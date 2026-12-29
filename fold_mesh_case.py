"""Automatic fold-aware mesh candidate with full-frame geometric safety checks."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from cascade import LocalOCR, summarize, checks, validate_text
from screen_document_case import document_boxes, ink_text_rows
from borderless_roll import roll_metrics, cross_validated_models
from visual_rectification import angles
from safety_gate import original_ink
from full_frame_case import footprint_sharpness
from page_boundary_case import compensate_resampling


def paper_mask(image):
    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
    threshold, binary = cv2.threshold(cv2.GaussianBlur(saturation, (5, 5), 0), 0, 255, cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError('no chromatic boundary')
    contour = max(contours, key=cv2.contourArea)
    mask = np.zeros_like(binary)
    cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
    fraction = np.mean(mask>0)
    if not .2<=fraction<=.95 or np.any(mask[[0,-1]]) or np.any(mask[:,[0,-1]]):
        raise ValueError('complete chromatic boundary not verified')
    contrast = float(np.median(saturation[mask==0])-np.median(saturation[mask>0]))
    if contrast<25:
        raise ValueError('chromatic separation below 25')
    return mask, dict(area_fraction=float(fraction), saturation_threshold=float(threshold), saturation_contrast=contrast)


def edge_fold(mask, start, end, axis, high):
    """Fit a continuous two-segment edge from alternate contour samples."""
    low, upper = sorted((int(start[axis]), int(end[axis])))
    positions = np.arange(low+4, upper-3)
    samples = []
    for position in positions:
        indices = np.flatnonzero(mask[:,position] if axis==0 else mask[position,:])
        if len(indices): samples.append((position,indices[-1] if high else indices[0]))
    points = np.asarray(samples,float)
    if len(points)<40: raise ValueError('insufficient edge samples')
    extent = points[-1,0]-points[0,0]
    x = (points[:,0]-points[0,0])/extent
    y = points[:,1]
    train = np.arange(len(x))%2==0
    held = ~train
    straight = np.column_stack((np.ones(len(x)),x))
    base_coef = np.linalg.lstsq(straight[train],y[train],rcond=None)[0]
    base_error = float(np.sqrt(np.mean((straight[held]@base_coef-y[held])**2)))
    alternatives=[]
    for kink in np.linspace(.25,.75,51):
        matrix=np.column_stack((straight,np.maximum(x-kink,0)))
        coef=np.linalg.lstsq(matrix[train],y[train],rcond=None)[0]
        error=float(np.sqrt(np.mean((matrix[held]@coef-y[held])**2)))
        alternatives.append((error,kink,coef))
    error,kink,coef=min(alternatives,key=lambda item:item[0])
    improvement=1-error/max(base_error,1e-9)
    point=np.array([points[0,0]+kink*extent,coef[0]+coef[1]*kink])
    if axis==1: point=point[::-1]
    report=dict(point=point.tolist(),heldout_rms_px=error,straight_rms_px=base_error,improvement=improvement,fold_position_fraction=float(kink),samples=len(points),slope_change_deg=float(abs(np.degrees(np.arctan((coef[1]+coef[2])/extent)-np.arctan(coef[1]/extent)))))
    peaks=[]
    for selection in (train,held):
        outer=selection&((x<.2)|(x>.8))
        coef=np.linalg.lstsq(straight[outer],y[outer],rcond=None)[0]
        residual=y-straight@coef
        indexes=np.flatnonzero(selection&(x>=.3)&(x<=.7))
        values=np.abs(residual[indexes])
        index=indexes[int(np.argmax(values))]
        peaks.append((index,float(values.max()),float(np.std(residual[outer]))))
    first,second=peaks
    separation=abs(x[first[0]]-x[second[0]])
    if separation<=.035 and min(first[1],second[1])>=max(3.,3*max(first[2],second[2])):
        point=(points[first[0]]+points[second[0]])/2
        if axis==1: point=point[::-1]
        report.update(point=point.tolist(),method='independent_local_deviation',fold_position_fraction=float(np.mean(x[[first[0],second[0]]])),peak_separation_fraction=float(separation),peak_residual_px=min(first[1],second[1]),outer_noise_px=max(first[2],second[2]))
    elif base_error<1.5 or improvement<.25 or error>max(4.,.015*extent):
        raise ValueError('fold edge not identifiable: '+json.dumps(report))
    return point,report


def mesh_points(mask):
    contour=max(cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea).reshape(-1,2)
    sums=contour.sum(axis=1); differences=contour[:,0]-contour[:,1]
    tl,tr,br,bl=map(lambda point:point.astype(float),(contour[sums.argmin()],contour[differences.argmax()],contour[sums.argmax()],contour[differences.argmin()]))
    top,top_report=edge_fold(mask,tl,tr,0,False)
    bottom,bottom_report=edge_fold(mask,bl,br,0,True)
    left,left_report=edge_fold(mask,tl,bl,1,False)
    right,right_report=edge_fold(mask,tr,br,1,True)
    line1=np.cross(np.r_[top,1],np.r_[bottom,1]); line2=np.cross(np.r_[left,1],np.r_[right,1])
    center=np.cross(line1,line2)
    if abs(center[2])<1e-8: raise ValueError('fold directions degenerate')
    center=center[:2]/center[2]
    grid=np.array([[tl,top,tr],[left,center,right],[bl,bottom,br]])
    return grid,dict(top=top_report,bottom=bottom_report,left=left_report,right=right_report,center=center.tolist(),center_source='intersection of independently detected edge folds')


def build_maps(grid, shape, return_forward=False):
    widths=np.mean(np.linalg.norm(np.diff(grid,axis=1),axis=2),axis=0)
    heights=np.mean(np.linalg.norm(np.diff(grid,axis=0),axis=2),axis=1)
    if min(*widths,*heights)<20: raise ValueError('degenerate mesh cell')
    extent=max(shape[:2]); padding=int(np.ceil(.18*extent))+16
    xs=np.r_[0,padding,padding+np.cumsum(widths),2*padding+widths.sum()]
    ys=np.r_[0,padding,padding+np.cumsum(heights),2*padding+heights.sum()]
    expanded=np.concatenate((grid[:,:1]-(grid[:,1:2]-grid[:,:1])*padding/widths[0],grid,grid[:,-1:]+(grid[:,-1:]-grid[:,-2:-1])*padding/widths[-1]),axis=1)
    expanded=np.concatenate((expanded[:1]-(expanded[1:2]-expanded[:1])*padding/heights[0],expanded,expanded[-1:]+(expanded[-1:]-expanded[-2:-1])*padding/heights[-1]),axis=0)
    out_width,out_height=int(np.floor(xs[-1]))+1,int(np.floor(ys[-1]))+1
    map_x=np.full((out_height,out_width),-1,np.float32); map_y=map_x.copy()
    source_x=np.full(shape[:2],np.nan,np.float32); source_y=source_x.copy()
    determinants=[]; conditions=[]
    for row in range(len(ys)-1):
        for col in range(len(xs)-1):
            dst=np.float32([[xs[col],ys[row]],[xs[col+1],ys[row]],[xs[col+1],ys[row+1]],[xs[col],ys[row+1]]])
            src=np.float32([expanded[row,col],expanded[row,col+1],expanded[row+1,col+1],expanded[row+1,col]])
            for indices in ([0,1,2],[0,2,3]):
                a,b=dst[indices],src[indices]
                transform=cv2.getAffineTransform(a,b)
                determinant=float(np.linalg.det(transform[:,:2])); condition=float(np.linalg.cond(transform[:,:2]))
                determinants.append(determinant); conditions.append(condition)
                if determinant<=.2 or determinant>=5 or condition>5: raise ValueError('mesh jacobian outside bounds')
                for triangle,matrix,mx,my in ((a,transform,map_x,map_y),(b,cv2.invertAffineTransform(transform),source_x,source_y)):
                    x0,y0=np.maximum(np.floor(triangle.min(axis=0)).astype(int),0)
                    x1,y1=np.minimum(np.ceil(triangle.max(axis=0)).astype(int)+1,[mx.shape[1],mx.shape[0]])
                    if x1<=x0 or y1<=y0: continue
                    yy,xx=np.mgrid[y0:y1,x0:x1]
                    rel=np.stack((xx,yy),axis=-1)-triangle[0]
                    basis=np.column_stack((triangle[1]-triangle[0],triangle[2]-triangle[0]))
                    weights=rel@np.linalg.inv(basis).T
                    inside=(weights[:,:,0]>=-1e-5)&(weights[:,:,1]>=-1e-5)&(weights.sum(axis=2)<=1.00001)
                    mx[y0:y1,x0:x1][inside]=(matrix[0,0]*xx+matrix[0,1]*yy+matrix[0,2])[inside]
                    my[y0:y1,x0:x1][inside]=(matrix[1,0]*xx+matrix[1,1]*yy+matrix[1,2])[inside]
    valid=np.isfinite(source_x)&np.isfinite(source_y)
    if not valid.all(): raise ValueError('mesh does not cover complete source frame')
    margin=float(min(source_x.min(),source_y.min(),out_width-1-source_x.max(),out_height-1-source_y.max()))
    if margin<12: raise ValueError('mesh full-frame margin below 12')
    reconstructed_x=cv2.remap(map_x,source_x,source_y,cv2.INTER_LINEAR)
    reconstructed_y=cv2.remap(map_y,source_x,source_y,cv2.INTER_LINEAR)
    source_rows,source_cols=np.indices(shape[:2],dtype=np.float32)
    roundtrip=np.hypot(reconstructed_x-source_cols,reconstructed_y-source_rows)
    roundtrip_max=float(roundtrip.max())
    if roundtrip_max>1: raise ValueError('mesh inverse consistency error above 1 px')
    left=max(0,int(np.floor(source_x.min()))-16)
    top=max(0,int(np.floor(source_y.min()))-16)
    right=min(out_width,int(np.ceil(source_x.max()))+17)
    bottom=min(out_height,int(np.ceil(source_y.max()))+17)
    margin=float(min(source_x.min()-left,source_y.min()-top,right-1-source_x.max(),bottom-1-source_y.max()))
    map_x=map_x[top:bottom,left:right].copy()
    map_y=map_y[top:bottom,left:right].copy()
    report=dict(passed=True,full_source_frame_preserved=True,reference_space='pre_warp_original_ink',ink_coverage_retained=1.,min_ink_margin_px=margin,margin_threshold_px=12,crop_percent={'x':0.,'y':0.},clipped_components_count=0,dropped_components_count=0,folding=False,inverse_jacobian_min=min(determinants),inverse_jacobian_max=max(determinants),jacobian_condition_max=max(conditions),roundtrip_max_error_px=roundtrip_max,padding_only_crop=[left,top,right,bottom])
    if return_forward:
        return map_x,map_y,report,source_x-left,source_y-top
    return map_x,map_y,report


def local_polynomial(rows, shape):
    """Fit a bounded vertical displacement from independently held-out row slopes."""
    if len(rows)<8:
        return None, {'reason':'insufficient_rows','row_count':len(rows),'threshold':8}
    points=np.asarray(rows,float); scale=float(max(shape[:2])); center=np.array(shape[:2][::-1])/2
    normalized=(points-center)/scale
    first,second=normalized[:,0],normalized[:,1]
    delta=second-first
    features=np.column_stack((delta[:,0],.5*(second[:,0]**2-first[:,0]**2),second[:,0]*second[:,1]-first[:,0]*first[:,1]))
    target=delta[:,1]
    midpoint=normalized.mean(axis=1)
    if np.ptp(midpoint[:,0])<.2 or np.ptp(midpoint[:,1])<.15:
        return None, {'reason':'insufficient_spatial_support','x_span':float(np.ptp(midpoint[:,0])),'y_span':float(np.ptp(midpoint[:,1]))}
    errors=[]
    for index in range(len(rows)):
        keep=np.arange(len(rows))!=index
        if np.linalg.matrix_rank(features[keep])<3:
            return None,{'reason':'degenerate_polynomial_fit'}
        coefficient=np.linalg.lstsq(features[keep],target[keep],rcond=None)[0]
        errors.append(float(np.degrees(np.arctan2(target[index]-features[index]@coefficient,delta[index,0]))))
    coefficient=np.linalg.lstsq(features,target,rcond=None)[0]
    metrics=dict(valid_folds=len(errors),horizontal_angle_median=float(np.median(abs(np.array(errors)))),horizontal_angle_std=float(np.std(errors)),residuals_deg=errors,coefficients=coefficient.tolist())
    if metrics['horizontal_angle_median']>=.5 or metrics['horizontal_angle_std']>=1. or np.max(abs(coefficient))>.3:
        return None,metrics
    return coefficient,metrics


def internal_crease_candidates(image, mask, grid, mx, my, sx, sy):
    """Find coherent illumination ridges on alternating independent strips."""
    left,top,width,height=cv2.boundingRect(mask)
    inset=10
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype(np.float32)
    response=cv2.GaussianBlur(gray,(0,0),4)-cv2.GaussianBlur(gray,(0,0),18)
    region=response[top+inset:top+height-inset,left+inset:left+width-inset]
    projected=np.stack((cv2.remap(sx,grid[:,:,0].astype(np.float32),grid[:,:,1].astype(np.float32),cv2.INTER_LINEAR),cv2.remap(sy,grid[:,:,0].astype(np.float32),grid[:,:,1].astype(np.float32),cv2.INTER_LINEAR)),axis=-1)
    evidence=[]; candidates=[]
    for axis in (0,1):
        strips=np.array_split(region if axis==0 else region.T,8,axis=0)
        profiles=np.array([np.median(strip,axis=0) for strip in strips]); length=profiles.shape[1]
        origin=(left if axis==0 else top)+inset
        existing=float(np.median(projected[:,1,0] if axis==0 else projected[1,:,1]))-origin
        train=np.median(profiles[::2],axis=0)
        peaks=[index for index in range(int(.18*length),int(.82*length)) if abs(train[index])==max(abs(train[index-10:index+11]))]
        for index in sorted(peaks,key=lambda item:abs(train[item]),reverse=True)[:8]:
            sign=np.sign(train[index]); positions=[]; strengths=[]
            for profile in profiles:
                local=sign*profile[index-10:index+11]; offset=int(np.argmax(local))
                positions.append(index-10+offset); strengths.append(float(local[offset]))
            coordinate=np.arange(8)+.5; train_ids=np.arange(8)%2==0; held=~train_ids
            fit=np.polyfit(coordinate[train_ids],np.array(positions)[train_ids],1)
            rms=float(np.sqrt(np.mean((np.polyval(fit,coordinate[held])-np.array(positions)[held])**2)))
            support=int(np.sum(np.array(strengths)>=4)); strength=float(np.median(np.array(strengths)[held]))
            fraction=float(index/length); additional=bool(abs(index-existing)>.12*length)
            accepted=bool(support>=7 and strength>=5 and rms<=6)
            item=dict(orientation='vertical' if axis==0 else 'horizontal',position_fraction=fraction,heldout_rms_px=rms,heldout_strength=strength,support_strips=support,additional=additional,accepted=accepted,evidence_type='illumination_ridge_not_independent_metric_geometry')
            evidence.append(item)
            if not accepted or not additional: continue
            if axis==1:
                along=projected[1,:,0]; fraction_along=(along-(left+inset))/max(width-2*inset,1)*8
                point_x=along; point_y=origin+np.polyval(fit,fraction_along)
            else:
                along=projected[:,1,1]; fraction_along=(along-(top+inset))/max(height-2*inset,1)*8
                point_y=along; point_x=origin+np.polyval(fit,fraction_along)
            source=np.column_stack((cv2.remap(mx,point_x.astype(np.float32)[None,:],point_y.astype(np.float32)[None,:],cv2.INTER_LINEAR).ravel(),cv2.remap(my,point_x.astype(np.float32)[None,:],point_y.astype(np.float32)[None,:],cv2.INTER_LINEAR).ravel()))
            if np.any(source<0): continue
            insertion=1 if index<existing else 2
            new_grid=np.insert(grid, insertion, source, axis=0) if axis==1 else np.insert(grid,insertion,source,axis=1)
            candidates.append((new_grid,item))
    return candidates,evidence


def compose_horizontal(mx,my,source_x,source_y,coefficient):
    height,width=mx.shape; scale=float(max(height,width)); center=np.array([width,height])/2
    alpha,beta,gamma=coefficient
    source_norm_x=(source_x-center[0])/scale; source_norm_y=(source_y-center[1])/scale
    target_y=(source_norm_y*(1-gamma*source_norm_x)-alpha*source_norm_x-.5*beta*source_norm_x**2)*scale+center[1]
    top=int(np.floor(target_y.min()))-16; bottom=int(np.ceil(target_y.max()))+17
    yy,xx=np.mgrid[top:bottom,0:width].astype(np.float32)
    xn=(xx-center[0])/scale; yn=(yy-center[1])/scale
    divisor=1-gamma*xn
    if divisor.min()<.8 or divisor.max()>1.2: raise ValueError('horizontal pass Jacobian outside bounds')
    inverse_y=((yn+alpha*xn+.5*beta*xn*xn)/divisor)*scale+center[1]
    next_x=cv2.remap(mx,xx,inverse_y.astype(np.float32),cv2.INTER_LINEAR,borderValue=-1)
    next_y=cv2.remap(my,xx,inverse_y.astype(np.float32),cv2.INTER_LINEAR,borderValue=-1)
    return next_x,next_y,source_x,target_y-top,float(divisor.min())


def crop_audit(candidate_mask,source_x,source_y,ink,source_paper,padding=14):
    left,top,width,height=cv2.boundingRect(candidate_mask)
    x0=max(0,left-padding); y0=max(0,top-padding)
    x1=min(candidate_mask.shape[1],left+width+padding); y1=min(candidate_mask.shape[0],top+height+padding)
    protected=(source_paper>0)|(ink>0)
    inside=(source_x>=x0)&(source_x<=x1-1)&(source_y>=y0)&(source_y<=y1-1)
    paper=source_paper>0
    margin=float(min((source_x[protected]-x0).min(),(source_y[protected]-y0).min(),(x1-1-source_x[protected]).min(),(y1-1-source_y[protected]).min()))
    paper_margin=float(min((source_x[paper]-x0).min(),(source_y[paper]-y0).min(),(x1-1-source_x[paper]).min(),(y1-1-source_y[paper]).min()))
    crop_x=(candidate_mask.shape[1]-(x1-x0))/candidate_mask.shape[1]; crop_y=(candidate_mask.shape[0]-(y1-y0))/candidate_mask.shape[0]
    retention=float(np.mean(inside[ink>0])) if np.any(ink) else 1.
    return dict(rect=[x0,y0,x1,y1],ink_coverage_retained=retention,paper_coverage_retained=float(np.mean(inside[paper])),min_ink_margin_px=margin,paper_margin_px=paper_margin,crop_percent={'x':crop_x,'y':crop_y},passed=bool(inside[protected].all() and margin>=14 and max(crop_x,crop_y)<=.12))


def roi_sharpness(image,support):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    lap=cv2.Laplacian(gray,cv2.CV_64F)
    values=lap[support>0]
    return float(values.var()) if len(values) else 0.


def fragile_flags(metrics):
    flags=[]
    for name,threshold,direction in [('sharpness_retention_ratio',.95,'min'),('whole_page_sharpness_retention_ratio',.95,'min'),('horizontal_angle_median',.5,'max'),('horizontal_angle_std',1.,'max')]:
        measured=metrics.get(name)
        if measured is None: continue
        distance=abs(measured-threshold)/threshold*100
        if distance<=5:
            flags.append(dict(metric_name=name,measured=measured,threshold=threshold,direction=direction,distance_pct=distance,passing=measured>=threshold if direction=='min' else measured<threshold))
    return flags


def execute(source, output):
    cv2.setRNGSeed(42); np.random.seed(42)
    output.mkdir(parents=True,exist_ok=False)
    with Image.open(source) as opened:
        original=np.asarray(ImageOps.exif_transpose(opened).convert('RGB'))[:,:,::-1].copy()
        orientation=int(opened.getexif().get(274,1))
    report=dict(seed=42,fragile_flags=[],source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),source_dimensions=list(original.shape[:2][::-1]),exif_orientation=orientation,metric_identifiability='METRIC_UNOBSERVABLE',geometry_mode='FOLD_MESH',license_manifest='../LICENSE-MANIFEST.json')
    try:
        mask,boundary=paper_mask(original)
        grid,folds=mesh_points(mask)
        report.update(boundary=boundary,fold_evidence=folds,source_mesh=grid.tolist())
        mx,my,safety,sx,sy=build_maps(grid,original.shape,return_forward=True)
    except ValueError as error:
        report.update(status='UNPROCESSABLE',rejection=str(error))
        (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8'); return report
    candidate=cv2.remap(original,mx,my,cv2.INTER_LANCZOS4,borderValue=(255,255,255))
    candidate_mask=cv2.remap(mask,mx,my,cv2.INTER_NEAREST)
    ink=original_ink(original)
    support=cv2.bitwise_and(cv2.dilate(cv2.bitwise_and(ink,mask),np.ones((3,3),np.uint8)),cv2.erode(mask,np.ones((7,7),np.uint8)))
    source_sharp=roi_sharpness(original,support)
    ocr=LocalOCR(); original_boxes=document_boxes(ocr(original),mask); boxes=document_boxes(ocr(candidate),candidate_mask)
    def rows_for(image,boxes,mask):
        return ink_text_rows(image,boxes,mask,min_width_fraction=.15,separate_columns=True)
    before=roll_metrics(rows_for(original,original_boxes,mask))
    rows=rows_for(candidate,boxes,candidate_mask)
    geometry=roll_metrics(rows)
    six_candidates,crease_evidence=internal_crease_candidates(candidate,candidate_mask,grid,mx,my,sx,sy)
    report['fold_topology']={'rows':2,'cols':2,'vertex_grid':[3,3],'faces_count':4,'internal_creases':crease_evidence}
    report['six_face_trials']=[]
    for index,(trial_grid,evidence) in enumerate(six_candidates):
        trial_report={'crease':evidence,'vertex_grid':list(trial_grid.shape[:2]),'accepted':False}
        report['six_face_trials'].append(trial_report)
        try:
            nx,ny,trial_safety,tx,ty=build_maps(trial_grid,original.shape,return_forward=True)
        except ValueError as error:
            trial_report['rejection']=str(error); continue
        trial=cv2.remap(original,nx,ny,cv2.INTER_LANCZOS4,borderValue=(255,255,255))
        trial_mask=cv2.remap(mask,nx,ny,cv2.INTER_NEAREST)
        trial_boxes=document_boxes(ocr(trial),trial_mask)
        trial_rows=rows_for(trial,trial_boxes,trial_mask)
        trial_geometry=roll_metrics(trial_rows)
        trial_support=cv2.remap(support,nx,ny,cv2.INTER_NEAREST)
        ratio=roi_sharpness(trial,trial_support)/max(source_sharp,1e-9)
        trial_report.update(geometry=trial_geometry,sharpness_roi_ratio=ratio,safety=trial_safety,source_mesh=trial_grid.tolist())
        cv2.imwrite(str(output/f'six_face_trial_{index}.png'),trial)
        if trial_geometry['horizontal_count']>=max(4,len(rows)*.8) and trial_geometry['horizontal_angle_median']<geometry['horizontal_angle_median'] and trial_geometry['horizontal_angle_std']<geometry['horizontal_angle_std'] and ratio>=.95:
            grid=trial_grid; mx,my,sx,sy=nx,ny,tx,ty; safety=trial_safety
            candidate,candidate_mask,boxes,rows,geometry=trial,trial_mask,trial_boxes,trial_rows,trial_geometry
            trial_report['accepted']=True
            report.update(source_mesh=grid.tolist(),geometry_mode='FOLD_MESH_6F',fold_topology={'rows':grid.shape[0]-1,'cols':grid.shape[1]-1,'vertex_grid':list(grid.shape[:2]),'faces_count':6,'internal_creases':crease_evidence})
    coefficient,validation=local_polynomial(rows,candidate.shape)
    report['horizontal_pass']={'model':'POLY_AXIS_H','baseline':geometry,'heldout':validation,'accepted':False}
    if coefficient is not None:
        try:
            nx,ny,tx,ty,jac=compose_horizontal(mx,my,sx,sy,coefficient)
            yy,xx=np.indices(mask.shape,dtype=np.float32)
            error=float(np.hypot(cv2.remap(nx,tx,ty,cv2.INTER_LINEAR)-xx,cv2.remap(ny,tx,ty,cv2.INTER_LINEAR)-yy).max())
            margin=float(min(tx.min(),ty.min(),nx.shape[1]-1-tx.max(),nx.shape[0]-1-ty.max()))
            report['horizontal_pass'].update(roundtrip_max_error_px=error,margin_px=margin,jacobian_min=jac)
            if error<=1 and margin>=14:
                trial=cv2.remap(original,nx,ny,cv2.INTER_LANCZOS4,borderValue=(255,255,255))
                trial_mask=cv2.remap(mask,nx,ny,cv2.INTER_NEAREST)
                trial_boxes=document_boxes(ocr(trial),trial_mask)
                trial_geometry=roll_metrics(rows_for(trial,trial_boxes,trial_mask))
                report['horizontal_pass']['remeasured']=trial_geometry
                trial_support=cv2.remap(support,nx,ny,cv2.INTER_NEAREST)
                if not checks(trial_geometry,[('horizontal_count','>=',4),('horizontal_angle_median','<',.5),('horizontal_angle_std','<',1.)]) and roi_sharpness(trial,trial_support)>=.95*source_sharp:
                    mx,my,sx,sy=nx,ny,tx,ty
                    candidate,candidate_mask,boxes,geometry=trial,trial_mask,trial_boxes,trial_geometry
                    safety.update(min_ink_margin_px=margin,roundtrip_max_error_px=error,horizontal_jacobian_min=jac)
                    report['horizontal_pass']['accepted']=True
        except ValueError as error:
            report['horizontal_pass']['rejection']=str(error)
    mapped_support=cv2.remap(support,mx,my,cv2.INTER_NEAREST)
    raw_sharp=roi_sharpness(candidate,mapped_support)
    if raw_sharp<.95*source_sharp:
        enhanced,compensation=compensate_resampling(candidate,candidate_mask)
        enhanced[mapped_support==0]=candidate[mapped_support==0]
        if roi_sharpness(enhanced,mapped_support)>raw_sharp:
            candidate=enhanced; report['resampling_compensation']=compensation
            boxes=document_boxes(ocr(candidate),candidate_mask)
            geometry=roll_metrics(rows_for(candidate,boxes,candidate_mask))
    info=summarize(candidate,boxes)
    sharp=roi_sharpness(candidate,mapped_support)
    whole_ratio=footprint_sharpness(candidate,candidate_mask)/max(footprint_sharpness(original,mask),1e-9)
    info.update(source_laplacian_variance=source_sharp,post_warp_laplacian_variance=sharp,sharpness_retention_ratio=sharp/max(source_sharp,1e-9),raw_resampling_laplacian_variance=raw_sharp,whole_page_sharpness_retention_ratio=whole_ratio,sharpness_roi_pixels=int(np.count_nonzero(mapped_support)))
    crop=crop_audit(candidate_mask,sx,sy,ink,mask,padding=16)
    report['crop_attempt']=crop
    x0,y0,x1,y1=crop['rect']
    crop_status='CROP_REJECTED_CONTENT_SAFETY'
    if crop['passed']:
        candidate=candidate[y0:y1,x0:x1]; candidate_mask=candidate_mask[y0:y1,x0:x1]
        safety.update(min_ink_margin_px=crop['min_ink_margin_px'],crop_percent=crop['crop_percent'])
        crop_status='PAPER_CROP_ACCEPTED'
    else:
        cv2.imwrite(str(output/'paper_crop_rejected_diagnostic.png'),candidate[y0:y1,x0:x1])
    failures=checks(geometry,[('horizontal_count','>=',4),('horizontal_angle_median','<',.5),('horizontal_angle_std','<',1.)])
    failures+=checks(info,[('valid_word_count','>=',10),('source_laplacian_variance','>',50),('sharpness_retention_ratio','>=',.95)])
    if not crop['passed']:
        report['crop_rejection_reasons']=checks(crop,[('ink_coverage_retained','>=',.995),('min_ink_margin_px','>=',14)])+checks(crop['crop_percent'],[('x','<=',.12),('y','<=',.12)])
        failures.extend(report['crop_rejection_reasons'])
    if not report['horizontal_pass']['accepted']:
        failures.append(dict(metric_name='independent_horizontal_validation',measured_value=validation.get('horizontal_angle_median'),threshold=.5,reason_text='held-out correction and final geometry not jointly verified'))
    mode='ROLL_ALIGNED_VISUAL_VALID' if not failures else 'DIAGNOSTIC_ONLY'
    report.update(status=mode,output_mode=mode,safety=safety,geometry_before=before,final_metrics={**geometry,**info},rejection_reasons=failures,page_crop_status=crop_status,fragile_flags=fragile_flags({**geometry,**info}))
    overlay=original.copy()
    for line in list(grid)+list(grid.transpose(1,0,2)):
        cv2.polylines(overlay,[np.rint(line).astype(np.int32)],False,(0,0,255),2)
    cv2.imwrite(str(output/'mesh_evidence.png'),overlay); cv2.imwrite(str(output/'boundary_mask.png'),mask)
    cv2.imwrite(str(output/'corrected_mask.png'),candidate_mask); cv2.imwrite(str(output/'diagnostic.png'),candidate)
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8'); return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('source',type=Path); parser.add_argument('output',type=Path)
    args=parser.parse_args(); result=execute(args.source,args.output)
    print(json.dumps({key:result.get(key) for key in ('status','rejection','final_metrics','rejection_reasons','safety')},indent=2))
