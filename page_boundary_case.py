"""Rectify a visible page using independently sampled boundary evidence."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from cascade import LocalOCR, boundary, normalize, full_frame, project, checks, line_metrics, summarize, validate_text
from safety_gate import check_safety_gate, original_ink
from curved_rules import straight_rules
from full_frame_case import footprint_sharpness


def fit_edges(image, quad):
    lab=cv2.GaussianBlur(cv2.cvtColor(image,cv2.COLOR_BGR2LAB).astype(np.float32),(5,5),0)
    center=quad.mean(axis=0)
    fits=[]; validation=[]; reports=[]
    for start,end in zip(quad,np.roll(quad,-1,axis=0)):
        direction=(end-start)/np.linalg.norm(end-start)
        normal=np.array([-direction[1],direction[0]])
        if np.dot(center-(start+end)/2,normal)<0: normal=-normal
        samples=start+np.linspace(.04,.96,70)[:,None]*(end-start)
        offsets=np.arange(-max(8,int(.025*min(image.shape[:2]))),max(8,int(.025*min(image.shape[:2])))+1)
        coords=samples[:,None,:]+offsets[None,:,None]*normal
        inside=coords+2*normal; outside=coords-2*normal
        def sample(points):
            return cv2.remap(lab,points[:,:,0].astype(np.float32),points[:,:,1].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        delta=sample(inside)-sample(outside)
        score=np.linalg.norm(delta,axis=2)
        index=np.argmax(score,axis=1)
        strength=score[np.arange(len(samples)),index]
        points=coords[np.arange(len(samples)),index]
        valid=strength>=8
        train=points[::2][valid[::2]]; held=points[1::2][valid[1::2]]
        if len(train)<20 or len(held)<20: raise ValueError('edge gradient support below 20/35 independent samples')
        along=(train-start)@direction; across=(train-start)@normal
        hypotheses=[]
        for first in range(len(train)):
            for second in range(first+1,len(train)):
                if abs(along[second]-along[first])<.25*np.linalg.norm(end-start): continue
                slope=(across[second]-across[first])/(along[second]-along[first])
                intercept=across[first]-slope*along[first]
                inlier=abs(across-slope*along-intercept)<2.
                hypotheses.append((int(inlier.sum()),-float(np.median(abs(across-slope*along-intercept))),inlier))
        if not hypotheses: raise ValueError('edge fit has insufficient span')
        inlier=max(hypotheses,key=lambda item:item[:2])[2]
        slope,intercept=np.polyfit(along[inlier],across[inlier],1)
        held_coordinates=coords[1::2]
        held_scores=score[1::2]
        residuals=abs((held_coordinates-start)@normal-slope*((held_coordinates-start)@direction)-intercept)
        supported=(residuals<3.)&(held_scores>=8)&(held_scores>=.5*np.max(held_scores,axis=1,keepdims=True))
        selected=np.argmax(np.where(supported,held_scores,-1),axis=1)
        supported_rows=np.any(supported,axis=1)
        held=held_coordinates[np.arange(len(selected)),selected][supported_rows]
        held_error=residuals[np.arange(len(selected)),selected][supported_rows]
        support=float(np.mean(supported_rows))
        if not len(held_error): raise ValueError('no independent gradient support')
        report=dict(training_points=len(train),heldout_points=len(held),heldout_support_fraction=support,heldout_p90_px=float(np.percentile(held_error,90)),support_threshold=.85)
        reports.append(report)
        if support<.85: raise ValueError('edge held-out support below 85%: '+json.dumps(reports))
        line=np.array([start+intercept*normal,end+(intercept+slope*np.linalg.norm(end-start))*normal])
        fits.append(np.cross(*np.column_stack((line,np.ones(2)))))
        validation.append(held)
    corners=[]
    for previous,current in zip(np.roll(fits,1,axis=0),fits):
        point=np.cross(previous,current)
        if abs(point[2])<1e-9: raise ValueError('parallel adjacent edges')
        corners.append(point[:2]/point[2])
    return np.float32(corners),validation,reports


def fitted_segment(points):
    direction,center=cv2.fitLine(np.asarray(points,np.float32),cv2.DIST_HUBER,0,.01,.01).reshape(2,2)
    coordinates=(points-center)@direction
    return np.array([center+coordinates.min()*direction,center+coordinates.max()*direction])


def compensate_resampling(image, footprint):
    """Bounded unsharp compensation; never exceed local channel extrema."""
    source=image.astype(np.float32)
    blurred=cv2.GaussianBlur(source,(0,0),.7)
    correction=np.clip(.15*(source-blurred),-3.,3.)
    kernel=np.ones((3,3),np.uint8)
    enhanced=np.clip(source+correction,cv2.erode(image,kernel),cv2.dilate(image,kernel))
    interior=cv2.erode(footprint,np.ones((9,9),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    result=image.copy(); result[interior]=np.rint(enhanced[interior]).astype(np.uint8)
    return result,dict(sigma=.7,amount=.15,max_channel_change=int(np.max(abs(result.astype(np.int16)-image.astype(np.int16)))),local_extrema_bounded=True)


def execute(source,output):
    output.mkdir(parents=True,exist_ok=False)
    with Image.open(source) as opened:
        orientation=int(opened.getexif().get(274,1))
        original=np.asarray(ImageOps.exif_transpose(opened).convert('RGB'))[:,:,::-1].copy()
    report=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),source_dimensions=list(original.shape[:2][::-1]),exif_orientation=orientation,metric_identifiability='METRIC_UNOBSERVABLE',license_manifest='../LICENSE-MANIFEST.json',attempted_actions=[])
    candidates=[]
    for gamma in (1.,.8,1.25):
        quad,metrics=boundary(normalize(original,gamma))
        if quad is None: continue
        try:
            refined,held,edges=fit_edges(original,quad)
            if not cv2.isContourConvex(refined): raise ValueError('nonconvex boundary')
            candidates.append((min(item['heldout_support_fraction'] for item in edges),refined,held,edges,metrics))
        except ValueError as error:
            report['attempted_actions'].append(dict(gamma=gamma,rejection=str(error)))
    if not candidates:
        report.update(status='UNPROCESSABLE',root_cause='UNVERIFIED_BOUNDARY')
        (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8'); return report
    _,quad,held,edge_metrics,boundary_metrics=max(candidates,key=lambda item:item[0])
    candidate,matrix,reprojection,condition=full_frame(original,quad)
    size=candidate.shape[:2][::-1]
    candidate=cv2.warpPerspective(original,matrix,size,flags=cv2.INTER_LANCZOS4,borderValue=(255,255,255))
    footprint=cv2.warpPerspective(np.full(original.shape[:2],255,np.uint8),matrix,size,flags=cv2.INTER_NEAREST)
    raw_candidate=candidate.copy()
    candidate,compensation=compensate_resampling(candidate,footprint)
    page=np.zeros(original.shape[:2],np.uint8)
    cv2.fillConvexPoly(page,np.rint(quad).astype(np.int32),255)
    mask=cv2.warpPerspective(page,matrix,size,flags=cv2.INTER_NEAREST)
    ocr=LocalOCR(); source_boxes=ocr(original); boxes=ocr(candidate)
    safe=check_safety_gate(np.full(original.shape[:2],255,np.uint8),original_ink(original),source_boxes,matrix,size,(0,0,*size))
    groups={'horizontal':[fitted_segment(project(held[index],matrix)) for index in (0,2)],'vertical':[fitted_segment(project(held[index],matrix)) for index in (1,3)]}
    left,top,width,height=cv2.boundingRect(mask)
    roi=candidate[top:top+height,left:left+width]
    roi_mask=mask[top:top+height,left:left+width]
    internal=straight_rules(roi,roi_mask)
    internal_segments=[model['points']+[left,top] for model in internal]
    groups['horizontal']+=internal_segments
    geometry=line_metrics(groups)
    criteria=[('horizontal_count','>=',2),('vertical_count','>=',2),('horizontal_angle_median','<',.5),('vertical_angle_median','<',.5),('horizontal_angle_std','<',1.),('vertical_angle_std','<',1.),('horizontal_spacing_difference_ratio','<=',.02)]
    geometry_fail=checks(geometry,criteria)
    info=summarize(candidate,boxes)
    text_mask=np.zeros(mask.shape,np.uint8)
    inside_boxes=[]
    for text,confidence,polygon in boxes:
        center=np.rint(polygon.mean(axis=0)).astype(int)
        if 0<=center[0]<size[0] and 0<=center[1]<size[1] and mask[center[1],center[0]]:
            inside_boxes.append((text,confidence,polygon))
            if confidence>.6: cv2.fillPoly(text_mask,[polygon.astype(np.int32)],255)
    info.update(summarize(candidate,inside_boxes))
    info['canvas_text_coverage']=info['text_coverage']
    info['text_coverage']=float(np.count_nonzero((text_mask>0)&(mask>0))/np.count_nonzero(mask))
    source_sharp=footprint_sharpness(original,page); after_sharp=footprint_sharpness(candidate,mask)
    info.update(source_laplacian_variance=source_sharp,post_warp_laplacian_variance=after_sharp,raw_resampling_laplacian_variance=footprint_sharpness(raw_candidate,mask),sharpness_retention_ratio=after_sharp/max(source_sharp,1e-9),laplacian_variance=after_sharp)
    report['resampling_compensation']=compensation
    info.update(structural_horizontal_count=len(internal_segments),structural_vertical_count=0)
    ocr_fail=validate_text(info)+checks(info,[('source_laplacian_variance','>',50),('sharpness_retention_ratio','>=',.95)])
    accepted=not geometry_fail and not ocr_fail and safe['passed'] and safe['ink_coverage_retained']==1.
    status='RECTIFIED_VISUAL_VALID' if accepted else 'DIAGNOSTIC_ONLY'
    report.update(status=status,output_mode=status,page_crop_status='VERIFIED_VISIBLE_BOUNDARY_UNCROPPED',aspect_ratio_status='NON_METRIC',boundary=dict(quad=quad.tolist(),edges=edge_metrics,corner_fit_reprojection_error=reprojection,jacobian_condition=condition,**boundary_metrics),reference_method='Lab_gradient_RANSAC_heldout_edges_and_internal_rules',safety=safe,final_metrics={**geometry,**info},geometry_rejections=geometry_fail,ocr_rejections=ocr_fail,rejection_reasons=geometry_fail+ocr_fail+safe['violations'],transform=matrix.tolist())
    overlay=candidate.copy()
    for name,segments in groups.items():
        for segment in segments: cv2.line(overlay,tuple(np.rint(segment[0]).astype(int)),tuple(np.rint(segment[1]).astype(int)),(255,0,0) if name=='horizontal' else (0,255,0),2)
    cv2.imwrite(str(output/'boundary_mask.png'),page); cv2.imwrite(str(output/'corrected_mask.png'),mask); cv2.imwrite(str(output/'line_evidence.png'),overlay)
    cv2.imwrite(str(output/('corrected_candidate.png' if accepted else 'diagnostic.png')),candidate)
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8'); return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('source',type=Path); parser.add_argument('output',type=Path)
    args=parser.parse_args(); result=execute(args.source,args.output)
    print(json.dumps({key:result.get(key) for key in ('status','final_metrics','rejection_reasons')},indent=2))
