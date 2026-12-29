"""Full-frame preservation and horizontal alignment of documents in screen views."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from cascade import LocalOCR, checks, summarize
from partial_boundary import visible_paper
from curved_rules import straight_rules
from visual_rectification import angles, text_segments, map_segments, render_full
from borderless_roll import roll_metrics, cross_validated_models
from safety_gate import check_safety_gate, original_ink
from full_frame_case import footprint_sharpness
from page_boundary_case import compensate_resampling


def document_boxes(boxes, mask):
    selected=[]
    for box in boxes:
        polygon=box[2]
        region=np.zeros(mask.shape,np.uint8)
        cv2.fillPoly(region,[np.rint(polygon).astype(np.int32)],255)
        if np.count_nonzero((region>0)&(mask>0))/max(1,np.count_nonzero(region))>=.95:
            selected.append(box)
    return selected


def long_text_rows(boxes, mask):
    _,_,width,_=cv2.boundingRect(mask)
    return [segment for segment in text_segments(boxes,mask.shape) if np.ptp(segment[:,0])>=.25*width]


def ink_text_rows(image,boxes,mask,angle_limit=5.,inverse_axis=None,min_width_fraction=.25,separate_columns=False):
    """Estimate baseline direction by maximizing the concentration of ink projections."""
    _,_,width,_=cv2.boundingRect(mask)
    result=[]
    for text,confidence,polygon in boxes:
        if confidence<=.6 or len(polygon)!=4 or np.ptp(polygon[:,0])<min_width_fraction*width: continue
        left,top=np.maximum(0,np.floor(polygon.min(axis=0)).astype(int))
        right,bottom=np.minimum(image.shape[:2][::-1],np.ceil(polygon.max(axis=0)).astype(int)+1)
        if right-left<30 or bottom-top<8: continue
        gray=cv2.cvtColor(image[top:bottom,left:right],cv2.COLOR_BGR2GRAY).astype(np.float32)
        roi=np.zeros(gray.shape,np.uint8); cv2.fillPoly(roi,[np.rint(polygon-[left,top]).astype(np.int32)],255)
        darkness=cv2.GaussianBlur(gray,(0,0),max(2.,gray.shape[0]*.2))-gray
        values=darkness[roi>0]
        if len(values)<100: continue
        noise=max(1.,1.4826*np.median(abs(values-np.median(values))))
        signal=np.percentile(values,90)
        if signal/noise<1.5: continue
        yy,xx=np.nonzero((roi>0)&(darkness>max(1.5*noise,.3*signal)))
        if len(xx)<80 or np.ptp(xx)<.7*(right-left): continue
        weights=darkness[yy,xx]; center=np.average(xx,weights=weights)
        if inverse_axis is not None:
            mapped=np.empty(len(yy),float)
            for column in np.unique(xx):
                selected=xx==column
                mapped[selected]=np.interp(yy[selected]+top,inverse_axis[:,column+left],np.arange(inverse_axis.shape[0]))
            yy=mapped-mapped.min()
        grid=np.arange(-angle_limit,angle_limit+.001,.1); scores=[]
        for angle in grid:
            positions=yy-np.tan(np.radians(angle))*(xx-center)+right-left
            lower=np.floor(positions).astype(int); fraction=positions-lower
            bins=max(2*(right-left)+bottom-top+2,int(lower.max())+2)
            projection=np.bincount(lower,weights*(1-fraction),minlength=bins)+np.bincount(lower+1,weights*fraction,minlength=bins)
            projection=cv2.GaussianBlur(projection.astype(np.float32)[:,None],(1,5),.7).ravel()
            scores.append(float(np.dot(projection,projection)))
        index=int(np.argmax(scores))
        if index in (0,len(grid)-1) or scores[index] < 1.01*np.median(scores): continue
        yc=float(np.average(yy,weights=weights))+top
        x1,x2=float(xx.min()+left),float(xx.max()+left); slope=np.tan(np.radians(grid[index]))
        result.append(np.array([[x1,yc-slope*(center+left-x1)],[x2,yc+slope*(x2-center-left)]]))
    independent=[]
    for segment in sorted(result,key=lambda item:-np.ptp(item[:,0])):
        if not any(abs(segment.mean(axis=0)[1]-other.mean(axis=0)[1])<max(4,.008*mask.shape[0]) and (not separate_columns or abs(segment.mean(axis=0)[0]-other.mean(axis=0)[0])<.15*width) for other in independent): independent.append(segment)
    return sorted(independent,key=lambda segment:segment.mean(axis=0)[1])


def execute(source,output):
    output.mkdir(parents=True,exist_ok=False)
    with Image.open(source) as opened:
        orientation=int(opened.getexif().get(274,1))
        original=np.asarray(ImageOps.exif_transpose(opened).convert('RGB'))[:,:,::-1].copy()
    mask,boundary=visible_paper(original)
    report=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),source_dimensions=list(original.shape[:2][::-1]),exif_orientation=orientation,boundary=boundary,metric_identifiability='METRIC_UNOBSERVABLE',license_manifest='../LICENSE-MANIFEST.json')
    if mask is None:
        report.update(status='UNPROCESSABLE',root_cause='NO_VISIBLE_DOCUMENT_REGION')
        (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8'); return report
    ocr=LocalOCR(); boxes=ocr(original); inside=document_boxes(boxes,mask)
    rules=[model['points'] for model in straight_rules(original,mask)]
    rows=long_text_rows(inside,mask)
    pixel_rows=ink_text_rows(original,inside,mask)
    candidates=[('identity',np.eye(3),None)]
    rule_angles=angles(rules) if len(rules) else np.array([])
    if len(rules)>=2 and np.ptp(rule_angles)<.5 and abs(np.median(rule_angles))<=5:
        angle=float(np.median(rule_angles))
        center=tuple(np.array(original.shape[:2][::-1],float)/2)
        candidates.append(('separator_consensus_rigid_roll',np.vstack((cv2.getRotationMatrix2D(center,angle,1.),[0,0,1.])),None))
    models,model_report=cross_validated_models(rows,[1.]*len(rows),original.shape)
    for method,matrix,cross in models:
        if method=='rigid_roll' and cross['valid_folds']==len(rows):
            candidates.append(('text_consensus_rigid_roll',matrix,cross))
    footprint=np.full(original.shape[:2],255,np.uint8); ink=original_ink(original)
    criteria=[('horizontal_count','>=',4),('horizontal_angle_median','<',.5),('horizontal_angle_std','<',1.)]
    rule_criteria=[('horizontal_count','>=',2),('horizontal_angle_median','<',.5),('horizontal_angle_std','<',1.)]
    attempts=[]; best=None
    for name,matrix,cross in candidates:
        candidate,matrix=render_full(original,matrix)
        size=candidate.shape[:2][::-1]
        if name!='identity':
            candidate=cv2.warpPerspective(original,matrix,size,flags=cv2.INTER_LANCZOS4,borderValue=(255,255,255))
        candidate_mask=cv2.warpPerspective(mask,matrix,size,flags=cv2.INTER_NEAREST)
        transformed_frame=cv2.warpPerspective(footprint,matrix,size,flags=cv2.INTER_NEAREST)
        raw_sharp=footprint_sharpness(candidate,candidate_mask); source_sharp=footprint_sharpness(original,mask)
        compensation=None
        if name!='identity' and source_sharp>50 and raw_sharp/source_sharp<.95:
            candidate,compensation=compensate_resampling(candidate,transformed_frame)
        safe=check_safety_gate(footprint,ink,boxes,matrix,size,(0,0,*size))
        final_boxes=document_boxes(ocr(candidate),candidate_mask)
        final_rows=long_text_rows(final_boxes,candidate_mask)
        final_pixel_rows=ink_text_rows(candidate,final_boxes,candidate_mask)
        final_rules=[model['points'] for model in straight_rules(candidate,candidate_mask)]
        geom=roll_metrics(final_rows)
        held=roll_metrics(map_segments(rows,matrix) if rows else []) if cross is None else {**cross,'horizontal_count':cross['valid_folds']}
        separators=roll_metrics(final_rules)
        pixel_geom=roll_metrics(final_pixel_rows)
        pixel_held=roll_metrics(map_segments(pixel_rows,matrix) if pixel_rows else [])
        failures=checks(pixel_geom,criteria)+checks(pixel_held,criteria)+checks(separators,rule_criteria)
        info=summarize(candidate,final_boxes)
        text_mask=np.zeros(candidate_mask.shape,np.uint8)
        for _,confidence,polygon in final_boxes:
            if confidence>.6: cv2.fillPoly(text_mask,[polygon.astype(np.int32)],255)
        info['canvas_text_coverage']=info['text_coverage']
        info['text_coverage']=float(np.count_nonzero((text_mask>0)&(candidate_mask>0))/max(1,np.count_nonzero(candidate_mask)))
        sharp=footprint_sharpness(candidate,candidate_mask)
        info.update(layout_class='SCREEN_DOCUMENT_VIEW',source_laplacian_variance=source_sharp,post_warp_laplacian_variance=sharp,sharpness_retention_ratio=sharp/max(source_sharp,1e-9),raw_resampling_laplacian_variance=raw_sharp,laplacian_variance=sharp)
        quality_fail=checks(info,[('valid_word_count','>=',10),('text_coverage','>=',.15),('source_laplacian_variance','>',50),('sharpness_retention_ratio','>=',.95)])
        accepted=not failures and not quality_fail and safe['passed'] and safe['ink_coverage_retained']==1.
        result=dict(method=name,geometry=pixel_geom,independent_text_geometry=pixel_held,separator_geometry=separators,ocr_box_geometry=geom,ocr_box_validation=held,source_pixel_text_geometry=roll_metrics(pixel_rows),ocr=info,safety=safe,geometry_rejections=failures,ocr_rejections=quality_fail,accepted=accepted,transform=matrix.tolist(),resampling_compensation=compensation)
        attempts.append(result)
        score=(accepted,safe['passed'],not quality_fail,-len(failures),-(pixel_geom['horizontal_angle_median'] if pixel_geom['horizontal_angle_median'] is not None else 90))
        if best is None or score>best[0]: best=(score,result,candidate,candidate_mask,final_pixel_rows,final_rules)
    _,chosen,candidate,candidate_mask,final_rows,final_rules=best
    status='ROLL_ALIGNED_VISUAL_VALID' if chosen['accepted'] else 'DIAGNOSTIC_ONLY'
    report.update(status=status,output_mode=status,geometry_mode='SCREEN_DOCUMENT_VIEW_RIGID_ROLL',vertical_reference_status='NO_VERTICAL_STRUCTURAL_REFERENCE',perspective_status='UNOBSERVABLE_NO_VERTICAL_REFERENCE',page_crop_status='PARTIAL_BOUNDARY_UNCROPPED',aspect_ratio_status='UNCHANGED_UNCROPPED',reference_method='document_separator_rules_and_ink_projection_baselines',geometry_before=roll_metrics(pixel_rows),source_separator_geometry=roll_metrics(rules),text_model=model_report,attempted_actions=attempts,final_metrics={**chosen['geometry'],**chosen['ocr']},safety=chosen['safety'],rejection_reasons=chosen['geometry_rejections']+chosen['ocr_rejections']+chosen['safety']['violations'])
    overlay=candidate.copy()
    for segments,color in ((final_rows,(255,0,0)),(final_rules,(0,255,0))):
        for segment in segments: cv2.line(overlay,tuple(np.rint(segment[0]).astype(int)),tuple(np.rint(segment[1]).astype(int)),color,2)
    cv2.imwrite(str(output/'boundary_mask.png'),mask); cv2.imwrite(str(output/'corrected_mask.png'),candidate_mask); cv2.imwrite(str(output/'line_evidence.png'),overlay)
    cv2.imwrite(str(output/('corrected_candidate.png' if chosen['accepted'] else 'diagnostic.png')),candidate)
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8'); return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('source',type=Path); parser.add_argument('output',type=Path)
    args=parser.parse_args(); report=execute(args.source,args.output)
    print(json.dumps({key:report.get(key) for key in ('status','final_metrics','rejection_reasons')},indent=2))
