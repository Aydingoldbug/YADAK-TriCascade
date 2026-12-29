"""Conservative visual alignment for tightly framed, non-white documents."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from cascade import LocalOCR, checks, summarize
from safety_gate import check_safety_gate, original_ink
from visual_rectification import angles, fit_candidates, map_segments, render_full, text_segments
from frame_orientation import structural_segments, robust_roll, text_reference_rows, affine_axis_candidate
from borderless_roll import field_rows, roll_metrics, cross_validated_models


def boundary_evidence(image):
    height, width = image.shape[:2]
    lab = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2LAB), (9, 9), 0).astype(np.float32)
    gradients = np.sqrt(sum(cv2.Sobel(lab[:, :, channel], cv2.CV_32F, 1, 0)**2 +
                            cv2.Sobel(lab[:, :, channel], cv2.CV_32F, 0, 1)**2 for channel in range(3)))
    threshold = max(20., float(np.percentile(gradients, 90)))
    edge = np.uint8(gradients >= threshold)*255
    lines = cv2.HoughLinesP(edge, 1, np.pi/180, 70, minLineLength=int(.35*min(height,width)), maxLineGap=12)
    support = dict(top=0., bottom=0., left=0., right=0.)
    for x1,y1,x2,y2 in ([] if lines is None else lines[:,0]):
        dx,dy = abs(x2-x1),abs(y2-y1)
        if dx > 5*dy:
            if max(y1,y2) < .12*height: support['top'] = max(support['top'], dx/width)
            if min(y1,y2) > .88*height: support['bottom'] = max(support['bottom'], dx/width)
        if dy > 5*dx:
            if max(x1,x2) < .12*width: support['left'] = max(support['left'], dy/height)
            if min(x1,x2) > .88*width: support['right'] = max(support['right'], dy/height)
    return edge, {'status':'FULL_FRAME_UNVERIFIED_BOUNDARY', 'method':'Lab_gradient_Hough',
                  'gradient_threshold':threshold, 'side_line_support':support,
                  'physical_four_corners_verified':False, 'side_support_threshold':.6}


def column_segments(boxes, shape):
    height,width = shape[:2]
    polygons = [np.asarray(p, float) for _,c,p in boxes if c>.6 and len(p)==4]
    result = []
    for side in (0,1):
        points = np.array([(p[side]+p[3-side])/2 for p in polygons])
        if len(points)<5: continue
        candidates = []
        for first in points:
            for second in points:
                if abs(second[1]-first[1]) < .25*height: continue
                slope = (second[0]-first[0])/(second[1]-first[1])
                if abs(slope)>.15: continue
                distance = abs(points[:,0]-first[0]-slope*(points[:,1]-first[1]))
                inliers = points[distance<max(3,.006*width)]
                if len(inliers)>=5: candidates.append(inliers)
        if not candidates: continue
        inliers = max(candidates,key=lambda p:(len(p),np.ptp(p[:,1])))
        inliers = inliers[np.argsort(inliers[:,1])]
        if np.ptp(inliers[:,1]) < .25*height: continue
        train, held = inliers[::2], inliers[1::2]
        if len(held)<2: continue
        fit = np.polyfit(train[:,1], train[:,0],1)
        if np.max(abs(held[:,0]-np.polyval(fit,held[:,1]))) > max(3,.006*width): continue
        result.append(np.array([held[0],held[-1]]))
    return result


def measure(rows, columns):
    horizontal = angles(rows) if len(rows) else np.array([])
    vertical = angles(np.asarray(columns)[:,:,::-1]) if len(columns) else np.array([])
    return {'horizontal_count':len(rows),'vertical_count':len(columns),
            'horizontal_angle_median':float(np.median(abs(horizontal))) if len(horizontal) else None,
            'vertical_angle_median':float(np.median(abs(vertical))) if len(vertical) else None,
            'horizontal_angle_std':float(np.std(horizontal)) if len(horizontal) else None,
            'vertical_angle_std':float(np.std(vertical)) if len(vertical) else None,
            'horizontal_spacing_difference_ratio':float(np.ptp(np.tan(np.radians(horizontal)))) if len(horizontal)>=2 else None}


def execute(source, output):
    output.mkdir(parents=True, exist_ok=False)
    with Image.open(source) as opened:
        orientation=int(opened.getexif().get(274,1))
        original=np.asarray(ImageOps.exif_transpose(opened).convert('RGB'))[:,:,::-1].copy()
        _blur=cv2.GaussianBlur(original,(0,0),1.0)
        original=np.clip(original.astype(np.float32)+0.3*(original.astype(np.float32)-_blur.astype(np.float32)),0,255).astype(np.uint8)
    edge,boundary=boundary_evidence(original)
    ocr=LocalOCR()
    boxes=ocr(original)
    rows=text_reference_rows(boxes,original.shape)
    horizontal_edges,vertical_edges=structural_segments(original,boxes)
    columns=column_segments(boxes,original.shape)
    physical_columns=[segment for segment,_ in vertical_edges]
    columns+=physical_columns
    before=summarize(original,boxes)
    borderless=not vertical_edges and max(boundary['side_line_support'].values())<boundary['side_support_threshold']
    if borderless:
        return execute_roll(original,boxes,ocr,edge,boundary,source,output,orientation,before)
    initial=measure(rows,columns)
    candidates=[('identity',np.eye(3))]
    candidates.extend((method,matrix) for method,matrix,_ in fit_candidates(rows,original.shape))
    training=rows[::2]+[segment for segment,_ in horizontal_edges]
    roll=robust_roll(training)
    if roll is not None:
        center=tuple(np.array(original.shape[:2][::-1],float)/2)
        candidates.append(('robust_pixel_ocr_roll',np.vstack((cv2.getRotationMatrix2D(center,roll,1.),[0,0,1]))))
    axis=affine_axis_candidate(training,columns,original.shape)
    if axis is not None:
        candidates.append(('bounded_affine_axis',axis))
    criteria=[('horizontal_count','>=',4),('vertical_count','>=',2),('horizontal_angle_median','<',.5),
              ('vertical_angle_median','<',.5),('horizontal_angle_std','<',1.),('vertical_angle_std','<',1.),
              ('horizontal_spacing_difference_ratio','<=',.02)]
    attempts=[]
    best=None
    footprint=np.full(original.shape[:2],255,np.uint8)
    ink=original_ink(original)
    for name,matrix in candidates:
        candidate,transform=render_full(original,matrix)
        size=candidate.shape[:2][::-1]
        safe=check_safety_gate(footprint,ink,boxes,transform,size,(0,0,*size))
        new_boxes=ocr(candidate)
        new_rows=text_reference_rows(new_boxes,candidate.shape)
        mapped=cv2.warpPerspective(footprint,transform,size,flags=cv2.INTER_NEAREST)
        new_horizontal_edges,new_vertical_edges=structural_segments(candidate,new_boxes,mapped)
        new_columns=column_segments(new_boxes,candidate.shape)+[segment for segment,_ in new_vertical_edges]
        geom=measure(new_rows,new_columns)
        failures=checks(geom,criteria)
        held=measure(map_segments(rows[1::2],transform) if rows else [],map_segments(columns,transform) if columns else [])
        failures+=checks(held,criteria)
        failures+=checks({'independent_pixel_vertical_count':min(len(vertical_edges),len(new_vertical_edges))},[('independent_pixel_vertical_count','>=',1)])
        info=summarize(candidate,new_boxes)
        text_mask=np.zeros(mapped.shape,np.uint8)
        for _,confidence,poly in new_boxes:
            if confidence>.6: cv2.fillPoly(text_mask,[poly.astype(np.int32)],255)
        info['canvas_text_coverage']=info['text_coverage']
        info['text_coverage']=float(np.count_nonzero((mapped>0)&(text_mask>0))/max(1,np.count_nonzero(mapped)))
        compact=(len(rows)>=4 and before['valid_word_count']>=8 and before['ocr_confidence']>=.6 and original.shape[1]>original.shape[0]
                 and max(boundary['side_line_support'].values())<boundary['side_support_threshold'])
        info.update(layout_class='FULL_FRAME_DOCUMENT' if compact else 'UNCLASSIFIED',text_coverage_threshold=.10 if compact else .15)
        ocr_fail=checks(info,[('valid_word_count','>=',8 if compact else 10),('laplacian_variance','>',50),('text_coverage','>=',info['text_coverage_threshold'])])
        accepted=not failures and not ocr_fail and safe['passed'] and safe['ink_coverage_retained']==1.
        result=dict(method=name,geometry=geom,held_out_geometry=held,ocr=info,safety=safe,geometry_rejections=failures,ocr_rejections=ocr_fail,accepted=accepted,
                    vertical_reference_method='pixel_LSD_and_OCR_field_alignment',pixel_vertical_supported_fraction=[support for _,support in new_vertical_edges],pixel_horizontal_supported_fraction=[support for _,support in new_horizontal_edges],
                    vertical_reference_status='AUXILIARY' if new_vertical_edges else 'WEAK_OCR_ONLY',transform=transform.tolist())
        attempts.append(result)
        score=(accepted,safe['passed'],not ocr_fail, name=='identity' if failures else False,-len(failures), -(geom['horizontal_angle_median'] if geom['horizontal_angle_median'] is not None else 90))
        if best is None or score>best[0]: best=(score,result,candidate,new_rows,new_columns)
    _,chosen,candidate,new_rows,new_columns=best
    status='RECTIFIED_VISUAL_VALID' if chosen['accepted'] else 'DIAGNOSTIC_ONLY'
    report=dict(status=status,output_mode=status,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),source_dimensions=list(original.shape[:2][::-1]),exif_orientation=orientation,
                boundary=boundary,page_crop_status='FULL_FRAME_UNCROPPED',metric_identifiability='METRIC_UNOBSERVABLE',aspect_ratio_status='UNVERIFIED',
                metric_rejection_reasons=[dict(metric_name='physical_four_corners_verified',measured_value=False,threshold=True)],
                root_cause=None if chosen['accepted'] else 'INSUFFICIENT_INDEPENDENT_GEOMETRY',reference_method='robust_letter_rows_and_pixel_supported_edges',
                vertical_reference_method=chosen['vertical_reference_method'],vertical_reference_status=chosen['vertical_reference_status'],
                supported_fraction=chosen['pixel_vertical_supported_fraction'],source_pixel_vertical_supported_fraction=[support for _,support in vertical_edges],source_pixel_horizontal_supported_fraction=[support for _,support in horizontal_edges],robust_roll_deg=roll,
                ocr_before=before,geometry_before=initial,attempted_actions=attempts,final_metrics={**chosen['geometry'],**chosen['ocr']},
                rejection_reasons=chosen['geometry_rejections']+chosen['ocr_rejections']+chosen['safety']['violations'],safety=chosen['safety'],
                license_manifest='../LICENSE-MANIFEST.json')
    overlay=candidate.copy()
    for segments,color in ((new_rows,(255,0,0)),(new_columns,(0,255,0))):
        for segment in segments: cv2.line(overlay,tuple(np.rint(segment[0]).astype(int)),tuple(np.rint(segment[1]).astype(int)),color,2)
    cv2.imwrite(str(output/'boundary_evidence.png'),edge)
    cv2.imwrite(str(output/'line_evidence.png'),overlay)
    cv2.imwrite(str(output/('corrected_candidate.png' if chosen['accepted'] else 'diagnostic.png')),candidate)
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    return report


def footprint_sharpness(image, footprint):
    interior=cv2.erode(footprint,np.ones((5,5),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    response=cv2.Laplacian(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),cv2.CV_64F)
    return float(response[interior].var()) if interior.any() else 0.


def roll_sharpness_gate(source_value, post_value, method, transform):
    linear=transform[:2,:2]
    rigid=(method=='rigid_roll' and np.allclose(transform[2],[0,0,1],atol=1e-9)
           and np.allclose(linear.T@linear,np.eye(2),atol=1e-7) and np.linalg.det(linear)>0)
    retention=post_value/source_value if source_value>0 else 0.
    metrics=dict(source_laplacian_variance=source_value,post_warp_laplacian_variance=post_value,
                 sharpness_retention_ratio=retention,sharpness_retention_threshold=.95,
                 sharpness_policy='SOURCE_AND_RIGID_RETENTION' if rigid else 'ABSOLUTE_SOURCE_AND_OUTPUT')
    failures=checks(metrics,[('source_laplacian_variance','>',50)])
    if not (post_value>50 or (rigid and retention>=.95)):
        failures+=checks(metrics,[('sharpness_retention_ratio','>=',.95)] if rigid else [('post_warp_laplacian_variance','>',50)])
    return metrics,failures


def execute_roll(original, boxes, ocr, edge, boundary, source, output, orientation, before):
    rows,weights=field_rows(boxes,original.shape,original,True)
    models,model=cross_validated_models(rows,weights,original.shape)
    criteria=[('horizontal_count','>=',4),('horizontal_angle_median','<',.5),('horizontal_angle_std','<',1.)]
    candidates=[('identity',np.eye(3),None)]+models
    footprint=np.full(original.shape[:2],255,np.uint8)
    source_sharpness=footprint_sharpness(original,footprint)
    ink=original_ink(original)
    attempts=[]
    best=None
    for name,transform,cross in candidates:
        candidate,transform=render_full(original,transform)
        size=candidate.shape[:2][::-1]
        if name!='identity':
            candidate=cv2.warpPerspective(original,transform,size,flags=cv2.INTER_LANCZOS4,borderValue=(255,255,255))
        _blur=cv2.GaussianBlur(candidate,(0,0),1.0)
        candidate=np.clip(candidate.astype(np.float32)+0.3*(candidate.astype(np.float32)-_blur.astype(np.float32)),0,255).astype(np.uint8)
        safe=check_safety_gate(footprint,ink,boxes,transform,size,(0,0,*size))
        new_boxes=ocr(candidate)
        new_rows=field_rows(new_boxes,candidate.shape,candidate)
        geom=roll_metrics(new_rows)
        held=cross if cross is not None else {'valid_folds':0,'horizontal_angle_median':None,'horizontal_angle_std':None}
        failures=checks(geom,criteria)+checks(held,[('valid_folds','>=',max(5,len(rows))),('horizontal_angle_median','<',.5),('horizontal_angle_std','<',1.)])
        if name=='horizontal_pencil':
            rigid=next((entry for entry in model['models'] if entry['method']=='rigid_roll'),{})
            rigid_error=rigid.get('horizontal_angle_median')
            pencil_error=held.get('horizontal_angle_median')
            improvement=rigid_error-pencil_error if rigid_error is not None and pencil_error is not None else None
            failures+=checks({'cv_improvement_deg':improvement},[('cv_improvement_deg','>',.05)])
        info=summarize(candidate,new_boxes)
        mapped=cv2.warpPerspective(footprint,transform,size,flags=cv2.INTER_NEAREST)
        info['canvas_laplacian_variance']=info['laplacian_variance']
        info['laplacian_variance']=footprint_sharpness(candidate,mapped)
        info['sharpness_reference']='source_footprint_excluding_interpolation_boundary'
        quality,sharpness_fail=roll_sharpness_gate(source_sharpness,info['laplacian_variance'],name,transform)
        info.update(quality)
        text_mask=np.zeros(mapped.shape,np.uint8)
        for _,confidence,poly in new_boxes:
            if confidence>.6: cv2.fillPoly(text_mask,[poly.astype(np.int32)],255)
        info['canvas_text_coverage']=info['text_coverage']
        info['text_coverage']=float(np.count_nonzero((mapped>0)&(text_mask>0))/max(1,np.count_nonzero(mapped)))
        info.update(layout_class='FULL_FRAME_DOCUMENT',text_coverage_threshold=.10)
        ocr_fail=checks(info,[('valid_word_count','>=',8),('text_coverage','>=',.10)])+sharpness_fail
        accepted=not failures and not ocr_fail and safe['passed'] and safe['ink_coverage_retained']==1.
        result=dict(method=name,geometry=geom,held_out_geometry=held,ocr=info,safety=safe,geometry_rejections=failures,ocr_rejections=ocr_fail,accepted=accepted,transform=transform.tolist())
        attempts.append(result)
        if name!='identity' and safe['passed']:
            cv2.imwrite(str(output/(name+'_candidate.png')),candidate)
        score=(accepted,safe['passed'],not ocr_fail,-len(failures),-(geom['horizontal_angle_median'] if geom['horizontal_angle_median'] is not None else 90),name=='identity')
        if best is None or score>best[0]: best=(score,result,candidate,new_rows)
    _,chosen,candidate,new_rows=best
    status=('HORIZONTAL_PENCIL_VISUAL_VALID' if chosen['method']=='horizontal_pencil' else 'ROLL_ALIGNED_VISUAL_VALID') if chosen['accepted'] else 'DIAGNOSTIC_ONLY'
    report=dict(status=status,output_mode=status,geometry_mode='HORIZONTAL_PENCIL_RECTIFICATION' if chosen['method']=='horizontal_pencil' else 'BORDERLESS_RIGID_ROLL',geometry_status=('HORIZONTAL_PENCIL_ALIGNED' if chosen['method']=='horizontal_pencil' else 'RIGID_ROLL_ALIGNED') if chosen['accepted'] else 'HORIZONTAL_ALIGNMENT_UNVERIFIED',
                vertical_reference_status='NO_VERTICAL_STRUCTURAL_REFERENCE',perspective_status='UNOBSERVABLE_NO_VERTICAL_REFERENCE',metric_identifiability='METRIC_UNOBSERVABLE',
                aspect_ratio_status='NON_METRIC_HORIZONTAL_ONLY' if chosen['method']=='horizontal_pencil' else 'UNCHANGED_UNCROPPED',page_crop_status='FULL_FRAME_UNCROPPED',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),source_dimensions=list(original.shape[:2][::-1]),exif_orientation=orientation,
                boundary=boundary,roll_model=model,reference_method='contrast_weighted_ink_component_centers_LOOCV',root_cause=None if chosen['accepted'] else 'INSUFFICIENT_INDEPENDENT_GEOMETRY',
                ocr_before=before,geometry_before=roll_metrics(rows),attempted_actions=attempts,final_metrics={**chosen['geometry'],**chosen['ocr']},
                rejection_reasons=chosen['geometry_rejections']+chosen['ocr_rejections']+chosen['safety']['violations'],safety=chosen['safety'],license_manifest='../LICENSE-MANIFEST.json')
    overlay=candidate.copy()
    for segment in new_rows: cv2.line(overlay,tuple(np.rint(segment[0]).astype(int)),tuple(np.rint(segment[1]).astype(int)),(255,0,0),2)
    cv2.imwrite(str(output/'boundary_evidence.png'),edge)
    cv2.imwrite(str(output/'line_evidence.png'),overlay)
    cv2.imwrite(str(output/('corrected_candidate.png' if chosen['accepted'] else 'diagnostic.png')),candidate)
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path); parser.add_argument('output',type=Path)
    args=parser.parse_args(); report=execute(args.source,args.output)
    print(json.dumps({key:report[key] for key in ('status','final_metrics','rejection_reasons')},indent=2))
