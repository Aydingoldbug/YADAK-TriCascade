"""Run the general partial-boundary and curved-rule experiment on one image."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from cascade import LocalOCR, summarize, checks, validate_text
from curved_rules import rules, straight_rules, warp_axis, describe
from partial_boundary import visible_paper
from safety_gate import original_ink
from nonlinear_gate import check_nonlinear
from rule_consensus import recover_rules


def angle_metrics(models, width):
    if len(models)<2:
        return None,None,None
    slopes=[]
    for model in models:
        points=model['points']
        fit=np.polyfit(points[:,0],points[:,1],1)
        slopes.append(float(fit[0]))
    angles=np.degrees(np.arctan(slopes))
    return float(np.median(abs(angles))),float(np.std(angles)),float(np.ptp(slopes))


def execute(source, destination):
    destination.mkdir(parents=True,exist_ok=False)
    with Image.open(source) as opened:
        orientation=int(opened.getexif().get(274,1))
        original=np.asarray(ImageOps.exif_transpose(opened).convert('RGB'))[:,:,::-1].copy()
    paper,boundary=visible_paper(original)
    report={'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'source_dimensions':list(original.shape[:2][::-1]),
            'exif_orientation':orientation,'boundary':boundary,'metric_identifiability':'METRIC_UNOBSERVABLE',
            'corner_reprojection_error':None,'license_manifest':'../LICENSE-MANIFEST.json'}
    if paper is None:
        report['status']='UNPROCESSABLE'
        (destination/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
        return report
    horizontal, evidence=rules(original,paper)
    overlay=original.copy()
    for model in horizontal:
        cv2.polylines(overlay,[np.rint(model['points']).astype(np.int32)],False,(255,0,0),2)
    cv2.imwrite(str(destination/'boundary_mask.png'),paper)
    cv2.imwrite(str(destination/'line_evidence.png'),overlay)
    cv2.imwrite(str(destination/'rule_mask.png'),evidence)
    try:
        try:
            interim,mask,first,first_map=warp_axis(original,horizontal,paper)
        except ValueError:
            from screen_axis_case import evidence
            _,horizontal=evidence(original,paper)
            interim,mask,first,first_map=warp_axis(original,horizontal,paper)
            report['horizontal_reference_method']='contrast_normalized_traced_rules'
        vertical=straight_rules(interim.transpose(1,0,2).copy(),mask.T.copy())
        recovered=len(vertical)<2
        if recovered:
            vertical=recover_rules(interim.transpose(1,0,2).copy(),mask.T.copy())
        try:
            second,mask_out,second_report,second_map=warp_axis(interim.transpose(1,0,2).copy(),vertical,mask.T.copy())
        except ValueError:
            from screen_axis_case import evidence
            _,vertical=evidence(interim.transpose(1,0,2).copy(),mask.T.copy())
            second,mask_out,second_report,second_map=warp_axis(interim.transpose(1,0,2).copy(),vertical,mask.T.copy())
            recovered=True
    except ValueError as error:
        report.update(status='UNPROCESSABLE',rejection=str(error))
        (destination/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
        return report
    final=second.transpose(1,0,2).copy()
    mask_out=mask_out.T.copy()
    # Mild unsharp mask to recover high-frequency detail lost by resampling.
    _blur=cv2.GaussianBlur(final,(0,0),1.0)
    final=np.clip(final.astype(np.float32)+0.4*(final.astype(np.float32)-_blur.astype(np.float32)),0,255).astype(np.uint8)
    h_final,_=rules(final,mask_out)
    v_final=(recover_rules if recovered else straight_rules)(final.transpose(1,0,2).copy(),mask_out.T.copy())
    h_median,h_std,spacing=angle_metrics(h_final,final.shape[1])
    v_median,v_std,_=angle_metrics(v_final,final.shape[0])
    from full_frame_case import footprint_sharpness
    source_sharp=footprint_sharpness(original,paper)
    after_sharp=footprint_sharpness(final,mask_out)
    retention=after_sharp/max(source_sharp,1e-9)
    metrics={'horizontal_angle_median':h_median,'horizontal_angle_std':h_std,'vertical_angle_median':v_median,
             'vertical_angle_std':v_std,'horizontal_spacing_difference_ratio':spacing,'horizontal_count':len(h_final),
             'vertical_count':len(v_final),'output_dimensions':list(final.shape[:2][::-1]),
             'source_laplacian_variance':source_sharp,'post_warp_laplacian_variance':after_sharp,
             'sharpness_retention_ratio':retention,'sharpness_roi_ratio':retention,'laplacian_variance':after_sharp}
    failures=checks(metrics,[('horizontal_angle_median','<',.5),('vertical_angle_median','<',.5),
                              ('horizontal_angle_std','<',1.),('vertical_angle_std','<',1.),
                              ('horizontal_spacing_difference_ratio','<=',.02),('horizontal_count','>=',2),('vertical_count','>=',2)])
    safe=check_nonlinear(original_ink(original),first_map,second_map)
    ocr=LocalOCR()
    baseline=summarize(original,ocr(original)); final_boxes=ocr(final); after=summarize(final,final_boxes)
    footprint=np.full(original.shape[:2],255,np.uint8)
    first_x=np.broadcast_to(np.arange(first_map.shape[1],dtype=np.float32),first_map.shape).copy()
    footprint=cv2.remap(footprint,first_x,first_map,cv2.INTER_NEAREST)
    second_x=np.broadcast_to(np.arange(second_map.shape[1],dtype=np.float32),second_map.shape).copy()
    footprint=cv2.remap(footprint.T.copy(),second_x,second_map,cv2.INTER_NEAREST).T.copy()
    text_mask=np.zeros(final.shape[:2],np.uint8)
    for _,confidence,polygon in final_boxes:
        if confidence>.60:
            cv2.fillPoly(text_mask,[polygon.astype(np.int32)],255)
    after['canvas_text_coverage']=after['text_coverage']
    after['text_coverage']=float(np.count_nonzero((text_mask>0)&(footprint>0))/max(1,np.count_nonzero(footprint)))
    after['text_coverage_reference']='transformed_source_frame_without_padding'
    after.update(structural_horizontal_count=len(h_final),structural_vertical_count=len(v_final))
    ocr_fail=validate_text(after)
    metrics.update(after)
    accepted=bool(not failures and not ocr_fail and safe['passed'])
    mode='RECTIFIED_VISUAL_VALID' if accepted else 'DIAGNOSTIC_ONLY'
    report.update(status=mode,geometry_status='RULE_ALIGNMENT_VALID' if not failures else 'RULE_ALIGNMENT_REJECTED',
                  safety=safe,axis_warps=[first,second_report],horizontal_models=describe(horizontal),vertical_models=describe(vertical),
                  vertical_reference_method='shadow_robust_ridge_trace' if recovered else 'straight_hough',
                  final_horizontal_models=describe(h_final),final_vertical_models=describe(v_final),final_metrics=metrics,
                  geometry_rejections=failures,ocr_before=baseline,ocr_after=after,ocr_rejections=ocr_fail,
                  metric_rejection_reasons=[{'metric_name':'physical_four_corners_verified','measured_value':False,'threshold':True},
                                     {'metric_name':'corner_reprojection_error','measured_value':None,'threshold':'<8px'}],
                  page_crop_status='PARTIAL_BOUNDARY_UNCROPPED' if boundary['status']=='PARTIAL_VISIBLE_BOUNDARY' else 'UNCROPPED_UNVERIFIED_BOUNDARY',
                  full_source_frame_preserved=safe['full_source_frame_preserved'],aspect_ratio_status='RULE_ALIGNED_NON_METRIC',output_mode=mode)
    cv2.imwrite(str(destination/'corrected_candidate.png'),final)
    cv2.imwrite(str(destination/'corrected_mask.png'),mask_out)
    (destination/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path); parser.add_argument('output',type=Path)
    args=parser.parse_args(); result=execute(args.source,args.output)
    print(json.dumps({key:result.get(key) for key in ('status','geometry_status','final_metrics','safety','geometry_rejections','ocr_rejections')},indent=2))
