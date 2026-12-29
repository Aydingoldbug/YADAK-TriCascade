"""Evidence-driven horizontal dewarping of partial screen documents."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from cascade import LocalOCR, checks, summarize
from curved_rules import rules, warp_axis, describe
from rule_consensus import trace_models
from partial_boundary import visible_paper
from screen_document_case import document_boxes, ink_text_rows, long_text_rows
from borderless_roll import roll_metrics
from safety_gate import original_ink
from nonlinear_gate import check_nonlinear
from full_frame_case import footprint_sharpness
from page_boundary_case import compensate_resampling


def evidence(image, mask):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(3., (8, 8)).apply(lab[:, :, 0])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    seeds, _ = rules(enhanced, mask)
    traced = trace_models(enhanced, seeds)
    return seeds, [model for model in traced if model['supported_fraction'] >= .75 and model['coverage'] >= .6]


def segments(models):
    result = []
    for model in models:
        points = model['points']
        slope, offset = np.polyfit(points[:, 0], points[:, 1], 1)
        ends = np.array([points[:, 0].min(), points[:, 0].max()])
        result.append(np.column_stack((ends, slope * ends + offset)))
    return result


def map_rows(rows, mapping, padding):
    result = []
    for row in rows:
        transformed = []
        for x, y in row:
            col = int(np.clip(round(x), 0, mapping.shape[1]-1))
            transformed.append([x+padding, np.interp(y, mapping[:, col], np.arange(mapping.shape[0]))])
        result.append(np.asarray(transformed))
    return result


def execute(source, output, seed=42):
    cv2.setRNGSeed(seed)
    np.random.seed(seed)
    output.mkdir(parents=True, exist_ok=False)
    with Image.open(source) as opened:
        orientation = int(opened.getexif().get(274, 1))
        original = np.asarray(ImageOps.exif_transpose(opened).convert('RGB'))[:, :, ::-1].copy()
    mask, boundary = visible_paper(original)
    report = dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), source_dimensions=list(original.shape[:2][::-1]), exif_orientation=orientation, boundary=boundary, metric_identifiability='METRIC_UNOBSERVABLE', license_manifest='../LICENSE-MANIFEST.json', seed=seed)
    if mask is None:
        report.update(status='UNPROCESSABLE', rejection_reasons=[dict(metric_name='visible_region_valid', measured_value=False, threshold=True)])
        (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf8')
        return report
    ocr = LocalOCR()
    source_boxes = document_boxes(ocr(original), mask)
    source_rows = ink_text_rows(original, source_boxes, mask, angle_limit=8.)
    source_proxy = long_text_rows(source_boxes, mask)
    seeds, traced = evidence(original, mask)
    source_sharp = footprint_sharpness(original, mask)
    criteria = [('horizontal_count','>=',4), ('horizontal_angle_median','<',.5), ('horizontal_angle_std','<',1.)]
    separator_criteria = [('horizontal_count','>=',2), *criteria[1:]]
    attempts = []
    best = None
    padding = 16
    raw_traced = [model for model in trace_models(original, seeds) if model['supported_fraction'] >= .75 and model['coverage'] >= .6]
    for name, models in [('clahe_seed_axis', seeds), ('clahe_traced_axis', traced), ('original_ridge_axis', raw_traced)]:
        try:
            warped, warped_mask, warp_info, mapping = warp_axis(original, models, mask)
        except ValueError as error:
            attempts.append(dict(method=name, accepted=False, reason=str(error), rule_count=len(models)))
            continue
        candidate = cv2.copyMakeBorder(warped, 0, 0, padding, padding, cv2.BORDER_CONSTANT, value=(255,255,255))
        candidate_mask = cv2.copyMakeBorder(warped_mask, 0, 0, padding, padding, cv2.BORDER_CONSTANT, value=0)
        second = np.broadcast_to(np.arange(original.shape[1]+2*padding, dtype=np.float32)[:,None]-padding, (original.shape[1]+2*padding, warped.shape[0])).copy()
        safe = check_nonlinear(original_ink(original), mapping, second)
        raw_sharp = footprint_sharpness(candidate, candidate_mask)
        compensation = None
        if source_sharp>50 and raw_sharp/source_sharp<.95:
            frame = np.uint8((mapping>=0)&(mapping<=original.shape[0]-1))*255
            frame = cv2.copyMakeBorder(frame,0,0,padding,padding,cv2.BORDER_CONSTANT,value=0)
            candidate, compensation = compensate_resampling(candidate, frame)
        final_boxes = document_boxes(ocr(candidate), candidate_mask)
        final_rows = ink_text_rows(candidate, final_boxes, candidate_mask)
        new_seeds, new_traced = evidence(candidate, candidate_mask)
        geometry = roll_metrics(final_rows)
        endpoint_proxy = roll_metrics(map_rows(source_rows, mapping, padding))
        held = roll_metrics(ink_text_rows(original, source_boxes, mask, inverse_axis=mapping))
        proxy = roll_metrics(map_rows(source_proxy, mapping, padding))
        separators = roll_metrics(segments(new_traced if len(new_traced)>=2 else new_seeds))
        failures = []
        for label, metrics, limits in [('ink_rows', geometry, criteria), ('independent_source_rows', held, criteria), ('ocr_boxes', proxy, criteria), ('separators', separators, separator_criteria)]:
            failures.extend(dict(evidence=label, **item) for item in checks(metrics, limits))
        info = summarize(candidate, final_boxes)
        text_mask = np.zeros(candidate_mask.shape, np.uint8)
        for _, confidence, polygon in final_boxes:
            if confidence>.6:
                cv2.fillPoly(text_mask,[polygon.astype(np.int32)],255)
        sharp = footprint_sharpness(candidate, candidate_mask)
        info.update(text_coverage=float(np.count_nonzero((text_mask>0)&(candidate_mask>0))/max(1,np.count_nonzero(candidate_mask))), source_laplacian_variance=source_sharp, post_warp_laplacian_variance=sharp, sharpness_retention_ratio=sharp/max(source_sharp,1e-9), raw_resampling_laplacian_variance=raw_sharp)
        quality = checks(info,[('valid_word_count','>=',10),('text_coverage','>=',.15),('source_laplacian_variance','>',50),('sharpness_retention_ratio','>=',.95)])
        accepted = bool(not failures and not quality and safe['passed'] and safe['ink_coverage_retained']==1.)
        result = dict(method=name, accepted=accepted, geometry=geometry, independent_text_geometry=held, source_straight_endpoint_proxy=endpoint_proxy, independent_validation_method='forward-map original ink pixels in original OCR regions before projection; no fit to text', ocr_box_validation=proxy, separator_geometry=separators, ocr=info, safety=safe, geometry_rejections=failures, ocr_rejections=quality, warp=warp_info, resampling_compensation=compensation, source_rules=describe(models))
        attempts.append(result)
        score = (accepted,safe['passed'],-len(failures)-len(quality),-(geometry['horizontal_angle_median'] if geometry['horizontal_angle_median'] is not None else 90))
        if best is None or score>best[0]:
            best = (score,result,candidate,candidate_mask,final_rows,new_traced or new_seeds)
    report.update(attempted_actions=attempts, geometry_before=roll_metrics(source_rows), source_rules=describe(traced), page_crop_status='PARTIAL_BOUNDARY_UNCROPPED', aspect_ratio_status='NON_METRIC', vertical_reference_status='NO_VERTICAL_STRUCTURAL_REFERENCE')
    if best is None:
        report.update(status='UNPROCESSABLE', rejection_reasons=attempts)
    else:
        _,chosen,candidate,candidate_mask,final_rows,final_rules = best
        status = 'RECTIFIED_VISUAL_VALID' if chosen['accepted'] else 'DIAGNOSTIC_ONLY'
        report.update(status=status, output_mode=status, geometry_mode='SCREEN_DOCUMENT_HORIZONTAL_AXIS', final_metrics={**chosen['geometry'],**chosen['ocr']}, safety=chosen['safety'], rejection_reasons=chosen['geometry_rejections']+chosen['ocr_rejections'], selected_method=chosen['method'])
        overlay = candidate.copy()
        for line in final_rows+[model['points'] for model in final_rules]:
            cv2.polylines(overlay,[np.rint(line).astype(np.int32)],False,(255,0,0),2)
        cv2.imwrite(str(output/'line_evidence.png'),overlay)
        cv2.imwrite(str(output/'corrected_mask.png'),candidate_mask)
        cv2.imwrite(str(output/('corrected_candidate.png' if chosen['accepted'] else 'diagnostic.png')),candidate)
    cv2.imwrite(str(output/'boundary_mask.png'),mask)
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    result=execute(args.source,args.output)
    print(json.dumps({key:result.get(key) for key in ('status','final_metrics','rejection_reasons')},indent=2))
