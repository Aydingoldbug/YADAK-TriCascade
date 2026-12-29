"""One-degree-of-freedom alignment of repeated borderless text fields."""
import cv2
import numpy as np

from visual_rectification import angles, map_segments


def field_rows(boxes, shape, image=None, with_quality=False):
    height, width = shape[:2]
    fields = []
    for text, confidence, polygon in boxes:
        if confidence <= .6 or len(polygon) != 4 or sum(c.isalnum() for c in text) < 3:
            continue
        points = np.asarray(polygon, float)
        center = points.mean(axis=0)
        thickness = np.mean([np.linalg.norm(points[3]-points[0]), np.linalg.norm(points[2]-points[1])])
        extent = np.ptp(points[:,0])
        if .015*height <= thickness <= .10*height and extent >= .035*width:
            fields.append((center, thickness, points[:,0].min(), points[:,0].max(), points))
    pairs = []
    for left in fields:
        for right in fields:
            separation = right[0]-left[0]
            if separation[0] < .08*width or left[3] > right[2]+.025*width:
                continue
            if min(left[1],right[1])/max(left[1],right[1]) < .75:
                continue
            if abs(separation[1]) > min(.10*separation[0], .45*min(left[1],right[1])):
                continue
            pairs.append((np.array([left[0],right[0]]),left[3],right[2],left[4],right[4]))
    if not pairs:
        return ([],[]) if with_quality else []
    clusters = []
    for _, edge_left, edge_right, _, _ in pairs:
        support = [pair for pair in pairs if abs(pair[1]-edge_left)<.05*width and abs(pair[2]-edge_right)<.05*width]
        clusters.append(support)
    selected = max(clusters, key=lambda group: len(group))
    rows = []
    for segment,_,_,left,right in sorted(selected, key=lambda pair: -np.ptp(pair[0][:,0])):
        if not any(abs(segment.mean(axis=0)[1]-row[0].mean(axis=0)[1]) < .035*height for row in rows):
            if image is None:
                rows.append((segment,1.))
            else:
                anchors=[ink_anchor(image,polygon) for polygon in (left,right)]
                if all(anchor is not None for anchor in anchors):
                    rows.append((np.array([anchor[0] for anchor in anchors]),min(anchor[1] for anchor in anchors)))
    rows.sort(key=lambda row:row[0].mean(axis=0)[1])
    return ([row[0] for row in rows],[row[1] for row in rows]) if with_quality else [row[0] for row in rows]


def ink_anchor(image, polygon):
    """Contrast-weighted component centers inside a detected field, without modifying content."""
    height,width=image.shape[:2]
    left,top=np.maximum(0,np.floor(polygon.min(axis=0)).astype(int))
    right,bottom=np.minimum([width,height],np.ceil(polygon.max(axis=0)).astype(int)+1)
    if right-left<5 or bottom-top<5: return None
    patch=cv2.cvtColor(image[top:bottom,left:right],cv2.COLOR_BGR2GRAY).astype(np.float32)
    mask=np.zeros(patch.shape,np.uint8)
    cv2.fillPoly(mask,[np.rint(polygon-[left,top]).astype(np.int32)],255)
    sigma=max(2.,min(patch.shape)*.18)
    background=cv2.GaussianBlur(patch,(0,0),sigma)
    darkness=background-patch
    values=darkness[mask>0]
    noise=max(1.,float(np.median(abs(values-np.median(values))))*1.4826)
    signal=float(np.percentile(values,90))
    if signal<3. or signal/noise<1.5: return None
    foreground=np.uint8((darkness>max(noise*1.5,signal*.30))&(mask>0))
    count,labels,stats,centers=cv2.connectedComponentsWithStats(foreground)
    anchors=[]; weights=[]
    for index in range(1,count):
        area=stats[index,cv2.CC_STAT_AREA]
        component_height=stats[index,cv2.CC_STAT_HEIGHT]
        if area<max(4,patch.size*.001) or component_height<.12*patch.shape[0]: continue
        weight=float(np.sqrt(area)*np.mean(darkness[labels==index]))
        anchors.append(centers[index]); weights.append(weight)
    if not anchors: return None
    center=np.average(np.array(anchors),axis=0,weights=weights)+[left,top]
    return center,float(np.clip(signal/noise,1.5,10.))


def roll_metrics(rows):
    values = angles(rows) if len(rows) else np.array([])
    return dict(horizontal_count=len(values),horizontal_angle_median=float(np.median(abs(values))) if len(values) else None,
                horizontal_angle_std=float(np.std(values)) if len(values) else None,
                horizontal_spacing_difference_ratio=None,vertical_count=None,vertical_angle_median=None)


def roll_model(rows, shape):
    train, held = rows[::2], rows[1::2]
    report = dict(training_count=len(train),heldout_count=len(held),inlier_count=0,inlier_std=None,angle_deg=None)
    if len(train)<3 or len(held)<2:
        return None,report
    values=angles(train)
    center=max(values,key=lambda value:(int(np.sum(abs(values-value)<.75)),-float(np.median(abs(values-value)))))
    inliers=values[abs(values-center)<.75]
    angle=float(np.median(inliers))
    report.update(inlier_count=len(inliers),inlier_std=float(np.std(inliers)),angle_deg=angle)
    if len(inliers)<3 or len(inliers)/len(train)<.75 or report['inlier_std']>=.5 or abs(angle)>5:
        return None,report
    matrix=np.vstack((cv2.getRotationMatrix2D(tuple(np.array(shape[:2][::-1],float)/2),angle,1.),[0,0,1]))
    report['heldout_after']=roll_metrics(map_segments(held,matrix))
    return matrix,report


def consensus_angle(values, weights):
    center=max(values,key=lambda angle:float(weights[abs(values-angle)<.75].sum()))
    valid=abs(values-center)<.75
    if valid.sum()<3 or valid.sum()/len(values)<.75 or np.std(values[valid])>=.5:
        return None
    selected=np.argsort(values[valid]); angles_sorted=values[valid][selected]; mass=weights[valid][selected]
    angle=float(angles_sorted[np.searchsorted(np.cumsum(mass),mass.sum()/2)])
    return angle if abs(angle)<=5 else None


def pencil_model(rows, weights, shape):
    """Remove horizontal convergence only when its slope/intercept relation is observable."""
    height,width=shape[:2]
    scale=float(max(height,width)); center=np.array([width/2,height/2])
    normalization=np.array([[1/scale,0,-center[0]/scale],[0,1/scale,-center[1]/scale],[0,0,1.]])
    normalized=map_segments(rows,normalization)
    slopes=np.diff(normalized[:,:,1],axis=1).ravel()/np.diff(normalized[:,:,0],axis=1).ravel()
    intercept=normalized[:,0,1]-slopes*normalized[:,0,0]
    if len(rows)<4 or np.ptp(intercept)<.12: return None,{'reason':'insufficient_row_span'}
    coefficient,offset=np.polyfit(intercept,slopes,1,w=np.sqrt(weights))
    predicted=coefficient*intercept+offset
    denominator=np.sum(weights*(slopes-np.average(slopes,weights=weights))**2)
    r_squared=float(1-np.sum(weights*(slopes-predicted)**2)/denominator) if denominator>1e-12 else 0.
    spread=float(np.degrees(abs(np.arctan(predicted.max())-np.arctan(predicted.min()))))
    report=dict(r_squared=r_squared,predicted_angle_range_deg=spread,coefficient=float(coefficient),offset=float(offset))
    if r_squared<.75 or spread<=.25 or abs(coefficient)>.15: return None,report
    transform=np.array([[1.,0,0],[-offset,1.,0],[coefficient,0,1.]])
    return np.linalg.inv(normalization)@transform@normalization,report


def cross_validated_models(rows, weights, shape):
    """Every row is predicted once without using it to fit the transform."""
    weights=np.asarray(weights,float)
    values=angles(rows) if len(rows) else np.array([])
    reports=[]
    if len(rows)<5: return [],dict(row_count=len(rows),minimum_rows=5,models=reports)
    lengths=np.array([np.linalg.norm(row[1]-row[0]) for row in rows])
    weights=weights*np.sqrt(np.clip(lengths/np.median(lengths),.5,2.))
    candidates=[]
    for method in ('rigid_roll','horizontal_pencil'):
        errors=[]; folds=[]
        for index in range(len(rows)):
            keep=np.arange(len(rows))!=index
            subset=[row for idx,row in enumerate(rows) if idx!=index]
            if method=='rigid_roll':
                angle=consensus_angle(values[keep],weights[keep]); details={'angle_deg':angle}
                matrix=None if angle is None else np.vstack((cv2.getRotationMatrix2D(tuple(np.array(shape[:2][::-1],float)/2),angle,1.),[0,0,1]))
            else: matrix,details=pencil_model(subset,weights[keep],shape)
            residual=None if matrix is None else float(angles(map_segments([rows[index]],matrix))[0])
            folds.append(dict(index=index,residual_deg=residual,**details))
            if residual is not None: errors.append(residual)
        cross=dict(method=method,folds=folds,valid_folds=len(errors),horizontal_angle_median=float(np.median(abs(np.array(errors)))) if len(errors)==len(rows) else None,
                   horizontal_angle_std=float(np.std(errors)) if len(errors)==len(rows) else None,max_error_deg=float(np.max(abs(np.array(errors)))) if len(errors)==len(rows) else None)
        if method=='rigid_roll':
            angle=consensus_angle(values,weights); details={'angle_deg':angle}
            if angle is not None:
                details['fit_outlier_indices']=np.flatnonzero(abs(values-angle)>=.75).tolist()
            matrix=None if angle is None else np.vstack((cv2.getRotationMatrix2D(tuple(np.array(shape[:2][::-1],float)/2),angle,1.),[0,0,1]))
        else: matrix,details=pencil_model(rows,weights,shape)
        cross['fit']=details; reports.append(cross)
        if matrix is not None: candidates.append((method,matrix,cross))
    return candidates,dict(row_count=len(rows),row_weights=weights.tolist(),source_row_angles_deg=values.tolist(),models=reports)
