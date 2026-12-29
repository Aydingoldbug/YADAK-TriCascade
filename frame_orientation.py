"""Pixel-supported auxiliary card orientation, separate from OCR box geometry."""
import cv2
import numpy as np

from visual_rectification import angles


def structural_segments(image, boxes, footprint=None):
    height,width=image.shape[:2]
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    mask=np.zeros(gray.shape,np.uint8)
    for _,confidence,polygon in boxes:
        if confidence>.6:
            cv2.fillPoly(mask,[polygon.astype(np.int32)],255)
    mask=cv2.dilate(mask,np.ones((9,9),np.uint8))
    if footprint is not None:
        mask[cv2.erode(footprint,np.ones((15,15),np.uint8))==0]=255
    detected=cv2.createLineSegmentDetector().detect(gray)[0]
    groups=[[],[]]
    if detected is None: return groups
    for coords in detected[:,0]:
        points=coords.reshape(2,2).astype(float)
        delta=points[1]-points[0]
        length=np.linalg.norm(delta)
        axis=int(abs(delta[1])>abs(delta[0]))
        major=(width,height)[axis]
        if length<.05*major or abs(delta[1-axis])>.10*abs(delta[axis]): continue
        samples=np.rint(np.linspace(*points,max(2,int(length)))).astype(int)
        if np.any(mask[samples[:,1],samples[:,0]]): continue
        groups[axis].append(points)
    result=[]
    for axis,segments in enumerate(groups):
        major=(width,height)[axis]
        minor=(height,width)[axis]
        merged=[]
        for segment in sorted(segments,key=lambda item:-np.linalg.norm(item[1]-item[0])):
            oriented=segment[:,[axis,1-axis]]
            slope=np.diff(oriented[:,1])[0]/np.diff(oriented[:,0])[0]
            intercept=oriented[0,1]-slope*oriented[0,0]
            center=intercept+slope*major/2
            for group in merged:
                if abs(center-group['center'])<max(3,.008*minor) and abs(slope-group['slope'])<.025:
                    group['segments'].append(oriented)
                    break
            else:
                merged.append(dict(center=center,slope=slope,segments=[oriented]))
        accepted=[]
        for group in merged:
            intervals=sorted((min(seg[:,0]),max(seg[:,0])) for seg in group['segments'])
            covered=0.; end=-1.
            for start,stop in intervals:
                covered+=max(0.,stop-max(start,end)); end=max(end,stop)
            if covered/major<.18: continue
            points=np.concatenate(group['segments'])
            slope,intercept=np.polyfit(points[:,0],points[:,1],1)
            low,high=points[:,0].min(),points[:,0].max()
            if np.max(abs(points[:,1]-slope*points[:,0]-intercept))>max(2,.004*minor): continue
            line=np.array([[low,slope*low+intercept],[high,slope*high+intercept]])[:,[axis,1-axis]]
            accepted.append((line,float(covered/major)))
        result.append(accepted)
    return result


def robust_roll(rows):
    if len(rows)<3: return None
    values=angles(rows)
    weights=np.array([np.linalg.norm(row[1]-row[0]) for row in rows])
    center=max(values,key=lambda value:float(weights[abs(values-value)<1.].sum()))
    inliers=abs(values-center)<1.
    if inliers.sum()<3 or weights[inliers].sum()<.6*weights.sum(): return None
    order=np.argsort(values[inliers]); selected=values[inliers][order]; mass=weights[inliers][order]
    return float(selected[np.searchsorted(np.cumsum(mass),mass.sum()/2)])


def text_reference_rows(boxes, shape):
    from visual_rectification import text_segments
    filtered=[box for box in boxes if sum(char.isalpha() for char in box[0])>=3]
    return text_segments(filtered,shape)


def affine_axis_candidate(horizontal, vertical, shape):
    if len(horizontal)<3 or len(vertical)<2: return None
    roll=robust_roll(horizontal)
    if roll is None: return None
    vertical_angles=angles(np.asarray(vertical)[:,:,::-1])
    if np.ptp(vertical_angles)>1.: return None
    h=np.tan(np.radians(roll)); v=np.tan(np.radians(np.median(vertical_angles)))
    linear=np.array([[1.,v],[h,1.]])
    if np.linalg.det(linear)<=0 or np.linalg.cond(linear)>1.25: return None
    center=np.array(shape[:2][::-1],float)/2
    inverse=np.linalg.inv(linear)
    return np.vstack((np.column_stack((inverse,center-inverse@center)),[0.,0.,1.]))
