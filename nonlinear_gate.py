"""Safety gate for two separable inverse axis maps."""
import cv2
import numpy as np


def axis_gate(mapping, source_height):
    if mapping.ndim != 2 or min(mapping.shape)<2 or not np.isfinite(mapping).all():
        return {"passed":False,"reason":"invalid map"}
    padding=(mapping.shape[0]-source_height)/2
    derivative=np.diff(mapping,axis=0)
    minimum,maximum=float(derivative.min()),float(derivative.max())
    shear=float(np.max(np.abs(np.diff(mapping,axis=1))))
    shift=float(np.max(np.abs(mapping-(np.arange(mapping.shape[0])[:,None]-padding))))
    covered=bool(mapping.shape[0]>=source_height+24 and mapping[12].max()<=0 and mapping[-13].min()>=source_height-1)
    return {"passed":bool(.5<=minimum<=maximum<=2 and covered and shift<=.25*source_height and shear<=.5),
            "inverse_jacobian_min":minimum,"inverse_jacobian_max":maximum,"max_cross_axis_shear":shear,
            "max_shift_px":shift,"max_shift_threshold_px":.25*source_height,"source_frame_covered":covered,
            "folding":minimum<=0,"padding_px":padding}


def check_nonlinear(ink, first, second):
    height,width=ink.shape
    stages=[axis_gate(first,height),axis_gate(second,width)]
    valid_shape=first.shape[1]==width and second.shape[1]==first.shape[0]
    result={"axis_checks":stages,"passed":False,"full_source_frame_preserved":False,"margin_threshold_px":12}
    if not valid_shape or not all(stage['passed'] for stage in stages):
        return result
    ys,xs=np.nonzero(ink)
    if not len(xs):
        return result
    new_y=np.empty(len(xs),float)
    for col in np.unique(xs):
        indices=np.flatnonzero(xs==col)
        new_y[indices]=np.interp(ys[indices],first[:,col],np.arange(first.shape[0]))
    lower=np.floor(new_y).astype(int)
    upper=np.minimum(lower+1,first.shape[0]-1)
    fraction=new_y-lower
    new_x=np.empty(len(xs),float)
    for row in np.unique(lower):
        indices=np.flatnonzero(lower==row)
        weight=fraction[indices]
        coordinates=xs[indices]
        # Monotone interpolation between adjacent inverse-map columns.
        low=np.interp(coordinates,second[:,row],np.arange(second.shape[0]))
        high=np.interp(coordinates,second[:,min(row+1,second.shape[1]-1)],np.arange(second.shape[0]))
        new_x[indices]=(1-weight)*low+weight*high
    kept=(new_x>=0)&(new_x<=second.shape[0]-1)&(new_y>=0)&(new_y<=first.shape[0]-1)
    _,labels=cv2.connectedComponents(np.uint8(ink>0))
    total=np.bincount(labels[ys,xs]); retained=np.bincount(labels[ys[kept],xs[kept]],minlength=len(total))
    clipped=int(np.sum((retained[1:]>0)&(retained[1:]<total[1:])))
    dropped=int(np.sum((retained[1:]==0)&(total[1:]>0)))
    margin=float(min(new_x.min(),new_y.min(),second.shape[0]-1-new_x.max(),first.shape[0]-1-new_y.max()))
    result.update(ink_coverage_retained=float(kept.mean()),clipped_components_count=clipped,dropped_components_count=dropped,
                  min_ink_margin_px=margin,full_source_frame_preserved=True,crop_percent={'x':0.,'y':0.},folding=False,
                  verification_scope='monotone full source frame mapping; detected ink geometry, not raster or semantic proof',
                  passed=bool(kept.all() and not clipped and not dropped and margin>=12))
    return result
