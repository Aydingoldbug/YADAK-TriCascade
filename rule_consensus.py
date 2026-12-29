"""Trace a thin, continuous rule through interruptions and varying illumination."""
import cv2
import numpy as np


def trace_models(image, seeds):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype(np.float32)
    saturation=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)[:,:,1]
    height,width=gray.shape
    response=np.minimum(np.roll(gray,4,axis=0),np.roll(gray,-4,axis=0))-gray
    response=np.maximum(response,0)
    response[saturation>60]=0
    dense=cv2.boxFilter(np.float32(response>10),-1,(17,17))
    response[dense>.30]=0
    response[:5]=0; response[-5:]=0
    step=max(4,width//170)
    samples=np.arange(step//2,width,step)
    response=cv2.boxFilter(response,-1,(step,1))[:,samples]
    result=[]
    for seed in seeds:
        points=seed['points']
        linear=np.polyfit(points[:,0],points[:,1],1)
        expected=np.polyval(linear,samples)
        radius=max(12,int(.085*height))
        lower=max(5,int(expected.min()-radius)); upper=min(height-5,int(expected.max()+radius)+1)
        if upper-lower<4:
            continue
        positions=np.arange(lower,upper)
        local=response[lower:upper].copy()
        local[np.abs(positions[:,None]-expected[None,:])>radius]=-1000
        anchor=(samples>=points[:,0].min())&(samples<=points[:,0].max())
        estimated=np.polyval(seed['coefficients'],2*samples/(width-1)-1)
        local[:,anchor]-=.8*np.abs(positions[:,None]-estimated[None,:])[:,anchor]
        score=local[:,0].copy(); history=[]
        max_delta=max(2,int(.18*step))
        for column in range(1,len(samples)):
            proposals=np.full((2*max_delta+1,len(positions)),-1e9,np.float32)
            for index,shift in enumerate(range(-max_delta,max_delta+1)):
                if shift<0:
                    proposals[index,:shift]=score[-shift:]-.85*abs(shift)
                elif shift>0:
                    proposals[index,shift:]=score[:-shift]-.85*abs(shift)
                else:
                    proposals[index]=score
            choice=proposals.argmax(axis=0)
            score=proposals[choice,np.arange(len(positions))]+local[:,column]
            history.append(choice-max_delta)
        path=np.empty(len(samples),int); path[-1]=int(score.argmax())
        for column in range(len(samples)-1,0,-1):
            path[column-1]=path[column]-history[column-1][path[column]]
        traced=positions[path]
        valid=response[traced,np.arange(len(samples))]>=3.5
        if np.mean(valid)<.45 or np.count_nonzero(valid)<20:
            continue
        pts=np.column_stack((samples[valid],traced[valid])).astype(float)
        normalized=2*pts[:,0]/(width-1)-1
        fit_options=[]
        for degree in range(1,5):
            coef=np.polyfit(normalized[::2],pts[::2,1],degree)
            residual=abs(np.polyval(coef,normalized[1::2])-pts[1::2,1])
            error=float(np.percentile(residual,90)); fit_options.append((error+.25*degree,degree,error))
        _,degree,error=min(fit_options)
        if error>max(3.,.006*height):
            continue
        coef=np.polyfit(normalized,pts[:,1],degree)
        result.append(dict(points=pts,coefficients=coef,degree=degree,heldout_error_px=error,
                           center=float(coef[-1]),coverage=float(np.ptp(pts[:,0])/width),
                           supported_fraction=float(np.mean(valid))))
    unique=[]
    for model in sorted(result,key=lambda item:(-item['supported_fraction'],item['heldout_error_px'])):
        if not any(abs(model['center']-other['center'])<max(5,.008*height) for other in unique):
            unique.append(model)
    return sorted(unique,key=lambda item:item['center'])


def recover_rules(image, paper):
    from curved_rules import rules
    hull=np.zeros_like(paper)
    cv2.fillConvexPoly(hull,cv2.convexHull(cv2.findNonZero(paper)),255)
    seeds,_=rules(image,hull)
    return trace_models(image,seeds)
