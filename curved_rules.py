"""Independent curved-rule detection and bounded, monotone full-frame dewarping."""
import cv2
import numpy as np


def rules(image, paper):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 8)
    if paper is not None:
        ink[cv2.erode(paper,np.ones((5,5),np.uint8)) == 0] = 0
    opened = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1,max(7,width//85)),np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(opened)
    models = []
    step = max(3,width//160)
    for index, (left,top,extent,thickness,area) in enumerate(stats):
        if not index or extent < .45*width or thickness > .16*height:
            continue
        points = []
        for start in range(left,left+extent,step):
            rows, cols = np.nonzero(labels[:,start:start+step] == index)
            if len(rows) > 3:
                points.append([float(start+np.median(cols)),float(np.median(rows))])
        if len(points) < 16:
            continue
        points = np.array(points)
        normalized = 2*points[:,0]/(width-1)-1
        fits = []
        for degree in (1,2,3,4):
            coefficients = np.polyfit(normalized[::2],points[::2,1],degree)
            error = float(np.percentile(abs(np.polyval(coefficients,normalized[1::2])-points[1::2,1]),90))
            fits.append((error+.25*degree,degree,error))
        _, degree, error = min(fits)
        if error > max(3.,.018*height):
            continue
        coefficients = np.polyfit(normalized,points[:,1],degree)
        models.append({"points":points,"coefficients":coefficients,"degree":degree,"heldout_error_px":error,
                       "center":float(np.polyval(coefficients,0)),"coverage":float(extent/width)})
    return sorted(models,key=lambda model:model["center"]), opened


def warp_axis(image, models, paper):
    height,width = image.shape[:2]
    if len(models)<2:
        raise ValueError("fewer than two independent rules")
    centers = np.array([model["center"] for model in models])
    if np.min(np.diff(centers)) < max(5,.025*height):
        raise ValueError("ambiguous overlapping rules")
    normalized = np.linspace(-1,1,width)
    shifts = []
    for model in models:
        points = model["points"]
        lower,upper = 2*points[:,0].min()/(width-1)-1,2*points[:,0].max()/(width-1)-1
        support = normalized if model["degree"] == 1 else np.clip(normalized,lower,upper)
        shift = np.polyval(model["coefficients"],support)-model["center"]
        shifts.append(shift)
    shifts = np.array(shifts)
    max_shift = float(np.max(np.abs(shifts)))
    if max_shift > .25*height:
        raise ValueError("correction exceeds 25% of axis")
    margin = int(np.ceil(max_shift))+16
    target = np.arange(height+2*margin,dtype=np.float32)-margin
    maps = np.empty((len(target),width),np.float32)
    for col in range(width):
        maps[:,col] = target+np.interp(target,centers,shifts[:,col])
    derivative = np.diff(maps,axis=0)
    if derivative.min()<.5 or derivative.max()>2:
        raise ValueError("local scale outside [0.5,2]")
    if maps[12].max()>0 or maps[-13].min()<height-1:
        raise ValueError("source frame margin below 12 pixels")
    map_x = np.broadcast_to(np.arange(width,dtype=np.float32),maps.shape).copy()
    corrected = cv2.remap(image,map_x,maps,cv2.INTER_LANCZOS4,borderMode=cv2.BORDER_CONSTANT,borderValue=(255,255,255))
    mask = cv2.remap(paper,map_x,maps,cv2.INTER_NEAREST) if paper is not None else None
    report = {"inverse_jacobian_min":float(derivative.min()),"inverse_jacobian_max":float(derivative.max()),
              "max_shift_px":max_shift,"padding_px":margin,"source_frame_covered":True,
              "source_frame_margin_px":12,"crop_percent":0.,"folding":False}
    return corrected,mask,report,maps


def describe(models):
    return [{key:(value.tolist() if isinstance(value,np.ndarray) else value) for key,value in model.items() if key!="points"} for model in models]


def straight_rules(image, paper):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height,width = gray.shape
    ink = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,31,8)
    if paper is not None:
        ink[cv2.erode(paper,np.ones((9,9),np.uint8))==0]=0
    raw = cv2.HoughLinesP(ink,1,np.pi/720,max(25,width//12),minLineLength=max(20,int(.45*width)),maxLineGap=9)
    models=[]
    if raw is None:
        return models
    for segment in sorted(raw[:,0],key=lambda item:-np.linalg.norm(item[2:]-item[:2])):
        points = segment.reshape(2,2).astype(float)
        delta=points[1]-points[0]
        if abs(delta[0])<.45*width or abs(delta[1])>.25*abs(delta[0]):
            continue
        samples=np.rint(np.linspace(points[0],points[1],max(2,int(np.linalg.norm(delta))))).astype(int)
        if np.mean(ink[samples[:,1],samples[:,0]]>0)<.85:
            continue
        coefficients=np.polyfit(2*points[:,0]/(width-1)-1,points[:,1],1)
        center=float(coefficients[-1])
        if any(abs(center-model['center'])<max(5,.008*height) for model in models):
            continue
        models.append({'points':points,'coefficients':coefficients,'degree':1,'center':center,
                       'coverage':float(abs(delta[0])/width),'heldout_error_px':None})
    return sorted(models,key=lambda model:model['center'])
