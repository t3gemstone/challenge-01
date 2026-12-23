"""A4-referenced planar measurements. Reads images and writes annotated copies."""
from pathlib import Path

import cv2
import numpy as np

A4 = np.float32([[0, 0], [297, 0], [297, 210], [0, 210]])


def read(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Görüntü okunamadı: {path}")
    return image


def grey(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def paper_corners(image, seeds):
    """Refine a user-supplied quadrilateral using the paper edge near each side."""
    blur = cv2.GaussianBlur(grey(image), (5, 5), 0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1)
    lines = []
    for start, end in zip(seeds, np.roll(seeds, -1, axis=0)):
        v = end - start
        normal = np.array([-v[1], v[0]]) / np.linalg.norm(v)
        along = start + np.linspace(.06, .94, 220)[:, None] * v
        delta = np.arange(-8, 9)
        coords = along[:, None, :] + delta[None, :, None] * normal
        # Clip to keep calibration safe when the sheet is close to the image boundary.
        xs = np.clip(np.rint(coords[:, :, 0]).astype(int), 0, gx.shape[1]-1)
        ys = np.clip(np.rint(coords[:, :, 1]).astype(int), 0, gx.shape[0]-1)
        response = np.abs(gx[ys, xs] * normal[0] + gy[ys, xs] * normal[1])
        best = response.argmax(axis=1)
        selected = response[np.arange(len(along)), best] >= 10
        if selected.sum() < 30:
            lines.append((normal, float(normal @ start)))
            continue
        hits = coords[np.arange(len(along)), best][selected]
        vx, vy, x, y = cv2.fitLine(hits.astype(np.float32), cv2.DIST_HUBER, 0, .01, .01).ravel()
        n = np.array([-vy, vx])
        lines.append((n, float(n @ [x, y])))
    return np.float32([np.linalg.solve(np.stack([lines[i-1][0], line[0]]),
                                       [lines[i-1][1], line[1]])
                       for i, line in enumerate(lines)])


def project(points, matrix):
    return cv2.perspectiveTransform(np.float32(points).reshape(-1, 1, 2), matrix)[:, 0]


def a4_transform(corners):
    """Assign the long side to 297 mm regardless of the first clicked corner."""
    corners = np.asarray(corners, dtype=np.float32)
    lengths = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    if lengths[0] + lengths[2] < lengths[1] + lengths[3]:
        corners = np.roll(corners, -1, axis=0)
    return cv2.getPerspectiveTransform(corners, A4)


def local_image(gray):
    gray = gray.astype(np.float32)
    height, width = gray.shape
    coarse = cv2.resize(gray, (max(1, width//4), max(1, height//4)),
                        interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(coarse, (0, 0), 5.5)
    return gray - cv2.resize(blurred, (width, height), interpolation=cv2.INTER_LINEAR)


def contours(gray, background):
    detail = local_image(gray)
    original = local_image(background)
    change = np.abs(detail - original)
    # Local contrast rejects low-frequency changes in exposure and tabletop shading.
    raw = np.uint8((change >= 14) & (np.abs(detail) >= 10)) * 255
    scale = min(gray.shape[1]/1280,gray.shape[0]/960)
    close_size = max(3, 2*round(3*scale)+1)
    raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE,
                           np.ones((close_size, close_size), np.uint8))
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    found, _ = cv2.findContours(raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    minimum_area = max(45,420*scale**2)
    return sorted((p for p in found if cv2.contourArea(p) >= minimum_area),
                  key=lambda p: cv2.boundingRect(p)[0])


def oval(gray, origin, radius, inner=False):
    theta = np.arange(360) * (np.pi / 180)
    direction = np.column_stack([np.cos(theta), np.sin(theta)])
    radii = np.arange(radius * (.26 if inner else .76),
                      radius * (.52 if inner else 1.15), .25)
    points = origin + radii[:, None, None] * direction
    smooth = cv2.GaussianBlur(gray, (5, 5), .85)
    sample = cv2.remap(smooth.astype(np.float32), points[:, :, 0].astype(np.float32),
                       points[:, :, 1].astype(np.float32), cv2.INTER_LINEAR)
    gradient = np.abs(np.gradient(sample, axis=0))
    average = np.median(gradient, axis=1)
    if inner:
        peaks = [i for i in range(1, len(average)-1)
                 if average[i] >= average[i-1] and average[i] >= average[i+1]
                 and average[i] >= max(1.4, .26*average.max())]
        if not peaks:
            return None
        target = radii[peaks[0]]
    else:
        # Seek the outermost edge with angular support, excluding the soft shadow.
        peaks = [i for i in range(1, len(average)-1)
                 if average[i] >= average[i-1] and average[i] >= average[i+1]
                 and average[i] >= max(1.5, .33*average.max())]
        if not peaks:
            return None
        target = radii[peaks[-1]]
    band = np.flatnonzero(np.abs(radii-target) <= (2.7 if inner else 3.1))
    indices = band[gradient[band].argmax(axis=0)]
    valid = gradient[indices, np.arange(360)] > max(1.4, float(average.max())*.35)
    if valid.sum() < 200:
        return None
    selected = points[indices, np.arange(360)][valid]
    ellipse = cv2.fitEllipse(selected.astype(np.float32))
    center, axes, _ = ellipse
    if np.linalg.norm(np.asarray(center)-origin) > radius*.22 or min(axes)/max(axes) < .76:
        return None
    return ellipse


def circle_outline(ellipse):
    (x, y), (d1, d2), angle = ellipse
    return cv2.ellipse2Poly((round(x*16), round(y*16)),
                            (round(d1*8), round(d2*8)), round(angle), 0, 360, 5)/16


def diameter(ellipse, matrix):
    plane = project(circle_outline(ellipse), matrix)
    return float(np.mean(cv2.fitEllipse(plane)[1]))


def bearing_candidates(gray, contour):
    x, y, w, h = cv2.boundingRect(contour)
    pad = max(6, min(w, h)//12)
    left, top = max(0, x-pad), max(0, y-pad)
    roi = cv2.GaussianBlur(gray[top:y+h+pad, left:x+w+pad], (5, 5), 0)
    limit = min(w,h)
    circles = cv2.HoughCircles(roi, cv2.HOUGH_GRADIENT, 1, max(7,limit*.095),
                               param1=95, param2=max(14,min(26,limit*.21)),
                               minRadius=max(6,round(limit*.17)), maxRadius=round(limit*.55))
    if circles is None:
        return []
    angles = np.arange(120)*np.pi/60
    directions = np.column_stack((np.cos(angles),np.sin(angles)))
    candidates = []
    for cx, cy, r in circles[0]:
        origin = np.array([cx+left, cy+top])
        if cv2.pointPolygonTest(contour, tuple(origin), False) < 0:
            continue
        radii = np.arange(r*.32,r*1.50,.5)
        points = np.array([cx,cy]) + radii[:,None,None]*directions
        cross = cv2.remap(roi.astype(np.float32), points[:,:,0].astype(np.float32),
                          points[:,:,1].astype(np.float32), cv2.INTER_LINEAR)
        profile = np.median(np.abs(np.gradient(cross,axis=0)),axis=1)
        # Sharp, concentric edges produce several coherent peaks across the ring.
        peaks = [i for i in range(1,len(profile)-1) if profile[i]>=profile[i-1]
                 and profile[i]>=profile[i+1] and profile[i] > 3]
        if len(peaks) >= 3:
            candidates.append((float(sum(sorted(profile[peaks])[-5:])), origin))
    records = []
    for _, origin in sorted(candidates,key=lambda item: -item[0]):
        if any(np.linalg.norm(origin - np.array(r["center"])) < min(r["outer"][1])*.65
               for r in records):
            continue
        # Use the last coherent radial edge as the outside, after ranking centers.
        radii = np.arange(limit*.19,limit*.46,.5)
        points = origin + radii[:,None,None]*directions
        cross = cv2.remap(gray.astype(np.float32), points[:,:,0].astype(np.float32),
                          points[:,:,1].astype(np.float32), cv2.INTER_LINEAR)
        profile = np.median(np.abs(np.gradient(cross,axis=0)),axis=1)
        peaks = [i for i in range(1,len(profile)-1) if profile[i]>=profile[i-1]
                 and profile[i]>=profile[i+1] and profile[i] >= max(4, .37*profile.max())]
        if not peaks:
            continue
        outer = oval(gray, origin, radii[peaks[-1]])
        if outer is None:
            continue
        hole = oval(gray,np.array(outer[0]),np.mean(outer[1])/2,inner=True)
        if hole is None:
            continue
        records.append({"kind":"round","center":outer[0],"outer":outer,"hole":hole})
    return sorted(records,key=lambda r:r["center"][0])


def color_rectangle(image, background):
    """Recover a single contrasting rectangle when luminance found no object."""
    chroma = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 1:]
    empty_chroma = cv2.cvtColor(background, cv2.COLOR_BGR2LAB)[:, :, 1:]
    delta = chroma.astype(np.float32) - empty_chroma
    delta -= np.median(delta[::4, ::4], axis=(0, 1))
    change = np.max(np.abs(delta), axis=2)
    if np.median(change[::4, ::4]) > 6:
        return []
    mask = np.uint8(change >= 20) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    found, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    candidates = []
    for contour in found:
        area = cv2.contourArea(contour)
        x, y, w, h = cv2.boundingRect(contour)
        if not (.001 * mask.size <= area <= .18 * mask.size
                and x >= 3 and y >= 3 and x+w <= mask.shape[1]-3 and y+h <= mask.shape[0]-3):
            continue
        a, b = cv2.minAreaRect(contour)[1]
        if min(a, b) > 0 and max(a, b) / min(a, b) <= 2.5 and area / (a*b) >= .93:
            candidates.append(contour)
    return candidates if len(candidates) == 1 else []


def proposals(image,background,segmenter=None):
    selected=hybrid(image,background,segmenter)
    g,b=grey(image),grey(background)
    # Restore isolated, strong foreground silhouettes missed by the network.
    delta=cv2.subtract(g,b,dtype=cv2.CV_16S)
    border=np.concatenate((delta[:5].ravel(),delta[-5:].ravel(),delta[:,:5].ravel(),delta[:,-5:].ravel()))
    diff=cv2.convertScaleAbs(delta,beta=-float(np.median(border)))
    mask=cv2.morphologyEx(np.uint8(diff>36),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    found,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    for c in sorted(found,key=cv2.contourArea,reverse=True):
        x,y,w,h=cv2.boundingRect(c)
        if min(w,h)<8 or cv2.contourArea(c)<max(45,g.size*.00014) or min(x,y,g.shape[1]-x-w,g.shape[0]-y-h)<3:
            continue
        def shared(q):
            a,b,u,v=cv2.boundingRect(q)
            overlap=max(0,min(x+w,a+u)-max(x,a))*max(0,min(y+h,b+v)-max(y,b))
            return overlap>.18*min(w*h,u*v)
        matches=[q for q in selected if shared(q)]
        if (cv2.contourArea(c)>.055*g.size and np.mean(diff[y:y+h,x:x+w]>52)>.48 and
                cv2.contourArea(c)>.88*cv2.contourArea(cv2.convexHull(c))):
            # A connected, high-contrast silhouette overrides fragmented neural proposals.
            def supported(q):
                a,b,u,v=cv2.boundingRect(q)
                return not shared(q) and np.mean(diff[b:b+v,a:a+u]>16)>.04
            selected=[q for q in selected if supported(q)]+[c]
        elif not matches and np.mean(diff[y:y+h,x:x+w]>50)>.12:
            selected.append(c)
        elif len(matches)==1 and box_iou(cv2.boundingRect(matches[0]),(x,y,w,h))>.45 and max(w,h)<40:
            selected=[q for q in selected if q is not matches[0]]+[c]
    return selected


def hybrid(image, background, segmenter=None):
    classical = contours(grey(image), grey(background))
    if segmenter is None:
        return classical or color_rectangle(image, background)
    small = tuple(cv2.resize(x,(64,48),interpolation=cv2.INTER_AREA).astype(np.float32)
                  for x in (image,background))
    delta = small[0]-small[1]
    delta -= np.median(delta.reshape(-1,3),axis=0)
    if np.median(np.max(np.abs(delta),axis=2)) > 12:
        # A different or strongly changed surface makes the empty-frame cue unreliable.
        return classical or color_rectangle(image, background)
    predicted = []
    for p in segmenter.candidates(image,background):
        x,y,w,h = cv2.boundingRect(p)
        if x>=3 and y>=3 and x+w<=image.shape[1]-3 and y+h<=image.shape[0]-3:
            predicted.append(p)
    if not predicted:
        return classical or color_rectangle(image, background)
    # Prefer the original high-resolution contour for an isolated overlapping object.
    # If one classical contour joins several model proposals, keep the proposals separate.
    boxes = [cv2.boundingRect(p) for p in predicted]
    candidates = [(p,cv2.boundingRect(p)) for p in classical]
    # A shared contour can still yield separate rings from their concentric edges.
    gray = grey(image)
    resolved = set()
    selected = []
    for contour, box in candidates:
        overlaps = [i for i, bounds in enumerate(boxes) if box_iou(box, bounds) > .15]
        if len(overlaps) < 2 or resolved.intersection(overlaps):
            continue
        rings = bearing_candidates(gray, contour)
        if len(rings) == len(overlaps) and all(
            sum(cv2.pointPolygonTest(predicted[i], ring["center"], False) >= 0
                for ring in rings) == 1 for i in overlaps
        ):
            selected.append(contour)
            resolved.update(overlaps)
    for i,p in enumerate(predicted):
        if i in resolved:
            continue
        matches = [q for q,b in candidates if box_iou(boxes[i],b) >= .48
                   and sum(box_iou(box,b) > .15 for box in boxes)==1]
        selected.append(max(matches,key=cv2.contourArea) if matches else p)
    return sorted(selected,key=lambda p:cv2.boundingRect(p)[0])


def box_iou(a, b):
    x,y,w,h=a
    X,Y,W,H=b
    intersection=max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y))
    return intersection/(w*h+W*H-intersection)


def measure(image, background, matrix, segmenter=None):
    g = grey(image)
    bg = grey(background)
    records = []
    for contour in proposals(image, background, segmenter):
        x, y, w, h = cv2.boundingRect(contour)
        if x < 2 or y < 2 or x+w > image.shape[1]-2 or y+h > image.shape[0]-2:
            continue
        refined = polygon_mask(g, bg, contour)
        rx, ry, rw, rh = cv2.boundingRect(refined)
        if rx < 2 or ry < 2 or rx+rw > image.shape[1]-2 or ry+rh > image.shape[0]-2:
            continue
        full_plane = project(refined, matrix)
        box = cv2.minAreaRect(full_plane)
        width, height = box[1]
        if (min(width, height) > 0 and max(width, height) / min(width, height) > 1.25
                and cv2.contourArea(cv2.convexHull(full_plane))/(width*height) >= .93
                and cv2.contourArea(full_plane)/(width*height) >= .75):
            rectangle = rectangular_part(full_plane, box, matrix)
            if rectangle is not None:
                records.append(rectangle)
                continue
        circle = circular_outline(refined, full_plane)
        if min(rw,rh)>=50:
            from hassas import rescue_disk
            radial=rescue_disk(g,refined,matrix,getattr(segmenter,"edge",None))
            if radial and (circle is None or radial["radial_support"]>=88):
                circle=radial
        if min(rw,rh)>=32:
            from hassas import shell
            verified=shell(image,background,refined,matrix)
            if verified is not None:
                circle=verified
        rings = bearing_candidates(g, contour)
        # Bir iç halkanın tahmini dış çapı, tam siluetin yerini alamaz.
        if circle and len(rings)==1 and np.mean(rings[0]["outer"][1])<.87*np.mean(circle["outer"][1]):
            rings=[]
        if rings:
            for r in rings:
                r["concentric"] = True
                r["outer_mm"] = diameter(r["outer"], matrix)
                r["hole_mm"] = diameter(r["hole"], matrix)
            records.extend(rings)
            continue
        if circle is not None:
            center_hole(circle,g,bg,matrix)
            records.append(circle)
            continue
        if max(rw,rh)<48:
            # Gölgeye taşan küçük maskeyi yerel kontrastın orta seviyesinde tekrar sınayın.
            roi=g[ry:ry+rh,rx:rx+rw]
            diff=cv2.absdiff(roi,bg[ry:ry+rh,rx:rx+rw])
            threshold=max(25,float(np.percentile(diff,90))*.55)
            cores,_=cv2.findContours(np.uint8(diff>threshold),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
            if cores:
                core=max(cores,key=cv2.contourArea)+np.int32([rx,ry])
                if cv2.contourArea(core)>.45*cv2.contourArea(refined):
                    circle=circular_outline(core,project(core,matrix))
                    if circle is not None:
                        records.append(circle)
                        continue
        if min(width, height) > 0 and cv2.contourArea(full_plane)/(width*height) >= .91:
            rectangle = rectangular_part(full_plane, box, matrix)
            if rectangle is not None:
                records.append(rectangle)
                continue
        polygon = cv2.approxPolyDP(refined, max(2.0, cv2.arcLength(refined, True)*.006), True)[:, 0]
        if len(polygon) < 3:
            continue
        plane = project(polygon, matrix)
        span = sorted(cv2.minAreaRect(plane)[1], reverse=True)
        records.append({"kind": "polygon", "center": tuple(np.mean(polygon, axis=0).tolist()),
                        "outline": polygon, "span_mm": span,
                        "edges_mm": np.linalg.norm(plane-np.roll(plane,-1,axis=0), axis=1).tolist()})
    recover_small_parts(g, bg, matrix, records)
    if getattr(segmenter,"edge",None) is not None:
        from hassas import refine
        refine(g,bg,matrix,records,segmenter.edge)
    return sorted(records, key=lambda item: item["center"][0])


def circular_outline(contour, plane):
    if len(plane)<5:
        return None
    perimeter=cv2.arcLength(plane,True)
    area=cv2.contourArea(plane)
    if perimeter<=0 or area<=0:
        return None
    # Uzun düz kenarları olan düzenli çokgenleri kaba daire testinden ayır.
    if min(cv2.boundingRect(contour)[2:])>=52:
        facets=cv2.approxPolyDP(plane,.006*perimeter,True)
        if 5<=len(facets)<=8 and cv2.isContourConvex(facets) and cv2.contourArea(facets)>.982*area:
            return None
    n=len(cv2.approxPolyDP(plane,.025*perimeter,True))
    if n<=4:
        return None
    center,axes,_=cv2.fitEllipse(plane)
    radius=sum(axes)/4
    if radius<=0:
        return None
    radii=np.linalg.norm(plane.reshape(-1,2)-center,axis=1)
    pixels=min(cv2.boundingRect(contour)[2:])/2
    # Allow pixel quantisation at low resolution, tighten on larger objects.
    tolerance=min(.16,.045+.85/max(pixels,1))
    if (min(axes)/max(axes)<1-tolerance*1.6 or
        np.quantile(np.abs(radii-radius),.9)>tolerance*radius or
        area/(np.pi*radius**2)<.80 or
        4*np.pi*area/perimeter**2<.65 or
        (pixels>18 and n<7)):
        return None
    outer=cv2.fitEllipse(contour)
    return dict(kind="round",center=outer[0],outer=outer,hole=None,outer_mm=2*radius)


def center_hole(record,g,bg,matrix):
    # Require a central opening with contrast to its surrounding rim.
    cx,cy=record["center"]
    radius=min(record["outer"][1])/2
    if radius<5:
        return
    x,y=int(round(cx)),int(round(cy))
    d=int(np.ceil(radius))
    if min(x,y)<d or y+d>=g.shape[0] or x+d>=g.shape[1]:
        return
    patch=g[y-d:y+d+1,x-d:x+d+1]
    yy,xx=np.ogrid[-d:d+1,-d:d+1]
    dist=np.hypot(xx+x-cx,yy+y-cy)/radius
    rim=np.median(patch[(dist>.74)&(dist<.94)])
    core=np.median(patch[dist<.14])
    if abs(core-rim)<32 or abs(float(core)-float(bg[y,x]))>65:
        return
    binary=np.uint8(patch>(core+rim)/2 if core>rim else patch<(core+rim)/2)
    inner,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    for q in inner:
        if len(q)<8 or cv2.pointPolygonTest(q,(d,d),False)<0:
            continue
        ellipse=cv2.fitEllipse(q+np.int32([x-d,y-d]))
        u,v=ellipse[1]
        if (min(u,v)>=3.5 and max(u,v)<1.55*radius and min(u,v)>.72*max(u,v)
                and np.linalg.norm(np.subtract(ellipse[0],(cx,cy)))<max(1.4,.14*radius)):
            record.update(hole=ellipse,hole_mm=diameter(ellipse,matrix))
            return


def recover_small_parts(gray, background, matrix, records):
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), .6), 38, 85)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    scale = gray.shape[1] / 1280
    shapes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if (max(7, 8*scale) <= min(w, h) <= max(w, h) <= 32*scale
                and min(w, h) >= .72*max(w, h) and area >= .45*w*h
                and x >= 2 and y >= 2 and x+w <= gray.shape[1]-2 and y+h <= gray.shape[0]-2):
            shapes.append((area, np.array([x+w/2, y+h/2]), contour))
    if not any(area >= 170 * scale**2 for area, _, _ in shapes):
        return
    detail, empty_detail = local_image(gray), local_image(background)
    # An edge or printed marking inside the outline belongs to the same part.
    envelopes = [cv2.convexHull(np.asarray(r["outline"], dtype=np.float32))
                 for r in records if "outline" in r]
    for area, center, contour in sorted(shapes, key=lambda shape: -shape[0]):
        if area < 170 * scale**2 or any(
            np.linalg.norm(center - r["center"]) <= max(8., np.sqrt(area)) for r in records
        ):
            continue
        if any(cv2.pointPolygonTest(hull, tuple(center), True) >= -3 for hull in envelopes):
            continue
        x, y, w, h = cv2.boundingRect(contour)
        delta = detail[y:y+h,x:x+w] - empty_detail[y:y+h,x:x+w]
        if np.quantile(np.abs(delta), .9) < 16:
            continue
        plane = project(contour, matrix)
        circle=circular_outline(contour,plane)
        if circle is not None:
            center_hole(circle,gray,background,matrix)
            records.append(circle)
            continue
        box = cv2.minAreaRect(plane)
        record = {"kind": "polygon", "center": tuple(center), "outline": contour.reshape(-1, 2),
                  "span_mm": sorted(box[1], reverse=True)}
        vertices=cv2.approxPolyDP(contour,max(1.,cv2.arcLength(contour,True)*.009),True).reshape(-1,2)
        if len(vertices)>=3:
            flat=project(vertices,matrix)
            record.update(outline=vertices,edges_mm=np.linalg.norm(flat-np.roll(flat,-1,axis=0),axis=1).tolist())
        for inner_area, inner_center, inner in sorted(shapes, key=lambda shape: -shape[0]):
            if (.18*area < inner_area < .57*area and np.linalg.norm(center-inner_center) < .16*np.sqrt(area)
                    and cv2.pointPolygonTest(contour, tuple(inner_center), False) >= 0):
                hole = cv2.fitEllipse(inner)
                if min(hole[1]) >= .77*max(hole[1]):
                    record.update(hole=hole, hole_mm=diameter(hole, matrix))
                    break
        records.append(record)


def measurement_fields(part):
    fields = ("fit_px","spread_mm","kind", "center", "outer_mm", "hole_mm", "span_mm", "edges_mm")
    result = {key: part[key] for key in fields if key in part}
    for diameter_key, radius_key in (("outer_mm", "outer_radius_mm"), ("hole_mm", "hole_radius_mm")):
        if result.get(diameter_key) is not None:
            result[radius_key] = result[diameter_key] / 2
    return result


def rectangular_part(points, box, matrix):
    """Estimate the four long sides, excluding rounded corners and isolated pixels."""
    angle = np.deg2rad(box[2])
    basis = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    center = np.asarray(box[0])
    local = (points-center) @ basis
    half = np.asarray(box[1])/2
    limits = []
    fits = []
    for axis in (0,1):
        main, across = local[:,axis], local[:,1-axis]
        middle = np.abs(across) <= half[1-axis]*.75
        sides = []
        lines = []
        for sign in (-1,1):
            use = middle & (sign*main >= .80*half[axis])
            if np.count_nonzero(use)<4 or np.ptp(across[use]) < .55*half[1-axis]:
                return None
            level = float(np.median(main[use]))
            sides.append(level)
            near = use & (np.abs(main-level) <= max(1., .065*half[axis]))
            normal = np.eye(2)[axis]
            intercept = level
            if np.count_nonzero(near) >= 5 and np.ptp(across[near]) >= .65*half[1-axis]:
                vx, vy, x, y = cv2.fitLine(np.float32(local[near]), cv2.DIST_HUBER, 0, .01, .01).ravel()
                candidate = np.array([-vy, vx])
                if abs(candidate[1-axis]) < .15:
                    normal, intercept = candidate, float(candidate @ [x, y])
            lines.append((normal, intercept))
        limits.append(sides)
        fits.append(lines)
    (lx,hx),(ly,hy) = limits
    nominal = np.array([[lx,ly],[hx,ly],[hx,hy],[lx,hy]])
    corners = []
    for a, b in ((0,0), (1,0), (1,1), (0,1)):
        first, second = fits[0][a], fits[1][b]
        corners.append(np.linalg.solve([first[0], second[0]], [first[1], second[1]]))
    corners = np.asarray(corners)
    if np.any(np.abs(corners - nominal) > np.maximum(1.2, half * .13)):
        corners = nominal
    outline = corners @ basis.T + center
    local_to_camera = np.linalg.inv(matrix)
    pixels = project(outline,local_to_camera)
    edges = np.linalg.norm(np.roll(outline,-1,axis=0)-outline,axis=1)
    sides = sorted(((edges[0]+edges[2])/2, (edges[1]+edges[3])/2), reverse=True)
    return {"kind":"rectangle","center":tuple(pixels.mean(axis=0).tolist()),
            "outline":np.rint(pixels).astype(np.int32),
            "span_mm":sides,"edges_mm":edges.tolist()}


def polygon_mask(gray, background, contour):
    x, y, w, h = cv2.boundingRect(contour)
    margin = 18
    left, top = max(0,x-margin), max(0,y-margin)
    right, bottom = x+w+margin, y+h+margin
    delta = gray[top:bottom,left:right].astype(np.float32)-background[top:bottom,left:right]
    rim = np.concatenate((delta[:4,:].ravel(),delta[-4:,:].ravel(),
                          delta[:,:4].ravel(),delta[:,-4:].ravel()))
    shift = np.median(rim)
    noise = np.median(np.abs(rim-shift))
    difference = np.abs(delta-shift)
    peak = np.percentile(difference[margin:margin+h,margin:margin+w] if min(x,y)>=margin else difference, 90)
    # Düşük kontrastta gölgenin karşı işaretli kenarını parçadan ayır.
    local=delta[y-top:y-top+h,x-left:x-left+w]-shift
    if 16<=peak<62 and min(w,h)>28:
        low,high=np.percentile(local,[12,88])
        polarity=1 if high>=-low else -1
        difference=(delta-shift)*polarity
        threshold=max(7,3.2*noise,(.51 if polarity>0 else .36)*max(-low,high))
    else:
        threshold=max(10,5*noise,.25*peak)
    foreground = np.uint8(difference >= threshold)*255
    kernel = np.ones((3,3),np.uint8)
    foreground = cv2.morphologyEx(foreground,cv2.MORPH_OPEN,kernel)
    foreground = cv2.morphologyEx(foreground,cv2.MORPH_CLOSE,kernel)
    exact,_ = cv2.findContours(foreground,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    # A larger neighbour in the padded ROI must not replace this object.
    best=None
    score=.12
    for q in exact:
        if cv2.contourArea(q)<30:
            continue
        a,b,u,v=cv2.boundingRect(q)
        match=box_iou((x,y,w,h),(a+left,b+top,u,v))
        if match>score:
            best=q
            score=match
    if best is None:
        return contour
    return best+np.array([[[left,top]]],dtype=np.int32)


def caption(image, text, where):
    x, y = where
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = .63
    (width, height), baseline = cv2.getTextSize(text, font, scale, 1)
    x = max(5, min(x, image.shape[1] - width - 15))
    y = max(height+9, min(y, image.shape[0]-baseline-6))
    cv2.rectangle(image, (x-5,y-height-6), (x+width+5,y+baseline+3), (29,37,33), -1)
    cv2.putText(image, text, (x,y), font, scale, (255,255,255), 1, cv2.LINE_AA)


def edge_labels(image, polygon, lengths, occupied):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = .40 if image.shape[1] < 900 else .52
    center = np.mean(polygon, axis=0)
    for j,(start,end,length) in enumerate(zip(polygon,np.roll(polygon,-1,axis=0),lengths),1):
        tangent = end.astype(float)-start
        norm = np.linalg.norm(tangent)
        if norm < 4:
            continue
        tangent /= norm
        normal = np.array([-tangent[1], tangent[0]])
        middle = (start.astype(float)+end)/2
        if normal @ (middle-center) < 0:
            normal *= -1
        text = f"K{j} {length:.1f}".replace(".",",")
        (width, height), baseline = cv2.getTextSize(text, font, scale, 1)
        half = np.array([(width+8)/2, (height+baseline+6)/2])
        offset = np.abs(normal) @ half + 5
        for extra in (0, 8, 17, 30):
            position = middle + normal * (offset+extra)
            x, y = np.rint(position-half).astype(int)
            right, bottom = np.rint(position+half).astype(int)
            if x < 2 or y < 2 or right >= image.shape[1]-2 or bottom >= image.shape[0]-2:
                continue
            roi = occupied[y:bottom+1,x:right+1]
            if np.any(roi):
                continue
            roi[:] = 255
            tip=np.clip(np.rint(middle).astype(int),[x,y],[right,bottom])
            cv2.line(image,tuple(np.rint(middle).astype(int)),tuple(tip),(65,155,93),1,cv2.LINE_AA)
            cv2.rectangle(image, (x,y), (right,bottom), (29,37,33), -1)
            cv2.putText(image, text, (x+4,y+height+2), font, scale, (255,255,255), 1, cv2.LINE_AA)
            break


def part_label(image,occupied,note,bounds,index):
    """Görüntü ve tablodaki aynı numarayı parçanın yanında tut."""
    x,y,w,h=bounds
    H,W=occupied.shape
    size=max(1,min(2,W/740))
    font=cv2.FONT_HERSHEY_SIMPLEX
    weight=1 if size<1.4 else 2
    scale=.47*size
    bh=int(26*size)
    for text in [note,""]:
        tw=cv2.getTextSize(text,font,scale,weight)[0][0]
        num=str(index)
        nw,nh=cv2.getTextSize(num,font,scale,weight)[0]
        badge=max(bh,nw+10)
        bw=badge+tw+(int(14*size) if tw else 0)
        mid=x+(w-bw)//2
        for u,v in [(mid,y-bh-7),(mid,y+h+7),(x+w+8,y+(h-bh)//2),(x-bw-8,y+(h-bh)//2)]:
            u=max(4,min(u,W-bw-5))
            if v<4 or v+bh+4>=H or u+bw>=W:continue
            space=occupied[v-3:v+bh+4,u-3:u+bw+4]
            if np.any(space):continue
            space[:]=255
            if text:
                cv2.rectangle(image,(u,v),(u+bw,v+bh),(53,34,18),-1)
                cv2.putText(image,text,(u+badge+6,v+(bh+nh)//2),font,scale,(255,255,255),weight,cv2.LINE_AA)
            cv2.rectangle(image,(u,v),(u+badge,v+bh),(204,73,32),-1)
            cv2.putText(image,num,(u+(badge-nw)//2,v+(bh+nh)//2),font,scale,(255,255,255),weight,cv2.LINE_AA)
            return


def annotate(image,records,distance):
    result=image.copy()
    occupied=np.zeros(image.shape[:2],dtype=np.uint8)
    labels=[]
    for i,item in enumerate(records,1):
        if item['kind']=='round':
            cv2.ellipse(occupied,item['outer'],255,-1)
            cv2.ellipse(result,item['outer'],(112,216,14),2,cv2.LINE_AA)
            bounds=cv2.boundingRect(np.float32(circle_outline(item['outer'])))
            note=f"D {item['outer_mm']:.1f} mm"
        else:
            poly=item['outline']
            cv2.fillPoly(occupied,[poly],255)
            cv2.polylines(result,[poly],True,(112,216,14),2,cv2.LINE_AA)
            bounds=cv2.boundingRect(poly)
            w,h=item['span_mm']
            note=f"{w:.1f} x {h:.1f} mm"
        if item.get("hole") is not None:
            cv2.ellipse(result,item["hole"],(20,202,255),2,cv2.LINE_AA)
        labels.append((note.replace(".",","),bounds,i))
    for item in records:
        if item.get("edges_mm") and item["kind"] in ("polygon","rectangle"):
            edge_labels(result,item["outline"],item["edges_mm"],occupied)
    for label,item in zip(labels,records):
        note,bounds,index=label
        part_label(result,occupied,"" if item.get("edges_mm") else note,bounds,index)
    return result


def write(path, image):
    cv2.imencode(".png", image)[1].tofile(path)
