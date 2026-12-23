import numpy as np
import cv2
def order_corners(points):
    points = np.asarray(points, np.float32).reshape(4, 2)
    center = points.mean(axis=0)
    angle = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    points = points[np.argsort(angle)]
    return np.roll(points, -np.argmin(points.sum(axis=1)), axis=0)


def find_a4(image):
    original_height, original_width = image.shape[:2]
    scale = min(1.0, 1400 / max(original_height, original_width))
    work = cv2.resize(image, None, fx=scale, fy=scale) if scale < 1 else image
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    # Onceki iyi aydinlatilmis goruntulerin davranisini koru.
    # Ancak aday cikmazsa zayif kenarlar ve yerel kontrast ile tekrar dene.
    stages = [
        (gray, [(20, 60), (35, 90), (50, 130)]),
        (gray, [(8, 25), (10, 30), (12, 36)]),
        (enhanced, [(8, 25), (10, 30), (20, 60)]),
    ]
    for source, thresholds in stages:
        candidates = []
        blurred = cv2.GaussianBlur(source, (3, 3), 0)
        for low, high in thresholds:
            edges = cv2.Canny(blurred, low, high)
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                area = cv2.contourArea(contour)
                if not 0.10 * gray.size < area < 0.90 * gray.size:
                    continue
                polygon = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
                if len(polygon) != 4 or not cv2.isContourConvex(polygon):
                    continue
                points = order_corners(polygon)
                if np.any(points[:, 0] < 3) or np.any(points[:, 0] > gray.shape[1] - 4) or np.any(points[:, 1] < 3) or np.any(points[:, 1] > gray.shape[0] - 4):
                    continue
                mask = np.zeros(gray.shape, np.uint8)
                cv2.fillConvexPoly(mask, np.rint(points).astype(np.int32), 255)
                saturation = cv2.mean(hsv[:, :, 1], mask)[0]
                brightness = cv2.mean(gray, mask)[0]
                if saturation > 65 or brightness < 90:
                    continue
                candidates.append((area * (1 - saturation / 255), points / scale))
        if candidates:
            return max(candidates, key=lambda candidate: candidate[0])[1]
    # Low contrast sheet, nearly aligned with camera axes.
    edges=cv2.Canny(cv2.GaussianBlur(gray,(5,5),0),12,28)
    h,w=gray.shape
    lines=cv2.HoughLines(edges,1,np.pi/720,max(45,int(.1*min(h,w))))
    sides={}
    if lines is not None:
        for rho,theta in lines[:300,0]:
            normal=np.array([np.cos(theta),np.sin(theta)])
            axis=int(np.argmax(abs(normal)))
            if abs(normal[axis])<.98:
                continue
            fraction=(rho-normal[1-axis]*[h,w][axis]/2)/normal[axis]/[w,h][axis]
            if .01<fraction<.35 or .65<fraction<.99:
                sides.setdefault((axis,int(fraction>.5)),(normal,rho))
            if len(sides)==4:
                corners=[]
                for x,y in [(0,0),(1,0),(1,1),(0,1)]:
                    normals,rhos=zip(sides[0,x],sides[1,y])
                    corners.append(np.linalg.solve(normals,rhos))
                return np.float32(corners)/scale
    raise ValueError("Dört köşeyi elle seçin.")
