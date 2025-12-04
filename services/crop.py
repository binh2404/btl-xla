import numpy as np
import cv2
from PIL import Image


def auto_bbox(image: Image.Image) -> tuple[int, int, int, int]:
    """Return (x, y, w, h) bbox around salient object; prefer face, then saliency, then contour."""
    img_rgb = np.array(image.convert('RGB'))
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    h, w = img_bgr.shape[:2]
    # 1) Face
    try:
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
        if len(faces) > 0:
            fx, fy, fw, fh = max(faces, key=lambda a: a[2] * a[3])
            pad = int(0.8 * max(fw, fh))
            cx, cy = fx + fw // 2, fy + fh // 2
            x = max(0, cx - pad)
            y = max(0, cy - pad)
            bw = min(w - x, 2 * pad)
            bh = min(h - y, 2 * pad)
            return (x, y, bw, bh)
    except Exception:
        pass
    # 2) Saliency
    try:
        sal = cv2.saliency.StaticSaliencySpectralResidual_create()
        success, sal_map = sal.computeSaliency(img_bgr)
        if success:
            sal_bin = (sal_map * 255).astype(np.uint8)
            sal_bin = cv2.GaussianBlur(sal_bin, (5, 5), 0)
            _, thr = cv2.threshold(sal_bin, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            thr = cv2.dilate(thr, np.ones((3, 3), np.uint8), 1)
            cnts, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                cnt = max(cnts, key=cv2.contourArea)
                x, y, bw, bh = cv2.boundingRect(cnt)
                return (x, y, bw, bh)
    except Exception:
        pass
    # 3) Contour
    try:
        edges = cv2.Canny(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), 50, 150)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), 1)
        cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            cnt = max(cnts, key=cv2.contourArea)
            x, y, bw, bh = cv2.boundingRect(cnt)
            return (x, y, bw, bh)
    except Exception:
        pass
    return (0, 0, w, h)


