from PIL import Image
import numpy as np
import cv2
import io


def remove_background(image: Image.Image) -> Image.Image:
    """Remove background using rembg if available; fallback to GrabCut-like approach."""
    # Try rembg
    try:
        from rembg import remove as remove_bg
        img_bytes = io.BytesIO()
        image.save(img_bytes, format='PNG')
        img_bytes.seek(0)
        output_bytes = remove_bg(img_bytes.read())
        result = Image.open(io.BytesIO(output_bytes)).convert("RGBA")
        background = Image.new('RGB', result.size, (255, 255, 255))
        background.paste(result, mask=result.split()[3])
        return background.convert('RGB')
    except Exception:
        pass

    # Fallback: simple GrabCut/edge mask
    img_np = np.array(image.convert('RGB'))
    h, w = img_np.shape[:2]
    rect = (max(1, w//20), max(1, h//20), max(2, w - w//10), max(2, h - h//10))
    mask = np.zeros((h, w), np.uint8)
    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img_np, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
        mask_bin = np.where((mask == 2) | (mask == 0), 0, 255).astype('uint8')
    except Exception:
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 60, 180)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), 1)
        mask_bin = cv2.bitwise_not(edges)
        mask_bin = cv2.GaussianBlur(mask_bin, (5, 5), 0)
        _, mask_bin = cv2.threshold(mask_bin, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    rgba = np.dstack([img_np, mask_bin])
    pil_rgba = Image.fromarray(rgba, mode='RGBA')
    background = Image.new('RGB', pil_rgba.size, (255, 255, 255))
    background.paste(pil_rgba, mask=pil_rgba.split()[3])
    return background.convert('RGB')


