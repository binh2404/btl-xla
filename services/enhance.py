import numpy as np
import cv2
from PIL import Image
import warnings


def enhance_image_basic(img: Image.Image, scale: float = 2.0, intensity: float = 0.6) -> Image.Image:
    img_array = np.array(img, dtype=np.float32)
    original_height, original_width = img_array.shape[:2]

    img_uint8 = img_array.astype(np.uint8)
    bilateral = cv2.bilateralFilter(img_uint8, 5, 50, 50).astype(np.float32)

    denoised = cv2.fastNlMeansDenoisingColored(
        bilateral.astype(np.uint8), None,
        h=5,
        templateWindowSize=7,
        searchWindowSize=21
    ).astype(np.float32)

    denoised = cv2.bilateralFilter(
        denoised.astype(np.uint8), 3, 30, 30
    ).astype(np.float32)

    current = denoised
    target_scale = scale
    if target_scale > 1.5:
        h, w = current.shape[:2]
        w1 = int(w * 1.5); h1 = int(h * 1.5)
        current = cv2.resize(current, (w1, h1), interpolation=cv2.INTER_LANCZOS4)
        remaining_scale = target_scale / 1.5
        if remaining_scale > 1.01:
            h2, w2 = current.shape[:2]
            final_w = int(w2 * remaining_scale)
            final_h = int(h2 * remaining_scale)
            upscaled = cv2.resize(current, (final_w, final_h), interpolation=cv2.INTER_LANCZOS4)
        else:
            upscaled = current
    else:
        h, w = current.shape[:2]
        new_w = int(w * target_scale)
        new_h = int(h * target_scale)
        upscaled = cv2.resize(current, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

    gray = cv2.cvtColor(upscaled.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    laplacian_abs = np.abs(laplacian)
    if laplacian_abs.max() > 0:
        laplacian_norm = (laplacian_abs / laplacian_abs.max() * 255).astype(np.uint8)
        detail_mask_2d = (laplacian_norm > 25).astype(np.float32)
    else:
        detail_mask_2d = np.ones((gray.shape[0], gray.shape[1]), dtype=np.float32)
    detail_mask = detail_mask_2d[:, :, np.newaxis]

    blurred_fine = cv2.GaussianBlur(upscaled, (0, 0), 0.8)
    details_fine = upscaled - blurred_fine
    blurred_medium = cv2.GaussianBlur(upscaled, (0, 0), 1.5)
    details_medium = upscaled - blurred_medium
    blurred_coarse = cv2.GaussianBlur(upscaled, (0, 0), 2.5)
    details_coarse = upscaled - blurred_coarse
    combined_details = (0.5 * details_fine + 0.3 * details_medium + 0.2 * details_coarse)

    enhanced = upscaled + intensity * 0.45 * combined_details * detail_mask
    enhanced += intensity * 0.12 * combined_details * (1 - detail_mask * 0.7)
    enhanced = np.clip(enhanced, 0, 255)

    lab = cv2.cvtColor(enhanced.astype(np.uint8), cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe_fine = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_fine = clahe_fine.apply(l)
    clahe_coarse = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(16, 16))
    l_coarse = clahe_coarse.apply(l)
    l_enhanced = (0.6 * l_fine.astype(np.float32) + 0.4 * l_coarse.astype(np.float32)).astype(np.uint8)

    hsv = cv2.cvtColor(cv2.merge([l_enhanced, a, b]), cv2.COLOR_LAB2RGB)
    hsv = cv2.cvtColor(hsv, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.08, 0, 255)
    hsv = hsv.astype(np.uint8)
    enhanced_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(np.float32)

    gray_enhanced = cv2.cvtColor(enhanced_rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    mean_val = np.mean(gray_enhanced)
    low_threshold = max(10, int(mean_val * 0.5))
    high_threshold = min(200, int(mean_val * 1.5))
    edges = cv2.Canny(gray_enhanced, low_threshold, high_threshold)
    edges_dilated = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
    edge_mask = (edges_dilated > 0).astype(np.float32)[:, :, np.newaxis]

    blurred_edges = cv2.GaussianBlur(enhanced_rgb, (0, 0), 0.6)
    edge_sharp = enhanced_rgb + 0.2 * intensity * (enhanced_rgb - blurred_edges) * edge_mask
    edge_sharp = np.clip(edge_sharp, 0, 255)

    kernel_size = 7
    kernel = np.ones((kernel_size, kernel_size), np.float32) / (kernel_size * kernel_size)
    local_mean = cv2.filter2D(edge_sharp, -1, kernel)
    local_contrast = edge_sharp - local_mean
    texture_enhanced = edge_sharp + 0.08 * intensity * local_contrast * detail_mask
    texture_enhanced = np.clip(texture_enhanced, 0, 255)

    final_uint8 = texture_enhanced.astype(np.uint8)
    if len(detail_mask.shape) == 2:
        detail_mask = detail_mask[:, :, np.newaxis]
    smooth_mask = 1.0 - detail_mask
    smooth_mask_2d = smooth_mask[:, :, 0] if len(smooth_mask.shape) == 3 else smooth_mask
    smooth_areas = (smooth_mask_2d > 0.7).astype(np.uint8)
    if np.sum(smooth_areas) > 100:
        denoised_smooth = cv2.fastNlMeansDenoisingColored(
            final_uint8, None, h=3, templateWindowSize=5, searchWindowSize=15
        )
        smooth_blend = smooth_areas.astype(np.float32)[:, :, np.newaxis] * 0.4
        final = (final_uint8.astype(np.float32) * (1 - smooth_blend) +
                 denoised_smooth.astype(np.float32) * smooth_blend).astype(np.uint8)
    else:
        final = final_uint8
    final = cv2.bilateralFilter(final, 2, 20, 20)
    return Image.fromarray(final)


def enhance_image_ai(img: Image.Image, scale: float, upsampler, realesrgan_available: bool) -> Image.Image:
    """Nâng cao ảnh bằng AI - sử dụng thuật toán nâng cao tối ưu (không dùng Real-ESRGAN)"""
    # Upsampler không dùng nữa, luôn sử dụng enhance_image_basic
    return enhance_image_basic(img, scale=scale, intensity=0.6)


def enhance_image_with_face_restoration(img: Image.Image, scale: float, upsampler, gfpgan_available: bool) -> Image.Image:
    if not gfpgan_available:
        return enhance_image_ai(img, scale, upsampler, realesrgan_available=True if upsampler is not None else False)
    try:
        img_array = np.array(img)
        if len(img_array.shape) == 3 and img_array.shape[2] == 3:
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        else:
            img_bgr = img_array
        try:
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        except Exception:
            faces = []
        if len(faces) > 0:
            try:
                from gfpgan import GFPGANer
                gfpgan_model = GFPGANer(
                    model_path='https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth',
                    upscale=2,
                    arch='clean',
                    channel_multiplier=2,
                    bg_upsampler=upsampler if upsampler else None
                )
                _, _, output = gfpgan_model.enhance(
                    img_bgr, has_aligned=False, only_center_face=False, paste_back=True
                )
                if scale > 2.0:
                    height, width = output.shape[:2]
                    new_width = int(width * scale / 2.0)
                    new_height = int(height * scale / 2.0)
                    output = cv2.resize(output, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4)
                if len(output.shape) == 3:
                    output = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
                return Image.fromarray(output)
            except Exception:
                return enhance_image_ai(img, scale, upsampler, realesrgan_available=True if upsampler is not None else False)
        else:
            return enhance_image_ai(img, scale, upsampler, realesrgan_available=True if upsampler is not None else False)
    except Exception:
        return enhance_image_ai(img, scale, upsampler, realesrgan_available=True if upsampler is not None else False)


