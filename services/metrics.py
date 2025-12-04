"""
Image quality metrics - tính toán % cải thiện chất lượng
"""
import numpy as np
import cv2
from PIL import Image


def calculate_sharpness(img_array: np.ndarray) -> float:
    """Tính độ sắc nét (sharpness) dùng Laplacian variance"""
    if len(img_array.shape) == 3:
        gray = cv2.cvtColor(img_array.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray = img_array.astype(np.uint8)
    
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness = laplacian.var()
    return max(0, sharpness)


def calculate_contrast(img_array: np.ndarray) -> float:
    """Tính độ tương phản (contrast) dùng standard deviation của pixel"""
    if len(img_array.shape) == 3:
        gray = cv2.cvtColor(img_array.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray = img_array.astype(np.uint8)
    
    contrast = np.std(gray.astype(float))
    return contrast


def calculate_noise(img_array: np.ndarray) -> float:
    """Tính mức nhiễu dùng Laplacian on blurred difference"""
    if len(img_array.shape) == 3:
        gray = cv2.cvtColor(img_array.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray = img_array.astype(np.uint8)
    
    # Blurred version
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    # Difference (noise estimate)
    diff = cv2.absdiff(gray.astype(float), blurred.astype(float))
    noise = np.mean(diff)
    return max(0, noise)


def calculate_brightness(img_array: np.ndarray) -> float:
    """Tính độ sáng trung bình"""
    if len(img_array.shape) == 3:
        gray = cv2.cvtColor(img_array.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray = img_array.astype(np.uint8)
    
    brightness = np.mean(gray.astype(float))
    return brightness


def calculate_quality_score(img: Image.Image) -> dict:
    """
    Tính toán các chỉ số chất lượng ảnh
    
    Returns:
        dict: {
            'sharpness': float,
            'contrast': float,
            'noise': float,
            'brightness': float,
            'overall': float (0-100)
        }
    """
    img_array = np.array(img.convert('RGB'), dtype=np.uint8)
    
    sharpness = calculate_sharpness(img_array)
    contrast = calculate_contrast(img_array)
    noise = calculate_noise(img_array)
    brightness = calculate_brightness(img_array)
    
    # Normalize sharpness (typically 0-10000, scale to 0-100)
    sharpness_norm = min(100, (sharpness / 100))
    
    # Normalize contrast (typically 0-128, scale to 0-100)
    contrast_norm = min(100, (contrast / 1.28))
    
    # Normalize noise (lower is better, invert: 100 - noise)
    # Typical range 0-30, so 100 - min(100, noise*3)
    noise_norm = max(0, 100 - min(100, noise * 2))
    
    # Normalize brightness (50 is ideal, penalize extremes)
    brightness_norm = 100 - abs(brightness - 128) / 1.28
    brightness_norm = max(0, min(100, brightness_norm))
    
    # Overall score: weighted average
    # Sharpness 30%, Contrast 25%, Noise 25%, Brightness 20%
    overall = (
        sharpness_norm * 0.30 +
        contrast_norm * 0.25 +
        noise_norm * 0.25 +
        brightness_norm * 0.20
    )
    
    return {
        'sharpness': sharpness_norm,
        'contrast': contrast_norm,
        'noise': noise_norm,
        'brightness': brightness_norm,
        'overall': overall
    }


def calculate_improvement(original: Image.Image, enhanced: Image.Image) -> dict:
    """
    So sánh ảnh gốc vs ảnh nâng cao, tính % cải thiện
    
    Returns:
        dict: {
            'sharpness_improvement': float (%),
            'contrast_improvement': float (%),
            'noise_improvement': float (%),
            'brightness_improvement': float (%),
            'overall_improvement': float (%),
            'original_score': float (0-100),
            'enhanced_score': float (0-100)
        }
    """
    try:
        # Scale enhanced to same size as original for fair comparison (or vice versa)
        # Resize enhanced down to original size for comparison
        if enhanced.size != original.size:
            enhanced_resized = enhanced.resize(original.size, Image.Resampling.LANCZOS)
        else:
            enhanced_resized = enhanced
        
        original_scores = calculate_quality_score(original)
        enhanced_scores = calculate_quality_score(enhanced_resized)
        
        # Calculate improvements (%)
        sharpness_imp = ((enhanced_scores['sharpness'] - original_scores['sharpness']) 
                         / max(1, original_scores['sharpness'])) * 100
        contrast_imp = ((enhanced_scores['contrast'] - original_scores['contrast']) 
                        / max(1, original_scores['contrast'])) * 100
        noise_imp = ((enhanced_scores['noise'] - original_scores['noise']) 
                     / max(1, original_scores['noise'])) * 100
        brightness_imp = ((enhanced_scores['brightness'] - original_scores['brightness']) 
                          / max(1, abs(original_scores['brightness']))) * 100
        overall_imp = ((enhanced_scores['overall'] - original_scores['overall']) 
                       / max(1, original_scores['overall'])) * 100
        
        return {
            'sharpness_improvement': max(-100, min(500, sharpness_imp)),  # Cap at ±500%
            'contrast_improvement': max(-100, min(500, contrast_imp)),
            'noise_improvement': max(-100, min(500, noise_imp)),
            'brightness_improvement': max(-100, min(500, brightness_imp)),
            'overall_improvement': max(-100, min(500, overall_imp)),
            'original_score': original_scores['overall'],
            'enhanced_score': enhanced_scores['overall']
        }
    except Exception as e:
        print(f"Error calculating improvement: {e}")
        return {
            'sharpness_improvement': 0,
            'contrast_improvement': 0,
            'noise_improvement': 0,
            'brightness_improvement': 0,
            'overall_improvement': 0,
            'original_score': 50,
            'enhanced_score': 50
        }
