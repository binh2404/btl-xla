"""
Histogram visualization for image quality analysis
"""
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


def create_histogram_figure(img: Image.Image, figsize=(3, 2.5), dpi=80) -> Figure:
    """
    Tạo biểu đồ histogram cho ảnh (RGB channels)
    
    Args:
        img: PIL Image
        figsize: Kích thước figure (inch)
        dpi: DPI
    
    Returns:
        matplotlib Figure object
    """
    try:
        img_array = np.array(img.convert('RGB'), dtype=np.uint8)
        
        fig = Figure(figsize=figsize, dpi=dpi, tight_layout=True)
        fig.patch.set_facecolor('#1a1a1a')  # Dark background
        ax = fig.add_subplot(111)
        ax.set_facecolor('#0d0d0d')
        
        # Calculate histograms for each channel
        colors = ('red', 'green', 'blue')
        for i, color in enumerate(colors):
            hist = cv2.calcHist([img_array], [i], None, [256], [0, 256])
            ax.plot(hist, color=color, linewidth=1.2, alpha=0.8)
        
        ax.set_xlim([0, 256])
        ax.set_ylim([0, np.max(hist) * 1.1])
        ax.set_xlabel('Pixel Value', color='white', fontsize=9)
        ax.set_ylabel('Frequency', color='white', fontsize=9)
        ax.tick_params(colors='white', labelsize=8)
        ax.grid(True, alpha=0.2, color='gray')
        
        # Title
        ax.set_title('RGB Histogram', color='white', fontsize=10, pad=5)
        
        return fig
    except Exception as e:
        print(f"Error creating histogram: {e}")
        return None


def create_metrics_display_image(metrics: dict, size=(250, 120)) -> Image.Image:
    """
    Tạo ảnh hiển thị chi tiết metrics (% cải thiện)
    
    Args:
        metrics: Dict từ calculate_improvement()
        size: (width, height)
    
    Returns:
        PIL Image
    """
    try:
        # Create image with dark background
        img = Image.new('RGB', size, color='#1a1a1a')
        draw = ImageDraw.Draw(img)
        
        # Try to use a nice font, fallback to default
        try:
            title_font = ImageFont.truetype("arial.ttf", 11, weight='bold')
            label_font = ImageFont.truetype("arial.ttf", 9)
        except Exception:
            title_font = ImageFont.load_default()
            label_font = ImageFont.load_default()
        
        # Title
        draw.text((5, 5), "📊 Improvement Metrics", fill='#00ff00', font=title_font)
        
        # Metrics
        y_offset = 22
        line_height = 15
        
        metrics_to_show = [
            ('🔷 Sharpness', f"{metrics.get('sharpness_improvement', 0):.1f}%"),
            ('🎨 Contrast', f"{metrics.get('contrast_improvement', 0):.1f}%"),
            ('🔊 Noise Red.', f"{metrics.get('noise_improvement', 0):.1f}%"),
            ('☀️ Brightness', f"{metrics.get('brightness_improvement', 0):.1f}%"),
        ]
        
        for label, value in metrics_to_show:
            draw.text((5, y_offset), label, fill='#ffffff', font=label_font)
            
            # Color code for value
            try:
                val_float = float(value.rstrip('%'))
                if val_float > 0:
                    color = '#00ff00'  # Green for improvement
                elif val_float < 0:
                    color = '#ff6b6b'  # Red for degradation
                else:
                    color = '#ffff00'  # Yellow for neutral
            except:
                color = '#ffffff'
            
            draw.text((160, y_offset), value, fill=color, font=label_font)
            y_offset += line_height
        
        # Overall improvement at bottom
        overall = metrics.get('overall_improvement', 0)
        overall_text = f"Overall: {overall:+.1f}%"
        overall_color = '#00ff00' if overall > 0 else '#ff6b6b' if overall < 0 else '#ffff00'
        draw.text((5, y_offset + 3), overall_text, fill=overall_color, font=title_font)
        
        return img
    except Exception as e:
        print(f"Error creating metrics display: {e}")
        return None
