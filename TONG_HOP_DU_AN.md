# 📋 TÓNG HỢP DỰ ÁN: AI Image Enhancer - Nâng Cao Chất Lượng Ảnh

**Tác vụ chính**: Ứng dụng Desktop Python sử dụng AI/Machine Learning để nâng cao chất lượng ảnh kỹ thuật số, bao gồm upscaling, giảm nhiễu, tăng độ sắc nét, xóa phông nền, cắt ảnh, phân tích histogram chất lượng và các công cụ hỗ trợ khác.

---

## 1️⃣ CÁC CHỨC NĂNG TRONG HỆ THỐNG

### 1.1 Chức Năng Chính (Main Features)

| Chức Năng | Nút UI | Mô Tả | Công Nghệ |
|-----------|--------|-------|----------|
| **📁 Chọn Ảnh** | Select Button | Load ảnh từ file; validation kích thước, định dạng | PIL/Pillow, Tkinter |
| **✨ Nâng Cao Bằng AI** | Enhance Button | Upscaling + denoise + detail enhancement dùng AI hoặc thuật toán tối ưu | GFPGAN (Face), OpenCV (Basic) |
| **🎭 Xóa Phông** | Remove BG Button | Loại bỏ phông nền, giữ lại chủ thể chính | rembg (ONNX) + fallback GrabCut |
| **✂️ Cắt Ảnh** | Crop Button | Kéo-thả vùng chọn trên ảnh để cắt | Tkinter Canvas + mapping tọa độ |
| **🔄 Xoay** | Rotate Button | Xoay ảnh 90 độ (chiều kim đồng hồ) | PIL.Image.rotate() |
| **💾 Lưu Ảnh** | Save Button | Lưu ảnh xử lý sang JPG/PNG | PIL/Pillow |
| **🔁 Reset Ảnh** | Reset Button | Xóa ảnh hiện tại, dừng xử lý, làm sạch UI | Thread flag + state clear |
| **🚀 Super Resolution 8x** | SR Button | Upscale ảnh lên 8 lần kích thước bằng Real-ESRGAN | Real-ESRGAN_x4plus (GAN-based) |
| **📊 Histogram** | Histogram Button | Hiển thị cửa sổ histogram RGB + metrics cải thiện % | Matplotlib + Tkinter |
| **🎚️ Bộ Lọc (Beta)** | Filters Button | Dialog điều chỉnh denoise, sharpen, saturation, artifact | UI dialog |

---

## 2️⃣ CÁC THUẬT TOÁN ĐƯỢC SỬ DỤNG

### A. Denoising (Giảm Nhiễu)

1. **Bilateral Filter** (`cv2.bilateralFilter`)
   - Input: Ảnh RGB uint8
   - Tác dụng: Làm mịn vùng smooth, giữ cạnh
   - Parameters: `diameter=5, sigmaColor=50, sigmaSpace=50` (đầu) hoặc `3, 30, 30` (giữa)
   - Khi dùng: Pre-processing → after denoising → final smoothing

2. **Non-Local Means Denoising** (`cv2.fastNlMeansDenoisingColored`)
   - Input: Ảnh RGB uint8
   - Tác dụng: Giảm nhiễu mạnh, so sánh các patch tương tự
   - Parameters: `h=5` (mạnh), `h=3` (nhẹ), `templateWindowSize=7`, `searchWindowSize=21`
   - Khi dùng: Denoising chính (giai đoạn 2) + selective denoising (giai đoạn 7)

3. **Edge-Preserving via Mask**
   - Sử dụng `cv2.Laplacian` để phát hiện chi tiết/cạnh
   - Tạo detail_mask (vùng có cạnh vs vùng smooth)
   - Chỉ denoise mạnh ở vùng smooth; giữ chi tiết ở cạnh

### B. Upscaling (Super-Resolution)

1. **Real-ESRGAN x4plus (Primary)**
   - Library: `realesrgan.RealESRGANer`
   - Model: RRDBNet với 23 residual dense blocks, 64 feature channels, scale=4
   - Scale: 4× base; hỗ trợ tùy chỉnh outscale (4x, 8x, 10x, v.v.)
   - Workflow: RGB → BGR → `model.enhance(outscale=8)` → BGR → RGB
   - Ưu điểm: GAN-based, upscale toàn ảnh (universal), chất lượng cao, auto-download model
   - Kích thước model: ~130MB (cached locally, tải một lần)

2. **Progressive Upscaling (LANCZOS4)** (Fallback)
   - Nếu scale > 1.5: upscale 1.5× trước, rồi upscale phần còn lại
   - Nếu scale ≤ 1.5: upscale trực tiếp
   - Interpolation: `cv2.INTER_LANCZOS4` (chất lượng cao)
   - Tác dụng: Tránh artifacts khi upscale lớn one-shot

3. **GFPGAN Face Restoration** (nếu phát hiện khuôn mặt)
   - Library: `gfpgan.GFPGANer`
   - Phát hiện: `cv2.CascadeClassifier('haarcascade_frontalface_default.xml')`
   - Model: GFPGANv1.3.pth (tải từ GitHub lần đầu)
   - Upscale: 2× (built-in)
   - Tác dụng: Restore khuôn mặt, smooth skin, sharp eyes

### C. Detail Enhancement (Tăng Độ Sắc Nét)

1. **Multi-Scale Unsharp Mask**
   - Tạo 3 mức blur: fine (σ=0.8), medium (σ=1.5), coarse (σ=2.5)
   - Detail = ảnh gốc - blur tương ứng
   - Combine: `0.5×fine + 0.3×medium + 0.2×coarse`
   - Áp dụng: `enhanced = upscaled + intensity × 0.45 × details × detail_mask`

2. **Edge-Aware Sharpening**
   - Phát hiện cạnh bằng `cv2.Canny` (adaptive threshold)
   - Tạo edge mask (dilate để mở rộng)
   - Sharpening chỉ ở cạnh: `edge_sharp = img + 0.2 × intensity × (img - blur) × edge_mask`
   - Tác dụng: Tăng nét mà tránh halo/artifacts

3. **Local Texture Enhancement**
   - Local mean filter: `local_mean = cv2.filter2D(img, kernel=7×7)`
   - Local contrast: `local_c = img - local_mean`
   - Enhance: `texture_enhanced = img + 0.08 × intensity × local_c × detail_mask`
   - Tác dụng: Tăng texture, làm chi tiết nổi bật

### D. Tone & Color Enhancement

1. **Dual CLAHE (Contrast Limited Adaptive Histogram Equalization)**
   - Trên kênh L (LAB color space)
   - Fine: 8×8 tiles, clipLimit=2.0 (chi tiết nhỏ)
   - Coarse: 16×16 tiles, clipLimit=1.5 (vùng lớn)
   - Blend: `L_final = 0.6 × L_fine + 0.4 × L_coarse`
   - Tác dụng: Tăng local contrast, làm nổi bật chi tiết

2. **Gamma Correction**
   - Formula: `output = input^(1/gamma)`
   - Gamma ≈ 0.95 (nâng midtones, làm sáng hơn)
   - Tác dụng: Làm sáng vùng tối, tăng độ nổi bật

3. **Saturation Boost**
   - Chuyển RGB → HSV
   - Tăng kênh S (Saturation): `S_new = min(255, S × 1.08)`
   - Tác dụng: Tăng màu sắc nhẹ, ảnh sống động hơn

### E. Background Removal (Xóa Phông)

1. **rembg (Primary)**
   - Library: `rembg.remove()`
   - Chạy bên trong: ONNX Runtime (CPU)
   - Model: U²-Net (trained on COCO)
   - Flow: PIL Image → PNG bytes → `remove()` → RGBA output → ghép nền trắng → RGB
   - Tác dụng: Loại phông nền tự động với accuracy cao

2. **Fallback: GrabCut + Edge Detection**
   - Nếu rembg không khả dụng:
     - `cv2.grabCut()` với initial rect từ 1/20 → 9/10 ảnh
     - Fallback tiếp: `cv2.Canny` + `cv2.dilate` + threshold OTSU
   - Ghép alpha channel vào ảnh, nền trắng

### F. Quality Metrics (Đánh Giá Chất Lượng)

**services/metrics.py** - Tính toán metrics cải thiện:

1. **Sharpness** (Độ Sắc Nét)
   - Formula: Laplacian variance
   - Normalized: 0-100%
   - Improvement: `(sharpness_enhanced - sharpness_original) / sharpness_original × 100`

2. **Contrast** (Độ Tương Phản)
   - Formula: Standard deviation của grayscale pixel values
   - Normalized: 0-100%
   - Improvement: `(contrast_enhanced - contrast_original) / contrast_original × 100`

3. **Noise** (Nhiễu)
   - Formula: Mean absolute difference |img - Gaussian_blur|
   - Lower is better (negative improvement = better = less noise)
   - Improvement: `(noise_original - noise_enhanced) / noise_original × 100`

4. **Brightness** (Độ Sáng)
   - Formula: Mean pixel value
   - Normalized: 0-100%
   - Improvement: `(brightness_enhanced - brightness_original) / brightness_original × 100`

5. **Overall Improvement** (Cải Thiện Tổng Thể)
   - Weighted average: `30% sharpness + 25% contrast + 25% noise + 20% brightness`
   - Displayed as: "📈 +X.X%" hoặc "📉 -X.X%"

### G. Visualization (Hiển Thị Histogram & Metrics)

**services/visualization.py**:

1. **RGB Histogram Figure** (matplotlib)
   - Tạo histogram từ 3 kênh R, G, B
   - Dark theme background (#1a1a1a)
   - Separate curves cho mỗi channel
   - Embedded trong Tkinter bằng FigureCanvasTkAgg

2. **Metrics Display Image** (PIL)
   - Hiển thị metrics text:
     - Sharpness %, Contrast %, Noise Reduction %, Brightness %
     - Overall Improvement %
   - Color-coded: Green (+), Red (-), Yellow (neutral)
   - Size: 250×120 pixels

---

## 3️⃣ DEPENDENCIES & INSTALLATION

### Core Libraries
- **Pillow** (PIL): Xử lý ảnh cơ bản, load/save
- **OpenCV** (cv2): Các thuật toán xử lý ảnh (filter, resize, Canny, GrabCut, v.v.)
  - **⚠️ Note**: Version 4.8.1.78 (NumPy 1.26.x compatibility)
- **NumPy**: Array operations, ma trận tính toán
  - **⚠️ Critical**: Version 1.26.4 (PyTorch/BasicSR không tương thích với NumPy 2.x)
- **CustomTkinter**: GUI hiện đại (có fallback sang Tkinter)
- **Tkinter**: Built-in với Python, dialogs/file picker
- **Matplotlib**: Histogram visualization, FigureCanvasTkAgg

### AI/ML Models (Optional)
- **realesrgan**: Super-resolution x8 (Real-ESRGAN_x4plus)
  - **basicsr**: Backend cho model architecture (RRDBNet)
  - **facexlib**: Face detection để tối ưu (optional)
  - Model: Auto-downloaded on first use (~130MB)
  
- **gfpgan**: Face restoration (tải lazy khi cần)
  - Model file: Downloaded on first use
  
- **rembg**: Background removal via ONNX
  - Requires: **onnxruntime** (CPU)
  - Model: U²-Net (tải tự động)

- **torch** & **torchvision**: Dependency cho Real-ESRGAN & BasicSR

### Installation Commands
```bash
# Activate venv và cài dependencies
C:\Users\binhp\OneDrive - MSFT\Desktop\BTL_XLA(bancao)\venv311\Scripts\Activate.ps1
pip install customtkinter pillow "opencv-python==4.8.1.78" "numpy<2" realesrgan basicsr facexlib gfpgan rembg onnxruntime matplotlib torch torchvision

# Hoặc dùng Python của venv trực tiếp
& 'C:\Users\binhp\OneDrive - MSFT\Desktop\BTL_XLA(bancao)\venv311\Scripts\python.exe' -m pip install <packages>
```

---

## 4️⃣ SUPER RESOLUTION 8x (Real-ESRGAN)

### 4.1 Module: `services/superres_realesrgan.py`

**Class**: `SuperResolutionRealESRGAN`

```python
class SuperResolutionRealESRGAN:
    def __init__(self):
        # Model Architecture
        model = RRDBNet(
            num_in_ch=3,           # RGB input
            num_out_ch=3,          # RGB output
            num_feat=64,           # 64 feature channels
            num_block=23,          # 23 residual dense blocks
            num_grow_ch=32,
            scale=4                # 4x base scale
        )
        
        # RealESRGANer Wrapper
        self.upsampler = RealESRGANer(
            scale=4,
            model_path=URL,        # Auto-download from GitHub
            model=model,
            tile=400,              # Tile processing for memory efficiency
            tile_pad=10,
            pre_pad=0,
            half=False             # Use FP32 for compatibility
        )
    
    def upscale_pil(img, outscale=4.0):
        """Upscale PIL Image (8x = outscale 8.0)"""
        # RGB → BGR (OpenCV format)
        input_bgr = cv2.cvtColor(...)
        # Enhance
        enhanced_bgr, _ = self.upsampler.enhance(input_bgr, outscale=outscale)
        # BGR → RGB
        output_rgb = cv2.cvtColor(...)
        # Return PIL Image
        return Image.fromarray(output_rgb)
```

**Key Features**:
- Model auto-downloads (~130MB) from GitHub on first use
- Tile processing: Handles large images without OOM
- Configurable outscale: 4x, 8x, 10x, etc.
- Lightweight initialization: ~2-3 seconds startup

### 4.2 UI Integration in `app_desktop.py`

**Button**: "🚀 Super Resolution 8x" (Purple #673AB7)
- **Position**: Sidebar, after "📁 Chọn Ảnh"
- **State**: 
  - 🟢 Enabled: When image loaded + model ready (`self.superres_model is not None`)
  - ⚫ Disabled: Initially, or when `self.original_image is None`
  - ⏳ Processing: Button disabled during enhancement (background thread)

**Initialization** (Line 87-96):
```python
try:
    self.superres_model = SuperResolutionRealESRGAN()
    print("✅ SuperResolution model loaded OK")
except Exception as e:
    print(f"❌ SuperResolution init error:\n{traceback.format_exc()}")
    self.superres_model = None
```

**Method**: `enhance_superres_8x()` (Line 1895-1962)
```python
def enhance_superres_8x(self):
    if not self.original_image or not self.superres_model:
        return
    
    # Background thread
    self.disable_all_buttons()
    self.status_label.configure(text="⏳ Super Resolution 8x...")
    
    def process():
        try:
            # Upscale 8x
            enhanced = self.superres_model.upscale_pil(
                self.original_image, 
                outscale=8.0
            )
            
            # Update UI
            self.root.after(0, lambda: [
                self.update_canvas_display(enhanced),
                self.enable_all_buttons(),
                self.status_label.configure(text="✅ Super Resolution 8x xong")
            ])
        except Exception as e:
            messagebox.showerror("Error", f"SR failed: {e}")
            self.enable_all_buttons()
    
    threading.Thread(target=process, daemon=True).start()
```

### 4.3 Process Flow: Khi Bấm "🚀 Super Resolution 8x"

```
User bấm "🚀 Super Resolution 8x"
    ↓
ImageEnhancerApp.enhance_superres_8x()
    ↓
Check: self.original_image? self.superres_model?
    ↓
UI state: Disable buttons, show progress "⏳ Super Resolution 8x..."
    ↓
Background thread:
    ├─ Input: PIL Image (RGB)
    ├─ RGB → BGR conversion
    ├─ Call: self.upsampler.enhance(input_bgr, outscale=8.0)
    │   └─ Tile processing (~400px tiles with 10px overlap)
    │   └─ RRDBNet inference on each tile
    │   └─ Combine tiles → full 8× upscaled image
    ├─ BGR → RGB conversion
    ├─ Output: PIL Image (8× size)
    └─ Update canvas + enable buttons
    
Display:
    ├─ Canvas: Kích thước ảnh × 8 (e.g., 1280×1600 → 10240×12800)
    ├─ Size info: "Kích thước: 10240x12800px | 📈 +X.X%"
    └─ Status: "✅ Super Resolution 8x xong"
```

**Metrics Calculation**:
- Sharpness ↑ (detail enhancement)
- Contrast ↑ (GAN-generated details)
- Noise ↑ (artifacts from upscaling)
- Overall: Positive if visual quality improves

---

## 5️⃣ PROCESS FLOW: KHI BẤM "✨ NÂNG CAO BẰNG AI"

### 5.1 Khởi Động & Lựa Chọn Phương Pháp

```
User bấm "✨ Nâng Cao Bằng AI"
    ↓
ImageEnhancerApp.enhance_image_ai_auto()
    ↓ (Gọi process_enhancement_auto() trong background thread)
    ↓
Kiểm tra: self.original_image có chưa? self.processing đang chạy?
    ↓
UI state: Disable buttons, show progress bar, status "⏳ Đang xử lý..."
    ↓
DECISION TREE:
  ├─ GFPGAN available?
  │   └─ Yes: enhance_image_with_face_restoration()
  │        ├─ Phát hiện khuôn mặt Haar Cascade
  │        ├─ Có mặt? → Khởi tạo GFPGANer → model.enhance(x2)
  │        └─ Không: Fallback → enhance_image_basic()
  │
  └─ Else:
      └─ enhance_image_basic()
           └─ Upscale LANCZOS4 x2 + detail enhancement

Tính toán metrics cải thiện (sharpness, contrast, noise, brightness %)
    ↓
Hiển thị ảnh + "📈 +X.X%" dưới ảnh
    ↓
Bật nút "📊 Histogram" để xem chi tiết
```

### 5.2 Chi Tiết: `enhance_image_basic()` (Primary Algorithm)

**Input**: `PIL.Image`, `scale=2.0`, `intensity=0.6`

**Các Bước (7 Giai Đoạn)**:

#### Giai Đoạn 1-3: DENOISING & UPSCALING
- Bilateral Filter → FastNlMeans (h=5) → Bilateral (nhẹ)
- Progressive upscale 1.5× + remaining scale (LANCZOS4)

#### Giai Đoạn 4-5: DETAIL & SHARPENING
- Multi-scale unsharp (3 mức: 0.8, 1.5, 2.5)
- Edge-aware sharpening (Canny + dilate)
- Áp dụng: `+0.45×intensity×details` + `+0.2×intensity×edge_sharp`

#### Giai Đoạn 6: TONE & COLOR
- Dual CLAHE trên L channel (LAB)
- Gamma correction (γ=0.95)
- Saturation boost (+8%)

#### Giai Đoạn 7: FINAL DENOISING
- Selective denoising vùng smooth (FastNlMeans h=3)
- Bilateral filter nhẹ cuối
- Kết quả: Ảnh sạch, tự nhiên, chi tiết được bảo toàn

---

## 6️⃣ HISTOGRAM & METRICS WINDOW

### 6.1 Cửa Sổ Floating Histogram

- **Button**: "📊 Histogram" (xanh lá cây) ở sidebar
- **Kích thước**: 600×500 pixels (có thể thay đổi)
- **Nội dung**:
  - RGB Histogram graph (matplotlib, dark theme)
  - Metrics breakdown:
    - 🔍 Chỉ số cải thiện:
      - Độ sắc nét: +X.X%
      - Độ tương phản: +X.X%
      - Giảm nhiễu: +X.X%
      - Độ sáng: +X.X%
      - Tổng cộng: +X.X%

### 6.2 Hiển Thị Dưới Ảnh

- Format: "Kích thước: 1280x1600px | 📈 +X.X%"
- Color: 📈 Xanh (improvement), 📉 Đỏ (decline)

---

## 7️⃣ CÁC CÔNG CỤ KHÁC

### 7.1 🎭 Xóa Phông
- Thử rembg → Fallback GrabCut → Fallback Canny
- Kết quả: Ảnh không phông nền (RGBA → RGB with white bg)

### 7.2 ✂️ Cắt Ảnh
- Interactive drag-to-crop trên canvas
- Map canvas coords → full image coords
- Xác nhận → crop → update display

### 7.3 🔄 Xoay
- PIL.Image.rotate(-90, expand=True)

### 7.4 💾 Lưu Ảnh
- Filedialog chọn path + định dạng
- Save: `PIL.Image.save(quality=95, optimize=True)`

### 7.5 🔁 Reset
- Clear all images, disable buttons, clear UI

---

## 8️⃣ GIAO DIỆN (UI)

### 8.1 Framework
- **Primary**: CustomTkinter (hiện đại, dark mode)
- **Fallback**: Tkinter (nếu CustomTkinter không có)

### 8.2 Layout
```
┌─────────────────────────────────────────────────────┐
│  ✨ AI Image Enhancer                              │
│  Nâng cao chất lượng ảnh với AI tiên tiến          │
├──────────┬──────────────────────────────────────────┤
│ Sidebar  │  📷 Ảnh Gốc   │ ✨ Ảnh Nâng Cao        │
│ 📁 Chọn  │  [canvas]     │  [canvas]              │
│ ✨ Nâng  │  size info    │  size info + %         │
│ 🎭 Xóa   │               │                        │
│ ✂️ Cắt   │               │                        │
│ 🔄 Xoay  │               │                        │
│ 💾 Lưu   │               │                        │
│ 🔁 Reset │               │                        │
│ 📊 Hist  │               │                        │
│ 🎚️ Lọc  │               │                        │
└──────────┴──────────────────────────────────────────┘
│ Status bar                                         │
└─────────────────────────────────────────────────────┘
```

### 8.3 Threading
- Background: `threading.Thread(target=process, daemon=True).start()`
- UI updates: `self.root.after(0, callback)` → thread-safe
- Cancellation: `self.processing = False`

---

## 9️⃣ FILE STRUCTURE

```
BTL_XLA(bancao)/
├── app_desktop.py                   # Main GUI (CustomTkinter)
├── app.py                           # Web API (Flask, optional)
├── services/
│   ├── models.py                    # ModelManager - init GFPGAN
│   ├── enhance.py                   # enhance_image_basic(), enhance_image_ai(), enhance_image_with_face_restoration()
│   ├── remove_bg.py                 # remove_background() - rembg + fallback
│   ├── crop.py                      # auto_bbox() - face/saliency/contour detection
│   ├── metrics.py                   # calculate_improvement() - quality metrics
│   ├── visualization.py             # create_histogram_figure(), create_metrics_display_image()
│   └── superres_realesrgan.py       # SuperResolutionRealESRGAN - Real-ESRGAN wrapper
├── venv311/                         # Python 3.11 virtual environment
│   ├── Lib/site-packages/           # All dependencies
│   └── Scripts/python.exe           # Python interpreter
├── gfpgan/                          # GFPGAN weights (optional, downloaded)
├── outputs/                         # Lưu ảnh xử lý (batch)
├── static/                          # Web assets (HTML, CSS, JS)
├── TONG_HOP_DU_AN.md                # This file
└── [requirements.txt, docs, etc.]
```

---

## 9️⃣ TÓNG HỢP THUẬT TOÁN

| Thuật Toán | Library | Tác Dụng | Khi Dùng |
|-----------|---------|---------|---------|
| Bilateral Filter | cv2 | Giữ cạnh, giảm nhiễu | Pre/final |
| FastNlMeans | cv2 | Giảm nhiễu mạnh | Denoising |
| Laplacian | cv2 | Phát hiện chi tiết | Detail mask |
| Multi-scale Unsharp | cv2/numpy | Tăng nét đa tỉ lệ | Sharpening |
| Canny Edge | cv2 | Phát hiện cạnh | Edge mask |
| CLAHE | cv2 | Tăng local contrast | Contrast |
| Gamma | numpy | Nâng midtones | Tone |
| HSV Saturation | cv2 | Tăng màu sắc | Color |
| cv2.resize LANCZOS4 | cv2 | Upscaling chất lượng | Upscale |
| **GFPGAN** | gfpgan | **Restore khuôn mặt** | **Face enhancement** |
| **rembg** | rembg | **Loại phông tự động** | **Background removal** |
| Haar Cascade | cv2 | Phát hiện khuôn mặt | Face detect |
| GrabCut | cv2 | Cắt foreground | BG fallback |
| Saliency | cv2 | Phát hiện vùng quan trọng | Auto crop |
| RGB Histogram | matplotlib | Visualize distribution | Quality analysis |

---

## 🔟 TÓNG HỢP THUẬT TOÁN

| Thuật Toán | Library | Tác Dụng | Khi Dùng |
|-----------|---------|---------|---------|
| Bilateral Filter | cv2 | Giữ cạnh, giảm nhiễu | Pre/final |
| FastNlMeans | cv2 | Giảm nhiễu mạnh | Denoising |
| Laplacian | cv2 | Phát hiện chi tiết | Detail mask |
| Multi-scale Unsharp | cv2/numpy | Tăng nét đa tỉ lệ | Sharpening |
| Canny Edge | cv2 | Phát hiện cạnh | Edge mask |
| CLAHE | cv2 | Tăng local contrast | Contrast |
| Gamma | numpy | Nâng midtones | Tone |
| HSV Saturation | cv2 | Tăng màu sắc | Color |
| cv2.resize LANCZOS4 | cv2 | Upscaling chất lượng | Upscale |
| **Real-ESRGAN** | realesrgan | **GAN-based upscale 8x** | **Super Resolution** |
| **GFPGAN** | gfpgan | **Restore khuôn mặt** | **Face enhancement** |
| **rembg** | rembg | **Loại phông tự động** | **Background removal** |
| Haar Cascade | cv2 | Phát hiện khuôn mặt | Face detect |
| GrabCut | cv2 | Cắt foreground | BG fallback |
| Saliency | cv2 | Phát hiện vùng quan trọng | Auto crop |
| RGB Histogram | matplotlib | Visualize distribution | Quality analysis |

---

## 1️⃣1️⃣ CHANGELOG (December 2025)

✅ **Re-introduced Real-ESRGAN (Super Resolution 8x)**:
- New button "🚀 Super Resolution 8x" (Purple #673AB7) in sidebar
- Module: `services/superres_realesrgan.py` with SuperResolutionRealESRGAN class
- Model: RRDBNet (23 blocks, 64 channels, scale=4) with RealESRGANer wrapper
- Upscale: 8× (outscale=8.0) GAN-based upsampling
- Auto model download (~130MB) from GitHub, cached locally
- State management: Button enabled when image loaded + model ready
- Threading: Background processing for responsive UI

✅ **Fixed NumPy/PyTorch Compatibility**:
- NumPy downgraded to 1.26.4 (PyTorch/BasicSR incompatible with 2.x)
- OpenCV downgraded to 4.8.1.78 (NumPy 1.x requirement)
- All dependencies now compatible with Python 3.11

✅ **Updated Dependencies**:
- Added: realesrgan, basicsr, facexlib, torch, torchvision
- Critical fixes for version compatibility documented

✅ **From Previous Updates (November 2025)**:
- Added Quality Metrics (sharpness, contrast, noise, brightness %)
- Added Histogram Window (RGB histogram + metrics breakdown)
- GFPGAN face restoration (2× upscale, optional)
- Background removal with rembg + GrabCut fallback
- Cleaned up UI with improved state management

---

## 🎯 KẾT LUẬN

**AI Image Enhancer** là công cụ desktop kết hợp:
1. **Nâng cao chất lượng thông minh** (GFPGAN face + Basic enhancement)
2. **Giảm nhiễu tinh tế** (bilateral + non-local means + detail mask)
3. **Tăng nét tự nhiên** (multi-scale unsharp + edge-aware)
4. **Cải thiện tone/màu** (CLAHE + gamma + saturation)
5. **Xóa phông tự động** (rembg + fallback GrabCut)
6. **Đánh giá chất lượng** (metrics + histogram visualization)
7. **Công cụ hỗ trợ** (cắt, xoay, lưu)

**Luồng dữ liệu**: File → Load → AI enhance → Calculate metrics → Display (with histogram) → (Crop/Remove BG) → Save

---

*Tài liệu được cập nhật từ phân tích source code `app_desktop.py`, `services/*.py` và dependencies hiện tại (Nov 2025).*
