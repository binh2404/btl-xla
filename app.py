"""
Ứng dụng nâng cao chất lượng ảnh bằng AI
Backend API sử dụng FastAPI và Real-ESRGAN
"""
import os
import io
import sys
from pathlib import Path
from typing import Optional
import numpy as np
from PIL import Image
import cv2
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# Fix encoding for Windows
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

# Import Real-ESRGAN
try:
    from realesrgan import RealESRGANer
except ImportError:
    print("Real-ESRGAN chua duoc cai dat. Vui long cai dat: pip install realesrgan")
    RealESRGANer = None

# Khởi tạo model Real-ESRGAN
model = None
upsampler = None

def init_model():
    """Khoi tao model Real-ESRGAN"""
    global model, upsampler
    if RealESRGANer is None:
        print("Real-ESRGAN chua duoc cai dat. Su dung phuong phap nang cao anh co ban.")
        print("De su dung AI, chay: pip install realesrgan")
        return False
    
    try:
        print("Dang khoi tao model Real-ESRGAN...")
        # Su dung model RealESRGAN_x4plus
        # Model se duoc tai tu dong tu URL neu chua co
        model_path = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth'
        
        # Khoi tao upsampler (model se duoc tai tu dong)
        # Su dung model_path truc tiep, Real-ESRGAN se tu dong tai neu can
        upsampler = RealESRGANer(
            scale=4,
            model_path=model_path,
            model=None,  # De Real-ESRGAN tu dong tai model
            tile=0,
            tile_pad=10,
            pre_pad=0,
            half=False  # Set True neu co GPU va muon tang toc
        )
        print("Model Real-ESRGAN da duoc khoi tao thanh cong!")
        return True
    except Exception as e:
        print(f"Loi khi khoi tao model: {e}")
        print("Su dung phuong phap nang cao anh co ban...")
        import traceback
        traceback.print_exc()
        return False

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager cho FastAPI"""
    # Startup
    init_model()
    yield
    # Shutdown (nếu cần cleanup)

app = FastAPI(title="AI Image Enhancement", version="1.0.0", lifespan=lifespan)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Tạo thư mục để lưu file
UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def root():
    """Trang chủ"""
    return FileResponse("static/index.html")

@app.get("/health")
async def health():
    """Kiểm tra trạng thái API"""
    return {
        "status": "healthy",
        "model_loaded": upsampler is not None
    }

def enhance_image_basic(img: Image.Image) -> Image.Image:
    """Nâng cao ảnh bằng phương pháp cơ bản (khi không có model AI)"""
    # Chuyển đổi sang numpy array
    img_array = np.array(img)
    
    # Áp dụng các kỹ thuật nâng cao cơ bản
    # 1. Tăng độ sắc nét
    kernel = np.array([[-1, -1, -1],
                       [-1,  9, -1],
                       [-1, -1, -1]])
    sharpened = cv2.filter2D(img_array, -1, kernel)
    
    # 2. Tăng độ tương phản
    lab = cv2.cvtColor(sharpened, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    enhanced = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)
    
    # 3. Upscale bằng interpolation
    height, width = enhanced.shape[:2]
    upscaled = cv2.resize(enhanced, (width * 2, height * 2), 
                         interpolation=cv2.INTER_LANCZOS4)
    
    return Image.fromarray(upscaled)

def enhance_image_ai(img: Image.Image) -> Image.Image:
    """Nâng cao ảnh bằng AI (Real-ESRGAN)"""
    if upsampler is None:
        return enhance_image_basic(img)
    
    try:
        # Chuyển đổi PIL Image sang numpy array
        img_array = np.array(img)
        
        # Chuyển đổi RGB sang BGR (OpenCV format)
        if len(img_array.shape) == 3 and img_array.shape[2] == 3:
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        else:
            img_bgr = img_array
        
        # Nâng cao ảnh bằng Real-ESRGAN
        output, _ = upsampler.enhance(img_bgr, outscale=2)
        
        # Chuyển đổi BGR sang RGB
        if len(output.shape) == 3:
            output = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
        
        return Image.fromarray(output)
    except Exception as e:
        print(f"Lỗi khi nâng cao ảnh bằng AI: {e}")
        return enhance_image_basic(img)

@app.post("/api/enhance")
async def enhance_image(
    file: UploadFile = File(...),
    scale: Optional[int] = 2
):
    """
    API endpoint để nâng cao chất lượng ảnh
    
    Parameters:
    - file: File ảnh cần nâng cao
    - scale: Tỷ lệ nâng cao (mặc định: 2x)
    """
    try:
        # Kiểm tra định dạng file
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File phải là ảnh")
        
        # Đọc file ảnh
        contents = await file.read()
        img = Image.open(io.BytesIO(contents))
        
        # Chuyển đổi sang RGB nếu cần
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Giới hạn kích thước ảnh đầu vào (tránh quá tải)
        max_size = 2048
        if img.width > max_size or img.height > max_size:
            img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        
        # Nâng cao ảnh
        enhanced_img = enhance_image_ai(img)
        
        # Lưu ảnh đã nâng cao
        output_path = OUTPUT_DIR / f"enhanced_{file.filename}"
        enhanced_img.save(output_path, quality=95, optimize=True)
        
        return {
            "success": True,
            "message": "Ảnh đã được nâng cao thành công",
            "original_size": f"{img.width}x{img.height}",
            "enhanced_size": f"{enhanced_img.width}x{enhanced_img.height}",
            "download_url": f"/api/download/{output_path.name}"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi khi xử lý ảnh: {str(e)}")

@app.get("/api/download/{filename}")
async def download_file(filename: str):
    """Tải xuống ảnh đã nâng cao"""
    file_path = OUTPUT_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File không tồn tại")
    return FileResponse(
        file_path,
        media_type="image/jpeg",
        filename=filename
    )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

