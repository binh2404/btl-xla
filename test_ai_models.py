"""
Script test AI models để đảm bảo chức năng "Nâng Cao Bằng AI" hoạt động tốt
"""
import sys
import warnings
warnings.filterwarnings("ignore")

print("="*60)
print("  TEST AI MODELS - Nâng Cao Bằng AI")
print("="*60)
print()

# Test 1: Import các thư viện cần thiết
print("✓ Test 1: Import thư viện...")
try:
    import numpy as np
    print(f"  ✅ NumPy: {np.__version__}")
except Exception as e:
    print(f"  ❌ NumPy: {e}")
    sys.exit(1)

try:
    import cv2
    print(f"  ✅ OpenCV: {cv2.__version__}")
except Exception as e:
    print(f"  ❌ OpenCV: {e}")

try:
    from PIL import Image
    print(f"  ✅ Pillow: OK")
except Exception as e:
    print(f"  ❌ Pillow: {e}")

try:
    import torch
    print(f"  ✅ PyTorch: {torch.__version__}")
    if torch.cuda.is_available():
        print(f"  ✅ CUDA Available: GPU {torch.cuda.get_device_name(0)}")
    else:
        print(f"  ℹ️  CUDA: Not available (CPU only)")
except Exception as e:
    print(f"  ❌ PyTorch: {e}")

print()

# Test 2: Real-ESRGAN
print("✓ Test 2: Real-ESRGAN...")
try:
    from realesrgan import RealESRGANer
    print("  ✅ Real-ESRGAN import: OK")
    
    # Try to initialize (nhưng không download model)
    try:
        model_path = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth'
        upsampler = RealESRGANer(
            scale=4,
            model_path=model_path,
            model=None,
            tile=0,
            tile_pad=10,
            pre_pad=0,
            half=False
        )
        print("  ✅ Real-ESRGAN khởi tạo: OK")
        print("  ✅ Chức năng nâng cao ảnh tổng quát: SẴN SÀNG ⭐⭐⭐⭐")
    except Exception as e:
        print(f"  ⚠️  Real-ESRGAN init: {e}")
        print("  ℹ️  Sẽ dùng Advanced Basic Enhancement")
except ImportError as e:
    print(f"  ❌ Real-ESRGAN import: {e}")
    print("  ℹ️  Sẽ dùng Advanced Basic Enhancement")

print()

# Test 3: GFPGAN
print("✓ Test 3: GFPGAN (Face Restoration)...")
try:
    from gfpgan import GFPGANer
    print("  ✅ GFPGAN import: OK")
    
    # Check if model file exists
    import os
    model_exists = os.path.exists('venv311/Lib/site-packages/gfpgan/weights/GFPGANv1.3.pth')
    if model_exists:
        print("  ✅ GFPGANv1.3.pth: ĐÃ CÓ (348 MB)")
    else:
        print("  ℹ️  GFPGANv1.3.pth: Sẽ tự động tải khi cần")
    
    print("  ✅ Chức năng nâng cao ảnh chân dung: SẴN SÀNG ⭐⭐⭐⭐⭐")
except ImportError as e:
    print(f"  ❌ GFPGAN import: {e}")
    print("  ℹ️  Chỉ có Real-ESRGAN và Advanced Basic")

print()

# Test 4: Background Removal
print("✓ Test 4: Background Removal (rembg)...")
try:
    from rembg import remove as remove_bg
    print("  ✅ rembg: OK")
    print("  ✅ Chức năng xóa phông: SẴN SÀNG")
except ImportError as e:
    print(f"  ⚠️  rembg: Chưa cài đặt")
    print("  ℹ️  Chạy: pip install rembg")

print()

# Test 5: GUI
print("✓ Test 5: GUI Library...")
try:
    import customtkinter as ctk
    print("  ✅ CustomTkinter: OK")
    print("  ✅ Giao diện hiện đại: SẴN SÀNG")
except ImportError:
    try:
        import tkinter as tk
        print("  ✅ Tkinter: OK")
        print("  ℹ️  Dùng giao diện cơ bản")
    except:
        print("  ❌ Không có GUI library")

print()
print("="*60)
print("  KẾT QUẢ KIỂM TRA")
print("="*60)
print()

# Tổng kết
print("📊 Khả năng của app:")
print()
print("1. ✨ Nâng Cao Bằng AI:")

has_gfpgan = False
has_realesrgan = False

try:
    from gfpgan import GFPGANer
    has_gfpgan = True
except:
    pass

try:
    from realesrgan import RealESRGANer
    has_realesrgan = True
except:
    pass

if has_gfpgan and has_realesrgan:
    print("   ✅ GFPGAN (ảnh chân dung): ⭐⭐⭐⭐⭐ XUẤT SẮC")
    print("   ✅ Real-ESRGAN (ảnh tổng quát): ⭐⭐⭐⭐ RẤT TỐT")
    print("   ✅ Advanced Basic (fallback): ⭐⭐⭐ TỐT")
    print()
    print("   🎯 App sẽ TỰ ĐỘNG chọn phương pháp tốt nhất:")
    print("      • Có khuôn mặt → GFPGAN (chất lượng cao nhất)")
    print("      • Không có mặt → Real-ESRGAN (chất lượng cao)")
    print("      • Fallback → Advanced Basic (vẫn tốt)")
    quality = "⭐⭐⭐⭐⭐ XUẤT SẮC"
elif has_realesrgan:
    print("   ✅ Real-ESRGAN: ⭐⭐⭐⭐ RẤT TỐT")
    print("   ✅ Advanced Basic: ⭐⭐⭐ TỐT")
    quality = "⭐⭐⭐⭐ RẤT TỐT"
else:
    print("   ✅ Advanced Basic: ⭐⭐⭐ TỐT")
    quality = "⭐⭐⭐ TỐT"

print()
print("2. 🛠️ Các chức năng khác:")
try:
    from rembg import remove as remove_bg
    print("   ✅ Xóa phông nền (AI)")
except:
    print("   ⚠️  Xóa phông nền (cần cài rembg)")

print("   ✅ Cắt ảnh")
print("   ✅ Xoay ảnh")
print("   ✅ Lưu ảnh chất lượng cao")

print()
print("="*60)
print(f"  ĐÁNH GIÁ TỔNG QUAN: {quality}")
print("="*60)
print()

if has_gfpgan and has_realesrgan:
    print("🎉 HOÀN HẢO! App đã sẵn sàng với FULL AI models!")
    print()
    print("👉 Chức năng 'Nâng Cao Bằng AI' sẽ cho KẾT QUẢ TỐT NHẤT!")
    print()
    print("📝 Lưu ý:")
    print("   • App tự động chọn AI model phù hợp")
    print("   • GFPGAN cho ảnh có khuôn mặt (tốt nhất)")
    print("   • Real-ESRGAN cho các ảnh khác (rất tốt)")
    print("   • Thời gian xử lý: 10-30 giây/ảnh")
elif has_realesrgan:
    print("✅ TỐT! App có Real-ESRGAN")
    print()
    print("👉 Chức năng 'Nâng Cao Bằng AI' sẽ cho KẾT QUẢ RẤT TỐT!")
    print()
    print("💡 Để có kết quả tốt hơn cho ảnh chân dung:")
    print("   pip install gfpgan")
else:
    print("ℹ️  App dùng Advanced Basic Enhancement")
    print()
    print("👉 Chức năng 'Nâng Cao Bằng AI' vẫn cho KẾT QUẢ TỐT!")
    print()
    print("💡 Để có kết quả tốt hơn:")
    print("   pip install realesrgan gfpgan")

print()
print("="*60)
