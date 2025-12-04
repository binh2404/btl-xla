"""Test script de kiem tra ung dung"""
import sys
import subprocess

# Fix encoding for Windows
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

print("=" * 50)
print("KIEM TRA UNG DUNG NANG CAO CHAT LUONG ANH")
print("=" * 50)
print()

# Kiểm tra Python version
print("1. Kiem tra Python version...")
print(f"   Python: {sys.version}")
print()

# Kiểm tra các package cần thiết
print("2. Kiem tra cac package can thiet...")
required_packages = {
    'fastapi': 'fastapi',
    'uvicorn': 'uvicorn',
    'python-multipart': 'multipart',  # Import name khac
    'pillow': 'PIL',
    'numpy': 'numpy',
    'cv2': 'cv2',
}

missing = []
for package_name, import_name in required_packages.items():
    try:
        __import__(import_name)
        print(f"   [OK] {package_name}")
    except ImportError:
        print(f"   [X] {package_name} - CHUA CAI DAT")
        missing.append(package_name)

if missing:
    print()
    print(f"Thieu {len(missing)} package. Chay: pip install {' '.join(missing)}")
else:
    print()
    print("Tat ca package can thiet da duoc cai dat!")

# Kiểm tra Real-ESRGAN (optional)
print()
print("3. Kiem tra Real-ESRGAN (tuy chon)...")
try:
    from realesrgan import RealESRGANer
    print("   [OK] Real-ESRGAN da duoc cai dat")
except ImportError:
    print("   [X] Real-ESRGAN chua duoc cai dat (se su dung phuong phap co ban)")

print()
print("=" * 50)
print("De chay ung dung:")
print("  python app.py")
print("Hoac:")
print("  uvicorn app:app --host 0.0.0.0 --port 8000")
print("=" * 50)

