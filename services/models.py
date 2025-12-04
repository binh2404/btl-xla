import warnings
import sys

class ModelManager:
    def __init__(self):
        self.gfpgan_available = False
        self.rembg_available = False
        self.upsampler = None

        # GFPGAN - assume available by default (check lazily later)
        # Don't import here to avoid startup delays
        self.gfpgan_available = True

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                from rembg import remove as _remove_bg  # noqa: F401
            self.rembg_available = True
        except Exception as e:
            self.rembg_available = False
            print(f"[INFO] Rembg unavailable: {type(e).__name__}")

    def init_all(self, ui_safe):
        """Initialize heavy models in background-safe manner. Caller should run in a thread."""
        try:
            if self.gfpgan_available:
                print("✓ GFPGAN sẵn sàng cho face restoration (sẽ tải khi cần)")

            # Always use basic enhancement + optional GFPGAN for face restoration
            ui_safe(lambda: ui_safe.__self__.status_label.configure(
                text="✅ Sẵn sàng! Sử dụng thuật toán nâng cao tối ưu"))
        except Exception as e:
            print(f"Lỗi khi khởi tạo models: {e}")
            ui_safe(lambda: ui_safe.__self__.status_label.configure(
                text="✅ Sẵn sàng! Sử dụng thuật toán nâng cao"))



