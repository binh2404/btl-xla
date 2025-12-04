"""
Ứng dụng Desktop nâng cao chất lượng ảnh bằng AI
Sử dụng CustomTkinter cho giao diện hiện đại
"""
import sys
import os
import io
import warnings

# Suppress ONNX Runtime CUDA warnings (from rembg)
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['ORT_LOGGING_LEVEL'] = '3'  # Only errors, suppress warnings
os.environ['ONNXRUNTIME_LOG_SEVERITY_LEVEL'] = '3'
warnings.filterwarnings("ignore")

from pathlib import Path
from tkinter import filedialog, messagebox
from tkinter import ttk
from PIL import Image, ImageTk
import cv2
import numpy as np
import threading
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

try:
    import customtkinter as ctk
    CTK_AVAILABLE = True
except ImportError:
    import tkinter as tk
    CTK_AVAILABLE = False
    print("CustomTkinter chua duoc cai dat. Su dung Tkinter co ban.")
    print("De co giao dien dep hon, chay: pip install customtkinter")

# Always have tkinter symbols available (for dialogs/toplevel even when using CustomTkinter)
import tkinter as tk
from services.models import ModelManager
from services.enhance import enhance_image_basic as svc_enhance_basic, enhance_image_ai as svc_enhance_ai, enhance_image_with_face_restoration as svc_enhance_fr
from services.remove_bg import remove_background as svc_remove_bg
from services.crop import auto_bbox as svc_auto_bbox
from services.metrics import calculate_improvement
from services.visualization import create_histogram_figure, create_metrics_display_image
from services.superres_realesrgan import SuperResolutionRealESRGAN


class ImageEnhancerApp:
    def __init__(self, root):
        self.root = root
        self.setup_window()
        
        # Variables
        self.original_image = None
        self.enhanced_image = None
        self.original_path = None
        self.upsampler = None
        self.current_operation = "enhance"  # enhance, remove_bg, adjust, crop, rotate
        self.processing = False  # Flag to allow canceling long operations (reset)
        # History and presets/compare
        self._history = []
        self._future = []
        self.selected_preset = None  # 'portrait'|'product'|'landscape'|'document'|'vintage'
        # compare mode removed
        # Expert mode and model selection (safe defaults)
        self.expert_mode = False
        self.expert_params = {
            'denoise': 0.0,    # -1..+1
            'sharpen': 0.0,    # -1..+1
            'saturation': 0.0, # -1..+1
            'artifact': 0.0    # -1..+1
        }
        self.crop_aspect = 'free'  # free, 1:1, 4:3, 3:4, 16:9, 9:16
        
        # UI components
        self.histogram_frame = None  # Will be created on first enhancement
        self.histogram_window = None  # Floating histogram window
        self.last_enhanced_image = None  # Store last enhanced image for histogram window
        self.last_metrics = None  # Store last metrics for histogram window
        
        # Initialize model
        self.model_manager = ModelManager()
        self.init_model()
        
        # Initialize Super Resolution model
        self.superres_model = None
        try:
            self.superres_model = SuperResolutionRealESRGAN()
            print("✅ SuperResolutionRealESRGAN loaded!")
        except Exception as e:
            print(f"⚠️ Không thể khởi tạo SuperResolutionRealESRGAN: {e}")
            import traceback
            traceback.print_exc()
        
        # Setup UI
        self.setup_ui()

        # Initialize model manager for GFPGAN + rembg
        self.model_manager = ModelManager()
    
    def ui_safe(self, func):
        """Schedule a UI update from any thread; ignore if Tk not ready."""
        try:
            self.root.after(0, func)
        except Exception:
            try:
                func()
            except Exception:
                pass
        
    def setup_window(self):
        """Thiet lap cua so ung dung"""
        if CTK_AVAILABLE:
            ctk.set_appearance_mode("dark")
            ctk.set_default_color_theme("blue")
            self.root.title("✨ AI Image Enhancer - Nâng Cao Chất Lượng Ảnh")
            self.root.geometry("1600x900")
            self.root.minsize(1200, 700)
        else:
            self.root.title("✨ AI Image Enhancer - Nâng Cao Chất Lượng Ảnh")
            self.root.geometry("1600x900")
            self.root.minsize(1200, 700)
            self.root.configure(bg="#0d1117")
    
    def init_model(self):
        """Khởi tạo các model AI (Real-ESRGAN, GFPGAN)"""
        def load_models():
            # Delegate to service; then update local upsampler reference
            self.model_manager.init_all(self.ui_safe)
            self.upsampler = self.model_manager.upsampler
        
        # Load models in background
        threading.Thread(target=load_models, daemon=True).start()
    
    def setup_ui(self):
        """Thiet lap giao dien nguoi dung"""
        if CTK_AVAILABLE:
            self.setup_ui_customtkinter()
        else:
            self.setup_ui_tkinter()
    
    def setup_ui_customtkinter(self):
        """Giao dien CustomTkinter - hien dai va dep mat"""
        # Modern header with gradient effect
        header_frame = ctk.CTkFrame(self.root, fg_color="transparent")
        header_frame.pack(fill="x", padx=0, pady=0)
        
        header = ctk.CTkLabel(
            header_frame,
            text="✨ AI Image Enhancer",
            font=ctk.CTkFont(size=32, weight="bold"),
            text_color="#ffffff"
        )
        header.pack(pady=(20, 5))
        
        subtitle = ctk.CTkLabel(
            header_frame,
            text="Nâng cao chất lượng ảnh với công nghệ AI tiên tiến",
            font=ctk.CTkFont(size=14),
            text_color="#8b949e"
        )
        subtitle.pack(pady=(0, 20))
        
        # Main container with modern layout
        main_container = ctk.CTkFrame(self.root, fg_color="transparent")
        main_container.pack(fill="both", expand=True, padx=20, pady=(0, 10))
        
        # Left sidebar for controls (scrollable)
        sidebar = ctk.CTkScrollableFrame(main_container, width=280, corner_radius=15)
        sidebar.pack(side="left", fill="y", padx=(0, 15), pady=0)
        
        # Control section title
        ctk.CTkLabel(
            sidebar,
            text="🎛️ Điều Khiển",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color="#ffffff"
        ).pack(pady=(20, 15))
        
        # Primary action button
        self.select_btn = ctk.CTkButton(
            sidebar,
            text="📁 Chọn Ảnh",
            command=self.select_image,
            width=240,
            height=50,
            font=ctk.CTkFont(size=16, weight="bold"),
            fg_color=("#4CAF50", "#45a049"),
            hover_color="#45a049",
            corner_radius=10
        )
        self.select_btn.pack(pady=(0, 15), padx=20)
        self.superres_btn = ctk.CTkButton(
         sidebar,
        text="🚀 Super Resolution 8x",
        command=self.enhance_superres_8x,
        width=240,
        height=45,
        font=ctk.CTkFont(size=15, weight="bold"),
        fg_color=("#673AB7", "#512DA8"),
        hover_color="#512DA8",
        corner_radius=10,
        state="disabled"
        )
        self.superres_btn.pack(pady=(0, 15), padx=20)

        # AI Enhancement button
        self.enhance_btn = ctk.CTkButton(
            sidebar,
            text="✨ Nâng Cao Bằng AI",
            command=self.enhance_image_ai_auto,
            width=240,
            height=50,
            font=ctk.CTkFont(size=16, weight="bold"),
            fg_color=("#2196F3", "#1976D2"),
            hover_color="#1976D2",
            corner_radius=10,
            state="disabled"
        )
        self.enhance_btn.pack(pady=(0, 20), padx=20)

        # (Removed: Preset một chạm, Chế độ chuyên gia, chọn mô hình SR theo yêu cầu)

        
        
        # Divider
        ctk.CTkFrame(sidebar, height=2, fg_color="#21262d").pack(fill="x", padx=20, pady=10)
        
        # Tools section
        ctk.CTkLabel(
            sidebar,
            text="🛠️ Công Cụ",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color="#ffffff"
        ).pack(pady=(10, 15))
        
        # Tool buttons in grid
        tools_frame = ctk.CTkFrame(sidebar, fg_color="transparent")
        tools_frame.pack(fill="x", padx=20, pady=(0, 15))
        
        self.remove_bg_btn = ctk.CTkButton(
            tools_frame,
            text="🎭 Xóa Phông",
            command=self.remove_background,
            width=110,
            height=45,
            font=ctk.CTkFont(size=13),
            fg_color=("#9C27B0", "#7B1FA2"),
            hover_color="#7B1FA2",
            corner_radius=8,
            state="disabled"
        )
        self.remove_bg_btn.grid(row=0, column=0, padx=5, pady=5)
        
        self.crop_btn = ctk.CTkButton(
            tools_frame,
            text="✂️ Cắt Ảnh",
            command=self.crop_image,
            width=110,
            height=45,
            font=ctk.CTkFont(size=13),
            fg_color=("#795548", "#5D4037"),
            hover_color="#5D4037",
            corner_radius=8,
            state="disabled"
        )
        self.crop_btn.grid(row=0, column=1, padx=5, pady=5)
        
        self.rotate_btn = ctk.CTkButton(
            tools_frame,
            text="🔄 Xoay",
            command=self.rotate_image,
            width=110,
            height=45,
            font=ctk.CTkFont(size=13),
            fg_color=("#607D8B", "#455A64"),
            hover_color="#455A64",
            corner_radius=8,
            state="disabled"
        )
        self.rotate_btn.grid(row=1, column=0, padx=5, pady=5)
        
        self.save_btn = ctk.CTkButton(
            tools_frame,
            text="💾 Lưu Ảnh",
            command=self.save_image,
            width=110,
            height=45,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color=("#FF9800", "#F57C00"),
            hover_color="#F57C00",
            corner_radius=8,
            state="disabled"
        )
        self.save_btn.grid(row=1, column=1, padx=5, pady=5)

        # (Removed: So sánh A/B)

        history_row = ctk.CTkFrame(sidebar, fg_color="transparent")
        history_row.pack(fill="x", padx=20, pady=(0, 8))
        self.undo_btn = ctk.CTkButton(history_row, text="↶ Hoàn tác", width=110, height=34, command=self.undo_action, state="disabled")
        self.redo_btn = ctk.CTkButton(history_row, text="↷ Làm lại", width=110, height=34, command=self.redo_action, state="disabled")
        self.undo_btn.pack(side="left", padx=(0, 6))
        self.redo_btn.pack(side="left")

        # Batch processing button
        self.batch_btn = ctk.CTkButton(
            sidebar,
            text="🗂️ Xử lý Hàng loạt",
            command=self.batch_process_dialog,
            width=240,
            height=38,
            font=ctk.CTkFont(size=14),
            corner_radius=10,
            state="normal"
        )
        self.batch_btn.pack(pady=(0, 10), padx=20)

        # (Removed: các nút tỉ lệ cắt để tránh rối giao diện)

        # Reset image button
        self.reset_btn = ctk.CTkButton(
            sidebar,
            text="🔁 Reset Ảnh",
            command=self.reset_image,
            width=240,
            height=42,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color=("#f44336", "#d32f2f"),
            hover_color="#d32f2f",
            corner_radius=10,
            state="disabled"
        )
        self.reset_btn.pack(pady=(10, 20), padx=20)
        
        # Progress bar (hidden initially)
        self.progress_bar = ctk.CTkProgressBar(sidebar, width=240, height=6)
        self.progress_bar.pack(pady=(10, 15), padx=20)
        self.progress_bar.set(0)
        self.progress_bar.pack_forget()

        # Filters dialog button (non-invasive)
        self.filters_btn = ctk.CTkButton(
            sidebar,
            text="🎚️ Bộ lọc (Beta)",
            command=self.open_filters_dialog,
            width=240,
            height=36,
            font=ctk.CTkFont(size=14),
            corner_radius=10
        )
        self.filters_btn.pack(pady=(0, 10), padx=20)
        
        # Histogram button
        self.histogram_btn = ctk.CTkButton(
            sidebar,
            text="📊 Histogram",
            command=self.show_histogram_window,
            width=240,
            height=36,
            font=ctk.CTkFont(size=14),
            fg_color=("#4CAF50", "#388E3C"),
            hover_color="#388E3C",
            corner_radius=10,
            state="disabled"
        )
        self.histogram_btn.pack(pady=(0, 10), padx=20)
        
        # Main content area for images
        content_area = ctk.CTkFrame(main_container, corner_radius=15)
        content_area.pack(side="right", fill="both", expand=True)
        
        # Image comparison view
        images_frame = ctk.CTkFrame(content_area, fg_color="transparent")
        images_frame.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Left image panel
        left_panel = ctk.CTkFrame(images_frame, corner_radius=12)
        left_panel.pack(side="left", fill="both", expand=True, padx=(0, 10))
        
        left_header = ctk.CTkFrame(left_panel, fg_color="transparent", height=50)
        left_header.pack(fill="x", padx=15, pady=(15, 10))
        left_header.pack_propagate(False)
        
        ctk.CTkLabel(
            left_header,
            text="📷 Ảnh Gốc",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color="#ffffff"
        ).pack(side="left")
        
        self.original_canvas = ctk.CTkCanvas(
            left_panel,
            bg="#0d1117",
            highlightthickness=0,
            borderwidth=0
        )
        self.original_canvas.pack(fill="both", expand=True, padx=15, pady=(0, 10))
        
        self.original_info = ctk.CTkLabel(
            left_panel,
            text="Chưa có ảnh",
            text_color="#8b949e",
            font=ctk.CTkFont(size=12)
        )
        self.original_info.pack(pady=(0, 15))
        
        # Right image panel
        right_panel = ctk.CTkFrame(images_frame, corner_radius=12)
        right_panel.pack(side="right", fill="both", expand=True, padx=(10, 0))
        
        right_header = ctk.CTkFrame(right_panel, fg_color="transparent", height=50)
        right_header.pack(fill="x", padx=15, pady=(15, 10))
        right_header.pack_propagate(False)
        
        ctk.CTkLabel(
            right_header,
            text="✨ Ảnh Đã Nâng Cao",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color="#ffffff"
        ).pack(side="left")
        
        self.enhanced_canvas = ctk.CTkCanvas(
            right_panel,
            bg="#0d1117",
            highlightthickness=0,
            borderwidth=0
        )
        self.enhanced_canvas.pack(fill="both", expand=True, padx=15, pady=(0, 10))
        
        self.enhanced_info = ctk.CTkLabel(
            right_panel,
            text="Chưa có ảnh",
            text_color="#8b949e",
            font=ctk.CTkFont(size=12)
        )
        self.enhanced_info.pack(pady=(0, 15))
        
        # Status bar at bottom
        status_frame = ctk.CTkFrame(self.root, height=50, corner_radius=0)
        status_frame.pack(fill="x", side="bottom", padx=0, pady=0)
        status_frame.pack_propagate(False)
        
        self.status_label = ctk.CTkLabel(
            status_frame,
            text="💡 Sẵn sàng! Chọn một ảnh để bắt đầu.",
            text_color="#8b949e",
            font=ctk.CTkFont(size=13),
            anchor="w"
        )
        self.status_label.pack(side="left", padx=20, pady=15)
    
    def setup_ui_tkinter(self):
        """Giao dien Tkinter hien dai"""
        # Modern header
        header_frame = tk.Frame(self.root, bg="#0d1117")
        header_frame.pack(fill="x", pady=(20, 10))
        
        header = tk.Label(
            header_frame,
            text="✨ AI Image Enhancer",
            font=("Arial", 32, "bold"),
            bg="#0d1117",
            fg="#ffffff"
        )
        header.pack(pady=(0, 5))
        
        subtitle = tk.Label(
            header_frame,
            text="Nâng cao chất lượng ảnh với công nghệ AI tiên tiến",
            font=("Arial", 14),
            bg="#0d1117",
            fg="#8b949e"
        )
        subtitle.pack(pady=(0, 20))
        
        # Main container
        main_container = tk.Frame(self.root, bg="#0d1117")
        main_container.pack(fill="both", expand=True, padx=20, pady=(0, 10))
        
        # Left sidebar (scrollable)
        sidebar_container = tk.Frame(main_container, bg="#0d1117")
        sidebar_container.pack(side="left", fill="y", padx=(0, 15))
        sidebar_canvas = tk.Canvas(sidebar_container, bg="#161b22", highlightthickness=0, bd=0, width=280)
        sidebar_scrollbar = tk.Scrollbar(sidebar_container, orient="vertical", command=sidebar_canvas.yview)
        sidebar = tk.Frame(sidebar_canvas, bg="#161b22", width=280, relief=tk.FLAT, bd=0)
        sidebar.bind(
            "<Configure>",
            lambda e: sidebar_canvas.configure(scrollregion=sidebar_canvas.bbox("all"))
        )
        sidebar_canvas.create_window((0, 0), window=sidebar, anchor="nw")
        sidebar_canvas.configure(yscrollcommand=sidebar_scrollbar.set)
        sidebar_canvas.pack(side="left", fill="y")
        sidebar_scrollbar.pack(side="right", fill="y")
        
        tk.Label(
            sidebar,
            text="🎛️ Điều Khiển",
            font=("Arial", 18, "bold"),
            bg="#161b22",
            fg="#ffffff"
        ).pack(pady=(20, 15))
        
        self.select_btn = tk.Button(
            sidebar,
            text="📁 Chọn Ảnh",
            command=self.select_image,
            width=25,
            height=2,
            font=("Arial", 14, "bold"),
            bg="#4CAF50",
            fg="white",
            relief=tk.FLAT,
            cursor="hand2"
        )
        self.select_btn.pack(pady=(0, 15), padx=20, fill="x")
        
        self.enhance_btn = tk.Button(
            sidebar,
            text="✨ Nâng Cao Bằng AI",
            command=self.enhance_image_ai_auto,
            width=25,
            height=2,
            font=("Arial", 14, "bold"),
            bg="#2196F3",
            fg="white",
            relief=tk.FLAT,
            state="disabled",
            cursor="hand2"
        )
        self.enhance_btn.pack(pady=(0, 20), padx=20, fill="x")

        # (Đã bỏ nút Nâng Cảnh/Nâng Sản Phẩm và điều khiển tinh chỉnh theo yêu cầu)

        
        
        # Divider
        tk.Frame(sidebar, height=2, bg="#21262d").pack(fill="x", padx=20, pady=10)
        
        tk.Label(
            sidebar,
            text="🛠️ Công Cụ",
            font=("Arial", 16, "bold"),
            bg="#161b22",
            fg="#ffffff"
        ).pack(pady=(10, 15))
        
        # Tools grid
        tools_frame = tk.Frame(sidebar, bg="#161b22")
        tools_frame.pack(fill="x", padx=20, pady=(0, 15))
        
        self.remove_bg_btn = tk.Button(
            tools_frame,
            text="🎭 Xóa Phông",
            command=self.remove_background,
            width=12,
            height=2,
            font=("Arial", 11),
            bg="#9C27B0",
            fg="white",
            relief=tk.FLAT,
            state="disabled",
            cursor="hand2"
        )
        self.remove_bg_btn.grid(row=0, column=0, padx=5, pady=5, sticky="ew")
        
        self.crop_btn = tk.Button(
            tools_frame,
            text="✂️ Cắt Ảnh",
            command=self.crop_image,
            width=12,
            height=2,
            font=("Arial", 11),
            bg="#795548",
            fg="white",
            relief=tk.FLAT,
            state="disabled",
            cursor="hand2"
        )
        self.crop_btn.grid(row=0, column=1, padx=5, pady=5, sticky="ew")
        
        self.rotate_btn = tk.Button(
            tools_frame,
            text="🔄 Xoay",
            command=self.rotate_image,
            width=12,
            height=2,
            font=("Arial", 11),
            bg="#607D8B",
            fg="white",
            relief=tk.FLAT,
            state="disabled",
            cursor="hand2"
        )
        self.rotate_btn.grid(row=1, column=0, padx=5, pady=5, sticky="ew")
        
        self.save_btn = tk.Button(
            tools_frame,
            text="💾 Lưu Ảnh",
            command=self.save_image,
            width=12,
            height=2,
            font=("Arial", 11, "bold"),
            bg="#FF9800",
            fg="white",
            relief=tk.FLAT,
            state="disabled",
            cursor="hand2"
        )
        self.save_btn.grid(row=1, column=1, padx=5, pady=5, sticky="ew")
        
        tools_frame.columnconfigure(0, weight=1)
        tools_frame.columnconfigure(1, weight=1)
        
        # Histogram button - full width in sidebar
        self.histogram_btn = tk.Button(
            sidebar,
            text="📊 Histogram",
            command=self.show_histogram_window,
            width=25,
            height=2,
            font=("Arial", 11),
            bg="#4CAF50",
            fg="white",
            relief=tk.FLAT,
            state="disabled",
            cursor="hand2"
        )
        self.histogram_btn.pack(pady=(6, 6), padx=20, fill="x")
        
        # Filters dialog button (Beta) for Tkinter UI
        self.reset_btn = tk.Button(
            sidebar,
            text="🔁 Reset Ảnh",
            command=self.reset_image,
            width=25,
            height=2,
            font=("Arial", 11, "bold"),
            bg="#f44336",
            fg="white",
            relief=tk.FLAT,
            state="disabled",
            cursor="hand2"
        )
        self.reset_btn.pack(pady=(10, 20), padx=20, fill="x")
        
        # Progress bar placeholder (tkinter doesn't have native progress bar)
        self.progress_label = tk.Label(
            sidebar,
            text="",
            bg="#161b22",
            fg="#8b949e",
            font=("Arial", 10)
        )
        self.progress_label.pack(pady=(10, 15), padx=20)
        
        # Main content area
        content_area = tk.Frame(main_container, bg="#161b22", relief=tk.FLAT)
        content_area.pack(side="right", fill="both", expand=True)
        
        # Images frame
        images_frame = tk.Frame(content_area, bg="#0d1117")
        images_frame.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Left panel
        left_panel = tk.Frame(images_frame, bg="#161b22", relief=tk.FLAT)
        left_panel.pack(side="left", fill="both", expand=True, padx=(0, 10))
        
        left_header = tk.Frame(left_panel, bg="#161b22", height=50)
        left_header.pack(fill="x", padx=15, pady=(15, 10))
        
        tk.Label(
            left_header,
            text="📷 Ảnh Gốc",
            font=("Arial", 18, "bold"),
            bg="#161b22",
            fg="#ffffff"
        ).pack(side="left")
        
        self.original_canvas = tk.Canvas(
            left_panel,
            bg="#0d1117",
            highlightthickness=0,
            borderwidth=0
        )
        self.original_canvas.pack(fill="both", expand=True, padx=15, pady=(0, 10))
        
        self.original_info = tk.Label(
            left_panel,
            text="Chưa có ảnh",
            bg="#161b22",
            fg="#8b949e",
            font=("Arial", 12)
        )
        self.original_info.pack(pady=(0, 15))
        
        # Right panel
        right_panel = tk.Frame(images_frame, bg="#161b22", relief=tk.FLAT)
        right_panel.pack(side="right", fill="both", expand=True, padx=(10, 0))
        
        right_header = tk.Frame(right_panel, bg="#161b22", height=50)
        right_header.pack(fill="x", padx=15, pady=(15, 10))
        
        tk.Label(
            right_header,
            text="✨ Ảnh Đã Nâng Cao",
            font=("Arial", 18, "bold"),
            bg="#161b22",
            fg="#ffffff"
        ).pack(side="left")
        
        # Canvas + histogram container
        right_content = tk.Frame(right_panel, bg="#161b22")
        right_content.pack(fill="both", expand=True, padx=15, pady=(0, 10))
        
        # Image canvas (main area)
        self.enhanced_canvas = tk.Canvas(
            right_content,
            bg="#0d1117",
            highlightthickness=0,
            borderwidth=0
        )
        self.enhanced_canvas.pack(fill="both", expand=True)
        
        # Histogram frame (bottom-right corner) - overlay using absolute positioning
        # We'll add this dynamically after canvas is visible
        self.histogram_frame = None
        
        self.enhanced_info = tk.Label(
            right_panel,
            text="Chưa có ảnh",
            bg="#161b22",
            fg="#8b949e",
            font=("Arial", 12)
        )
        self.enhanced_info.pack(pady=(0, 15))
        
        # Status bar
        status_frame = tk.Frame(self.root, bg="#161b22", height=50)
        status_frame.pack(fill="x", side="bottom")
        status_frame.pack_propagate(False)
        
        self.status_label = tk.Label(
            status_frame,
            text="💡 Sẵn sàng! Chọn một ảnh để bắt đầu.",
            bg="#161b22",
            fg="#8b949e",
            font=("Arial", 13),
            anchor="w"
        )
        self.status_label.pack(side="left", padx=20, pady=15)
    
    def select_image(self):
        """Chọn ảnh từ file với validation và error handling tốt hơn"""
        # Dừng xử lý hiện tại nếu có
        if self.processing:
            if not messagebox.askyesno("Xác nhận", "Đang xử lý ảnh. Bạn có muốn dừng và chọn ảnh mới?"):
                return
            self.processing = False
        
        file_path = filedialog.askopenfilename(
            title="Chọn ảnh",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp *.JPG *.JPEG *.PNG *.BMP *.WEBP"),
                ("JPEG files", "*.jpg *.jpeg *.JPG *.JPEG"),
                ("PNG files", "*.png *.PNG"),
                ("All files", "*.*")
            ]
        )
        
        if not file_path:
            return
        
        try:
            # Validate file exists
            if not os.path.exists(file_path):
                messagebox.showerror("Lỗi", "File không tồn tại!")
                return
            
            # Validate file size (max 50MB)
            file_size = os.path.getsize(file_path)
            if file_size > 50 * 1024 * 1024:  # 50MB
                if not messagebox.askyesno("Cảnh báo", 
                    f"File ảnh rất lớn ({file_size / (1024*1024):.1f}MB). "
                    "Xử lý có thể mất nhiều thời gian. Bạn có muốn tiếp tục?"):
                    return
            
            # Load image
            self.original_path = file_path
            self.original_image = Image.open(file_path)
            
            # Validate image dimensions
            if self.original_image.width < 10 or self.original_image.height < 10:
                messagebox.showerror("Lỗi", "Ảnh quá nhỏ! Kích thước tối thiểu: 10x10px")
                self.original_image = None
                return
            
            if self.original_image.width > 10000 or self.original_image.height > 10000:
                if not messagebox.askyesno("Cảnh báo", 
                    f"Ảnh rất lớn ({self.original_image.width}x{self.original_image.height}px). "
                    "Xử lý có thể mất nhiều thời gian và bộ nhớ. Bạn có muốn tiếp tục?"):
                    self.original_image = None
                    return
            
            # Convert to RGB if needed
            if self.original_image.mode != 'RGB':
                self.original_image = self.original_image.convert('RGB')
            
            # Clear previous enhanced image
            self.enhanced_image = None
            try:
                self.enhanced_canvas.delete("all")
                self.enhanced_info.configure(text="Chưa có ảnh")
            except Exception:
                pass
            
            # Limit size for display
            max_display_size = 500
            display_img = self.original_image.copy()
            if display_img.width > max_display_size or display_img.height > max_display_size:
                display_img.thumbnail((max_display_size, max_display_size), Image.Resampling.LANCZOS)
            
            # Display original image
            self.display_image(display_img, self.original_canvas)
            
            # Update info with file size
            file_size_mb = file_size / (1024 * 1024)
            info_text = f"Kích thước: {self.original_image.width} x {self.original_image.height}px"
            if file_size_mb > 0.1:
                info_text += f" | Dung lượng: {file_size_mb:.2f}MB"
            self.original_info.configure(text=info_text)
            
            # Enable all buttons
            buttons_to_enable = [self.enhance_btn, self.remove_bg_btn, self.crop_btn, self.rotate_btn]
            if self.superres_model is not None:
                buttons_to_enable.append(self.superres_btn)
            for btn in buttons_to_enable:
                try:
                    btn.configure(state="normal")
                except Exception:
                    pass

            # Enable reset button when image is loaded
            try:
                self.reset_btn.configure(state="normal")
            except Exception:
                pass
            
            # Disable save button (no enhanced image yet)
            try:
                self.save_btn.configure(state="disabled")
            except Exception:
                pass
            
            self.status_label.configure(text="✅ Ảnh đã được tải. Chọn chức năng để xử lý.")
            
        except Exception as e:
            error_msg = str(e)
            if "cannot identify image file" in error_msg.lower():
                messagebox.showerror("Lỗi", "File không phải là ảnh hợp lệ hoặc đã bị hỏng!")
            elif "truncated" in error_msg.lower():
                messagebox.showerror("Lỗi", "File ảnh bị hỏng hoặc không đầy đủ!")
            else:
                messagebox.showerror("Lỗi", f"Không thể tải ảnh:\n{error_msg}")
            
            # Reset state on error
            self.original_image = None
            self.original_path = None
    
    def display_image(self, img, canvas):
        """Hien thi anh tren canvas"""
        # Get canvas size
        canvas.update()
        canvas_width = canvas.winfo_width()
        canvas_height = canvas.winfo_height()
        
        if canvas_width <= 1 or canvas_height <= 1:
            canvas_width = 400
            canvas_height = 400
        
        # Resize image to fit canvas
        img_width, img_height = img.size
        scale = min(canvas_width / img_width, canvas_height / img_height, 1.0)
        new_width = int(img_width * scale)
        new_height = int(img_height * scale)
        
        img_resized = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        # Convert to PhotoImage
        photo = ImageTk.PhotoImage(img_resized)
        
        # Clear and display (no A/B compare)
        canvas.delete("all")
        x = (canvas_width - new_width) // 2
        y = (canvas_height - new_height) // 2
        canvas.create_image(x, y, anchor="nw", image=photo)
        canvas.image = photo  # Keep a reference

        # Store display info so we can map canvas coords back to original image coords
        try:
            if not hasattr(self, '_canvas_info'):
                self._canvas_info = {}
            self._canvas_info[id(canvas)] = {
                'scale': scale,
                'offset': (x, y),
                'display_size': (new_width, new_height),
                'img_size': (img_width, img_height)
            }
        except Exception:
            pass
    
    def display_histogram_and_metrics(self, enhanced_img, metrics):
        """Lưu metrics để hiển thị trong cửa sổ Histogram (không overlay)"""
        try:
            # Store for later use in floating window
            self.last_enhanced_image = enhanced_img
            self.last_metrics = metrics
            
            # Enable histogram button
            self.histogram_btn.configure(state="normal")
            
        except Exception as e:
            print(f"Error storing histogram data: {e}")
            import traceback
            traceback.print_exc()
    
    def show_histogram_window(self):
        """Hiển thị histogram trong cửa sổ riêng có thể di chuyển"""
        if self.last_enhanced_image is None:
            messagebox.showinfo("Thông báo", "Vui lòng nâng cao ảnh trước!")
            return
        
        # Close existing window if it's already open
        if self.histogram_window is not None and self.histogram_window.winfo_exists():
            self.histogram_window.lift()  # Bring to front if already open
            return
        
        # Create floating window
        self.histogram_window = tk.Toplevel(self.root)
        self.histogram_window.title("📊 Histogram")
        self.histogram_window.geometry("600x500")
        self.histogram_window.resizable(True, True)
        self.histogram_window.configure(bg="#161b22")
        
        # Header frame
        header_frame = tk.Frame(self.histogram_window, bg="#161b22", height=50)
        header_frame.pack(fill="x", padx=10, pady=(10, 0))
        
        tk.Label(
            header_frame,
            text="📊 Phân Tích Histogram",
            font=("Arial", 14, "bold"),
            bg="#161b22",
            fg="#ffffff"
        ).pack(side="left")
        
        # Main content frame
        content_frame = tk.Frame(self.histogram_window, bg="#0d1117")
        content_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Create and embed histogram figure
        try:
            fig = create_histogram_figure(self.last_enhanced_image, figsize=(7, 5), dpi=90)
            canvas = FigureCanvasTkAgg(fig, master=content_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)
            
            # Store references
            self.histogram_window.figure = fig
            self.histogram_window.canvas = canvas
            
        except Exception as e:
            print(f"Error creating histogram window: {e}")
            tk.Label(
                content_frame,
                text=f"Lỗi: {str(e)}",
                fg="#ff4444",
                bg="#0d1117",
                font=("Arial", 12)
            ).pack(fill="both", expand=True)
        
        # Info frame with metrics
        info_frame = tk.Frame(self.histogram_window, bg="#161b22")
        info_frame.pack(fill="x", padx=10, pady=(0, 10))
        
        if self.last_metrics:
            metrics_text = (
                f"🔍 Chỉ số cải thiện:\n"
                f"  • Độ sắc nét: +{self.last_metrics.get('sharpness_improvement', 0):.1f}%\n"
                f"  • Độ tương phản: +{self.last_metrics.get('contrast_improvement', 0):.1f}%\n"
                f"  • Giảm nhiễu: +{self.last_metrics.get('noise_improvement', 0):.1f}%\n"
                f"  • Độ sáng: +{self.last_metrics.get('brightness_improvement', 0):.1f}%\n"
                f"  • Tổng cộng: +{self.last_metrics.get('overall_improvement', 0):.1f}%"
            )
            tk.Label(
                info_frame,
                text=metrics_text,
                bg="#161b22",
                fg="#8b949e",
                font=("Arial", 10),
                justify="left"
            ).pack(anchor="w", pady=10)
        
        # Make window draggable (already is with Tkinter Toplevel)
        # Center window on screen
        self.histogram_window.update_idletasks()
        width = self.histogram_window.winfo_width()
        height = self.histogram_window.winfo_height()
        x = (self.histogram_window.winfo_screenwidth() // 2) - (width // 2)
        y = (self.histogram_window.winfo_screenheight() // 2) - (height // 2)
        self.histogram_window.geometry(f"{width}x{height}+{x}+{y}")
    
    def enhance_image_ai_auto(self):
        """Nang cao anh tu dong bang AI voi tham so toi uu"""
        if self.original_image is None:
            messagebox.showwarning("Canh bao", "Vui long chon anh truoc!")
            return
        
        # Tu dong chon tham so toi uu
        # Scale: 2.0x cho chat luong tot nhat
        # Intensity: 0.6 cho do net vua phai
        self.process_enhancement_auto()
    
    def process_enhancement_auto(self):
        """Xử lý nâng cao ảnh tự động bằng AI với tham số tối ưu và error handling tốt hơn"""
        # Validate input
        if self.original_image is None:
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn ảnh trước!")
            return
        
        # Check if already processing
        if self.processing:
            messagebox.showinfo("Thông báo", "Đang xử lý ảnh khác. Vui lòng chờ hoặc reset.")
            return
        
        # Disable buttons
        buttons_to_disable = [self.enhance_btn, self.select_btn, 
                              self.remove_bg_btn, self.crop_btn, self.rotate_btn]
        for btn in buttons_to_disable:
            try:
                btn.configure(state="disabled")
            except Exception:
                pass
        
        # Show progress bar
        if CTK_AVAILABLE:
            try:
                self.progress_bar.pack(pady=(10, 15), padx=20)
                self.progress_bar.set(0.1)
            except Exception:
                pass
        else:
            try:
                self.progress_label.configure(text="⏳ Đang xử lý...")
            except Exception:
                pass
        
        # Mark processing started so reset/cancel can stop it
        self.processing = True
        self.status_label.configure(text="⏳ Đang xử lý ảnh bằng AI... Vui lòng chờ!")
        
        def process():
            try:
                # Check if cancelled before start
                if not self.processing:
                    return

                # Update progress
                if CTK_AVAILABLE:
                    try:
                        self.root.after(0, lambda: self.progress_bar.set(0.2))
                    except Exception:
                        pass

                # Auto-select best method with priority:
                # 1. Face restoration (GFPGAN) if faces detected - BEST for portraits
                # 2. Advanced basic enhancement - FAST & GOOD quality
                
                use_face_restoration = getattr(self.model_manager, "gfpgan_available", False)
                
                if use_face_restoration and (self.selected_preset in [None, 'portrait', 'product', 'vintage']):
                    # Try face restoration first (best for portraits and faces)
                    self.root.after(0, lambda: self.status_label.configure(
                        text="👤 Đang xử lý với Face Restoration AI (GFPGAN)..."))
                    enhanced = self.enhance_image_with_face_restoration(self.original_image, scale=2.0)
                else:
                    # Use advanced basic enhancement with optimized parameters
                    self.root.after(0, lambda: self.status_label.configure(
                        text="⚙️ Đang xử lý bằng thuật toán nâng cao..."))
                    # Tune by preset without changing core behavior too much
                    preset_scale = 2.0
                    preset_intensity = 0.6
                    if self.selected_preset == 'document':
                        preset_scale, preset_intensity = 1.5, 0.5
                    elif self.selected_preset == 'landscape':
                        preset_scale, preset_intensity = 2.0, 0.7
                    elif self.selected_preset == 'product':
                        preset_scale, preset_intensity = 1.8, 0.55
                    enhanced = self.enhance_image_basic(self.original_image, scale=preset_scale, intensity=preset_intensity)
                
                # Check if cancelled during processing
                if not self.processing:
                    return

                # Update progress
                if CTK_AVAILABLE:
                    try:
                        self.root.after(0, lambda: self.progress_bar.set(0.9))
                    except Exception:
                        pass

                self.enhanced_image = enhanced
                # push history
                self._push_history(enhanced)
                
                # Display enhanced image
                max_display_size = 500
                display_img = enhanced.copy()
                if display_img.width > max_display_size or display_img.height > max_display_size:
                    display_img.thumbnail((max_display_size, max_display_size), Image.Resampling.LANCZOS)
                
                self.root.after(0, lambda: self.display_image(display_img, self.enhanced_canvas))
                
                # Calculate improvement metrics
                try:
                    metrics = calculate_improvement(self.original_image, enhanced)
                    improvement_pct = metrics['overall_improvement']
                    
                    # Format improvement text with color indicator
                    if improvement_pct >= 0:
                        improvement_indicator = f"📈 +{improvement_pct:.1f}%"
                    else:
                        improvement_indicator = f"📉 {improvement_pct:.1f}%"
                    
                    info_text = f"Kích thước: {enhanced.width}x{enhanced.height}px | {improvement_indicator}"
                    
                    # Display histogram and metrics
                    self.root.after(0, lambda: self.display_histogram_and_metrics(enhanced, metrics))
                except Exception as e:
                    print(f"Error calculating metrics: {e}")
                    info_text = f"Kích thước: {enhanced.width}x{enhanced.height}px"
                
                self.root.after(0, lambda: self.enhanced_info.configure(text=info_text))
                
                # Enable buttons
                self.root.after(0, lambda: self.enhance_btn.configure(state="normal"))
                self.root.after(0, lambda: self.select_btn.configure(state="normal"))
                self.root.after(0, lambda: self.save_btn.configure(state="normal"))
                self.root.after(0, lambda: self.remove_bg_btn.configure(state="normal"))
                self.root.after(0, lambda: self.crop_btn.configure(state="normal"))
                self.root.after(0, lambda: self.rotate_btn.configure(state="normal"))
                self.root.after(0, lambda: self.reset_btn.configure(state="normal"))
                
                # Hide progress bar
                if CTK_AVAILABLE:
                    self.root.after(0, lambda: self.progress_bar.pack_forget())
                else:
                    self.root.after(0, lambda: self.progress_label.configure(text=""))
                
                # Update final status (with None check for safety)
                if self.original_image is not None:
                    self.root.after(0, lambda: self.status_label.configure(
                        text=f"✅ Hoàn thành! Ảnh đã được nâng cao từ {self.original_image.width}x{self.original_image.height} "
                             f"lên {enhanced.width}x{enhanced.height}px"
                    ))
                else:
                    self.root.after(0, lambda: self.status_label.configure(
                        text="✅ Hoàn thành! Ảnh đã được nâng cao."
                    ))
                
                # Mark processing completed
                self.processing = False
                
            except MemoryError:
                error_msg = "Không đủ bộ nhớ! Ảnh quá lớn. Hãy thử với ảnh nhỏ hơn."
                self.root.after(0, lambda: messagebox.showerror("Lỗi Bộ Nhớ", error_msg))
                self._reset_processing_state()
            except Exception as e:
                error_msg = str(e)
                # Provide more helpful error messages
                if "out of memory" in error_msg.lower() or "memory" in error_msg.lower():
                    error_msg = "Không đủ bộ nhớ! Ảnh quá lớn. Hãy thử với ảnh nhỏ hơn."
                elif "shape" in error_msg.lower() or "broadcast" in error_msg.lower():
                    error_msg = "Lỗi xử lý ảnh. Vui lòng thử lại hoặc chọn ảnh khác."
                
                self.root.after(0, lambda: messagebox.showerror("Lỗi", f"Lỗi khi xử lý ảnh:\n{error_msg}"))
                self._reset_processing_state()
                self.root.after(0, lambda: self.status_label.configure(text="❌ Có lỗi xảy ra khi xử lý ảnh."))
        
        # Process in background thread
        threading.Thread(target=process, daemon=True).start()

    def apply_preset_and_enhance(self, preset_key):
        """Set preset key and trigger enhance flow safely."""
        try:
            self.selected_preset = preset_key
            self.enhance_image_ai_auto()
        except Exception:
            self.selected_preset = None

    def _push_history(self, img):
        try:
            if img is None:
                return
            # limit history
            MAX_HIS = 20
            self._history.append(img.copy())
            if len(self._history) > MAX_HIS:
                self._history.pop(0)
            # clear redo stack
            self._future.clear()
            # enable undo
            try:
                if hasattr(self, 'undo_btn'):
                    self.undo_btn.configure(state="normal")
                if hasattr(self, 'redo_btn'):
                    self.redo_btn.configure(state="disabled")
            except Exception:
                pass
        except Exception:
            pass

    def undo_action(self):
        try:
            if not self._history:
                return
            if self.enhanced_image is not None:
                self._future.append(self.enhanced_image.copy())
            self.enhanced_image = self._history.pop()
            # redraw
            max_display_size = 500
            display_img = self.enhanced_image.copy()
            if display_img.width > max_display_size or display_img.height > max_display_size:
                display_img.thumbnail((max_display_size, max_display_size), Image.Resampling.LANCZOS)
            self.display_image(display_img, self.enhanced_canvas)
            self.enhanced_info.configure(text=f"Kích thước: {self.enhanced_image.width} x {self.enhanced_image.height}px")
            # buttons state
            if not self._history and hasattr(self, 'undo_btn'):
                self.undo_btn.configure(state="disabled")
            if self._future and hasattr(self, 'redo_btn'):
                self.redo_btn.configure(state="normal")
        except Exception:
            pass

    def redo_action(self):
        try:
            if not self._future:
                return
            if self.enhanced_image is not None:
                self._history.append(self.enhanced_image.copy())
            self.enhanced_image = self._future.pop()
            # redraw
            max_display_size = 500
            display_img = self.enhanced_image.copy()
            if display_img.width > max_display_size or display_img.height > max_display_size:
                display_img.thumbnail((max_display_size, max_display_size), Image.Resampling.LANCZOS)
            self.display_image(display_img, self.enhanced_canvas)
            self.enhanced_info.configure(text=f"Kích thước: {self.enhanced_image.width} x {self.enhanced_image.height}px")
            # buttons state
            if not self._future and hasattr(self, 'redo_btn'):
                self.redo_btn.configure(state="disabled")
            if self._history and hasattr(self, 'undo_btn'):
                self.undo_btn.configure(state="normal")
        except Exception:
            pass

    # compare mode removed
    
    def _reset_processing_state(self):
        """Helper function to reset processing state"""
        self.processing = False
        
        # Re-enable buttons
        buttons_to_enable = [
            self.enhance_btn, self.select_btn, 
            self.remove_bg_btn, self.crop_btn, self.rotate_btn
        ]
        for btn in buttons_to_enable:
            try:
                self.root.after(0, lambda b=btn: b.configure(state="normal"))
            except Exception:
                pass
        
        # Hide progress bar
        if CTK_AVAILABLE:
            try:
                self.root.after(0, lambda: self.progress_bar.pack_forget())
            except Exception:
                pass
        else:
            try:
                self.root.after(0, lambda: self.progress_label.configure(text=""))
            except Exception:
                pass
    
    def enhance_image_basic(self, img, scale=2.0, intensity=0.6):
        return svc_enhance_basic(img, scale=scale, intensity=intensity)
    
    def enhance_image_ai(self, img, scale=1.5):
        """Nâng cao ảnh bằng AI - sử dụng thuật toán nâng cao tối ưu"""
        return svc_enhance_ai(img, scale, self.upsampler, False)

    def batch_process_dialog(self):
        """Batch process images with current preset/settings, non-blocking và không ảnh hưởng ảnh đang mở."""
        try:
            file_paths = filedialog.askopenfilenames(
                title="Chọn nhiều ảnh để xử lý",
                filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp *.JPG *.JPEG *.PNG *.BMP *.WEBP")]
            )
            if not file_paths:
                return
            out_dir = filedialog.askdirectory(title="Chọn thư mục lưu kết quả")
            if not out_dir:
                return

            def _work():
                processed = 0
                for fp in file_paths:
                    try:
                        img = Image.open(fp).convert('RGB')
                        use_face_restoration = getattr(self.model_manager, "gfpgan_available", False)
                        if use_face_restoration and (self.selected_preset in [None, 'portrait', 'product', 'vintage']):
                            result = self.enhance_image_with_face_restoration(img, scale=2.0)
                        else:
                            result = self.enhance_image_basic(img, scale=2.0, intensity=0.6)
                        name = os.path.splitext(os.path.basename(fp))[0] + "_enhanced.jpg"
                        save_path = os.path.join(out_dir, name)
                        result.save(save_path, quality=95, optimize=True)
                        processed += 1
                    except Exception as e:
                        print(f"Batch error for {fp}: {e}")
                self.root.after(0, lambda: messagebox.showinfo("Batch", f"Đã xử lý {processed}/{len(file_paths)} ảnh."))

            threading.Thread(target=_work, daemon=True).start()
        except Exception as e:
            try:
                messagebox.showerror("Lỗi", f"Batch processing lỗi: {e}")
            except Exception:
                print(f"Batch processing lỗi: {e}")

    def enhance_image_with_face_restoration(self, img, scale=2.0):
        """Nâng cao ảnh với face restoration nếu có khuôn mặt (GFPGAN) - chất lượng tốt nhất cho ảnh chân dung"""
        return svc_enhance_fr(img, scale, self.upsampler, getattr(self.model_manager, "gfpgan_available", False))
    
    def remove_background(self):
        """Xoa phong anh"""
        if self.original_image is None:
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn ảnh trước!")
            return
        
        if not getattr(self.model_manager, "rembg_available", False):
            messagebox.showwarning("Cảnh báo", 
                "rembg chưa được cài đặt!\nChạy: pip install rembg")
            return
        
        # Check if already processing
        if self.processing:
            messagebox.showinfo("Thông báo", "Đang xử lý ảnh khác. Vui lòng chờ hoặc reset.")
            return
        
        # Disable buttons
        buttons_to_disable = [self.remove_bg_btn, self.select_btn, self.enhance_btn, 
                              self.crop_btn, self.rotate_btn]
        for btn in buttons_to_disable:
            try:
                btn.configure(state="disabled")
            except Exception:
                pass
        
        self.status_label.configure(text="⏳ Đang xóa phông... Vui lòng chờ!")
        self.processing = True
        
        def process():
            try:
                result = svc_remove_bg(self.original_image)
                
                self.enhanced_image = result
                
                # Check if cancelled during processing
                if not self.processing:
                    return
                
                # Display result
                max_display_size = 500
                display_img = result.copy()
                if display_img.width > max_display_size or display_img.height > max_display_size:
                    display_img.thumbnail((max_display_size, max_display_size), Image.Resampling.LANCZOS)
                
                self.root.after(0, lambda: self.display_image(display_img, self.enhanced_canvas))
                
                # Update info
                info_text = f"Kích thước: {result.width} x {result.height}px"
                self.root.after(0, lambda: self.enhanced_info.configure(text=info_text))
                
                # Enable buttons
                buttons_to_enable = [self.remove_bg_btn, self.select_btn, self.enhance_btn,
                                   self.crop_btn, self.rotate_btn, self.save_btn, self.reset_btn]
                for btn in buttons_to_enable:
                    try:
                        self.root.after(0, lambda b=btn: b.configure(state="normal"))
                    except Exception:
                        pass
                
                # Hide progress bar
                if CTK_AVAILABLE:
                    self.root.after(0, lambda: self.progress_bar.pack_forget())
                else:
                    self.root.after(0, lambda: self.progress_label.configure(text=""))
                
                self.root.after(0, lambda: self.status_label.configure(text="✅ Xóa phông thành công!"))
                self.processing = False
                
            except Exception as e:
                error_msg = str(e)
                print(f"Error removing background: {error_msg}")
                self.root.after(0, lambda: messagebox.showerror("Lỗi", f"Lỗi khi xóa phông: {error_msg}"))
                
                # Re-enable buttons
                buttons_to_enable = [self.remove_bg_btn, self.select_btn, self.enhance_btn,
                                   self.crop_btn, self.rotate_btn, self.reset_btn]
                for btn in buttons_to_enable:
                    try:
                        self.root.after(0, lambda b=btn: b.configure(state="normal"))
                    except Exception:
                        pass
                
                # Hide progress bar
                if CTK_AVAILABLE:
                    self.root.after(0, lambda: self.progress_bar.pack_forget())
                else:
                    self.root.after(0, lambda: self.progress_label.configure(text=""))
                
                self.root.after(0, lambda: self.status_label.configure(text="❌ Có lỗi xảy ra khi xóa phông."))
                self.processing = False
        
        threading.Thread(target=process, daemon=True).start()
    
    def crop_image(self):
        """Crop với khung viền tự tạo quanh sản phẩm và kéo thả từng cạnh để tinh chỉnh.

        Quy trình:
        - Vào chế độ cắt: tự tạo khung bao lớn nhất quanh vật thể (nếu tìm thấy), nếu không thì full ảnh.
        - Kéo các cạnh/góc hoặc kéo bên trong để di chuyển khung.
        - Thả chuột sẽ hỏi xác nhận và áp dụng cắt.
        """
        # Chỉ cắt trên ảnh đã nâng cao (bên phải)
        if self.enhanced_image is None:
            messagebox.showwarning("Cảnh báo", "Vui lòng nâng cao ảnh trước rồi mới cắt!")
            return

        # Lấy thông tin hiển thị của canvas ảnh đã nâng cao
        try:
            info = self._canvas_info.get(id(self.enhanced_canvas), None)
        except Exception:
            info = None

        if info is None:
            messagebox.showwarning("Cảnh báo", "Không thể lấy thông tin hiển thị của ảnh đã nâng cao. Vui lòng thử lại.")
            return

        canvas = self.enhanced_canvas

        # Tạm thời tắt so sánh A/B để tránh canvas tự redraw khi di chuột (gây nhấp nháy khung crop)
        compare_prev = getattr(self, 'compare_mode', False)
        # compare mode removed; no need to adjust
        scale = info.get('scale', 1.0)
        off_x, off_y = info.get('offset', (0, 0))
        disp_w, disp_h = info.get('display_size', info.get('img_size', (1, 1)))
        full_w, full_h = self.enhanced_image.width, self.enhanced_image.height

        # Hàm tiện ích: vẽ khung và tay nắm
        HANDLE_SIZE = 8
        HANDLE_COLOR = "#00FF00"
        RECT_COLOR = "#00FF00"
        ACTIVE_COLOR = "#1E90FF"

        def _clear_crop_drawables():
            try:
                if getattr(self, '_crop_rect_id', None):
                    canvas.delete(self._crop_rect_id)
                if getattr(self, '_crop_handle_ids', None):
                    for hid in self._crop_handle_ids:
                        canvas.delete(hid)
                self._crop_rect_id = None
                self._crop_handle_ids = []
                if hasattr(self, '_crop_grid_ids'):
                    for gid in self._crop_grid_ids:
                        try:
                            canvas.delete(gid)
                        except Exception:
                            pass
                    self._crop_grid_ids = []
            except Exception:
                pass

        def _draw_rect_and_handles(lc, tc, rc, bc, active=False):
            _clear_crop_drawables()
            color = ACTIVE_COLOR if active else RECT_COLOR
            self._crop_rect_id = canvas.create_rectangle(lc, tc, rc, bc, outline=color, width=2)
            self._crop_handle_ids = []
            # Draw rule-of-thirds grid lines
            try:
                if not hasattr(self, '_crop_grid_ids'):
                    self._crop_grid_ids = []
                # clear old
                for gid in getattr(self, '_crop_grid_ids', []):
                    canvas.delete(gid)
                self._crop_grid_ids = []
                one_third_x1 = lc + (rc - lc) // 3
                one_third_x2 = lc + 2 * (rc - lc) // 3
                one_third_y1 = tc + (bc - tc) // 3
                one_third_y2 = tc + 2 * (bc - tc) // 3
                self._crop_grid_ids.append(canvas.create_line(one_third_x1, tc, one_third_x1, bc, fill=color, dash=(4, 3)))
                self._crop_grid_ids.append(canvas.create_line(one_third_x2, tc, one_third_x2, bc, fill=color, dash=(4, 3)))
                self._crop_grid_ids.append(canvas.create_line(lc, one_third_y1, rc, one_third_y1, fill=color, dash=(4, 3)))
                self._crop_grid_ids.append(canvas.create_line(lc, one_third_y2, rc, one_third_y2, fill=color, dash=(4, 3)))
            except Exception:
                pass
            # 8 handle positions
            pts = [
                (lc, tc), ((lc+rc)//2, tc), (rc, tc),
                (lc, (tc+bc)//2),            (rc, (tc+bc)//2),
                (lc, bc), ((lc+rc)//2, bc), (rc, bc)
            ]
            for (hx, hy) in pts:
                hid = canvas.create_rectangle(hx-HANDLE_SIZE//2, hy-HANDLE_SIZE//2,
                                              hx+HANDLE_SIZE//2, hy+HANDLE_SIZE//2,
                                              outline=HANDLE_COLOR, fill=HANDLE_COLOR)
                self._crop_handle_ids.append(hid)

        def _hit_test(x, y, rect):
            lc, tc, rc, bc = rect
            # corners and edges
            handles = [
                ('tl', (lc, tc)), ('tm', ((lc+rc)//2, tc)), ('tr', (rc, tc)),
                ('ml', (lc, (tc+bc)//2)),                  ('mr', (rc, (tc+bc)//2)),
                ('bl', (lc, bc)), ('bm', ((lc+rc)//2, bc)), ('br', (rc, bc))
            ]
            for name, (hx, hy) in handles:
                if abs(x - hx) <= HANDLE_SIZE and abs(y - hy) <= HANDLE_SIZE:
                    return name
            # inside move
            if lc + HANDLE_SIZE < x < rc - HANDLE_SIZE and tc + HANDLE_SIZE < y < bc - HANDLE_SIZE:
                return 'move'
            return None

        def _auto_bbox_full_to_canvas():
            # Chọn bbox thích nghi theo từng ảnh:
            x, y, w, h = svc_auto_bbox(self.enhanced_image)

            # Thêm padding để khung thoáng hơn, tuỳ theo ảnh
            pad_ratio = 0.08
            pad_x = int(w * pad_ratio)
            pad_y = int(h * pad_ratio)
            x = max(0, x - pad_x)
            y = max(0, y - pad_y)
            w = min(full_w - x, w + 2 * pad_x)
            h = min(full_h - y, h + 2 * pad_y)

            # Map full image -> display coords -> canvas coords (display_size already in canvas pixels)
            disp_x0 = x * (disp_w / max(1, full_w))
            disp_y0 = y * (disp_h / max(1, full_h))
            disp_x1 = (x + w) * (disp_w / max(1, full_w))
            disp_y1 = (y + h) * (disp_h / max(1, full_h))
            lc = int(off_x + disp_x0)
            tc = int(off_y + disp_y0)
            rc = int(off_x + disp_x1)
            bc = int(off_y + disp_y1)

            # Clamp within display area on canvas
            min_x = off_x
            max_x = off_x + int(disp_w)
            min_y = off_y
            max_y = off_y + int(disp_h)
            lc = max(min_x, min(max_x - 10, lc))
            rc = max(min_x + 10, min(max_x, rc))
            tc = max(min_y, min(max_y - 10, tc))
            bc = max(min_y + 10, min(max_y, bc))

            if rc - lc < 10 or bc - tc < 10:
                lc, tc, rc, bc = off_x + 10, off_y + 10, off_x + int(disp_w * scale) - 10, off_y + int(disp_h * scale) - 10
            return [lc, tc, rc, bc]

        # Vào crop mode
        self.crop_mode = True
        # Disable các nút khác
        try:
            self.enhance_btn.configure(state="disabled")
            self.remove_bg_btn.configure(state="disabled")
            self.rotate_btn.configure(state="disabled")
        except Exception:
            pass

        self.status_label.configure(text="✂️ Kéo các cạnh/góc khung để tinh chỉnh. Thả chuột để xác nhận cắt.")

        # Khởi tạo khung tự động
        self._crop_rect_canvas = _auto_bbox_full_to_canvas()
        _draw_rect_and_handles(*self._crop_rect_canvas, active=True)
        self._crop_active = None
        self._crop_drag_start = None

        def _on_down(e):
            try:
                self._crop_active = _hit_test(e.x, e.y, self._crop_rect_canvas)
                self._crop_drag_start = (e.x, e.y, *self._crop_rect_canvas)
            except Exception:
                self._crop_active = None
                self._crop_drag_start = None

        def _on_move(e):
            try:
                if not self._crop_drag_start or not self._crop_active:
                    return
                x, y, lc0, tc0, rc0, bc0 = self._crop_drag_start
                dx, dy = e.x - x, e.y - y
                lc, tc, rc, bc = lc0, tc0, rc0, bc0
                if self._crop_active == 'move':
                    lc += dx; rc += dx; tc += dy; bc += dy
                else:
                    if 'l' in self._crop_active:
                        lc += dx
                    if 'r' in self._crop_active:
                        rc += dx
                    if 't' in self._crop_active:
                        tc += dy
                    if 'b' in self._crop_active:
                        bc += dy
                # Enforce aspect ratio if chosen
                try:
                    if self.crop_aspect != 'free':
                        ratios = {'1:1': (1,1), '4:3': (4,3), '3:4': (3,4), '16:9': (16,9), '9:16': (9,16)}
                        if self.crop_aspect in ratios:
                            rw, rh = ratios[self.crop_aspect]
                            w = max(5, rc - lc); h = max(5, bc - tc)
                            desired_h = int(w * rh / rw)
                            desired_w = int(h * rw / rh)
                            if abs(desired_h - h) < abs(desired_w - w):
                                # adjust height
                                if 't' in self._crop_active and 'b' not in self._crop_active:
                                    tc = bc - desired_h
                                elif 'b' in self._crop_active and 't' not in self._crop_active:
                                    bc = tc + desired_h
                                else:
                                    # adjust symmetrically
                                    center_y = (tc + bc) // 2
                                    tc = center_y - desired_h // 2
                                    bc = center_y + desired_h // 2
                            else:
                                # adjust width
                                if 'l' in self._crop_active and 'r' not in self._crop_active:
                                    lc = rc - desired_w
                                elif 'r' in self._crop_active and 'l' not in self._crop_active:
                                    rc = lc + desired_w
                                else:
                                    center_x = (lc + rc) // 2
                                    lc = center_x - desired_w // 2
                                    rc = center_x + desired_w // 2
                except Exception:
                    pass
                # Clamp to display area
                min_x = off_x; max_x = off_x + int(disp_w)
                min_y = off_y; max_y = off_y + int(disp_h)
                lc = max(min_x, min(max_x - 5, lc))
                rc = max(min_x + 5, min(max_x, rc))
                tc = max(min_y, min(max_y - 5, tc))
                bc = max(min_y + 5, min(max_y, bc))
                # Ensure proper ordering
                if rc - lc < 5 or bc - tc < 5:
                    return
                self._crop_rect_canvas = [lc, tc, rc, bc]
                _draw_rect_and_handles(lc, tc, rc, bc, active=True)
            except Exception:
                pass

        def _on_up(e):
            try:
                if not self._crop_rect_canvas:
                    return
                lc, tc, rc, bc = self._crop_rect_canvas
                # Map canvas rect -> full image coords
                img_x0_disp = int((lc - off_x))
                img_y0_disp = int((tc - off_y))
                img_x1_disp = int((rc - off_x))
                img_y1_disp = int((bc - off_y))
                try:
                    sx = full_w / max(1, disp_w)
                    sy = full_h / max(1, disp_h)
                except Exception:
                    sx = sy = 1.0
                img_x0 = int(img_x0_disp * sx)
                img_y0 = int(img_y0_disp * sy)
                img_x1 = int(img_x1_disp * sx)
                img_y1 = int(img_y1_disp * sy)
                # Clamp
                img_x0 = max(0, min(full_w, img_x0))
                img_y0 = max(0, min(full_h, img_y0))
                img_x1 = max(0, min(full_w, img_x1))
                img_y1 = max(0, min(full_h, img_y1))
                if img_x1 - img_x0 < 5 or img_y1 - img_y0 < 5:
                    return
                if messagebox.askyesno("Xác nhận cắt", f"Áp dụng cắt vùng {img_x1-img_x0}x{img_y1-img_y0}px?"):
                    result = self.enhanced_image.crop((img_x0, img_y0, img_x1, img_y1))
                    self.enhanced_image = result
                    # Hiển thị kết quả
                    max_display_size = 500
                    display_img = result.copy()
                    if display_img.width > max_display_size or display_img.height > max_display_size:
                        display_img.thumbnail((max_display_size, max_display_size), Image.Resampling.LANCZOS)
                    self.display_image(display_img, self.enhanced_canvas)
                    self.enhanced_info.configure(text=f"Kích thước: {result.width} x {result.height}px")
                    try:
                        self.save_btn.configure(state="normal")
                    except Exception:
                        pass
                    self.status_label.configure(text="✅ Cắt ảnh thành công!")
                    _unbind_all()
                else:
                    # Ở lại crop mode để tiếp tục chỉnh
                    pass
            except Exception as e:
                messagebox.showerror("Lỗi", f"Lỗi khi cắt ảnh: {e}")
                _unbind_all()

        def _unbind_all():
            try:
                canvas.unbind("<Button-1>")
                canvas.unbind("<B1-Motion>")
                canvas.unbind("<ButtonRelease-1>")
            except Exception:
                pass
            _clear_crop_drawables()
            # Re-enable buttons
            try:
                self.enhance_btn.configure(state="normal")
                self.remove_bg_btn.configure(state="normal")
                self.rotate_btn.configure(state="normal")
                if self.enhanced_image is not None:
                    self.save_btn.configure(state="normal")
            except Exception:
                pass
            self.crop_mode = False
            # compare mode removed

        # Bind sự kiện
        try:
            canvas.bind("<Button-1>", _on_down)
            canvas.bind("<B1-Motion>", _on_move)
            canvas.bind("<ButtonRelease-1>", _on_up)
        except Exception:
            messagebox.showwarning("Cảnh báo", "Giao diện không hỗ trợ kéo-thả trên canvas này. Hủy crop.")
            _unbind_all()

        def _cancel_crop():
            try:
                canvas = self.enhanced_canvas
                if getattr(self, '_crop_rect_id', None):
                    try:
                        canvas.delete(self._crop_rect_id)
                    except Exception:
                        pass
                self._crop_start = None
                self._crop_rect_id = None
                self.status_label.configure(text="✂️ Đã hủy chọn vùng cắt.")
            except Exception:
                pass


    def open_filters_dialog(self):
        # Delegates to extracted module for cleaner separation
        try:
            from ui.filters_dialog import build_and_open_filters_dialog
            build_and_open_filters_dialog(self)
        except Exception as e:
            try:
                messagebox.showerror("Lỗi", f"Không mở được Bộ lọc (Beta): {e}")
            except Exception:
                print(f"Filters dialog error: {e}")

    
    def rotate_image(self):
        """Xoay anh 90 do"""
        if self.original_image is None:
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn ảnh trước!")
            return
        
        try:
            # Rotate 90 degrees clockwise, chaining from the latest result if available
            src_img = self.enhanced_image if self.enhanced_image is not None else self.original_image
            result = src_img.rotate(-90, expand=True)
            self.enhanced_image = result
            try:
                self._push_history(result)
            except Exception:
                pass
            
            # Display result
            max_display_size = 500
            display_img = result.copy()
            if display_img.width > max_display_size or display_img.height > max_display_size:
                display_img.thumbnail((max_display_size, max_display_size), Image.Resampling.LANCZOS)
            
            self.display_image(display_img, self.enhanced_canvas)
            
            # Update info
            info_text = f"Kich thuoc: {result.width} x {result.height}px"
            self.enhanced_info.configure(text=info_text)
            
            self.save_btn.configure(state="normal")
            self.status_label.configure(text="✅ Xoay ảnh thành công!")
            
        except Exception as e:
            messagebox.showerror("Lỗi", f"Lỗi khi xoay ảnh: {str(e)}")
    
    def save_image(self):
        """Luu anh da nang cao"""
        if self.enhanced_image is None:
            messagebox.showwarning("Cảnh báo", "Không có ảnh để lưu!")
            return
        
        file_path = filedialog.asksaveasfilename(
            title="Luu anh",
            defaultextension=".jpg",
            filetypes=[
                ("JPEG files", "*.jpg"),
                ("PNG files", "*.png"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            try:
                self.enhanced_image.save(file_path, quality=95, optimize=True)
                messagebox.showinfo("Thành công", f"Ảnh đã được lưu tại:\n{file_path}")
                self.status_label.configure(text=f"✅ Ảnh đã được lưu thành công!")
            except Exception as e:
                messagebox.showerror("Lỗi", f"Không thể lưu ảnh: {str(e)}")

    def reset_image(self):
        """Reset state: dừng xử lý (nếu có), xóa ảnh hiện tại và làm sạch giao diện"""
        # Ask confirmation (don't ask if nothing loaded)
        if self.original_image is None and self.enhanced_image is None:
            # Nothing to reset, just return
            return

        confirm = messagebox.askyesno("Reset Ảnh", "Bạn có chắc muốn reset ảnh và dừng xử lý hiện tại?")
        if not confirm:
            return

        # Signal cancellation to background processing
        self.processing = False

        # Clear image state
        self.original_image = None
        self.enhanced_image = None
        self.original_path = None

        # Clear canvases
        try:
            self.original_canvas.delete("all")
        except Exception:
            pass
        try:
            self.enhanced_canvas.delete("all")
        except Exception:
            pass

        # Reset info labels
        try:
            self.original_info.configure(text="Chưa có ảnh")
        except Exception:
            pass
        try:
            self.enhanced_info.configure(text="Chưa có ảnh")
        except Exception:
            pass

        # Disable action buttons
        try:
            self.enhance_btn.configure(state="disabled")
            self.remove_bg_btn.configure(state="disabled")
            self.crop_btn.configure(state="disabled")
            self.rotate_btn.configure(state="disabled")
            self.save_btn.configure(state="disabled")
            self.reset_btn.configure(state="disabled")
            self.superres_btn.configure(state="disabled")
        except Exception:
            pass

        # Show status
        try:
            self.status_label.configure(text="🔁 Đã reset. Chọn ảnh mới để bắt đầu.")
        except Exception:
            pass

    def enhance_superres_8x(self):
        """Real-ESRGAN x8 Super Resolution"""
        if self.original_image is None:
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn ảnh trước!")
            return
        if self.superres_model is None:
            messagebox.showerror("Lỗi", "Model Super Resolution chưa sẵn sàng!")
            return
        if self.processing:
            messagebox.showinfo("Thông báo", "Đang xử lý ảnh khác, vui lòng chờ.")
            return

        outscale = 8.0  # upscale 8x

        self.processing = True
        self.status_label.configure(text="⏳ Đang chạy Super Resolution 8x (Real-ESRGAN)...")

        for btn in [self.superres_btn, self.enhance_btn, self.remove_bg_btn,
                    self.crop_btn, self.rotate_btn, self.select_btn]:
            try:
                btn.configure(state="disabled")
            except:
                pass

        def worker():
            try:
                sr_img = self.superres_model.upscale_pil(self.original_image, outscale=outscale)
                self.enhanced_image = sr_img
                self._push_history(sr_img)

                # Calculate metrics for histogram
                try:
                    metrics = calculate_improvement(self.original_image, sr_img)
                    overall_improvement = metrics.get('overall', 0)
                    info = f"Kích thước: {sr_img.width} x {sr_img.height}px (x{int(outscale)}) | 📈 {overall_improvement:+.1f}%"
                    self.ui_safe(lambda: self.display_histogram_and_metrics(sr_img, metrics))
                except:
                    info = f"Kích thước: {sr_img.width} x {sr_img.height}px (x{int(outscale)})"

                display_img = sr_img.copy()
                max_display = 500
                if display_img.width > max_display or display_img.height > max_display:
                    display_img.thumbnail((max_display, max_display), Image.Resampling.LANCZOS)

                self.ui_safe(lambda: self.display_image(display_img, self.enhanced_canvas))
                self.ui_safe(lambda: self.enhanced_info.configure(text=info))

                def enable():
                    for btn in [self.superres_btn, self.enhance_btn, self.remove_bg_btn,
                                self.crop_btn, self.rotate_btn, self.select_btn, self.save_btn]:
                        try:
                            btn.configure(state="normal")
                        except:
                            pass
                    self.status_label.configure(text="✅ Super Resolution 8x hoàn tất!")
                self.ui_safe(enable)

            except Exception as e:
                def on_err():
                    messagebox.showerror("Lỗi", f"Lỗi khi chạy Super Resolution 8x:\n{e}")
                    for btn in [self.superres_btn, self.enhance_btn, self.remove_bg_btn,
                                self.crop_btn, self.rotate_btn, self.select_btn]:
                        try:
                            btn.configure(state="normal")
                        except:
                            pass
                    self.status_label.configure(text="❌ Lỗi Super Resolution 8x.")
                self.ui_safe(on_err)
            finally:
                self.processing = False

        import threading
        threading.Thread(target=worker, daemon=True).start()

def main():
    if CTK_AVAILABLE:
        root = ctk.CTk()
    else:
        root = tk.Tk()
    
    app = ImageEnhancerApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()

