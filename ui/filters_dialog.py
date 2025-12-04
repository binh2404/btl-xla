import tkinter as tk
from tkinter import ttk
import numpy as np
import cv2
from PIL import Image


def build_and_open_filters_dialog(app) -> None:
    base_img = app.enhanced_image if app.enhanced_image is not None else app.original_image
    if base_img is None:
        from tkinter import messagebox
        messagebox.showwarning("Cảnh báo", "Vui lòng chọn hoặc tạo ảnh trước!")
        return

    dlg = tk.Toplevel(app.root)
    dlg.title("Điều khiển")
    dlg.resizable(False, False)

    nb = ttk.Notebook(dlg)
    nb.pack(fill="both", expand=True, padx=8, pady=8)

    tab_basic = ttk.Frame(nb); tab_color = ttk.Frame(nb); tab_tone = ttk.Frame(nb); tab_custom = ttk.Frame(nb)
    nb.add(tab_basic, text="Cơ bản"); nb.add(tab_color, text="Màu/Chi tiết"); nb.add(tab_tone, text="Tông"); nb.add(tab_custom, text="Cài sẵn")

    def add_slider(parent, label, from_, to_, init):
        row = ttk.Frame(parent); row.pack(fill="x", padx=8, pady=4)
        ttk.Label(row, text=label, width=22).pack(side="left")
        var = tk.DoubleVar(value=init)
        sc = ttk.Scale(row, from_=from_, to=to_, orient="horizontal", variable=var)
        sc.pack(side="left", fill="x", expand=True)
        return var

    v_brightness = add_slider(tab_basic, "Độ sáng", -100, 100, 0)
    v_contrast   = add_slider(tab_basic, "Độ tương phản", -100, 100, 0)
    v_gamma      = add_slider(tab_basic, "Gamma (x0.01)", 50, 200, 100)
    v_temp       = add_slider(tab_basic, "Nhiệt độ (mát↔ấm)", -100, 100, 0)

    v_saturation = add_slider(tab_color, "Độ bão hòa", -100, 100, 0)
    v_vibrance   = add_slider(tab_color, "Độ sống", -100, 100, 0)
    wb_var = tk.BooleanVar(value=False)
    ttk.Checkbutton(tab_color, text="Cân bằng trắng (Gray-World)", variable=wb_var).pack(anchor="w", padx=12, pady=(4, 8))
    v_denoise    = add_slider(tab_color, "Khử nhiễu", 0, 100, 0)
    v_sharpen    = add_slider(tab_color, "Mức làm nét", 0, 100, 0)
    v_radius     = add_slider(tab_color, "Bán kính làm nét (x0.1)", 5, 50, 10)

    v_hdr_clip   = add_slider(tab_tone, "HDR (CLAHE clip x0.01)", 50, 300, 150)
    v_dehaze     = add_slider(tab_tone, "Khử sương mù", 0, 100, 0)

    btns = ttk.Frame(dlg); btns.pack(fill="x", padx=8, pady=(0, 8))

    def gray_world(img_np):
        img = img_np.astype(np.float32) + 1e-6
        b, g, r = img[:, :, 2].mean(), img[:, :, 1].mean(), img[:, :, 0].mean()
        gray = (r + g + b) / 3.0
        img[:, :, 0] *= gray / r; img[:, :, 1] *= gray / g; img[:, :, 2] *= gray / b
        return np.clip(img, 0, 255).astype(np.uint8)

    def apply_filters():
        img = (app.enhanced_image if app.enhanced_image is not None else app.original_image).copy()
        img_np = np.array(img).astype(np.float32)

        if wb_var.get():
            img_np = gray_world(img_np)

        temp = v_temp.get() / 100.0
        if abs(temp) > 1e-3:
            shift = np.array([15*temp, 0, -15*temp], dtype=np.float32)
            img_np = np.clip(img_np + shift, 0, 255)

        br = v_brightness.get() / 100.0; ct = v_contrast.get() / 100.0
        if abs(br) > 1e-3 or abs(ct) > 1e-3:
            img_np = img_np * (1.0 + ct) + br * 50.0; img_np = np.clip(img_np, 0, 255)

        gamma = max(0.01, v_gamma.get() / 100.0)
        if abs(gamma - 1.0) > 1e-3:
            img_np = np.power(img_np / 255.0, 1.0 / gamma) * 255.0

        sat = v_saturation.get() / 100.0; vib = v_vibrance.get() / 100.0
        hsv = cv2.cvtColor(img_np.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        if abs(sat) > 1e-3:
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.0 + sat), 0, 255)
        if abs(vib) > 1e-3:
            s = hsv[:, :, 1] / 255.0; boost = 1.0 + vib * (1.0 - s)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * boost, 0, 255)
        img_np = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)

        dn = int(max(0, v_denoise.get()))
        if dn > 0:
            img_np = cv2.fastNlMeansDenoisingColored(img_np.astype(np.uint8), None, h=dn/2, templateWindowSize=7, searchWindowSize=21).astype(np.float32)

        amount = v_sharpen.get() / 50.0; radius = max(0.1, v_radius.get() / 10.0)
        if amount > 0.01:
            blur = cv2.GaussianBlur(img_np, (0, 0), radius)
            img_np = np.clip(img_np*(1+amount) - blur*amount, 0, 255)

        clip = v_hdr_clip.get() / 100.0
        if abs(clip - 1.0) > 1e-3:
            lab = cv2.cvtColor(img_np.astype(np.uint8), cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=max(0.5, clip), tileGridSize=(8, 8))
            l = clahe.apply(l); lab = cv2.merge((l, a, b))
            img_np = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32)

        dh = v_dehaze.get() / 100.0
        if dh > 0.01:
            hsv = cv2.cvtColor(img_np.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
            vch = hsv[:, :, 2] / 255.0; blur = cv2.GaussianBlur(vch, (0, 0), 3.0)
            v_enh = np.clip(vch + dh * (vch - blur), 0, 1)
            hsv[:, :, 2] = (v_enh * 255.0).astype(np.float32)
            img_np = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)

        result = Image.fromarray(np.clip(img_np, 0, 255).astype(np.uint8))
        app.enhanced_image = result

        max_display_size = 500
        disp = result.copy()
        if disp.width > max_display_size or disp.height > max_display_size:
            disp.thumbnail((max_display_size, max_display_size), Image.Resampling.LANCZOS)
        app.display_image(disp, app.enhanced_canvas)
        app.enhanced_info.configure(text=f"Kích thước: {result.width} x {result.height}px")
        try:
            app.save_btn.configure(state="normal")
        except Exception:
            pass

    def reset_filters():
        v_brightness.set(0); v_contrast.set(0); v_gamma.set(100); v_temp.set(0)
        v_saturation.set(0); v_vibrance.set(0); wb_var.set(False)
        v_denoise.set(0); v_sharpen.set(0); v_radius.set(10)
        v_hdr_clip.set(150); v_dehaze.set(0)

    ttk.Button(btns, text="Áp dụng", command=apply_filters).pack(side="left", padx=6)
    ttk.Button(btns, text="Đặt lại", command=reset_filters).pack(side="left")
    ttk.Button(btns, text="Đóng", command=dlg.destroy).pack(side="right")


