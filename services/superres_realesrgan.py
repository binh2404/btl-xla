from __future__ import annotations

import os
from typing import Optional

import numpy as np
from PIL import Image
from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet

REAL_ESRGAN_X4_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/"
    "v0.1.0/RealESRGAN_x4plus.pth"
)


class SuperResolutionRealESRGAN:
    """Wrapper Real-ESRGAN_x4plus đã train sẵn"""

    def __init__(
        self,
        model_path: str = REAL_ESRGAN_X4_URL,
        scale: int = 4,
        tile: int = 0,
        tile_pad: int = 10,
        half: bool = False,
    ) -> None:
        # Build model architecture: RRDBNet with 23 blocks, 32 channels
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
        
        self.upsampler = RealESRGANer(
            scale=scale,
            model_path=model_path,
            model=model,  # Pass model architecture
            tile=tile,
            tile_pad=tile_pad,
            pre_pad=0,
            half=half,
        )

    def upscale_pil(self, img: Image.Image, outscale: float = 4.0) -> Image.Image:
        """Nhận PIL.Image, trả về ảnh đã upscale (4x, 8x, ...)"""
        img = img.convert("RGB")
        img_np = np.array(img)[:, :, ::-1]  # RGB -> BGR
        output, _ = self.upsampler.enhance(img_np, outscale=outscale)
        output = output[:, :, ::-1]  # BGR -> RGB
        return Image.fromarray(output)

    def upscale_file(
        self,
        input_path: str,
        output_path: Optional[str] = None,
        outscale: float = 4.0,
    ) -> str:
        if output_path is None:
            root, ext = os.path.splitext(input_path)
            output_path = f"{root}_srx{int(outscale)}{ext}"

        img = Image.open(input_path).convert("RGB")
        out_img = self.upscale_pil(img, outscale=outscale)
        out_img.save(output_path, quality=95)
        return output_path
