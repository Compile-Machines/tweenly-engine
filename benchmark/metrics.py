"""How close a remade frame is to the real one. Higher is better for both."""
from __future__ import annotations

import numpy as np

from app.engine.image import to_gray
from app.engine.pyramid import convolve_separable, gaussian_kernel


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """In decibel. 60 means (almost) identical."""
    error = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 60.0 if error < 0.065 else 10.0 * float(np.log10(255.0 ** 2 / error))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Structural similarity on the grey image (Wang et al., 2004), Gaussian window with sigma 1.5. 1 = identical."""
    x, y = to_gray(a) - 128.0, to_gray(b) - 128.0
    kernel = gaussian_kernel(1.5)
    blur = lambda img: convolve_separable(img, kernel)  # noqa: E731
    mx, my = blur(x), blur(y)
    vx, vy, cov = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
    mx, my = mx + 128.0, my + 128.0
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return float(np.mean((2 * mx * my + c1) * (2 * cov + c2) / ((mx * mx + my * my + c1) * (vx + vy + c2))))
