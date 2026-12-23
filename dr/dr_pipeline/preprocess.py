"""Preprocessing variants for fundus images. All take/return uint8 RGB arrays."""
import cv2
import numpy as np


def circle_crop(img: np.ndarray) -> np.ndarray:
    """Crop to the retina's bounding box (grey-level threshold) and pad to a square with black.
    No pixels inside the box are removed, and the aspect ratio is preserved (no stretching)."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    ys, xs = np.where(g > 10)
    if len(ys) == 0:
        return img
    img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = img.shape[:2]
    s = max(h, w)
    out = np.zeros((s, s, 3), img.dtype)
    out[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    return out


def clahe(img: np.ndarray, clip: float = 2.0, grid: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def ben_graham(img: np.ndarray, sigma_frac: float = 0.03) -> np.ndarray:
    """Local-mean subtraction. The result is masked to the eroded retina region (background = mid-grey) so the
    blur against the black border does not leave a halo ring that a model could use as a shortcut."""
    sigma = max(1.0, sigma_frac * img.shape[1])
    fg = (cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) > 10).astype(np.uint8)
    k = int(2 * sigma) | 1
    fg = cv2.erode(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    out = cv2.addWeighted(img, 4, blur, -4, 128)
    out[fg == 0] = 128
    return out


VARIANTS = {
    "raw": lambda x: x,
    "crop": circle_crop,
    "clahe": lambda x: clahe(circle_crop(x)),
    "ben": lambda x: ben_graham(circle_crop(x)),
    "clahe_ben": lambda x: ben_graham(clahe(circle_crop(x))),
}
