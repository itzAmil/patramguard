"""Image enhancement and padded zone crops. No bounding boxes from Patram are used.

Pillow is imported lazily. OpenCV and numpy are optional (used for CLAHE when present).

Zones are strips of the page by height, and they overlap on purpose so a field near a
boundary is still inside at least one crop:

    header      0% - 35%
    line_items 25% - 75%
    footer     60% - 100%

A field with no configured zone is re-read from the whole page ("page").
"""

from __future__ import annotations

import os
from typing import Any, Callable, Optional, Tuple

ZONES = {
    "header": (0.00, 0.35),
    "line_items": (0.25, 0.75),
    "footer": (0.60, 1.00),
}
PAGE_ZONE = "page"

DESKEW_MAX_DEG = 8.0
DESKEW_STEP_DEG = 0.5
DESKEW_MIN_APPLY_DEG = 0.3
_DESKEW_WORK_WIDTH = 600


def zone_box(width: int, height: int, zone: str, pad: float = 0.03) -> Tuple[int, int, int, int]:
    """Pixel box (left, top, right, bottom) of a padded zone, clamped to the page."""
    if zone == PAGE_ZONE:
        return (0, 0, width, height)
    if zone not in ZONES:
        raise ValueError(f"unknown zone {zone!r}; expected one of {sorted(ZONES)} or {PAGE_ZONE!r}")
    lo, hi = ZONES[zone]
    top = max(0, int(round((lo - pad) * height)))
    bottom = min(height, int(round((hi + pad) * height)))
    return (0, top, width, bottom)


def open_image(image: Any) -> Any:
    """Accept a path or an already-open image."""
    if isinstance(image, (str, bytes)) or hasattr(image, "__fspath__"):
        from PIL import Image  # lazy

        return Image.open(image).convert("RGB")
    if image is None:
        raise ValueError("no image provided")
    return image


def _pixels(image: Any) -> list:
    """Flattened pixel values. Pillow deprecated `getdata()` in favour of `get_flattened_data()`;
    fall back to `getdata()` on Pillow versions that predate the new name."""
    getter = getattr(image, "get_flattened_data", None) or image.getdata
    return list(getter())


def estimate_skew_degrees(image: Any) -> float:
    """Estimate the rotation (degrees, counter-clockwise) that makes text rows horizontal.

    Projection-profile method with Pillow only: rotate a small grayscale copy through
    candidate angles and keep the angle whose row-mean profile is sharpest. Ties prefer
    the smallest rotation, so blank or featureless crops return 0.
    """
    from PIL import Image

    gray = image.convert("L")
    scale = min(1.0, _DESKEW_WORK_WIDTH / max(1, gray.size[0]))
    if scale < 1.0:
        gray = gray.resize((max(1, int(gray.size[0] * scale)), max(1, int(gray.size[1] * scale))))
    steps = int(DESKEW_MAX_DEG / DESKEW_STEP_DEG)
    candidates = [0.0]
    for i in range(1, steps + 1):
        candidates += [i * DESKEW_STEP_DEG, -i * DESKEW_STEP_DEG]
    best_angle, best_score = 0.0, -1.0
    for angle in candidates:  # ordered by |angle|, strict > keeps the smallest on ties
        rotated = gray.rotate(angle, resample=Image.BILINEAR, fillcolor=255)
        rows = _pixels(rotated.resize((1, rotated.size[1]), Image.BOX))
        score = sum((a - b) ** 2 for a, b in zip(rows, rows[1:]))
        if score > best_score:
            best_angle, best_score = angle, score
    return best_angle


def enhance(image: Any) -> Tuple[Any, str]:
    """Light deskew then local contrast enhancement. Returns (image, method).

    method is "deskew+clahe-cv2" when OpenCV is available, otherwise
    "deskew+autocontrast" (a global contrast stretch, weaker than CLAHE).
    """
    from PIL import Image, ImageOps

    img = open_image(image).convert("RGB")
    angle = estimate_skew_degrees(img)
    if abs(angle) >= DESKEW_MIN_APPLY_DEG:
        img = img.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=(255, 255, 255))
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore

        lab = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)), "deskew+clahe-cv2"
    except ImportError:
        return ImageOps.autocontrast(img, cutoff=1), "deskew+autocontrast"


def crop_zone(
    image: Any,
    zone: str,
    pad: float,
    out_path: Optional[str] = None,
    enhance_fn: Optional[Callable[[Any], Tuple[Any, str]]] = None,
) -> Tuple[Any, Optional[str]]:
    """Crop a padded zone, enhance it, and save it as proof. Returns (crop, saved_path).

    `enhance_fn` defaults to `enhance`; tests may pass a stand-in.
    """
    img = open_image(image)
    width, height = img.size
    crop = img.crop(zone_box(width, height, zone, pad))
    crop, _method = (enhance_fn or enhance)(crop)
    saved = None
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        crop.save(out_path)
        saved = out_path
    return crop, saved
