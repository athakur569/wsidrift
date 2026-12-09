"""The damage ladder: graded synthetic damage for a laboratory's qualification (wsidrift 0.3.0).

A laboratory qualifies a monitor by applying known damage to its own verification slides and checking that the monitor
alarms on the harmful kinds and stays quiet on the harmless ones (``wsidrift.alarm``). This module produces that
damage. It is a port of the TCGA study's dose code (stainrob ``stain_benchmark.data.shifts.apply_shift``): the same
families, strengths, parameters and random-number handling, so a laboratory's ladder is the study's. A test checks the
output byte for byte against the study's function on fixed tiles for every family and strength; byte identity holds
with the study's library versions (OpenCV 4.9.0, scikit-image 0.22.0), and other versions may differ in the last bit
of a JPEG or colour conversion.

    blur         out-of-focus: Gaussian blur, sigma = strength (pixels)
    striping     scanner striping: alternate 16-px bands darkened by ``strength``
    clipped      missing or clipped tissue: a ``strength`` fraction of the tile blanked to glass
    jpeg         compression: JPEG quality = 100 - strength
    stain        stain intensity and colour: haematoxylin and eosin amounts scaled by 1 ± strength, a random
                 direction per tile, in HED space
    stain_batch  consistent over-staining: haematoxylin and eosin both scaled by 1 + strength for every tile

Every dose is deterministic given (tile, family, strength, seed, key); the study used seed 0 and the tile id
(``<slide id>_<x>_<y>``) as the key. Needs the optional extra: ``pip install wsidrift[ladder]`` (opencv-python-headless
and scikit-image).
"""

from __future__ import annotations

import zlib

import numpy as np

FAMILIES = ("blur", "striping", "clipped", "jpeg", "stain", "stain_batch")
GLASS = 240                 # RGB value of blanked (missing) tissue, close to slide background
STRIPE_PX = 16              # band height for striping

# The study's committed strengths (stainrob configs/shift_doses_camelyon17.json and its post hoc stain_batch table,
# shift seed 0); a dose is named <family>_<index>, e.g. blur_1 = Gaussian sigma 1.1844 px.
LEVELS = {
    "blur": (0.6674, 1.1844, 1.8755, 2.7992, 4.196),
    "striping": (0.0639, 0.1271, 0.1895, 0.2512, 0.3116, 0.4586, 0.5984, 0.7291, 0.8493),
    "clipped": (0.041, 0.0801, 0.123, 0.1621, 0.2051, 0.3066, 0.4082, 0.6152, 0.8223),
    "jpeg": (1.0, 23.0, 73.0, 88.0, 93.0, 95.0, 96.0),
    "stain": (0.1465, 0.3102, 0.4704, 0.6276, 0.7815, 0.9317),
    "stain_batch": (0.0645, 0.1409, 0.2213, 0.3064, 0.3966, 0.4925),
}
SEED = 0


def dose(name: str) -> tuple[str, float]:
    """(family, strength) of a named dose, e.g. 'stain_batch_2' -> ('stain_batch', 0.2213). ValueError for a name
    that is not a family and a level index the family has."""
    family, _, index = str(name).rpartition("_")
    if family not in LEVELS:
        raise ValueError(f"unknown dose {name!r}; a dose is a family and a level, e.g. 'blur_3'; families: {FAMILIES}")
    if not index.isdigit() or int(index) >= len(LEVELS[family]):
        raise ValueError(f"unknown dose {name!r}: {family} has levels 0 to {len(LEVELS[family]) - 1}")
    return family, LEVELS[family][int(index)]


def _rng(seed: int, key: str) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(key.encode())])


def apply_dose(img: np.ndarray, family: str, strength: float, seed: int = SEED, key: str = "") -> np.ndarray:
    """Return a damaged copy of an RGB uint8 tile. ``key`` (the tile id) makes the per-tile random choices (stripe
    phase, clipped edge, stain direction) reproducible."""
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; choose from {FAMILIES}")
    if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("expected an RGB uint8 image (H, W, 3)")
    if strength <= 0:
        return img.copy()
    rng = _rng(seed, f"{family}|{key}")
    h, w = img.shape[:2]

    if family == "blur":
        import cv2
        return cv2.GaussianBlur(img, (0, 0), sigmaX=float(strength), borderType=cv2.BORDER_REFLECT)

    if family == "striping":
        phase = int(rng.integers(0, 2))
        bands = ((np.arange(h) // STRIPE_PX) + phase) % 2 == 1
        out = img.astype(np.float32)
        out[bands] *= 1.0 - min(float(strength), 1.0)
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)

    if family == "clipped":
        frac = min(float(strength), 1.0)
        out = img.copy()
        edge = int(rng.integers(0, 4))
        n_rows, n_cols = int(round(frac * h)), int(round(frac * w))
        if edge == 0:
            out[:n_rows] = GLASS
        elif edge == 1:
            out[h - n_rows:] = GLASS
        elif edge == 2:
            out[:, :n_cols] = GLASS
        else:
            out[:, w - n_cols:] = GLASS
        return out

    if family == "jpeg":
        import cv2
        quality = int(np.clip(round(100 - strength), 1, 100))
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    from skimage.color import hed2rgb, rgb2hed
    u = np.ones(2) if family == "stain_batch" else rng.uniform(-1.0, 1.0, size=2)
    hed = rgb2hed(img)
    hed[..., 0] *= max(1.0 + strength * u[0], 0.0)
    hed[..., 1] *= max(1.0 + strength * u[1], 0.0)
    return np.clip(np.rint(hed2rgb(hed) * 255), 0, 255).astype(np.uint8)
