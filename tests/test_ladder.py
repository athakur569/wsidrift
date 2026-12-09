"""The damage ladder is the TCGA study's, byte for byte (wsidrift.ladder; fixture from stainrob's apply_shift)."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from wsidrift.ladder import LEVELS, apply_dose, dose

FIXTURE = json.loads((Path(__file__).parent / "data" / "ladder_identity.json").read_text())


def test_levels_are_the_studys():
    assert {k: tuple(v) for k, v in FIXTURE["levels"].items()} == LEVELS
    assert dose("stain_batch_2") == ("stain_batch", 0.2213) and dose("blur_1") == ("blur", 1.1844)


def test_every_dose_is_byte_identical_to_the_studys():
    pytest.importorskip("cv2")
    pytest.importorskip("skimage")
    import cv2
    import skimage
    tiles = np.random.default_rng(FIXTURE["tile_seed"]).integers(
        0, 256, (FIXTURE["n_tiles"], FIXTURE["size"], FIXTURE["size"], 3), dtype=np.uint8)
    differ = []
    for fam, levels in LEVELS.items():
        for i, s in enumerate(levels):
            for j in range(FIXTURE["n_tiles"]):
                key = f"slide{j}_{64 * j}_{128 * j}"
                got = hashlib.sha256(apply_dose(tiles[j], fam, s, FIXTURE["shift_seed"], key).tobytes()).hexdigest()
                if got != FIXTURE["sha256"][f"{fam}_{i}|{key}"]:
                    differ.append((fam, i, j))
    if not differ:
        return
    versions = (cv2.__version__, skimage.__version__)
    if versions != (FIXTURE["opencv"], FIXTURE["scikit_image"]):
        # byte identity is defined for the study's versions; on others a difference is reported, not hidden
        pytest.xfail(f"{len(differ)} doses differ on OpenCV {versions[0]} and scikit-image {versions[1]} (the study "
                     f"used {FIXTURE['opencv']} and {FIXTURE['scikit_image']}); first: {differ[0]}")
    pytest.fail(f"{len(differ)} doses differ from the study's on its own versions; first: {differ[0]}")


def test_zero_strength_and_bad_input():
    t = np.zeros((8, 8, 3), np.uint8)
    assert np.array_equal(apply_dose(t, "blur", 0.0), t)
    with pytest.raises(ValueError):
        apply_dose(t, "smudge", 1.0)
    with pytest.raises(ValueError):
        apply_dose(t.astype(float), "blur", 1.0)
