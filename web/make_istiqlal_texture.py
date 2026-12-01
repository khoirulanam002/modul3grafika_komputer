"""make_istiqlal_texture.py -- bangun atlas tekstur Istiqlal (512x256 P6).

Atlas dua sel, masing-masing 256x256:
  kiri  (u 0.0-0.5): fasad depan  (masjid_istiqlal/images (2).jfif)  -> dinding
  kanan (u 0.5-1.0): foto udara  (masjid_istiqlal/istiqlal-...webp)  -> atap/kubah

Dipanggil manual sekali (atau saat foto berubah):
    python web/make_istiqlal_texture.py
Output: data/istiqlal_texture.ppm
"""
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ppm_io import write_ppm  # noqa: E402

SRC_FACADE = os.path.join("masjid_istiqlal", "images (2).jfif")
SRC_AERIAL = os.path.join("masjid_istiqlal",
                          "istiqlal-mosque-infront-monas-aerial-view-istiqlal-mosque-infront-monas-aerial-amazing-architecture-indonesia-aerial-163515920.webp")
OUT = os.path.join("data", "istiqlal_texture.ppm")
CELL = 256


def center_square(im):
    w, h = im.size
    s = min(w, h)
    l, t = (w - s) // 2, (h - s) // 2
    return im.crop((l, t, l + s, t + s))


def cell(path, box=None):
    im = Image.open(path).convert("RGB")
    if box is not None:
        im = im.crop(box)
    else:
        im = center_square(im)
    return np.asarray(im.resize((CELL, CELL), Image.LANCZOS), dtype=np.uint8)


def build():
    facade = cell(SRC_FACADE, box=(30, 165, 610, 290))
    roof = cell(SRC_AERIAL, box=(240, 280, 680, 500))
    atlas = np.concatenate([facade, roof], axis=1)
    write_ppm(OUT, atlas)
    print(f"[texture] atlas {atlas.shape[1]}x{atlas.shape[0]} -> {OUT}")


if __name__ == "__main__":
    build()
