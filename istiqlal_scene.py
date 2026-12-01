"""istiqlal_scene.py -- Render Masjid Istiqlal (model prosedural + tekstur foto).

Geometri dibuat oleh web/generate_istiqlal.py (satu-satunya sumber model).
File ini hanya memuat data/istiqlal.obj, lalu merender dengan pipeline
raster3d.render + objio + ppm_io, memakai data/istiqlal_texture.ppm.

Usage:
    python web/generate_istiqlal.py          # buat data/istiqlal.obj (manual)
    python istiqlal_scene.py
    python istiqlal_scene.py --width 512 --height 512 --regenerate

Output:
    out/istiqlal_render.ppm     -- hasil render bertekstur
    out/istiqlal_depth.ppm      -- depth map (grayscale)
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from transforms import rot_y, scale
from objio import load_obj
from ppm_io import read_ppm, write_ppm
import raster3d

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "web"))
from generate_istiqlal import build_istiqlal, box_uv, save_obj  # noqa: E402

OBJ_PATH = os.path.join("data", "istiqlal.obj")
TEX_PATH = os.path.join("data", "istiqlal_texture.ppm")


def make_or_load_model(obj_path=OBJ_PATH, force=False):
    """Generate model OBJ dengan UV jika belum ada (atau force=True), lalu load."""
    if force or not os.path.exists(obj_path):
        vertices, faces = build_istiqlal()
        pos, tris, uvs = box_uv(vertices, faces)
        save_obj(obj_path, pos, tris, uvs)
        print(f"[istiqlal] model dibuat: {obj_path}  "
              f"({len(pos)} verts, {len(tris)} tris)")
    return load_obj(obj_path)


def render_istiqlal(width=512, height=512, force_regen=False):
    mesh = make_or_load_model(force=force_regen)
    tex = read_ppm(TEX_PATH)

    os.makedirs("out", exist_ok=True)

    model_mat = rot_y(25) @ scale((0.22, 0.22, 0.22))

    img, depth, filled, culled = raster3d.render(
        mesh,
        w=width, h=height,
        tex_u8=tex,
        model=model_mat,
        eye=(2.0, 1.8, 3.0),
        center=(0.0, 0.85, 0.0),
        fovy=42.0,
        near=0.3, far=20.0,
        light_dir=(0.55, 0.80, 0.30),
        ambient=0.20,
        cull_back=False,
    )

    out_color = "out/istiqlal_render.ppm"
    out_depth = "out/istiqlal_depth.ppm"

    write_ppm(out_color, img)

    fin = np.isfinite(depth)
    if fin.any():
        d = depth.copy()
        d[~fin] = d[fin].max()
        d = (d - d.min()) / (d.max() - d.min() + 1e-12)
        d_u8 = (np.clip(1.0 - d, 0, 1) * 255).astype(np.uint8)
        write_ppm(out_depth, np.stack([d_u8, d_u8, d_u8], axis=-1))

    print(f"[istiqlal] render {width}x{height}: "
          f"{filled} fragments rasterized, {culled} tris culled")
    print(f"[istiqlal] model: {len(mesh.faces)} tris, {len(mesh.positions)} verts")
    print(f"[istiqlal] tekstur: {TEX_PATH} ({tex.shape[1]}x{tex.shape[0]})")
    print(f"[istiqlal] output -> {out_color}")
    print(f"[istiqlal] depth  -> {out_depth}")


def main():
    ap = argparse.ArgumentParser(
        description="Render Masjid Istiqlal bertekstur via pipeline raster3d")
    ap.add_argument("--width",  "-W", type=int, default=512)
    ap.add_argument("--height", "-H", type=int, default=512)
    ap.add_argument("--regenerate", action="store_true",
                    help="Paksa regenerasi data/istiqlal.obj meski sudah ada")
    args = ap.parse_args()

    render_istiqlal(args.width, args.height, force_regen=args.regenerate)


if __name__ == "__main__":
    main()
