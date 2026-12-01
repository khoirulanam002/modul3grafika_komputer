import os
import numpy as np


def make_box(center, size):
    """
    Membuat kotak 3D (box) dengan winding order CCW dilihat dari luar.
    center: (cx, cy, cz) pusat kotak
    size: (sx, sy, sz) lebar (X), tinggi (Y), kedalaman (Z)
    Return: (vertices, faces) dengan indeks face berbasis 0
    """
    cx, cy, cz = center
    sx, sy, sz = size
    hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0

    vertices = np.array([
        [cx - hx, cy - hy, cz + hz],  # 0: depan-bawah-kiri
        [cx + hx, cy - hy, cz + hz],  # 1: depan-bawah-kanan
        [cx + hx, cy + hy, cz + hz],  # 2: depan-atas-kanan
        [cx - hx, cy + hy, cz + hz],  # 3: depan-atas-kiri
        [cx - hx, cy - hy, cz - hz],  # 4: belakang-bawah-kiri
        [cx + hx, cy - hy, cz - hz],  # 5: belakang-bawah-kanan
        [cx + hx, cy + hy, cz - hz],  # 6: belakang-atas-kanan
        [cx - hx, cy + hy, cz - hz],  # 7: belakang-atas-kiri
    ], dtype=np.float64)

    # Semua segitiga disusun CCW dilihat dari luar (sistem tangan kanan: X=kanan, Y=atas, Z=depan)
    faces = np.array([
        # Depan (+Z)
        [0, 1, 2], [0, 2, 3],
        # Belakang (-Z)
        [5, 4, 7], [5, 7, 6],
        # Kanan (+X)
        [1, 5, 6], [1, 6, 2],
        # Kiri (-X)
        [4, 0, 3], [4, 3, 7],
        # Atas (+Y)
        [3, 2, 6], [3, 6, 7],
        # Bawah (-Y)
        [4, 5, 1], [4, 1, 0],
    ], dtype=np.int32)

    return vertices, faces


def make_cylinder(center_base, radius_bottom, height, segments=16, radius_top=None):
    """
    Membuat silinder atau frustum (silinder meruncing) dengan alas di center_base.
    center_base: (cx, y_base, cz)
    radius_bottom: jari-jari bawah
    height: tinggi silinder ke arah +Y
    segments: jumlah segmen keliling
    radius_top: jari-jari atas (default = radius_bottom)
    Semua face CCW dilihat dari luar.
    """
    if radius_top is None:
        radius_top = radius_bottom

    cx, y0, cz = center_base
    y1 = y0 + height

    # Menggunakan (cos(theta), -sin(theta)) agar kenaikan theta bergerak CCW dilihat dari +Y
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    bottom_ring = np.column_stack([
        cx + radius_bottom * cos_a,
        np.full(segments, y0),
        cz - radius_bottom * sin_a,
    ])
    top_ring = np.column_stack([
        cx + radius_top * cos_a,
        np.full(segments, y1),
        cz - radius_top * sin_a,
    ])
    bottom_center = np.array([[cx, y0, cz]], dtype=np.float64)
    top_center = np.array([[cx, y1, cz]], dtype=np.float64)

    vertices = np.vstack([bottom_ring, top_ring, bottom_center, top_center])
    idx_bot_center = 2 * segments
    idx_top_center = 2 * segments + 1

    faces = []
    for i in range(segments):
        nxt = (i + 1) % segments
        b0 = i
        b1 = nxt
        t0 = segments + i
        t1 = segments + nxt

        # Dinding samping (CCW dari luar)
        faces.append([b0, b1, t1])
        faces.append([b0, t1, t0])

        # Tutup atas (+Y, CCW dari atas)
        faces.append([idx_top_center, t0, t1])

        # Tutup bawah (-Y, CCW dari bawah)
        faces.append([idx_bot_center, b1, b0])

    return vertices, np.array(faces, dtype=np.int32)


def make_dome(center_base, radius, height=None, segments=24, rings=12):
    """
    Membuat kubah hemisfer dengan alas di center_base.
    center_base: (cx, y_base, cz)
    radius: jari-jari dasar kubah
    height: tinggi kubah (default = radius untuk hemisfer murni)
    segments: jumlah segmen keliling (longitude)
    rings: jumlah ring dari dasar hingga puncak (latitude)
    Semua face CCW dilihat dari luar.
    """
    if height is None:
        height = radius

    cx, y0, cz = center_base

    thetas = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    # Elevasi dari 0 (dasar) hingga sebelum pi/2 (puncak memakai 1 vertex apex)
    phis = np.linspace(0.0, np.pi / 2.0, rings + 1)[:-1]

    ring_verts = []
    for phi in phis:
        r_ring = radius * np.cos(phi)
        y_ring = y0 + height * np.sin(phi)
        ring = np.column_stack([
            cx + r_ring * cos_t,
            np.full(segments, y_ring),
            cz - r_ring * sin_t,
        ])
        ring_verts.append(ring)

    apex = np.array([[cx, y0 + height, cz]], dtype=np.float64)
    base_center = np.array([[cx, y0, cz]], dtype=np.float64)

    vertices = np.vstack(ring_verts + [apex, base_center])
    idx_apex = rings * segments
    idx_base_center = rings * segments + 1

    faces = []

    # Band quad antar ring (CCW dilihat dari luar)
    for r in range(rings - 1):
        row0 = r * segments
        row1 = (r + 1) * segments
        for i in range(segments):
            nxt = (i + 1) % segments
            v00 = row0 + i
            v01 = row0 + nxt
            v10 = row1 + i
            v11 = row1 + nxt
            faces.append([v00, v01, v11])
            faces.append([v00, v11, v10])

    # Segitiga penutup puncak ke apex (CCW dari luar)
    last_row = (rings - 1) * segments
    for i in range(segments):
        nxt = (i + 1) % segments
        faces.append([last_row + i, last_row + nxt, idx_apex])

    # Tutup alas bawah (-Y, CCW dari bawah)
    for i in range(segments):
        nxt = (i + 1) % segments
        faces.append([idx_base_center, nxt, i])

    return vertices, np.array(faces, dtype=np.int32)


def make_platform(center_xz, y_base, levels):
    """
    Membuat platform bertingkat (undakan makin ke atas makin kecil).
    center_xz: (cx, cz)
    y_base: elevasi Y awal
    levels: list tuple (width_x, depth_z, height_y) dari bawah ke atas
    Return: (vertices, faces, y_top)
    """
    cx, cz = center_xz
    all_verts = []
    all_faces = []
    vertex_offset = 0
    current_y = y_base

    for sx, sz, sy in levels:
        v, f = make_box(
            center=(cx, current_y + sy / 2.0, cz),
            size=(sx, sy, sz),
        )
        all_verts.append(v)
        all_faces.append(f + vertex_offset)
        vertex_offset += len(v)
        current_y += sy

    return np.vstack(all_verts), np.vstack(all_faces), current_y


def merge_parts(parts):
    """
    Menggabungkan seluruh list (vertices, faces) menjadi satu mesh utuh
    dengan offset indeks face otomatis (0-based).
    """
    all_verts = []
    all_faces = []
    offset = 0

    for verts, faces in parts:
        all_verts.append(verts)
        all_faces.append(faces + offset)
        offset += len(verts)

    return np.vstack(all_verts), np.vstack(all_faces)


def build_istiqlal():
    """
    Merakit seluruh bagian Masjid Istiqlal:
    - Berpusat di X=0, Z=0, dasar di Y=0
    - Lebar badan utama = 6.0 unit, tinggi total dengan menara = 8.0 unit
    """
    parts = []

    # -------------------------------------------------------------------------
    # 1. BADAN UTAMA + PILAR FASAD VERTIKAL KHAS ISTIQLAL
    # -------------------------------------------------------------------------
    main_w = 6.0   # lebar X = 6.0 unit
    main_d = 5.4   # kedalaman Z
    main_h = 2.05  # tinggi badan utama (rasio H/W ~ 0.34)

    parts.append(make_box(
        center=(0.0, main_h / 2.0, 0.0),
        size=(main_w, main_h, main_d),
    ))

    # Sirip/pilar vertikal pada keempat sisi fasad badan utama
    pillar_w = 0.09
    pillar_depth = 0.10
    for x_pos in np.linspace(-2.1, 2.1, 7):
        parts.append(make_box(
            (x_pos, main_h / 2.0, main_d / 2.0 + pillar_depth / 2.0),
            (pillar_w, main_h, pillar_depth),
        ))
        parts.append(make_box(
            (x_pos, main_h / 2.0, -(main_d / 2.0 + pillar_depth / 2.0)),
            (pillar_w, main_h, pillar_depth),
        ))

    for z_pos in np.linspace(-1.75, 1.75, 6):
        parts.append(make_box(
            (main_w / 2.0 + pillar_depth / 2.0, main_h / 2.0, z_pos),
            (pillar_depth, main_h, pillar_w),
        ))
        parts.append(make_box(
            (-(main_w / 2.0 + pillar_depth / 2.0), main_h / 2.0, z_pos),
            (pillar_depth, main_h, pillar_w),
        ))

    # -------------------------------------------------------------------------
    # 2. ATAP DATAR (slab lebar overhang di sekeliling kubah)
    # -------------------------------------------------------------------------
    roof_h = 0.15
    roof_w = 6.50
    roof_d = 5.90
    y_roof_base = main_h
    parts.append(make_box(
        center=(0.0, y_roof_base + roof_h / 2.0, 0.0),
        size=(roof_w, roof_h, roof_d),
    ))
    y_roof_top = y_roof_base + roof_h  # Y = 2.20

    # -------------------------------------------------------------------------
    # 3. PLATFORM BERTINGKAT (3 undakan makin ke atas makin kecil + cincin kubah)
    # -------------------------------------------------------------------------
    platform_levels = [
        (4.80, 4.40, 0.24),  # Undakan 1
        (3.85, 3.65, 0.18),  # Undakan 2
        (3.25, 3.25, 0.14),  # Undakan 3
    ]
    plat_v, plat_f, y_plat_top = make_platform(
        center_xz=(0.0, 0.0),
        y_base=y_roof_top,
        levels=platform_levels,
    )
    parts.append((plat_v, plat_f))

    # Cincin dudukan melingkar tepat di pangkal kubah utama
    collar_h = 0.12
    dome_radius = 1.48
    parts.append(make_cylinder(
        center_base=(0.0, y_plat_top, 0.0),
        radius_bottom=dome_radius + 0.06,
        radius_top=dome_radius + 0.04,
        height=collar_h,
        segments=24,
    ))
    y_dome_base = y_plat_top + collar_h  # Y = 2.88

    # -------------------------------------------------------------------------
    # 4. KUBAH UTAMA (24 segmen x 12 ring + tiang mustaka di puncak)
    # -------------------------------------------------------------------------
    dome_height = 1.52
    parts.append(make_dome(
        center_base=(0.0, y_dome_base, 0.0),
        radius=dome_radius,
        height=dome_height,
        segments=48,
        rings=24,
    ))
    y_dome_top = y_dome_base + dome_height  # Y = 4.40

    # Tiang mustaka ramping di puncak kubah utama
    parts.append(make_cylinder(
        center_base=(0.0, y_dome_top - 0.02, 0.0),
        radius_bottom=0.04,
        radius_top=0.012,
        height=0.85,
        segments=8,
    ))

    # -------------------------------------------------------------------------
    # 5. EMPAT MENARA SUDUT (silinder + kubah kecil 12 segmen x 6 ring)
    #    Tinggi di atas atap = 1.32 = 60% tinggi kubah di atas atap (2.20)
    # -------------------------------------------------------------------------
    corner_x = main_w / 2.0 - 0.15  # 2.85
    corner_z = main_d / 2.0 - 0.15  # 2.55
    corner_r = 0.28
    corner_shaft_h = 3.22
    corner_dome_r = 0.28
    corner_dome_h = 0.30  # puncak di Y = 3.52

    corner_positions = [
        (-corner_x, -corner_z),
        ( corner_x, -corner_z),
        ( corner_x,  corner_z),
        (-corner_x,  corner_z),
    ]

    for cx, cz in corner_positions:
        # Batang silinder menara sudut
        parts.append(make_cylinder(
            center_base=(cx, 0.0, cz),
            radius_bottom=corner_r,
            radius_top=corner_r * 0.94,
            height=corner_shaft_h,
            segments=12,
        ))
        # Cincin balkon kecil di bawah kubah sudut
        parts.append(make_cylinder(
            center_base=(cx, corner_shaft_h - 0.10, cz),
            radius_bottom=corner_r * 1.15,
            radius_top=corner_r * 1.15,
            height=0.10,
            segments=12,
        ))
        # Kubah kecil 12 segmen x 6 ring
        parts.append(make_dome(
            center_base=(cx, corner_shaft_h, cz),
            radius=corner_dome_r,
            height=corner_dome_h,
            segments=12,
            rings=6,
        ))

    # -------------------------------------------------------------------------
    # 6. MENARA UTAMA (1 menara tinggi & ramping di sisi kiri, total Y = 8.0)
    # -------------------------------------------------------------------------
    minaret_x = -3.75
    minaret_z = -1.65

    # Pedestal dasar
    ped_h = 0.45
    parts.append(make_box(
        center=(minaret_x, ped_h / 2.0, minaret_z),
        size=(0.76, ped_h, 0.76),
    ))

    # Batang silinder utama yang tinggi dan sedikit meruncing ke atas
    shaft_h = 5.25  # Y = 0.45 -> 5.70
    parts.append(make_cylinder(
        center_base=(minaret_x, ped_h, minaret_z),
        radius_bottom=0.28,
        radius_top=0.21,
        height=shaft_h,
        segments=16,
    ))

    # Cincin balkon puncak beton
    balcony_y = ped_h + shaft_h  # Y = 5.70
    balcony_h = 0.22
    parts.append(make_cylinder(
        center_base=(minaret_x, balcony_y, minaret_z),
        radius_bottom=0.33,
        radius_top=0.35,
        height=balcony_h,
        segments=16,
    ))

    # Puncak baja meruncing tinggi tepat hingga Y = 8.00
    spire_base_y = balcony_y + balcony_h  # Y = 5.92
    minaret_spire_h = 8.00 - spire_base_y  # 2.08
    parts.append(make_cylinder(
        center_base=(minaret_x, spire_base_y, minaret_z),
        radius_bottom=0.14,
        radius_top=0.015,
        height=minaret_spire_h,
        segments=16,
    ))

    return merge_parts(parts)


BODY_TOP_Y = 2.1


def box_uv(vertices, faces):
    """UV untuk atlas tiga sel (lihat make_istiqlal_texture.py).
    Dinding badan utama (y <= BODY_TOP_Y, normal X/Z) -> sel fasad, proyeksi z-y / x-y.
    Atap dan platform (normal Y) -> sel udara, proyeksi x-z.
    Sisa (menara, kubah, kolom di atas badan) -> sel solid putih-abu.
    Tiap segitiga diberi vertex sendiri agar UV tidak saling tarik.
    Mengembalikan (positions, faces, uvs) dengan indeks 0-based."""
    tri = vertices[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    axis = np.argmax(np.abs(n), axis=1)
    cy = tri[:, :, 1].mean(axis=1)
    body = (cy <= BODY_TOP_Y) & (axis != 1)
    roof = axis == 1
    solid = ~(body | roof)
    all_uv = np.zeros((len(faces), 3, 2))
    for sel, (ua, va), (u0, u1) in [
        (body & (axis == 0), (2, 1), (0.0, 1 / 3)),
        (body & (axis == 2), (0, 1), (0.0, 1 / 3)),
        (roof, (0, 2), (1 / 3, 2 / 3)),
    ]:
        if not sel.any():
            continue
        uv = tri[sel][:, :, [ua, va]]
        lo = vertices[:, [ua, va]].min(axis=0)
        hi = vertices[:, [ua, va]].max(axis=0)
        norm = (uv - lo) / (hi - lo + 1e-12)
        norm[:, :, 0] = u0 + norm[:, :, 0] * (u1 - u0)
        all_uv[sel] = norm
    all_uv[solid] = np.array([5 / 6, 0.5])
    new_pos = tri.reshape(-1, 3)
    new_uv = all_uv.reshape(-1, 2)
    new_faces = np.arange(len(new_pos)).reshape(-1, 3)
    return new_pos, new_faces, new_uv


def save_obj(filepath, vertices, faces, uvs=None):
    """Menyimpan mesh ke file Wavefront OBJ (v, vt, f; 1-based).
    Jika uvs (per vertex, sejajar dengan vertices) diberikan, setiap face memakai
    indeks vt yang sama dengan indeks vertex."""
    out_dir = os.path.dirname(filepath)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write("# Masjid Istiqlal - generated\n")
        for v in vertices:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        if uvs is not None:
            for t in uvs:
                f.write(f"vt {t[0]:.6f} {t[1]:.6f}\n")
        for face in faces:
            a, b, c = face[0] + 1, face[1] + 1, face[2] + 1
            if uvs is not None:
                f.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")
            else:
                f.write(f"f {a} {b} {c}\n")


if __name__ == "__main__":
    output_path = os.path.join("data", "istiqlal.obj")
    vertices, faces = build_istiqlal()
    pos, tris, uvs = box_uv(vertices, faces)
    save_obj(output_path, pos, tris, uvs)

    print(f"Jumlah vertex : {len(vertices)}")
    print(f"Jumlah face   : {len(faces)}")
    print(f"File tersimpan: {output_path}")