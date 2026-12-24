#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_swordfish.py
Automated Blender 5.x / 4.x Python pipeline to build, rig, weight-paint,
animate (4 NLA looping actions), export (.blend + .glb), render previews
(preview_swordfish.png + preview_rig_test.png), and print full QA report for:
    Asset: SK_Swordfish_BowTie (Cá Kiếm Đeo Nơ / Stylized Swordfish with Bow Tie)
"""

import os
import math
import json
import struct
import bpy
import bmesh
from mathutils import Vector, Matrix


# ==============================================================================
# 0. PATHS & CONSTANTS
# ==============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
BLEND_PATH = os.path.join(SCRIPT_DIR, "swordfish_rigged.blend")
GLB_PATH = os.path.join(SCRIPT_DIR, "swordfish_rigged.glb")
PREVIEW_MAIN_PATH = os.path.join(SCRIPT_DIR, "preview_swordfish.png")
PREVIEW_RIG_PATH = os.path.join(SCRIPT_DIR, "preview_rig_test.png")

FPS = 30

# Exact HEX Color Palette from Spec Section 2
PALETTE_HEX = {
    "MAT_Dorsal_Purple":    "#6E1AF0",  # Upper bill, upper body, vertical caudal fin
    "MAT_Belly_SkyBlue":    "#7ADBF9",  # Lower bill, jaw, throat, belly flanks, lower peduncle
    "MAT_Ventral_IceBlue":  "#D4F3FC",  # Central flat/oval belly patch (bottom view)
    "MAT_Fin_SoftLavender": "#D28FF6",  # Main dorsal, secondary dorsal, 2 pectoral fins
    "MAT_BowTie_Indigo":    "#261754",  # Bow tie wings + center knot
    "MAT_Eye_WhiteSclera":  "#FFFFFF",  # Outer ring of eyes
    "MAT_Eye_BlackPupil":   "#141226",  # Inner pupil of eyes
}

MATERIAL_ORDER = [
    "MAT_Dorsal_Purple",
    "MAT_Belly_SkyBlue",
    "MAT_Ventral_IceBlue",
    "MAT_Fin_SoftLavender",
    "MAT_BowTie_Indigo",
    "MAT_Eye_WhiteSclera",
    "MAT_Eye_BlackPupil",
]


# ==============================================================================
# 1. COLOR, SCENE & MATERIAL UTILITIES
# ==============================================================================
def srgb_channel_to_linear(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear_rgba(hex_str: str, alpha: float = 1.0):
    h = hex_str.lstrip("#")
    r = srgb_channel_to_linear(int(h[0:2], 16) / 255.0)
    g = srgb_channel_to_linear(int(h[2:4], 16) / 255.0)
    b = srgb_channel_to_linear(int(h[4:6], 16) / 255.0)
    return (r, g, b, alpha)


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if abs(edge1 - edge0) < 1e-9:
        return 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def reset_scene():
    """Clear all objects, meshes, armatures, actions, materials, lights, cameras."""
    bpy.ops.wm.read_factory_settings(use_empty=True)

    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 1.0
    scene.render.fps = FPS

    # View Transform = Standard (critical for exact unshifted HEX colors)
    try:
        scene.view_settings.display_device = 'sRGB'
    except Exception:
        pass
    try:
        scene.view_settings.view_transform = 'Standard'
    except Exception:
        pass
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0


def create_materials():
    """
    Create the 7 stylized solid-color materials:
    Principled BSDF with Roughness=0.90, Metallic=0.00, Specular IOR Level=0.0,
    Backface Culling enabled (Double-Sided OFF).
    """
    mats = {}
    for mat_name in MATERIAL_ORDER:
        hex_code = PALETTE_HEX[mat_name]
        lin_rgba = hex_to_linear_rgba(hex_code, 1.0)

        mat = bpy.data.materials.new(name=mat_name)
        if not mat.use_nodes:
            mat.use_nodes = True

        mat.use_backface_culling = True
        if hasattr(mat, "use_backface_culling_shadow"):
            mat.use_backface_culling_shadow = True

        mat.diffuse_color = lin_rgba
        mat.roughness = 0.90
        mat.metallic = 0.00

        nt = mat.node_tree
        nt.nodes.clear()
        out_node = nt.nodes.new(type="ShaderNodeOutputMaterial")
        out_node.location = (300, 0)

        bsdf = nt.nodes.new(type="ShaderNodeBsdfPrincipled")
        bsdf.location = (0, 0)
        bsdf.inputs["Base Color"].default_value = lin_rgba
        bsdf.inputs["Roughness"].default_value = 0.90
        bsdf.inputs["Metallic"].default_value = 0.00
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.0
        elif "Specular" in bsdf.inputs:
            bsdf.inputs["Specular"].default_value = 0.0

        nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
        mats[mat_name] = mat

    return mats


# ==============================================================================
# 2. WATERTIGHT HALF-MESH GEOMETRY BUILDERS (X >= 0 + MIRROR CLIPPING)
# ==============================================================================
def add_mirror_and_apply(obj, weld_thresh=0.0001):
    """Apply Mirror Modifier along X=0 with Clipping enabled."""
    bpy.context.view_layer.objects.active = obj
    mod = obj.modifiers.new(name="Mirror_X", type='MIRROR')
    mod.use_axis[0] = True
    mod.use_axis[1] = False
    mod.use_axis[2] = False
    mod.use_clip = True
    mod.use_mirror_merge = True
    mod.merge_threshold = weld_thresh
    bpy.ops.object.modifier_apply(modifier=mod.name)


def build_body_and_rostrum(materials):
    """
    Build 100% pure-quad watertight half-mesh (X >= 0) for Body + Sword Bill (Rostrum):
      - Quad-capped rostrum tip at Y_bl = -0.675 m (8 mm x 6 mm rounded tip, 9 bill loops)
      - Smooth forehead blend + crisp stylized lower-jaw overhang notch behind bill root
      - Aerodynamic plump head/chest (max body width = 0.220 m) tapering to narrow peduncle
      - Exact longitudinal edge loop separating Dorsal Purple (#6E1AF0) & Belly Sky Blue (#7ADBF9)
      - Smooth elliptical ventral contour separating Ventral Ice Blue (#D4F3FC) on underside
    """
    # Columns: (y_bl, half_width_x, z_top, z_bot, z_split)
    stations = [
        # --- Sword Bill (Rostrum): Y_bl = -0.675 .. -0.255 (9 clean edge loops) ---
        (-0.672, 0.0040,  0.0030, -0.0030,  0.0000),
        (-0.635, 0.0068,  0.0048, -0.0045,  0.0001),
        (-0.585, 0.0104,  0.0074, -0.0066,  0.0003),
        (-0.530, 0.0142,  0.0102, -0.0089,  0.0006),
        (-0.470, 0.0182,  0.0132, -0.0112,  0.0010),
        (-0.410, 0.0222,  0.0165, -0.0136,  0.0016),
        (-0.350, 0.0262,  0.0205, -0.0158,  0.0024),
        (-0.295, 0.0310,  0.0268, -0.0175,  0.0036),
        (-0.255, 0.0395,  0.0370, -0.0188,  0.0055),  # Smooth sleek forehead blend at bill root
        # --- Head & Stylized Lower-Jaw Notch (matching anh1.jpg & anh2.jpg) ---
        (-0.232, 0.0545,  0.0510, -0.0235,  0.0088),  # Mouth corner tuck (recessed inward below)
        (-0.215, 0.0685,  0.0640, -0.0430,  0.0125),  # Pointed lower-jaw lip overhang
        (-0.190, 0.0820,  0.0778, -0.0615,  0.0168),
        (-0.165, 0.0930,  0.0895, -0.0745,  0.0205),  # Eye station (X_skin ~ 0.093 at Z=+0.025)
        (-0.125, 0.1040,  0.1030, -0.0865,  0.0245),  # Throat station (bow tie hangs cleanly below -0.0865)
        (-0.075, 0.1095,  0.1125, -0.0965,  0.0285),  # Pectoral root / plump chest
        (-0.020, 0.1100,  0.1165, -0.0995,  0.0310),  # Max body diameter (width = 0.220 m)
        # --- Mid-Body & Taper to Caudal Peduncle ---
        ( 0.045, 0.1055,  0.1135, -0.0965,  0.0315),
        ( 0.115, 0.0955,  0.1045, -0.0880,  0.0295),
        ( 0.185, 0.0810,  0.0910, -0.0755,  0.0265),
        ( 0.255, 0.0640,  0.0750, -0.0605,  0.0225),
        ( 0.325, 0.0465,  0.0580, -0.0455,  0.0180),
        ( 0.385, 0.0320,  0.0430, -0.0335,  0.0138),  # Secondary dorsal finlet station
        ( 0.435, 0.0215,  0.0305, -0.0240,  0.0100),
        ( 0.475, 0.0145,  0.0220, -0.0180,  0.0070),  # Caudal peduncle / tail root
        ( 0.486, 0.0095,  0.0150, -0.0125,  0.0050),  # Embedded rear peduncle cap ring
    ]

    bm = bmesh.new()
    rings = []
    n_half = 10  # 20 quads full circumference; j=5 is exact purple/blue longitudinal split!

    V_Y_START = -0.100
    V_Y_END = 0.355

    for idx, (y_base, hw, z_top, z_bot, z_split) in enumerate(stations):
        ring_verts = []
        for j in range(n_half + 1):
            theta = (j / n_half) * math.pi
            sin_t = math.sin(theta)
            cos_t = math.cos(theta)

            if j <= 5:
                u = cos_t
                z = z_split + (z_top - z_split) * (u ** 0.94)
            else:
                d = -cos_t
                z = z_split - (z_split - z_bot) * (d ** 0.94)

            x = hw * sin_t

            # Stylized lower-jaw notch at stations idx=9 (mouth corner recess) & idx=10 (pointed chin lip)
            y = y_base
            if idx == 9 and j >= 6:
                notch_w = ((j - 5) / 5.0) ** 1.15
                y = y_base + 0.034 * notch_w
            elif idx == 10 and j >= 7:
                chin_w = ((j - 6) / 4.0) ** 1.15
                y = y_base - 0.026 * chin_w

            # Smooth oval shaping for the Ventral Ice Blue border loop (j = 8, 9) on belly underside
            if V_Y_START <= y_base <= V_Y_END and j in (8, 9):
                tau = (y_base - V_Y_START) / (V_Y_END - V_Y_START)
                oval_factor = math.sin(math.pi * max(0.02, min(0.98, tau))) ** 0.72
                target_border_x = min(hw * 0.62, 0.056 * oval_factor)
                if j == 8:
                    x = lerp(x, target_border_x, 0.85)
                elif j == 9:
                    x = lerp(x, target_border_x * 0.52, 0.85)

            if j == 0 or j == n_half:
                x = 0.0

            ring_verts.append(bm.verts.new((x, y, z)))
        rings.append(ring_verts)

    bm.verts.ensure_lookup_table()

    for i in range(len(rings) - 1):
        r0 = rings[i]
        r1 = rings[i + 1]
        y_mid = 0.5 * (stations[i][0] + stations[i + 1][0])
        in_ventral_oval = (-0.088 <= y_mid <= 0.340)

        for j in range(n_half):
            f = bm.faces.new((r0[j], r0[j + 1], r1[j + 1], r1[j]))
            if j < 5:
                f.material_index = 0  # MAT_Dorsal_Purple
            else:
                if in_ventral_oval and j >= 8:
                    f.material_index = 2  # MAT_Ventral_IceBlue
                else:
                    f.material_index = 1  # MAT_Belly_SkyBlue

    # Pure-Quad Rounded Front Cap on Rostrum Tip (Y_bl = -0.675 m)
    r_front = rings[0]
    cap_front = [
        bm.verts.new((0.0000, -0.6750, 0.0000)),
        bm.verts.new((0.0013, -0.6749, 0.0000)),
        bm.verts.new((0.0025, -0.6746, 0.0000)),
        bm.verts.new((0.0034, -0.6741, 0.0000)),
    ]
    for quad_v in [
        (cap_front[0], cap_front[1], r_front[1], r_front[0]),
        (cap_front[1], cap_front[2], r_front[2], r_front[1]),
        (cap_front[2], cap_front[3], r_front[3], r_front[2]),
        (cap_front[3], r_front[5],   r_front[4], r_front[3]),
    ]:
        f = bm.faces.new(quad_v)
        f.material_index = 0

    for quad_v in [
        (r_front[10], r_front[9], cap_front[1], cap_front[0]),
        (r_front[9],  r_front[8], cap_front[2], cap_front[1]),
        (r_front[8],  r_front[7], cap_front[3], cap_front[2]),
        (r_front[7],  r_front[6], r_front[5],   cap_front[3]),
    ]:
        f = bm.faces.new(quad_v)
        f.material_index = 1

    # Pure-Quad Rear Cap on Peduncle Tip (Y_bl = +0.490 m, embedded inside tail root)
    r_back = rings[-1]
    z_sp_b = stations[-1][4]
    cap_back = [
        bm.verts.new((0.0000, 0.4900, z_sp_b)),
        bm.verts.new((0.0028, 0.4898, z_sp_b)),
        bm.verts.new((0.0055, 0.4894, z_sp_b)),
        bm.verts.new((0.0078, 0.4886, z_sp_b)),
    ]
    for quad_v in [
        (r_back[0], r_back[1], cap_back[1], cap_back[0]),
        (r_back[1], r_back[2], cap_back[2], cap_back[1]),
        (r_back[2], r_back[3], cap_back[3], cap_back[2]),
        (r_back[3], r_back[4], r_back[5],   cap_back[3]),
    ]:
        f = bm.faces.new(quad_v)
        f.material_index = 0

    for quad_v in [
        (cap_back[0], cap_back[1], r_back[9], r_back[10]),
        (cap_back[1], cap_back[2], r_back[8], r_back[9]),
        (cap_back[2], cap_back[3], r_back[7], r_back[8]),
        (cap_back[3], r_back[5],   r_back[6], r_back[7]),
    ]:
        f = bm.faces.new(quad_v)
        f.material_index = 1

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new("Mesh_Body_Rostrum")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("Part_Body_Rostrum", mesh)
    bpy.context.collection.objects.link(obj)
    for m_name in MATERIAL_ORDER:
        obj.data.materials.append(materials[m_name])

    add_mirror_and_apply(obj, weld_thresh=0.0001)
    return obj


def build_midline_solid_fin(name, grid_yz_x, mat_idx, materials):
    """
    Construct a 100% pure-quad, closed watertight 2-sided thick midline fin
    symmetric across X=0 via Mirror Clipping.
    """
    nv = len(grid_yz_x)
    nu = len(grid_yz_x[0])
    bm = bmesh.new()

    side_verts = [[None] * nu for _ in range(nv)]
    for iv in range(nv):
        for iu in range(nu):
            y, z, hx = grid_yz_x[iv][iu]
            y_in, z_in = y, z
            if iu == 0 and nu > 1:
                y_in = lerp(y, grid_yz_x[iv][1][0], 0.16)
                z_in = lerp(z, grid_yz_x[iv][1][1], 0.16)
            elif iu == nu - 1 and nu > 1:
                y_in = lerp(y, grid_yz_x[iv][nu - 2][0], 0.16)
                z_in = lerp(z, grid_yz_x[iv][nu - 2][1], 0.16)
            if iv == 0 and nv > 1:
                y_in = lerp(y_in, grid_yz_x[1][iu][0], 0.16)
                z_in = lerp(z_in, grid_yz_x[1][iu][1], 0.16)
            elif iv == nv - 1 and nv > 1:
                y_in = lerp(y_in, grid_yz_x[nv - 2][iu][0], 0.16)
                z_in = lerp(z_in, grid_yz_x[nv - 2][iu][1], 0.16)

            side_verts[iv][iu] = bm.verts.new((hx, y_in, z_in))

    for iv in range(nv - 1):
        for iu in range(nu - 1):
            f = bm.faces.new((
                side_verts[iv][iu],
                side_verts[iv][iu + 1],
                side_verts[iv + 1][iu + 1],
                side_verts[iv + 1][iu],
            ))
            f.material_index = mat_idx

    perim_indices = []
    for iu in range(nu - 1):
        perim_indices.append((0, iu))
    for iv in range(nv - 1):
        perim_indices.append((iv, nu - 1))
    for iu in range(nu - 1, 0, -1):
        perim_indices.append((nv - 1, iu))
    for iv in range(nv - 1, 0, -1):
        perim_indices.append((iv, 0))

    mid_ring = []
    center_ring = []
    for (iv, iu) in perim_indices:
        y_exact, z_exact, hx = grid_yz_x[iv][iu]
        sv = side_verts[iv][iu]
        y_mid = lerp(sv.co.y, y_exact, 0.68)
        z_mid = lerp(sv.co.z, z_exact, 0.68)
        mid_ring.append(bm.verts.new((hx * 0.62, y_mid, z_mid)))
        center_ring.append(bm.verts.new((0.0, y_exact, z_exact)))

    m = len(perim_indices)
    for k in range(m):
        kn = (k + 1) % m
        sv0 = side_verts[perim_indices[k][0]][perim_indices[k][1]]
        sv1 = side_verts[perim_indices[kn][0]][perim_indices[kn][1]]
        f1 = bm.faces.new((sv0, sv1, mid_ring[kn], mid_ring[k]))
        f2 = bm.faces.new((mid_ring[k], mid_ring[kn], center_ring[kn], center_ring[k]))
        f1.material_index = mat_idx
        f2.material_index = mat_idx

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new(f"Mesh_{name}")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    for m_name in MATERIAL_ORDER:
        obj.data.materials.append(materials[m_name])

    add_mirror_and_apply(obj, weld_thresh=0.0001)
    return obj


def build_caudal_fin(materials):
    """
    Vertical Forked Caudal Fin (MAT_Dorsal_Purple = 0):
      - Strictly vertical along X = 0, span Z_bl: -0.200 m to +0.200 m
      - Root embedded at Y_bl = +0.456 m inside caudal peduncle; lobe tips reach exact Y_bl = +0.675 m
      - Full thickness ~0.018 m at root tapering to ~0.008 m at rim
    """
    nv = 15
    nu = 4
    grid = []
    for iv in range(nv):
        s = -1.0 + 2.0 * (iv / (nv - 1))
        a = abs(s)
        z_lead = 0.194 * math.copysign(a ** 0.92, s)
        z_trail = 0.200 * math.copysign(a ** 0.88, s)

        y_lead = 0.456 + 0.206 * (a ** 1.55)
        y_trail = 0.546 + 0.129 * (a ** 1.32)

        row = []
        for iu in range(nu):
            u = iu / (nu - 1)
            y = lerp(y_lead, y_trail, u)
            z = lerp(z_lead, z_trail, u)
            if iv == 0:
                z = -0.200 + 0.004 * (1.0 - u)
            elif iv == nv - 1:
                z = 0.200 - 0.004 * (1.0 - u)
            if a > 0.98 and iu == nu - 1:
                y = 0.6750

            airfoil = 1.0 - 0.38 * abs(2.0 * u - 0.7)
            hx = lerp(0.0090, 0.0040, 0.55 * a + 0.45 * u) * airfoil
            row.append((y, z, max(0.0038, hx)))
        grid.append(row)

    return build_midline_solid_fin("Part_Caudal_Fin", grid, 0, materials)


def build_main_dorsal_fin(materials):
    """
    Main Dorsal Fin (MAT_Fin_SoftLavender = 3):
      - Base embedded ~0.020 m inside dorsal ridge (Z_bl = +0.094 m)
      - Base Y_bl: -0.082 m -> +0.092 m
      - Swept-back curved falcate peak reaching exact Z_bl = +0.280 m (matching anh1.jpg & anh2.jpg)
    """
    nv = 8
    nu = 4
    grid = []
    for iv in range(nv):
        v = iv / (nv - 1)
        z = lerp(0.094, 0.280, math.sin(v * math.pi * 0.5) ** 0.88)
        y_lead = -0.082 + 0.150 * (v ** 1.48)
        y_trail = 0.092 - 0.030 * math.sin(v * math.pi * 0.82) + 0.008 * (v ** 2.2)
        if iv == nv - 1:
            z = 0.2800
            y_trail = y_lead + 0.018

        row = []
        for iu in range(nu):
            u = iu / (nu - 1)
            y = lerp(y_lead, y_trail, u)
            z_pt = z - (0.004 * u if iv == nv - 1 else 0.0)
            if iv == nv - 1 and iu == 1:
                z_pt = 0.2800
            hx = lerp(0.0100, 0.0035, 0.45 * v + 0.55 * u)
            row.append((y, z_pt, max(0.0035, hx)))
        grid.append(row)

    return build_midline_solid_fin("Part_Dorsal_Main", grid, 3, materials)


def build_secondary_dorsal_fin(materials):
    """
    Secondary Dorsal Finlet (MAT_Fin_SoftLavender = 3):
      - Base along Y_bl: +0.348 m -> +0.412 m, embedded ~0.015 m inside dorsal ridge
      - Protrudes ~0.032 m above dorsal ridge (~0.045 -> apex Z_bl = +0.078 m)
    """
    nv = 4
    nu = 3
    grid = []
    for iv in range(nv):
        v = iv / (nv - 1)
        z = lerp(0.030, 0.078, v)
        y_lead = lerp(0.348, 0.392, v ** 1.25)
        y_trail = lerp(0.412, 0.404, v)
        row = []
        for iu in range(nu):
            u = iu / (nu - 1)
            y = lerp(y_lead, y_trail, u)
            hx = lerp(0.0052, 0.0035, 0.5 * v + 0.5 * u)
            row.append((y, z, hx))
        grid.append(row)

    return build_midline_solid_fin("Part_Dorsal_Second", grid, 3, materials)


def build_pectoral_fins(materials):
    """
    Pair of Long Curved Pectoral Fins (MAT_Fin_SoftLavender = 3):
      - Root embedded ~0.018 m deep inside lower chest flank at (X=+0.064, Y_bl=-0.075, Z_bl=-0.056)
      - Sweeps outward, downward, and backward with fuller curved mid-chord to exact extrema:
          max X = +0.2400 m (total width = 0.4800 m), min Z = -0.2200 m (total height = 0.5000 m)
    """
    nv = 8
    nu = 4

    bm = bmesh.new()
    top_grid = [[None] * nu for _ in range(nv)]
    bot_grid = [[None] * nu for _ in range(nv)]

    for iv in range(nv):
        v = iv / (nv - 1)
        x_c = lerp(0.064, 0.2385, math.sin(v * math.pi * 0.5) ** 0.86)
        z_c = -0.056 - 0.1625 * (v ** 1.16)
        y_lead = -0.102 + 0.155 * (v ** 1.38)
        belly_swell = math.sin(math.pi * min(1.0, v * 0.88)) * 0.018
        chord = lerp(0.066, 0.022, v ** 1.55) + belly_swell
        y_trail = y_lead + chord

        nx, ny, nz = 0.58, -0.08, 0.81
        n_len = math.sqrt(nx * nx + ny * ny + nz * nz)
        nx, ny, nz = nx / n_len, ny / n_len, nz / n_len

        half_thick = lerp(0.0078, 0.0040, v)

        for iu in range(nu):
            u = iu / (nu - 1)
            chord_profile = math.sin(math.pi * (0.12 + 0.76 * u))
            ht = half_thick * (0.65 + 0.35 * chord_profile)
            y_pt = lerp(y_lead, y_trail, u)
            x_pt = x_c - 0.006 * u * (1.0 - 0.5 * v)
            z_pt = z_c + 0.005 * u * (1.0 - 0.6 * v)

            top_co = Vector((x_pt + nx * ht, y_pt + ny * ht, z_pt + nz * ht))
            bot_co = Vector((x_pt - nx * ht, y_pt - ny * ht, z_pt - nz * ht))

            if iv == nv - 1 and iu == 1:
                bot_co.x = 0.2400
                bot_co.z = -0.2200
                top_co.x = min(0.2400, top_co.x)
                top_co.z = max(-0.2200, top_co.z)
            else:
                top_co.x = min(0.2395, top_co.x)
                bot_co.x = min(0.2395, bot_co.x)
                top_co.z = max(-0.2195, top_co.z)
                bot_co.z = max(-0.2195, bot_co.z)

            top_grid[iv][iu] = bm.verts.new(top_co)
            bot_grid[iv][iu] = bm.verts.new(bot_co)

    for iv in range(nv - 1):
        for iu in range(nu - 1):
            ft = bm.faces.new((
                top_grid[iv][iu],
                top_grid[iv][iu + 1],
                top_grid[iv + 1][iu + 1],
                top_grid[iv + 1][iu],
            ))
            fb = bm.faces.new((
                bot_grid[iv][iu],
                bot_grid[iv + 1][iu],
                bot_grid[iv + 1][iu + 1],
                bot_grid[iv][iu + 1],
            ))
            ft.material_index = 3
            fb.material_index = 3

    perim = []
    for iu in range(nu - 1):
        perim.append((0, iu))
    for iv in range(nv - 1):
        perim.append((iv, nu - 1))
    for iu in range(nu - 1, 0, -1):
        perim.append((nv - 1, iu))
    for iv in range(nv - 1, 0, -1):
        perim.append((iv, 0))

    rim_mid = []
    for (iv, iu) in perim:
        vt = top_grid[iv][iu].co
        vb = bot_grid[iv][iu].co
        mid = 0.5 * (vt + vb)
        if iv == nv - 1:
            mid.x = min(0.2400, mid.x + 0.0015)
            mid.z = max(-0.2200, mid.z - 0.0015)
        elif iu == 0 and iv > 0:
            mid.y -= 0.0022
        elif iu == nu - 1 and iv > 0:
            mid.y += 0.0022
        rim_mid.append(bm.verts.new(mid))

    m = len(perim)
    for k in range(m):
        kn = (k + 1) % m
        vt0 = top_grid[perim[k][0]][perim[k][1]]
        vt1 = top_grid[perim[kn][0]][perim[kn][1]]
        vb0 = bot_grid[perim[k][0]][perim[k][1]]
        vb1 = bot_grid[perim[kn][0]][perim[kn][1]]
        f1 = bm.faces.new((vt0, rim_mid[k], rim_mid[kn], vt1))
        f2 = bm.faces.new((rim_mid[k], vb0, vb1, rim_mid[kn]))
        f1.material_index = 3
        f2.material_index = 3

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new("Mesh_Pectoral_Fins")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("Part_Pectoral_Fins", mesh)
    bpy.context.collection.objects.link(obj)
    for m_name in MATERIAL_ORDER:
        obj.data.materials.append(materials[m_name])

    add_mirror_and_apply(obj, weld_thresh=0.0001)
    return obj


def build_bow_tie(materials):
    """
    Bow Tie (MAT_BowTie_Indigo = 4):
      - Center knot at (X = 0.0, Y_bl = -0.125, Z_bl = -0.098), top embedded >14 mm into throat
      - Total width across 2 wings = 0.145 m (X in [-0.0725, +0.0725])
      - Outer wing height = 0.068 m, block thickness = 0.024 m
      - Mirror Clipping + Bevel (2 segments, 0.003 m) + 0 N-gons cleanup.
    """
    bm = bmesh.new()

    bt_stations = [
        (0.0000, -0.1280, 0.0132, -0.0720, -0.1240),  # Center knot on X=0 (top embedded 14.5 mm into throat)
        (0.0145, -0.1275, 0.0130, -0.0735, -0.1235),  # Rounded-rect knot shoulder
        (0.0185, -0.1260, 0.0082, -0.0940, -0.1160),  # Crisp pleated pinch waist right below throat line
        (0.0350, -0.1240, 0.0108, -0.0850, -0.1290),  # Inner butterfly wing flare
        (0.0560, -0.1215, 0.0120, -0.0785, -0.1410),  # Mid-outer wing flare
        (0.0725, -0.1195, 0.0112, -0.0780, -0.1460),  # Outer rounded wing edge (height = 0.068 m, width = 0.145 m)
    ]

    loops = []
    for (x, yc, hy, zt, zb) in bt_stations:
        zm = 0.5 * (zt + zb)
        pleat_in = 0.0028 if x > 0.022 else 0.0
        pts = [
            (x, yc - hy,            zt),
            (x, yc - hy + pleat_in, zm),
            (x, yc - hy,            zb),
            (x, yc,                 zb),
            (x, yc + hy,            zb),
            (x, yc + hy - pleat_in, zm),
            (x, yc + hy,            zt),
            (x, yc,                 zt),
        ]
        loops.append([bm.verts.new(p) for p in pts])

    for i in range(len(loops) - 1):
        l0 = loops[i]
        l1 = loops[i + 1]
        for k in range(8):
            kn = (k + 1) % 8
            f = bm.faces.new((l0[k], l0[kn], l1[kn], l1[k]))
            f.material_index = 4

    end = loops[-1]
    for q in [
        (end[0], end[1], end[2], end[7]),
        (end[7], end[2], end[3], end[6]),
        (end[6], end[3], end[4], end[5]),
    ]:
        f = bm.faces.new(q)
        f.material_index = 4

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new("Mesh_BowTie")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("Part_BowTie", mesh)
    bpy.context.collection.objects.link(obj)
    for m_name in MATERIAL_ORDER:
        obj.data.materials.append(materials[m_name])

    bpy.context.view_layer.objects.active = obj
    mir = obj.modifiers.new(name="Mirror_X", type='MIRROR')
    mir.use_axis[0] = True
    mir.use_clip = True
    mir.use_mirror_merge = True
    mir.merge_threshold = 0.0001
    bpy.ops.object.modifier_apply(modifier=mir.name)

    bev = obj.modifiers.new(name="Bevel_BowTie", type='BEVEL')
    bev.width = 0.003
    bev.segments = 2
    bev.limit_method = 'ANGLE'
    bev.angle_limit = math.radians(32.0)
    bev.miter_outer = 'MITER_ARC'
    bpy.ops.object.modifier_apply(modifier=bev.name)

    bm2 = bmesh.new()
    bm2.from_mesh(obj.data)
    ngons = [f for f in bm2.faces if len(f.verts) > 4]
    if ngons:
        bmesh.ops.triangulate(bm2, faces=ngons)
    bmesh.ops.remove_doubles(bm2, verts=bm2.verts, dist=0.00005)
    bmesh.ops.recalc_face_normals(bm2, faces=bm2.faces)
    bm2.to_mesh(obj.data)
    bm2.free()

    return obj


def make_circular_quad_dome(bm, center: Vector, normal: Vector, radius: float,
                            front_height: float, back_embed: float, mat_idx: int):
    """
    Create a 100% pure-quad closed watertight circular dome (64 quads = 128 tris, 0 poles, 0 N-gons)
    with an EXACT 16-segment circular silhouette by wrapping a 4x4 quad grid inside a 16-gon ring.
    """
    n_axis = normal.normalized()
    up_ref = Vector((0.0, 0.0, 1.0)) if abs(n_axis.z) < 0.9 else Vector((0.0, 1.0, 0.0))
    u_axis = up_ref.cross(n_axis).normalized()
    v_axis = n_axis.cross(u_axis).normalized()

    def build_cap(sign_z: float, depth_scale: float):
        g = [[None] * 5 for _ in range(5)]
        for iy in range(5):
            for ix in range(5):
                gx = -1.0 + 0.5 * ix
                gy = -1.0 + 0.5 * iy
                dx = gx * math.sqrt(max(0.0, 1.0 - 0.5 * gy * gy)) * 0.68
                dy = gy * math.sqrt(max(0.0, 1.0 - 0.5 * gx * gx)) * 0.68
                r2 = dx * dx + dy * dy
                dz = sign_z * depth_scale * math.sqrt(max(0.0, 1.0 - r2))
                p = center + u_axis * (dx * radius) + v_axis * (dy * radius) + n_axis * dz
                g[iy][ix] = bm.verts.new(p)

        for iy in range(4):
            for ix in range(4):
                if sign_z > 0:
                    f = bm.faces.new((g[iy][ix], g[iy][ix + 1], g[iy + 1][ix + 1], g[iy + 1][ix]))
                else:
                    f = bm.faces.new((g[iy][ix], g[iy + 1][ix], g[iy + 1][ix + 1], g[iy][ix + 1]))
                f.material_index = mat_idx

        perim = []
        for ix in range(4):
            perim.append(g[0][ix])
        for iy in range(4):
            perim.append(g[iy][4])
        for ix in range(4, 0, -1):
            perim.append(g[4][ix])
        for iy in range(4, 0, -1):
            perim.append(g[iy][0])
        return perim

    front_inner = build_cap(+1.0, front_height)
    back_inner = build_cap(-1.0, back_embed)

    front_rim = []
    back_rim = []
    for k in range(16):
        # Match exact angular position of each vertex on the elliptical square-to-disk perimeter!
        iv_local = front_inner[k].co - center
        ang = math.atan2(iv_local.dot(v_axis), iv_local.dot(u_axis))
        ca, sa = math.cos(ang), math.sin(ang)
        pf = center + u_axis * (ca * radius) + v_axis * (sa * radius) + n_axis * (0.16 * front_height)
        pb = center + u_axis * (ca * radius * 0.96) + v_axis * (sa * radius * 0.96) - n_axis * (0.45 * back_embed)
        front_rim.append(bm.verts.new(pf))
        back_rim.append(bm.verts.new(pb))

    for k in range(16):
        kn = (k + 1) % 16
        f1 = bm.faces.new((front_inner[k], front_rim[k], front_rim[kn], front_inner[kn]))
        f2 = bm.faces.new((front_rim[k], back_rim[k], back_rim[kn], front_rim[kn]))
        f3 = bm.faces.new((back_rim[k], back_inner[k], back_inner[kn], back_rim[kn]))
        f1.material_index = mat_idx
        f2.material_index = mat_idx
        f3.material_index = mat_idx


def build_eyes(materials):
    """
    2-Layer Circular Eyes (x2) at (+-0.095, Y_bl = -0.165, Z_bl = +0.025):
      - Outer Ring: Eye White Sclera (#FFFFFF = 5), Ø = 0.072 m (R = 0.036 m), embedded ~0.010 m into head
      - Inner Pupil: Eye Black Pupil (#141226 = 6), Ø = 0.042 m (R = 0.021 m), protruding +0.0032 m above sclera
    """
    bm = bmesh.new()

    cheek_normal = Vector((0.920, -0.345, 0.185)).normalized()
    eye_center = Vector((0.0910, -0.1650, 0.0245))

    make_circular_quad_dome(
        bm,
        center=eye_center,
        normal=cheek_normal,
        radius=0.0360,
        front_height=0.0075,
        back_embed=0.0105,
        mat_idx=5,
    )

    pupil_center = eye_center + cheek_normal * 0.0062
    make_circular_quad_dome(
        bm,
        center=pupil_center,
        normal=cheek_normal,
        radius=0.0210,
        front_height=0.0045,
        back_embed=0.0045,
        mat_idx=6,
    )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new("Mesh_Eyes")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("Part_Eyes", mesh)
    bpy.context.collection.objects.link(obj)
    obj.visible_shadow = False
    for m_name in MATERIAL_ORDER:
        obj.data.materials.append(materials[m_name])

    add_mirror_and_apply(obj, weld_thresh=0.0001)
    return obj


# ==============================================================================
# 3. COMBINE PARTS, PART-WISE STATS, CLEANUP & MANIFOLD QA
# ==============================================================================
def count_mesh_stats(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    verts = len(bm.verts)
    faces = len(bm.faces)
    tris = sum(max(1, len(f.verts) - 2) for f in bm.faces)
    ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
    non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
    boundary = sum(1 for e in bm.edges if e.is_boundary)
    bm.free()
    return {
        "verts": verts,
        "faces": faces,
        "tris": tris,
        "ngons": ngons,
        "non_manifold": non_manifold,
        "boundary": boundary,
    }


def assemble_character_mesh(materials):
    part_body = build_body_and_rostrum(materials)
    part_caudal = build_caudal_fin(materials)
    part_dorsal1 = build_main_dorsal_fin(materials)
    part_dorsal2 = build_secondary_dorsal_fin(materials)
    part_pectoral = build_pectoral_fins(materials)
    part_bowtie = build_bow_tie(materials)
    part_eyes = build_eyes(materials)

    part_entries = [
        ("TAG_BODY",     part_body,     "Thân cá + Mũi kiếm"),
        ("TAG_CAUDAL",   part_caudal,   "Đuôi chẻ dọc"),
        ("TAG_DORSAL1",  part_dorsal1,  "3 Vây tím hồng (Lưng chính/phụ + 2 Ngực)"),
        ("TAG_DORSAL2",  part_dorsal2,  "3 Vây tím hồng (Lưng chính/phụ + 2 Ngực)"),
        ("TAG_PECTORAL", part_pectoral, "3 Vây tím hồng (Lưng chính/phụ + 2 Ngực)"),
        ("TAG_BOWTIE",   part_bowtie,   "Nơ cổ (2 cánh + nút thắt)"),
        ("TAG_EYES",     part_eyes,     "2 Mắt tròn (2 lớp Trắng + Đen)"),
    ]

    part_stats_report = {}
    for tag_name, pobj, report_group in part_entries:
        st = count_mesh_stats(pobj)
        if report_group not in part_stats_report:
            part_stats_report[report_group] = {"verts": 0, "tris": 0, "faces": 0}
        part_stats_report[report_group]["verts"] += st["verts"]
        part_stats_report[report_group]["tris"] += st["tris"]
        part_stats_report[report_group]["faces"] += st["faces"]

        vg = pobj.vertex_groups.new(name=tag_name)
        vg.add(list(range(len(pobj.data.vertices))), 1.0, 'REPLACE')

    bpy.ops.object.select_all(action='DESELECT')
    for _, o, _ in part_entries:
        o.select_set(True)
    bpy.context.view_layer.objects.active = part_body
    bpy.ops.object.join()

    char_obj = bpy.context.view_layer.objects.active
    char_obj.name = "SK_Swordfish_BowTie"
    char_obj.data.name = "SK_Swordfish_BowTie_Mesh"
    char_obj.visible_shadow = False

    bm = bmesh.new()
    bm.from_mesh(char_obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0001)

    loose_verts = [v for v in bm.verts if not v.link_faces]
    if loose_verts:
        bmesh.ops.delete(bm, geom=loose_verts, context='VERTS')
    loose_edges = [e for e in bm.edges if not e.link_faces]
    if loose_edges:
        bmesh.ops.delete(bm, geom=loose_edges, context='EDGES')

    ngons = [f for f in bm.faces if len(f.verts) > 4]
    if ngons:
        bmesh.ops.triangulate(bm, faces=ngons)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        f.smooth = True

    bm.to_mesh(char_obj.data)
    bm.free()

    char_obj.location = (0.0, 0.0, 0.0)
    char_obj.rotation_euler = (0.0, 0.0, 0.0)
    char_obj.scale = (1.0, 1.0, 1.0)
    bpy.ops.object.select_all(action='DESELECT')
    char_obj.select_set(True)
    bpy.context.view_layer.objects.active = char_obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    return char_obj, part_stats_report


# ==============================================================================
# 4. ARMATURE (`Armature_Swordfish`), `Hook_Socket` & SKIN WEIGHTING
# ==============================================================================
def build_armature_and_weights(char_obj):
    arm_data = bpy.data.armatures.new("Armature_Swordfish_Data")
    arm_obj = bpy.data.objects.new("Armature_Swordfish", arm_data)
    bpy.context.collection.objects.link(arm_obj)

    bpy.ops.object.select_all(action='DESELECT')
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode='EDIT')

    eb = arm_data.edit_bones

    b_root = eb.new("Root_Bone")
    b_root.head = (0.0, 0.0, 0.0)
    b_root.tail = (0.0, 0.0, 0.08)
    b_root.roll = 0.0
    b_root.use_deform = False

    b_head = eb.new("Spine_01_Head")
    b_head.head = (0.0, 0.0, 0.0)
    b_head.tail = (0.0, -0.260, 0.0)
    b_head.roll = 0.0
    b_head.parent = b_root
    b_head.use_connect = False
    b_head.use_deform = True

    b_bow = eb.new("BowTie_Bone")
    b_bow.head = (0.0, -0.125, -0.098)
    b_bow.tail = (0.0, -0.125, -0.142)
    b_bow.roll = 0.0
    b_bow.parent = b_head
    b_bow.use_connect = False
    b_bow.use_deform = True

    b_pec_l = eb.new("Fin_Pectoral_L")
    b_pec_l.head = (0.080, -0.075, -0.068)
    b_pec_l.tail = (0.232, 0.035, -0.212)
    b_pec_l.roll = 0.0
    b_pec_l.parent = b_head
    b_pec_l.use_connect = False
    b_pec_l.use_deform = True

    b_pec_r = eb.new("Fin_Pectoral_R")
    b_pec_r.head = (-0.080, -0.075, -0.068)
    b_pec_r.tail = (-0.232, 0.035, -0.212)
    b_pec_r.roll = 0.0
    b_pec_r.parent = b_head
    b_pec_r.use_connect = False
    b_pec_r.use_deform = True

    b_hook = eb.new("Hook_Socket")
    b_hook.head = (0.0, -0.250, -0.040)
    b_hook.tail = (0.0, -0.285, -0.040)
    b_hook.roll = 0.0
    b_hook.parent = b_head
    b_hook.use_connect = False
    b_hook.use_deform = False

    b_mid = eb.new("Spine_02_Mid")
    b_mid.head = (0.0, 0.0, 0.0)
    b_mid.tail = (0.0, 0.230, 0.0)
    b_mid.roll = 0.0
    b_mid.parent = b_root
    b_mid.use_connect = False
    b_mid.use_deform = True

    b_tail1 = eb.new("Tail_01")
    b_tail1.head = (0.0, 0.230, 0.0)
    b_tail1.tail = (0.0, 0.455, 0.0)
    b_tail1.roll = 0.0
    b_tail1.parent = b_mid
    b_tail1.use_connect = True
    b_tail1.use_deform = True

    b_tail2 = eb.new("Tail_02")
    b_tail2.head = (0.0, 0.455, 0.0)
    b_tail2.tail = (0.0, 0.660, 0.0)
    b_tail2.roll = 0.0
    b_tail2.parent = b_tail1
    b_tail2.use_connect = True
    b_tail2.use_deform = True

    bpy.ops.object.mode_set(mode='OBJECT')

    bpy.ops.object.select_all(action='DESELECT')
    char_obj.select_set(True)
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.parent_set(type='ARMATURE_AUTO')

    tag_names = ["TAG_BODY", "TAG_CAUDAL", "TAG_DORSAL1", "TAG_DORSAL2", "TAG_PECTORAL", "TAG_BOWTIE", "TAG_EYES"]
    tag_idx_map = {t: char_obj.vertex_groups[t].index for t in tag_names if t in char_obj.vertex_groups}

    vert_part = {}
    for v in char_obj.data.vertices:
        assigned = "TAG_BODY"
        for g in v.groups:
            for t_name, t_idx in tag_idx_map.items():
                if g.group == t_idx and g.weight > 0.5:
                    assigned = t_name
                    break
        vert_part[v.index] = assigned

    for t_name in tag_names:
        if t_name in char_obj.vertex_groups:
            char_obj.vertex_groups.remove(char_obj.vertex_groups[t_name])

    deform_bones = [
        "Spine_01_Head",
        "BowTie_Bone",
        "Fin_Pectoral_L",
        "Fin_Pectoral_R",
        "Spine_02_Mid",
        "Tail_01",
        "Tail_02",
    ]
    all_v_indices = list(range(len(char_obj.data.vertices)))
    vgs = {}
    for bname in list(char_obj.vertex_groups.keys()):
        if bname not in deform_bones:
            char_obj.vertex_groups.remove(char_obj.vertex_groups[bname])

    for bname in deform_bones:
        vg = char_obj.vertex_groups.get(bname) or char_obj.vertex_groups.new(name=bname)
        vg.remove(all_v_indices)
        vgs[bname] = vg

    def spine_chain_weights(y_val: float):
        if y_val <= -0.115:
            return {"Spine_01_Head": 1.0}
        if y_val < 0.060:
            t = smoothstep(-0.115, 0.060, y_val)
            return {"Spine_01_Head": 1.0 - t, "Spine_02_Mid": t}
        if y_val < 0.255:
            t = smoothstep(0.060, 0.255, y_val)
            return {"Spine_02_Mid": 1.0 - t, "Tail_01": t}
        if y_val < 0.475:
            t = smoothstep(0.255, 0.475, y_val)
            return {"Tail_01": 1.0 - t, "Tail_02": t}
        return {"Tail_02": 1.0}

    for v in char_obj.data.vertices:
        idx = v.index
        co = v.co
        ptag = vert_part[idx]
        w_map = {}

        if ptag == "TAG_EYES":
            w_map["Spine_01_Head"] = 1.0
        elif ptag == "TAG_BOWTIE":
            wing_t = smoothstep(0.008, 0.028, abs(co.x))
            bow_w = lerp(0.55, 1.00, wing_t)
            w_map["BowTie_Bone"] = bow_w
            if 1.0 - bow_w > 1e-4:
                w_map["Spine_01_Head"] = 1.0 - bow_w
        elif ptag == "TAG_PECTORAL":
            flap_t = smoothstep(0.072, 0.112, abs(co.x))
            pec_bone = "Fin_Pectoral_L" if co.x >= 0.0 else "Fin_Pectoral_R"
            w_map[pec_bone] = flap_t
            if 1.0 - flap_t > 1e-4:
                w_map["Spine_01_Head"] = 1.0 - flap_t
        elif ptag == "TAG_CAUDAL":
            t = smoothstep(0.450, 0.505, co.y)
            w_map["Tail_02"] = t
            if 1.0 - t > 1e-4:
                w_map["Tail_01"] = 1.0 - t
        else:
            w_map = spine_chain_weights(co.y)

        total_w = sum(w_map.values())
        for bname, wval in w_map.items():
            nw = wval / total_w
            if nw > 1e-5:
                vgs[bname].add([idx], nw, 'REPLACE')

    bpy.ops.object.select_all(action='DESELECT')
    char_obj.select_set(True)
    bpy.context.view_layer.objects.active = char_obj
    bpy.ops.object.vertex_group_limit_total(group_select_mode='ALL', limit=4)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode='ALL', lock_active=False)

    return arm_obj


# ==============================================================================
# 5. FOUR SEAMLESS LOOP ANIMATION ACTIONS (30 FPS) & BLENDER 5.3 NLA STRIPS
# ==============================================================================
def reset_pose(arm_obj):
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = 'XYZ'
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)


def create_slotted_action(arm_obj, action_name: str):
    if not arm_obj.animation_data:
        arm_obj.animation_data_create()

    act = bpy.data.actions.new(name=action_name)
    act.use_fake_user = True

    slot = None
    if hasattr(act, "slots"):
        slot = act.slots.new(id_type='OBJECT', name=arm_obj.name)

    arm_obj.animation_data.action = act
    if slot is not None and hasattr(arm_obj.animation_data, "action_slot"):
        arm_obj.animation_data.action_slot = slot

    return act, slot


def push_action_to_nla(arm_obj, act, slot, track_name: str, frame_start: int = 1):
    ad = arm_obj.animation_data
    ad.action = None
    track = ad.nla_tracks.new()
    track.name = track_name
    strip = track.strips.new(name=track_name, start=frame_start, action=act)
    strip.name = track_name
    if slot is not None and hasattr(strip, "action_slot"):
        try:
            strip.action_slot = slot
        except Exception:
            pass
    track.mute = False
    track.is_solo = False
    return track, strip


def build_four_animations(arm_obj):
    r = math.radians
    pb = arm_obj.pose.bones

    # 1. `Swim` (40 frames, graceful S-wave cruise, steady rostrum)
    N_swim = 40
    act_swim, slot_swim = create_slotted_action(arm_obj, "Swim")
    reset_pose(arm_obj)
    for f in range(1, N_swim + 2):
        ph = 2.0 * math.pi * ((f - 1) / N_swim)

        pb["Root_Bone"].location = (0.012 * math.sin(ph), 0.0, 0.014 * math.sin(2.0 * ph))
        pb["Root_Bone"].rotation_euler = (r(1.8 * math.sin(2.0 * ph)), 0.0, r(3.5 * math.sin(ph)))
        pb["Spine_01_Head"].rotation_euler = (r(1.2 * math.cos(2.0 * ph)), 0.0, r(-5.5 * math.sin(ph)))
        pb["Spine_02_Mid"].rotation_euler  = (0.0, 0.0, r(11.0 * math.sin(ph - 0.55)))
        pb["Tail_01"].rotation_euler       = (0.0, 0.0, r(17.5 * math.sin(ph - 1.25)))
        pb["Tail_02"].rotation_euler       = (0.0, 0.0, r(24.0 * math.sin(ph - 1.95)))

        flap = math.sin(ph - 0.4)
        pb["Fin_Pectoral_L"].rotation_euler = (r(8.0 * flap), r(12.0 * flap), r(6.0 * math.cos(ph)))
        pb["Fin_Pectoral_R"].rotation_euler = (r(8.0 * flap), r(-12.0 * flap), r(-6.0 * math.cos(ph)))
        pb["BowTie_Bone"].rotation_euler    = (r(3.5 * math.sin(2.0 * ph)), r(7.5 * math.sin(ph - 0.8)), r(4.0 * math.cos(ph)))

        pb["Root_Bone"].keyframe_insert("location", frame=f)
        for bname in ["Root_Bone", "Spine_01_Head", "Spine_02_Mid", "Tail_01", "Tail_02",
                      "Fin_Pectoral_L", "Fin_Pectoral_R", "BowTie_Bone"]:
            pb[bname].keyframe_insert("rotation_euler", frame=f)

    push_action_to_nla(arm_obj, act_swim, slot_swim, "Swim", 1)

    # 2. `Bite_Struggle` (24 frames, frantic multi-axis hook thrash)
    N_bite = 24
    act_bite, slot_bite = create_slotted_action(arm_obj, "Bite_Struggle")
    reset_pose(arm_obj)
    for f in range(1, N_bite + 2):
        ph = 2.0 * math.pi * ((f - 1) / N_bite)

        pb["Root_Bone"].location = (
            0.025 * math.sin(2.0 * ph),
            0.018 * math.cos(ph),
            0.022 * math.sin(2.0 * ph + 0.6),
        )
        pb["Root_Bone"].rotation_euler = (
            r(11.0 * math.sin(2.0 * ph)),
            r(9.0 * math.cos(ph)),
            r(16.0 * math.sin(ph)),
        )
        pb["Spine_01_Head"].rotation_euler = (
            r(12.0 * math.sin(2.0 * ph + 0.4)),
            r(8.0 * math.cos(2.0 * ph)),
            r(18.0 * math.sin(2.0 * ph)),
        )
        pb["Spine_02_Mid"].rotation_euler = (
            r(-9.0 * math.sin(2.0 * ph)),
            0.0,
            r(-22.0 * math.sin(2.0 * ph - 0.5)),
        )
        pb["Tail_01"].rotation_euler = (
            r(10.0 * math.cos(2.0 * ph)),
            0.0,
            r(-28.0 * math.sin(2.0 * ph - 1.1)),
        )
        pb["Tail_02"].rotation_euler = (
            r(-8.0 * math.cos(2.0 * ph)),
            0.0,
            r(-32.0 * math.sin(2.0 * ph - 1.7)),
        )

        pb["Fin_Pectoral_L"].rotation_euler = (r(18.0 * math.sin(3.0 * ph)), r(24.0 * math.cos(2.0 * ph)), r(10.0 * math.sin(2.0 * ph)))
        pb["Fin_Pectoral_R"].rotation_euler = (r(-18.0 * math.sin(3.0 * ph)), r(24.0 * math.cos(2.0 * ph)), r(10.0 * math.sin(2.0 * ph)))
        pb["BowTie_Bone"].rotation_euler    = (r(14.0 * math.cos(3.0 * ph)), r(22.0 * math.sin(2.0 * ph - 0.4)), r(16.0 * math.sin(3.0 * ph)))

        pb["Root_Bone"].keyframe_insert("location", frame=f)
        for bname in ["Root_Bone", "Spine_01_Head", "Spine_02_Mid", "Tail_01", "Tail_02",
                      "Fin_Pectoral_L", "Fin_Pectoral_R", "BowTie_Bone"]:
            pb[bname].keyframe_insert("rotation_euler", frame=f)

    push_action_to_nla(arm_obj, act_bite, slot_bite, "Bite_Struggle", 1)

    # 3. `Pull_Line` (32 frames, pitched forward/downward power-sprint pulling line)
    N_pull = 32
    act_pull, slot_pull = create_slotted_action(arm_obj, "Pull_Line")
    reset_pose(arm_obj)
    for f in range(1, N_pull + 2):
        ph = 2.0 * math.pi * ((f - 1) / N_pull)
        fast = 2.0 * ph

        pb["Root_Bone"].location = (0.015 * math.sin(fast), -0.022 * (0.5 + 0.5 * math.sin(ph)), -0.015 * math.cos(ph))
        pb["Root_Bone"].rotation_euler = (r(15.0 + 3.5 * math.sin(ph)), 0.0, r(5.5 * math.sin(fast)))

        pb["Spine_01_Head"].rotation_euler = (r(-4.0 + 2.5 * math.cos(ph)), 0.0, r(-7.0 * math.sin(fast)))
        pb["Spine_02_Mid"].rotation_euler  = (r(3.0 * math.sin(ph)), 0.0, r(15.0 * math.sin(fast - 0.5)))
        pb["Tail_01"].rotation_euler       = (0.0, 0.0, r(24.0 * math.sin(fast - 1.15)))
        pb["Tail_02"].rotation_euler       = (0.0, 0.0, r(31.0 * math.sin(fast - 1.80)))

        sweep = math.sin(fast - 0.3)
        pb["Fin_Pectoral_L"].rotation_euler = (r(14.0 + 10.0 * sweep), r(16.0 * sweep), r(-12.0))
        pb["Fin_Pectoral_R"].rotation_euler = (r(14.0 + 10.0 * sweep), r(-16.0 * sweep), r(12.0))
        pb["BowTie_Bone"].rotation_euler    = (r(8.0 + 6.0 * math.sin(fast)), r(12.0 * math.sin(fast - 0.6)), r(6.0 * math.cos(fast)))

        pb["Root_Bone"].keyframe_insert("location", frame=f)
        for bname in ["Root_Bone", "Spine_01_Head", "Spine_02_Mid", "Tail_01", "Tail_02",
                      "Fin_Pectoral_L", "Fin_Pectoral_R", "BowTie_Bone"]:
            pb[bname].keyframe_insert("rotation_euler", frame=f)

    push_action_to_nla(arm_obj, act_pull, slot_pull, "Pull_Line", 1)

    # 4. `Caught_Tail_Flail` (28 frames, hoisted upward by Hook_Socket, rapid tail flailing)
    N_caught = 28
    act_caught, slot_caught = create_slotted_action(arm_obj, "Caught_Tail_Flail")
    reset_pose(arm_obj)
    for f in range(1, N_caught + 2):
        ph = 2.0 * math.pi * ((f - 1) / N_caught)
        flail = 2.0 * ph

        pb["Root_Bone"].location = (0.014 * math.sin(flail), 0.0, 0.016 * math.sin(ph))
        pb["Root_Bone"].rotation_euler = (
            r(-42.0 + 4.0 * math.sin(ph)),
            r(4.0 * math.sin(flail)),
            r(7.0 * math.cos(flail)),
        )

        pb["Spine_01_Head"].rotation_euler = (
            r(4.0 * math.sin(ph)),
            0.0,
            r(-7.0 * math.sin(flail)),
        )
        pb["Spine_02_Mid"].rotation_euler = (
            r(-5.0 + 3.0 * math.cos(ph)),
            0.0,
            r(19.0 * math.sin(flail - 0.45)),
        )
        pb["Tail_01"].rotation_euler = (
            r(-4.0),
            0.0,
            r(26.0 * math.sin(flail - 1.05)),
        )
        pb["Tail_02"].rotation_euler = (
            0.0,
            0.0,
            r(30.0 * math.sin(flail - 1.65)),
        )

        flutter = math.sin(flail + 0.5)
        pb["Fin_Pectoral_L"].rotation_euler = (r(12.0 * flutter), r(22.0 * flutter), r(8.0 * math.cos(flail)))
        pb["Fin_Pectoral_R"].rotation_euler = (r(12.0 * flutter), r(-22.0 * flutter), r(-8.0 * math.cos(flail)))
        pb["BowTie_Bone"].rotation_euler    = (r(-8.0 + 7.0 * math.cos(flail)), r(15.0 * math.sin(flail - 0.5)), r(9.0 * math.sin(flail)))

        pb["Root_Bone"].keyframe_insert("location", frame=f)
        for bname in ["Root_Bone", "Spine_01_Head", "Spine_02_Mid", "Tail_01", "Tail_02",
                      "Fin_Pectoral_L", "Fin_Pectoral_R", "BowTie_Bone"]:
            pb[bname].keyframe_insert("rotation_euler", frame=f)

    push_action_to_nla(arm_obj, act_caught, slot_caught, "Caught_Tail_Flail", 1)

    reset_pose(arm_obj)
    bpy.context.scene.frame_set(1)


# ==============================================================================
# 6. SAVE `.BLEND`, EXPORT `.GLB`, AND RENDER 1024x1024 WHITE-BG PREVIEWS
# ==============================================================================
def export_clean_blend_and_glb(arm_obj, char_obj):
    ad = arm_obj.animation_data
    ad.action = None
    for tr in ad.nla_tracks:
        tr.mute = False
        tr.is_solo = False

    starts = {"Swim": 1, "Bite_Struggle": 60, "Pull_Line": 100, "Caught_Tail_Flail": 150}
    for tr in ad.nla_tracks:
        for st in tr.strips:
            dur = st.action_frame_end - st.action_frame_start
            s0 = starts.get(tr.name, 1)
            st.frame_start = s0
            st.frame_end = s0 + dur
            st.extrapolation = 'NOTHING'

    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = 180
    bpy.context.scene.frame_set(0)
    reset_pose(arm_obj)
    bpy.context.view_layer.update()

    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH, compress=True)

    bpy.ops.object.select_all(action='DESELECT')
    arm_obj.select_set(True)
    char_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj

    bpy.ops.export_scene.gltf(
        filepath=GLB_PATH,
        export_format='GLB',
        use_selection=True,
        export_yup=True,
        export_apply=False,
        export_skins=True,
        export_animations=True,
        export_nla_strips=True,
        export_animation_mode='NLA_TRACKS',
        export_anim_slide_to_zero=True,
        export_materials='EXPORT',
    )


def composite_png_over_pure_white(png_path: str):
    img_raw = bpy.data.images.load(png_path, check_existing=False)
    try:
        img_raw.colorspace_settings.name = 'Non-Color'
    except Exception:
        pass
    px = list(img_raw.pixels)
    n = len(px)
    out = [1.0] * n
    for i in range(0, n, 4):
        a = max(0.0, min(1.0, px[i + 3]))
        inv_a = 1.0 - a
        out[i]     = px[i]     * a + inv_a
        out[i + 1] = px[i + 1] * a + inv_a
        out[i + 2] = px[i + 2] * a + inv_a
        out[i + 3] = 1.0
    img_raw.pixels[:] = out
    img_raw.save()
    bpy.data.images.remove(img_raw)


def auto_frame_camera_50mm(cam_obj, eval_obj, view_dir: Vector, target_occupancy: float = 0.75):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    obj_eval = eval_obj.evaluated_get(depsgraph)
    mesh_eval = obj_eval.to_mesh()
    mw = obj_eval.matrix_world
    world_pts = [mw @ v.co for v in mesh_eval.vertices]
    obj_eval.to_mesh_clear()

    min_v = Vector((min(p.x for p in world_pts), min(p.y for p in world_pts), min(p.z for p in world_pts)))
    max_v = Vector((max(p.x for p in world_pts), max(p.y for p in world_pts), max(p.z for p in world_pts)))
    center = 0.5 * (min_v + max_v)

    vdir = view_dir.normalized()
    forward = -vdir
    world_up = Vector((0.0, 0.0, 1.0))
    right = forward.cross(world_up).normalized()
    up = right.cross(forward).normalized()

    rot_mat = Matrix((
        (right.x, up.x, -forward.x),
        (right.y, up.y, -forward.y),
        (right.z, up.z, -forward.z),
    ))
    cam_obj.rotation_euler = rot_mat.to_euler('XYZ')

    tan_half_fov = (cam_obj.data.sensor_width * 0.5) / cam_obj.data.lens

    dist = 2.4
    target = center.copy()
    for _ in range(4):
        cam_pos = target + vdir * dist
        us, vs = [], []
        for p in world_pts:
            rel = p - cam_pos
            zc = rel.dot(forward)
            if zc < 0.05:
                zc = 0.05
            uc = rel.dot(right) / (zc * tan_half_fov)
            vc = rel.dot(up) / (zc * tan_half_fov)
            us.append(uc)
            vs.append(vc)

        u_min, u_max = min(us), max(us)
        v_min, v_max = min(vs), max(vs)
        span = max(u_max - u_min, v_max - v_min)
        desired_ndc_span = 2.0 * target_occupancy

        u_mid = 0.5 * (u_min + u_max)
        v_mid = 0.5 * (v_min + v_max)
        target += right * (u_mid * dist * tan_half_fov) + up * (v_mid * dist * tan_half_fov)
        dist *= (span / desired_ndc_span)

    cam_obj.location = target + vdir * dist
    bpy.context.view_layer.update()


def render_previews(arm_obj, char_obj):
    scene = bpy.context.scene
    scene.render.engine = 'BLENDER_EEVEE'
    scene.render.resolution_x = 1024
    scene.render.resolution_y = 1024
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '8'

    try:
        scene.view_settings.view_transform = 'Standard'
    except Exception:
        pass
    scene.view_settings.look = 'None'

    world = bpy.data.worlds.new("PreviewWorld")
    scene.world = world
    if not world.use_nodes:
        world.use_nodes = True
    bg_node = world.node_tree.nodes.get("Background")
    if bg_node:
        bg_node.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        bg_node.inputs["Strength"].default_value = 0.90

    temp_objs = []

    def add_sun(name, rot_deg, energy):
        ldata = bpy.data.lights.new(name=name, type='SUN')
        ldata.energy = energy
        ldata.use_shadow = False
        if hasattr(ldata, "specular_factor"):
            ldata.specular_factor = 0.0
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        lobj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        bpy.context.collection.objects.link(lobj)
        temp_objs.append(lobj)

    add_sun("Preview_KeySun", (52.0, -18.0, 42.0), 0.38)
    add_sun("Preview_FillSun", (118.0, 20.0, -135.0), 0.22)

    cam_data = bpy.data.cameras.new("Preview_Cam_50mm")
    cam_data.lens = 50.0
    cam_data.sensor_width = 36.0
    cam_data.sensor_fit = 'HORIZONTAL'
    cam_obj = bpy.data.objects.new("Preview_Cam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    temp_objs.append(cam_obj)

    # Render 1: `preview_swordfish.png` (3/4 Front-Left-Upper view matching anh2.jpg)
    scene.frame_set(0)
    reset_pose(arm_obj)
    bpy.context.view_layer.update()

    auto_frame_camera_50mm(cam_obj, char_obj, Vector((0.80, -0.56, 0.20)), target_occupancy=0.76)
    scene.render.filepath = PREVIEW_MAIN_PATH
    bpy.ops.render.render(write_still=True)
    composite_png_over_pure_white(PREVIEW_MAIN_PATH)

    # Render 2: `preview_rig_test.png` (`Caught_Tail_Flail` at frame 162, broadside-3/4 upper view
    # showing upward-hoisted straight sword bill, intact bow tie, and full unobstructed S-bent tail!)
    scene.frame_set(162)
    bpy.context.view_layer.update()

    auto_frame_camera_50mm(cam_obj, char_obj, Vector((0.85, -0.18, 0.49)), target_occupancy=0.76)
    scene.render.filepath = PREVIEW_RIG_PATH
    bpy.ops.render.render(write_still=True)
    composite_png_over_pure_white(PREVIEW_RIG_PATH)

    scene.camera = None
    for tobj in temp_objs:
        data_block = tobj.data
        bpy.data.objects.remove(tobj, do_unlink=True)
        if isinstance(data_block, bpy.types.Camera):
            bpy.data.cameras.remove(data_block)
        elif isinstance(data_block, bpy.types.Light):
            bpy.data.lights.remove(data_block)
    scene.world = None
    bpy.data.worlds.remove(world)

    scene.frame_set(0)
    reset_pose(arm_obj)
    bpy.context.view_layer.update()


# ==============================================================================
# 7. AUTOMATED QA AUDIT & PART 4 ACCEPTANCE REPORT
# ==============================================================================
def verify_and_print_report(arm_obj, char_obj, part_stats_report):
    total_stats = count_mesh_stats(char_obj)

    verts_w = [char_obj.matrix_world @ v.co for v in char_obj.data.vertices]
    min_x, max_x = min(v.x for v in verts_w), max(v.x for v in verts_w)
    min_y, max_y = min(v.y for v in verts_w), max(v.y for v in verts_w)
    min_z, max_z = min(v.z for v in verts_w), max(v.z for v in verts_w)

    len_z_gltf = max_y - min_y
    wid_x_gltf = max_x - min_x
    hei_y_gltf = max_z - min_z

    glb_bytes = os.path.getsize(GLB_PATH)
    with open(GLB_PATH, "rb") as f:
        raw = f.read()
    magic, version, _ = struct.unpack("<4sII", raw[:12])
    chunk0_len, _ = struct.unpack("<I4s", raw[12:20])
    gltf_json = json.loads(raw[20:20 + chunk0_len].decode("utf-8"))

    gltf_nodes = [n.get("name", "") for n in gltf_json.get("nodes", [])]
    gltf_anims = [a.get("name", "") for a in gltf_json.get("animations", [])]
    gltf_mats = [m.get("name", "") for m in gltf_json.get("materials", [])]
    gltf_prims = sum(len(m.get("primitives", [])) for m in gltf_json.get("meshes", []))
    gltf_cams = len(gltf_json.get("cameras", []))
    double_sided_any = any(m.get("doubleSided", False) for m in gltf_json.get("materials", []))

    hook_node = next((n for n in gltf_json.get("nodes", []) if n.get("name") == "Hook_Socket"), None)

    assert magic == b"glTF" and version == 2, "Invalid GLB header!"
    assert total_stats["ngons"] == 0, f"Found N-gons: {total_stats['ngons']}"
    assert total_stats["non_manifold"] == 0, f"Found non-manifold edges: {total_stats['non_manifold']}"
    assert total_stats["boundary"] == 0, f"Found open boundary edges: {total_stats['boundary']}"
    assert 2200 <= total_stats["tris"] <= 3800, f"Polycount {total_stats['tris']} outside [2200, 3800]!"
    assert abs(len_z_gltf - 1.350) < 0.003, f"Length Z mismatch: {len_z_gltf}"
    assert abs(wid_x_gltf - 0.480) < 0.003, f"Width X mismatch: {wid_x_gltf}"
    assert abs(hei_y_gltf - 0.500) < 0.003, f"Height Y mismatch: {hei_y_gltf}"
    assert gltf_cams == 0, "GLB must not contain cameras!"
    assert not double_sided_any, "Double-Sided must be disabled on all materials!"
    assert hook_node is not None, "Hook_Socket missing from GLB nodes!"
    for req_anim in ["Swim", "Bite_Struggle", "Pull_Line", "Caught_Tail_Flail"]:
        assert req_anim in gltf_anims, f"Missing animation {req_anim} in GLB! Found: {gltf_anims}"

    print("\n" + "=" * 78)
    print(" BÁO CÁO NGHIỆM THU MODEL 3D: SK_Swordfish_BowTie (CÁ KIẾM ĐEO NƠ)")
    print("=" * 78)
    print("1. TỔNG POLYCOUNT THỰC TẾ (LOD0):")
    print(f"   - Tổng Triangles : {total_stats['tris']:,} tris (Ngân sách mục tiêu: 2,200 – 3,800 tris)")
    print(f"   - Tổng Vertices  : {total_stats['verts']:,} verts | Tổng Faces: {total_stats['faces']:,} (Quads/Tris)")
    print(f"   - Kiểm tra Lưới  : N-gons = {total_stats['ngons']} | Non-Manifold = {total_stats['non_manifold']} | Lỗ hở (Boundary) = {total_stats['boundary']}")
    print("   - Phân bổ chi tiết theo từng bộ phận:")
    for pname, pst in part_stats_report.items():
        print(f"     * {pname:<42}: {pst['tris']:>5} Triangles | {pst['verts']:>5} Vertices")

    print("\n2. VẬT LIỆU, DRAW CALLS, DUNG LƯỢNG & BOUNDING BOX (.GLB Y-UP):")
    print(f"   - Số Material    : {len(gltf_mats)} Materials ({', '.join(gltf_mats)})")
    print(f"   - Số Mesh / Draw Calls (glTF Primitives): 1 SkinnedMesh / {gltf_prims} Primitives (Double-Sided = {double_sided_any})")
    print(f"   - Dung lượng .GLB: {glb_bytes:,} bytes ({glb_bytes / 1024.0:.2f} KB)")
    print(f"   - Kích thước BBox: Dài (Z) = {len_z_gltf:.4f} m [{-max_y:+.4f} -> {-min_y:+.4f}]")
    print(f"                      Rộng (X) = {wid_x_gltf:.4f} m [{min_x:+.4f} -> {max_x:+.4f}]")
    print(f"                      Cao  (Y) = {hei_y_gltf:.4f} m [{min_z:+.4f} -> {max_z:+.4f}]")
    print(f"   - Vị trí Pivot   : Armature = {tuple(round(x, 4) for x in arm_obj.location)}, Mesh = {tuple(round(x, 4) for x in char_obj.location)}, Scale = {tuple(round(x, 4) for x in char_obj.scale)}")

    print("\n3. HỆ XƯƠNG, SOCKET & 4 ANIMATION ACTIONS (NLA STRIPS TRONG .GLB):")
    bone_names = [b.name for b in arm_obj.data.bones]
    print(f"   - Hệ xương ({len(bone_names)} nodes trong Armature_Swordfish): {', '.join(bone_names)}")
    print(f"   - Attachment Socket: Hook_Socket (parent = Spine_01_Head, glTF world pos = (0.0, -0.04, +0.25), bone local = {hook_node.get('translation')})")
    print(f"   - GLB Animations ({len(gltf_anims)} NLA Clips exported): {', '.join(gltf_anims)}")
    print(f"   - Danh sách Nodes trong .GLB (0 đèn/camera/sàn): {', '.join(gltf_nodes)}")

    print("\n4. TRẠNG THÁI 5 FILE XUẤT:")
    for fp in [
        os.path.join(SCRIPT_DIR, "build_swordfish.py"),
        BLEND_PATH,
        GLB_PATH,
        PREVIEW_MAIN_PATH,
        PREVIEW_RIG_PATH,
    ]:
        exists = os.path.isfile(fp)
        sz = os.path.getsize(fp) if exists else 0
        print(f"   - [{'OK' if exists and sz > 0 else 'MISSING'}] {os.path.basename(fp):<24} ({sz / 1024.0:.2f} KB)")
    print("=" * 78 + "\n")


# ==============================================================================
# MAIN ENTRYPOINT
# ==============================================================================
def main():
    reset_scene()
    materials = create_materials()
    char_obj, part_stats_report = assemble_character_mesh(materials)
    arm_obj = build_armature_and_weights(char_obj)
    build_four_animations(arm_obj)
    export_clean_blend_and_glb(arm_obj, char_obj)
    render_previews(arm_obj, char_obj)
    verify_and_print_report(arm_obj, char_obj, part_stats_report)


if __name__ == "__main__":
    main()
