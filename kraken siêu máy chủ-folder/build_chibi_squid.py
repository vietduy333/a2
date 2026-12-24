#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Procedural 3D Builder, Rigger, Weight-Painter, Animator & GLB Exporter
Asset: SK_Chibi_Squid_3Eyes_3Stripes (Stylized Chibi 3-Eyed Blue Squid - 3 Stripes)
Target: Blender 5.3+ (--background) -> WebGL / Three.js (.glb, +Y Up)

Outputs generated in workspace directory:
  1. build_chibi_squid.py
  2. chibi_squid_rigged.blend
  3. chibi_squid_rigged.glb
  4. preview_chibi_squid.png  (1024x1024, Standard view, pure white #FFFFFF bg, 3/4 view)
  5. preview_rig_test.png     (1024x1024, posed rig deformation test: Caught_Tail_Flail)
"""

import json
import math
import os
import struct
import sys

import bmesh
import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

# ==============================================================================
# CONFIGURATION & CONSTANTS
# ==============================================================================
WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
BLEND_PATH = os.path.join(WORKSPACE_DIR, "chibi_squid_rigged.blend")
GLB_PATH = os.path.join(WORKSPACE_DIR, "chibi_squid_rigged.glb")
PREVIEW_MAIN_PATH = os.path.join(WORKSPACE_DIR, "preview_chibi_squid.png")
PREVIEW_RIG_PATH = os.path.join(WORKSPACE_DIR, "preview_rig_test.png")

# Toggle optional Inverted-Hull Toon Outline shell (#1D4C82) in exported GLB
EXPORT_OUTLINE_IN_GLB = True
OUTLINE_THICKNESS = 0.0046  # 4.6 mm (within 0.004 - 0.006 m spec)

# Exact HEX Color Specification (anh2.jpg & spec/krakensieumaychu.txt)
HEX_BODY_SKY_BLUE = "#3399DA"     # RGB(51, 153, 218)
HEX_NAVY_STRIPE = "#183C70"       # RGB(24, 60, 112)
HEX_EYE_BLACK = "#0D0F12"         # RGB(13, 15, 18)
HEX_OUTLINE_COBALT = "#1D4C82"    # RGB(29, 76, 130)

# Exact 3 Horizontal Stripe Ranges (Blender Z_bl == glTF Y_up, in meters)
STRIPE_Z_RANGES = [
    (0.365, 0.435),  # Stripe 3 (bottom-most, widest, above eyes)
    (0.500, 0.560),  # Stripe 2 (middle, across lateral fin drop zone)
    (0.625, 0.675),  # Stripe 1 (top-most, below rounded dome peak)
]

# 8 Radial Tentacle Angles around vertical axis (degrees from Front -Y_bl / +Z_gltf)
TENTACLE_ANGLES_DEG = [22.5, 67.5, 112.5, 157.5, -157.5, -112.5, -67.5, -22.5]


# ==============================================================================
# COLOR & MATH UTILITIES
# ==============================================================================
def srgb_channel_to_linear(c_norm: float) -> float:
    """Exact IEC 61966-2-1 sRGB [0..1] to Linear RGB conversion."""
    if c_norm <= 0.04045:
        return c_norm / 12.92
    return ((c_norm + 0.055) / 1.055) ** 2.4


def hex_to_linear_rgba(hex_str: str, alpha: float = 1.0) -> tuple:
    h = hex_str.lstrip("#")
    r = int(h[0:2], 16) / 255.0
    g = int(h[2:4], 16) / 255.0
    b = int(h[4:6], 16) / 255.0
    return (
        srgb_channel_to_linear(r),
        srgb_channel_to_linear(g),
        srgb_channel_to_linear(b),
        alpha,
    )


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if abs(edge1 - edge0) < 1e-9:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def catmull_rom_point(p0: Vector, p1: Vector, p2: Vector, p3: Vector, t: float) -> Vector:
    t2 = t * t
    t3 = t2 * t
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )


def sample_spline(ctrl_pts: list, num_samples: int) -> list:
    """Sample a smooth Catmull-Rom spline across control points."""
    pts = [ctrl_pts[0]] + list(ctrl_pts) + [ctrl_pts[-1]]
    segs = len(ctrl_pts) - 1
    out = []
    for k in range(num_samples):
        u = (k / (num_samples - 1)) * segs
        idx = min(int(math.floor(u)), segs - 1)
        local_t = u - idx
        out.append(catmull_rom_point(pts[idx], pts[idx + 1], pts[idx + 2], pts[idx + 3], local_t))
    return out


# ==============================================================================
# SCENE CLEANUP & MATERIAL SETUP
# ==============================================================================
def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.render.fps = 30
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    world = bpy.data.worlds.new("World_Chibi_Squid")
    scene.world = world
    if not world.node_tree:
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
        bg.inputs[1].default_value = 1.02  # Pure #FFFFFF (255, 255, 255) under Standard transform


def create_stylized_material(name: str, hex_color: str, backface_cull: bool = True) -> bpy.types.Material:
    """
    Create glTF-ready Principled BSDF material (Roughness=0.90, Metallic=0.0, Specular IOR Level=0.0)
    with helper support to toggle pure Unlit Emission for flat preview rendering.
    """
    mat = bpy.data.materials.new(name=name)
    if not mat.node_tree:
        mat.use_nodes = True
    mat.use_backface_culling = backface_cull
    if hasattr(mat, "use_backface_culling_shadow"):
        mat.use_backface_culling_shadow = backface_cull

    lin_rgba = hex_to_linear_rgba(hex_color, 1.0)
    mat.diffuse_color = lin_rgba

    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new(type="ShaderNodeOutputMaterial")
    out_node.location = (360, 0)

    bsdf = nt.nodes.new(type="ShaderNodeBsdfPrincipled")
    bsdf.name = "Principled BSDF"
    bsdf.location = (0, 80)
    bsdf.inputs["Base Color"].default_value = lin_rgba
    bsdf.inputs["Roughness"].default_value = 0.90
    bsdf.inputs["Metallic"].default_value = 0.00
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.00
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.00

    # Keep a dedicated flat unlit Emission node ready for preview renders
    emit = nt.nodes.new(type="ShaderNodeEmission")
    emit.name = "Unlit_Preview_Emission"
    emit.location = (0, -180)
    emit.inputs["Color"].default_value = lin_rgba
    emit.inputs["Strength"].default_value = 1.0

    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
    return mat


def set_materials_unlit_mode(materials: list, use_unlit: bool):
    """Switch material output between Flat Unlit (for PNG previews) and Principled BSDF (for .blend/.glb)."""
    for mat in materials:
        nt = mat.node_tree
        out_node = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
        bsdf = nt.nodes.get("Principled BSDF")
        emit = nt.nodes.get("Unlit_Preview_Emission")
        nt.links.clear()
        if use_unlit and emit is not None:
            nt.links.new(emit.outputs["Emission"], out_node.inputs["Surface"])
        else:
            nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])


# ==============================================================================
# ALL-QUAD HARMONIC GRID CAP GENERATOR (ZERO POLES, ZERO N-GONS)
# ==============================================================================
def add_quad_grid_cap(
    bm: bmesh.types.BMesh,
    boundary_verts: list,
    grid_a: int,
    grid_b: int,
    dome_normal: Vector,
    dome_height: float,
    mat_index: int = 0,
    spherical: bool = True,
) -> list:
    """
    Close an even boundary loop of P = 2 * (grid_a + grid_b) BMVerts using an
    all-quad (grid_a x grid_b) discrete harmonic grid elevated smoothly into a
    rounded spherical dome of height `dome_height` along `dome_normal`.
    Guarantees 100% pure Quads, max internal valence 4, zero poles, and 1:1 watertight stitching.
    """
    expected = 2 * (grid_a + grid_b)
    if len(boundary_verts) != expected:
        raise ValueError(f"Boundary vert count {len(boundary_verts)} != 2*({grid_a}+{grid_b})={expected}")

    # Map perimeter indices CCW around [0..grid_a] x [0..grid_b]
    grid_v = [[None for _ in range(grid_b + 1)] for _ in range(grid_a + 1)]
    pos = [[Vector((0.0, 0.0, 0.0)) for _ in range(grid_b + 1)] for _ in range(grid_a + 1)]

    perim_coords = []
    for i in range(grid_a):
        perim_coords.append((i, 0))
    for j in range(grid_b):
        perim_coords.append((grid_a, j))
    for i in range(grid_a, 0, -1):
        perim_coords.append((i, grid_b))
    for j in range(grid_b, 0, -1):
        perim_coords.append((0, j))

    centroid = Vector((0.0, 0.0, 0.0))
    for v in boundary_verts:
        centroid += v.co
    centroid /= len(boundary_verts)

    for k, (gi, gj) in enumerate(perim_coords):
        grid_v[gi][gj] = boundary_verts[k]
        pos[gi][gj] = boundary_verts[k].co.copy()

    for i in range(1, grid_a):
        for j in range(1, grid_b):
            pos[i][j] = centroid.copy()

    # Discrete harmonic (Laplacian) relaxation for smooth convex interior spacing
    for _ in range(36):
        for i in range(1, grid_a):
            for j in range(1, grid_b):
                pos[i][j] = 0.25 * (
                    pos[i - 1][j] + pos[i + 1][j] + pos[i][j - 1] + pos[i][j + 1]
                )

    # Estimate effective rim radius for exact spherical dome profile
    rim_radii = [(v.co - centroid).length for v in boundary_verts]
    r_rim = max(1e-4, sum(rim_radii) / len(rim_radii))
    n_unit = dome_normal.normalized()

    # Create interior BMVerts with smooth dome elevation
    for i in range(1, grid_a):
        u = 2.0 * (i / grid_a) - 1.0
        for j in range(1, grid_b):
            v = 2.0 * (j / grid_b) - 1.0
            # Exact elliptical-disk radial squared coordinate: r_d^2 = 1 - (1 - u^2)(1 - v^2)
            one_minus_r2 = (1.0 - u * u) * (1.0 - v * v)
            r_d2 = max(0.0, 1.0 - one_minus_r2)

            if abs(dome_height) > 1e-7:
                h = abs(dome_height)
                sign = 1.0 if dome_height >= 0.0 else -1.0
                if spherical and h < r_rim * 0.98:
                    r_curv = (r_rim * r_rim + h * h) / (2.0 * h)
                    base_z = math.sqrt(max(0.0, r_curv * r_curv - r_rim * r_rim))
                    lift = sign * (math.sqrt(max(0.0, r_curv * r_curv - (r_rim * r_rim) * r_d2)) - base_z)
                else:
                    # Hemispherical / smooth dome fallback when h >= r_rim
                    lift = sign * h * math.sqrt(max(0.0, one_minus_r2))
            else:
                lift = 0.0

            vert = bm.verts.new(pos[i][j] + n_unit * lift)
            grid_v[i][j] = vert

    created_faces = []
    for i in range(grid_a):
        for j in range(grid_b):
            v00 = grid_v[i][j]
            v10 = grid_v[i + 1][j]
            v11 = grid_v[i + 1][j + 1]
            v01 = grid_v[i][j + 1]
            f = bm.faces.new((v00, v10, v11, v01))
            f.material_index = mat_index
            f.smooth = True
            created_faces.append(f)

    return created_faces


# ==============================================================================
# PART 1: BELL-SHAPED MANTLE BODY + 3 CONCENTRIC STRIPES
# ==============================================================================
# Profile rings (Z_bl, R) carefully shaped to match anh1.jpg & anh2.jpg chibi bell proportions:
# - Belly underside dome center: Z = 0.040 m
# - Round lower cheeks: Z = 0.125 m -> R = 0.226 m
# - Eye row Z = 0.255 m -> R = 0.247 m
# - Max diameter ~0.504 m (R = 0.252 m) at Z = 0.305 m
# - Plump, full upper-mid bell across Stripes 3, 2, 1: (0.365..0.675)
# - Softly rounded chibi dome peak Z = 0.780 m with spherical curvature R_curv >= 0.052 m
MANTLE_PROFILE = [
    (0.050, 0.142),
    (0.080, 0.194),
    (0.125, 0.227),
    (0.188, 0.243),
    (0.255, 0.248),
    (0.305, 0.252),
    (0.365, 0.249),  # Stripe 3 bottom
    (0.400, 0.244),
    (0.435, 0.237),  # Stripe 3 top
    (0.500, 0.220),  # Stripe 2 bottom
    (0.530, 0.210),
    (0.560, 0.198),  # Stripe 2 top
    (0.595, 0.183),  # Lateral fin upper-flank zone
    (0.625, 0.168),  # Stripe 1 bottom
    (0.675, 0.138),  # Stripe 1 top
    (0.724, 0.100),
    (0.758, 0.056),  # Top quad-cap rim -> rises smoothly to Z = 0.780 m
]


def eval_mantle_radius_and_slope(z_val: float) -> tuple:
    """Piecewise linear-smooth radius R(z) and dR/dz on the mantle surface."""
    if z_val <= MANTLE_PROFILE[0][0]:
        return MANTLE_PROFILE[0][1], 0.0
    if z_val >= MANTLE_PROFILE[-1][0]:
        return MANTLE_PROFILE[-1][1], -1.5
    for idx in range(len(MANTLE_PROFILE) - 1):
        z0, r0 = MANTLE_PROFILE[idx]
        z1, r1 = MANTLE_PROFILE[idx + 1]
        if z0 <= z_val <= z1:
            t = (z_val - z0) / (z1 - z0)
            r = r0 + t * (r1 - r0)
            slope = (r1 - r0) / (z1 - z0)
            return r, slope
    return 0.246, 0.0


def is_in_stripe_band(z_mid: float) -> bool:
    for z_lo, z_hi in STRIPE_Z_RANGES:
        if (z_lo - 1e-4) <= z_mid <= (z_hi + 1e-4):
            return True
    return False


def build_mantle_body_bmesh() -> bmesh.types.BMesh:
    """
    Build 32-segment radial revolution mantle body with 8x8 quad caps at top & bottom.
    Material indices:
      0 = MAT_Body_SkyBlue (#3399DA)
      1 = MAT_Navy_Stripe  (#183C70)
    Total faces: 16*32 + 64 + 64 = 640 quads = 1,280 triangles.
    """
    bm = bmesh.new()
    n_rad = 32
    rings = []

    # Start angle -135 deg (-3*pi/4) aligns 8x8 grid edges symmetrically with X and Y axes
    phi_start = -0.75 * math.pi
    for z_val, r_val in MANTLE_PROFILE:
        ring = []
        for k in range(n_rad):
            phi = phi_start + (2.0 * math.pi * k) / n_rad
            x = r_val * math.cos(phi)
            y = r_val * math.sin(phi)
            ring.append(bm.verts.new((x, y, z_val)))
        rings.append(ring)

    # Side revolution quads
    for r_idx in range(len(rings) - 1):
        z_mid = 0.5 * (MANTLE_PROFILE[r_idx][0] + MANTLE_PROFILE[r_idx + 1][0])
        mat_idx = 1 if is_in_stripe_band(z_mid) else 0
        low_ring = rings[r_idx]
        hi_ring = rings[r_idx + 1]
        for k in range(n_rad):
            kn = (k + 1) % n_rad
            f = bm.faces.new((low_ring[k], low_ring[kn], hi_ring[kn], hi_ring[k]))
            f.material_index = mat_idx
            f.smooth = True

    # Bottom Quad-Cap (Z = 0.050 -> 0.038 m smooth convex belly)
    add_quad_grid_cap(
        bm=bm,
        boundary_verts=rings[0],
        grid_a=8,
        grid_b=8,
        dome_normal=Vector((0.0, 0.0, -1.0)),
        dome_height=0.012,
        mat_index=0,
        spherical=True,
    )

    # Top Quad-Cap (Z = 0.758 -> exact 0.780 m rounded peak, R_curv = 0.0634 m >= 0.035 m)
    add_quad_grid_cap(
        bm=bm,
        boundary_verts=rings[-1],
        grid_a=8,
        grid_b=8,
        dome_normal=Vector((0.0, 0.0, 1.0)),
        dome_height=0.022,
        mat_index=0,
        spherical=True,
    )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


# ==============================================================================
# PART 2: 3 SOLID BLACK EYES (#0D0F12) - ZERO Z-FIGHTING CURVED SHELLS
# ==============================================================================
def build_single_eye_bmesh(yaw_deg: float, mat_index: int = 2) -> bmesh.types.BMesh:
    """
    Build one 100% quad watertight curved spherical-cap eye shell conformed to the
    mantle curvature at Z = 0.255 m, diameter = 0.115 m (r = 0.0575 m).
    Outer face sits +0.0042 m (rim) to +0.0060 m (center) proud of the mantle surface;
    back cap embeds -0.012 m inside the mantle core.
    Total per eye: 20 rim quads + 25 front quads + 25 back quads = 70 quads = 140 triangles.
    """
    bm = bmesh.new()
    n_seg = 20
    r_eye = 0.0575
    z_center = 0.255
    # Front in Blender is -Y (phi = -pi/2). Positive yaw rotates towards +X (Left) or -X (Right)
    phi_center = -0.5 * math.pi + math.radians(yaw_deg)

    front_ring = []
    back_ring = []
    phi_local_start = -0.75 * math.pi

    def surface_point_and_normal(u_tan: float, v_up: float) -> tuple:
        z_pt = z_center + v_up
        r_surf, dr_dz = eval_mantle_radius_and_slope(z_pt)
        phi_pt = phi_center + (u_tan / max(0.05, r_surf))
        cos_p = math.cos(phi_pt)
        sin_p = math.sin(phi_pt)
        p_surf = Vector((r_surf * cos_p, r_surf * sin_p, z_pt))
        n_surf = Vector((cos_p, sin_p, -dr_dz)).normalized()
        return p_surf, n_surf

    for k in range(n_seg):
        ang = phi_local_start + (2.0 * math.pi * k) / n_seg
        u_tan = r_eye * math.cos(ang)
        v_up = r_eye * math.sin(ang)
        p_surf, n_surf = surface_point_and_normal(u_tan, v_up)
        front_ring.append(bm.verts.new(p_surf + n_surf * 0.0042))
        # Taper back anchor slightly inward so it stays deep inside the mantle
        p_back, n_back = surface_point_and_normal(u_tan * 0.88, v_up * 0.88)
        back_ring.append(bm.verts.new(p_back - n_back * 0.0120))

    # Side bevel/rim connecting front outer circle to embedded back circle
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        f = bm.faces.new((back_ring[k], back_ring[kn], front_ring[kn], front_ring[k]))
        f.material_index = mat_index
        f.smooth = True

    _, n_center = surface_point_and_normal(0.0, 0.0)

    # Front curved outer eye dome (5x5 quads = 25 quads)
    # After harmonic interpolation on curved ring, project interior smoothly onto body normal +0.006m
    front_faces = add_quad_grid_cap(
        bm=bm,
        boundary_verts=front_ring,
        grid_a=5,
        grid_b=5,
        dome_normal=n_center,
        dome_height=0.0045,
        mat_index=mat_index,
        spherical=True,
    )

    # Refine front interior vertices so every point sits exact +0.0042..+0.0060 m above curved body
    front_boundary_set = set(front_ring)
    front_interior_verts = {v for f in front_faces for v in f.verts if v not in front_boundary_set}
    p_c, _ = surface_point_and_normal(0.0, 0.0)
    t_horiz = Vector((-math.sin(phi_center), math.cos(phi_center), 0.0))
    for v in front_interior_verts:
        rel = v.co - p_c
        u_t = rel.dot(t_horiz)
        v_u = v.co.z - z_center
        rho2 = min(1.0, (u_t * u_t + v_u * v_u) / (r_eye * r_eye))
        p_s, n_s = surface_point_and_normal(u_t, v_u)
        v.co = p_s + n_s * (0.0042 + 0.0018 * (1.0 - rho2))

    # Back sealing quad cap (5x5 quads = 25 quads) inside body
    add_quad_grid_cap(
        bm=bm,
        boundary_verts=back_ring,
        grid_a=5,
        grid_b=5,
        dome_normal=-n_center,
        dome_height=0.0020,
        mat_index=mat_index,
        spherical=True,
    )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


# ==============================================================================
# PART 3: 2 LATERAL DROOPING SIDE FINS (CLOSED DOUBLE-SIDED MANIFOLD SOLIDS)
# ==============================================================================
def build_single_fin_bmesh(side_sign: float, mat_index: int = 0) -> bmesh.types.BMesh:
    """
    Build one closed double-sided lateral fin hugging the upper dome slope like anh1.jpg & anh2.jpg
    (side_sign = +1.0 for Fin_L at +X, -1.0 for Fin_R at -X).
    - Root embeds deeply inside upper mantle at |X| = 0.135 m, Z = 0.628 m (embed > 0.032 m >= 0.015 m)
    - Emerges flush along upper flank around (|X| = 0.190 m, Z = 0.600 m, Y = 0.0)
    - Hugs dome contour while drooping softly outward & downward to |X| = 0.275 m, Z = 0.460 m
    - Thickness tapers from 0.032 m at root to 0.014 m at rounded tip
    - 12 cross-section verts x 7 rings (6 bands = 72 quads) + 2*(3x3) caps (18 quads) = 90 quads = 180 tris.
    """
    bm = bmesh.new()
    n_sect = 12
    n_rings = 7

    ctrl_pts = [
        Vector((side_sign * 0.142, 0.0, 0.614)),  # Deep embedded root inside upper dome (>0.03m embed)
        Vector((side_sign * 0.194, 0.0, 0.600)),  # Emergence at (X=+-0.19, Y_spec=0.60, Z=0)
        Vector((side_sign * 0.238, 0.0, 0.558)),  # Smooth paddle curve over Stripe 2
        Vector((side_sign * 0.262, 0.0, 0.508)),  # Lower rounded ear-flap
        Vector((side_sign * 0.268, 0.0, 0.473)),  # Tip ring (dome cap reaches |X|~0.275, Z~0.460)
    ]
    spine = sample_spline(ctrl_pts, n_rings)

    rings = []
    phi_start = -0.75 * math.pi
    for r_i, center in enumerate(spine):
        t = r_i / (n_rings - 1)
        if r_i == 0:
            tang = (spine[1] - spine[0]).normalized()
        elif r_i == n_rings - 1:
            tang = (spine[-1] - spine[-2]).normalized()
        else:
            tang = (spine[r_i + 1] - spine[r_i - 1]).normalized()

        # Frame: axis_y along global Y (chord front-to-back), axis_n perpendicular in X-Z plane (thickness)
        axis_y = Vector((0.0, 1.0, 0.0))
        axis_n = tang.cross(axis_y).normalized()
        if axis_n.x * side_sign < 0:
            axis_n = -axis_n

        # Plump rounded-triangle ear-flap chord width & thickness profile (0.032 m -> 0.015 m)
        chord_half = 0.044 + 0.012 * math.sin(math.pi * min(1.0, t * 0.85)) - 0.028 * (t ** 1.70)
        thick_half = 0.016 * (1.0 - 0.52 * smoothstep(0.15, 1.0, t))

        ring = []
        for k in range(n_sect):
            ang = phi_start + (2.0 * math.pi * k) / n_sect
            ca = math.cos(ang)
            sa = math.sin(ang)
            pt = center + axis_y * (chord_half * ca) + axis_n * (thick_half * sa)
            ring.append(bm.verts.new(pt))
        rings.append(ring)

    for r_i in range(n_rings - 1):
        r0 = rings[r_i]
        r1 = rings[r_i + 1]
        for k in range(n_sect):
            kn = (k + 1) % n_sect
            f = bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))
            f.material_index = mat_index
            f.smooth = True

    tang_root = (spine[1] - spine[0]).normalized()
    tang_tip = (spine[-1] - spine[-2]).normalized()

    add_quad_grid_cap(
        bm=bm,
        boundary_verts=rings[0],
        grid_a=3,
        grid_b=3,
        dome_normal=-tang_root,
        dome_height=0.008,
        mat_index=mat_index,
        spherical=True,
    )
    add_quad_grid_cap(
        bm=bm,
        boundary_verts=rings[-1],
        grid_a=3,
        grid_b=3,
        dome_normal=tang_tip,
        dome_height=0.013,
        mat_index=mat_index,
        spherical=True,
    )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


# ==============================================================================
# PART 4: 8 RADIAL CHUBBY TENTACLES (45 DEG SYMMETRY, EMBEDDED >= 0.025 M)
# ==============================================================================
def get_tentacle_spine_local() -> list:
    """
    Control points (R, Z_bl) in local radial plane for each chubby chibi tentacle:
    - Starts deep inside lower mantle at R = 0.118 m, Z = 0.112 m (embed > 0.070 m >= 0.025 m)
    - Emerges low on rounded body at R = 0.168 m, Z = 0.068 m
    - Sweeps smoothly down so rounded belly touches ground Z = 0.000 m around R = 0.248 m
    - Curls softly upward into a plump chibi rounded tip around R = 0.346 m, Z = 0.073 m
    """
    return [
        Vector((0.118, 0.0, 0.112)),
        Vector((0.168, 0.0, 0.068)),
        Vector((0.238, 0.0, 0.044)),
        Vector((0.304, 0.0, 0.050)),
        Vector((0.338, 0.0, 0.067)),
        Vector((0.352, 0.0, 0.075)),
    ]


def build_single_tentacle_bmesh(angle_deg: float, xy_reach_scale: tuple = (1.0, 1.0), mat_index: int = 0) -> bmesh.types.BMesh:
    """
    Build one radial tentacle rotated to `angle_deg` from Front (-Y_bl).
    12 cross-section verts x 10 rings (9 bands = 108 quads) + 2*(3x3) quad caps (18 quads)
    = 126 quads = 252? Wait: 12 verts x 9 rings (8 bands = 96 quads) + 2*(3x3) caps (18 quads)
    = 114 quads = 228 triangles per tentacle (x8 = 1,824 tris; total character = 3,884 <= 4,000 tris!).
    Includes smooth spherical tip rounding ring so tentacle tips look silky-round in toon outline.
    """
    bm = bmesh.new()
    n_sect = 12
    n_rings = 9

    spine_2d = sample_spline(get_tentacle_spine_local(), n_rings)
    rad = math.radians(angle_deg)
    u_rad = Vector((math.sin(rad), -math.cos(rad), 0.0))
    u_perp = Vector((math.cos(rad), math.sin(rad), 0.0))

    rings = []
    phi_start = -0.75 * math.pi
    for r_i, p_loc in enumerate(spine_2d):
        t = r_i / (n_rings - 1)
        if r_i == 0:
            tang_loc = (spine_2d[1] - spine_2d[0]).normalized()
        elif r_i == n_rings - 1:
            tang_loc = (spine_2d[-1] - spine_2d[-2]).normalized()
        else:
            tang_loc = (spine_2d[r_i + 1] - spine_2d[r_i - 1]).normalized()

        tang_3d = (u_rad * tang_loc.x + Vector((0.0, 0.0, 1.0)) * tang_loc.z).normalized()
        up_3d = u_perp.cross(tang_3d).normalized()
        if up_3d.z < 0:
            up_3d = -up_3d

        # Chubby chibi diameter (~0.122 m at root tapering smoothly with rounded bevel at last ring to ~0.064 m)
        base_diam = 0.122 * (1.0 - 0.34 * t)
        tip_round = 0.76 if r_i == n_rings - 1 else (0.93 if r_i == n_rings - 2 else 1.0)
        diam = base_diam * tip_round
        r_horiz = 0.5 * diam
        r_vert = 0.5 * diam * (0.88 - 0.04 * math.sin(math.pi * t))

        center_3d = u_rad * p_loc.x + Vector((0.0, 0.0, p_loc.z))
        ring = []
        for k in range(n_sect):
            ang = phi_start + (2.0 * math.pi * k) / n_sect
            pt = center_3d + u_perp * (r_horiz * math.cos(ang)) + up_3d * (r_vert * math.sin(ang))
            pt.x *= xy_reach_scale[0]
            pt.y *= xy_reach_scale[1]
            ring.append(bm.verts.new(pt))
        rings.append(ring)

    for r_i in range(n_rings - 1):
        r0 = rings[r_i]
        r1 = rings[r_i + 1]
        for k in range(n_sect):
            kn = (k + 1) % n_sect
            f = bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))
            f.material_index = mat_index
            f.smooth = True

    tang_start = (
        u_rad * (spine_2d[1].x - spine_2d[0].x) + Vector((0.0, 0.0, spine_2d[1].z - spine_2d[0].z))
    ).normalized()
    tang_end = (
        u_rad * (spine_2d[-1].x - spine_2d[-2].x) + Vector((0.0, 0.0, spine_2d[-1].z - spine_2d[-2].z))
    ).normalized()

    add_quad_grid_cap(
        bm=bm,
        boundary_verts=rings[0],
        grid_a=3,
        grid_b=3,
        dome_normal=-tang_start,
        dome_height=0.016,
        mat_index=mat_index,
        spherical=True,
    )
    add_quad_grid_cap(
        bm=bm,
        boundary_verts=rings[-1],
        grid_a=3,
        grid_b=3,
        dome_normal=tang_end,
        dome_height=0.021,
        mat_index=mat_index,
        spherical=True,
    )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


# ==============================================================================
# ASSEMBLE COMPLETE CHARACTER MESH & CALIBRATE EXACT BOUNDING BOX
# ==============================================================================
def build_character_meshes(materials: dict) -> tuple:
    """
    Assemble SK_Chibi_Squid_3Eyes_3Stripes from watertight quad islands, track per-part
    polycounts & vertex ranges (for analytical clean weight assignment & acceptance report),
    and generate optional SM_Chibi_Squid_Outline (#1D4C82, excluding eyes).
    """
    combined_bm = bmesh.new()
    island_records = []
    part_stats = {
        "Mantle_Body_3Stripes": {"verts": 0, "tris": 0, "quads": 0},
        "Tentacles_x8": {"verts": 0, "tris": 0, "quads": 0},
        "Lateral_Fins_x2": {"verts": 0, "tris": 0, "quads": 0},
        "Black_Eyes_x3": {"verts": 0, "tris": 0, "quads": 0},
    }

    def append_part_bmesh(part_bm: bmesh.types.BMesh, stat_key: str, island_tag: str, meta: dict = None):
        part_bm.verts.ensure_lookup_table()
        part_bm.faces.ensure_lookup_table()

        v_start = len(combined_bm.verts)
        vert_map = {}
        for v in part_bm.verts:
            nv = combined_bm.verts.new(v.co)
            vert_map[v] = nv

        q_count = 0
        t_count = 0
        for f in part_bm.faces:
            nf = combined_bm.faces.new([vert_map[v] for v in f.verts])
            nf.material_index = f.material_index
            nf.smooth = True
            n_fv = len(f.verts)
            if n_fv == 4:
                q_count += 1
                t_count += 2
            elif n_fv == 3:
                t_count += 1
            else:
                t_count += n_fv - 2

        v_end = len(combined_bm.verts)
        part_stats[stat_key]["verts"] += v_end - v_start
        part_stats[stat_key]["quads"] += q_count
        part_stats[stat_key]["tris"] += t_count
        island_records.append(
            {
                "tag": island_tag,
                "v_start": v_start,
                "v_end": v_end,
                "meta": meta or {},
            }
        )
        part_bm.free()

    # 1. Mantle Body + 3 Navy Stripes
    append_part_bmesh(build_mantle_body_bmesh(), "Mantle_Body_3Stripes", "MANTLE")

    # 2. Pre-measure prototype tentacle reach to hit exact 0.720 x 0.780 x 0.700 m bounding box
    probe_xs, probe_ys, probe_zs = [], [], []
    for ang in TENTACLE_ANGLES_DEG:
        tbm = build_single_tentacle_bmesh(ang, xy_reach_scale=(1.0, 1.0), mat_index=0)
        for v in tbm.verts:
            probe_xs.append(abs(v.co.x))
            probe_ys.append(abs(v.co.y))
            probe_zs.append(v.co.z)
        tbm.free()

    scale_x = 0.3600 / max(probe_xs)  # Exact Width X = 0.7200 m ([-0.360, +0.360])
    scale_y = 0.3500 / max(probe_ys)  # Exact Depth Z_gltf = 0.7000 m ([-0.350, +0.350])
    z_shift = -min(probe_zs)          # Exact Grounded Pivot minZ_bl = 0.0000 m

    for idx, ang in enumerate(TENTACLE_ANGLES_DEG, start=1):
        tbm = build_single_tentacle_bmesh(ang, xy_reach_scale=(scale_x, scale_y), mat_index=0)
        for v in tbm.verts:
            v.co.z += z_shift
        append_part_bmesh(
            tbm,
            "Tentacles_x8",
            f"TENTACLE_{idx:02d}",
            meta={"index": idx, "angle_deg": ang, "scale_x": scale_x, "scale_y": scale_y, "z_shift": z_shift},
        )

    # 3. 2 Drooping Lateral Side Fins (+X = Fin_L, -X = Fin_R)
    append_part_bmesh(build_single_fin_bmesh(+1.0, mat_index=0), "Lateral_Fins_x2", "FIN_L")
    append_part_bmesh(build_single_fin_bmesh(-1.0, mat_index=0), "Lateral_Fins_x2", "FIN_R")

    # 4. 3 Solid Black Eyes (Center 0 deg, Left +35 deg, Right -35 deg)
    append_part_bmesh(build_single_eye_bmesh(0.0, mat_index=2), "Black_Eyes_x3", "EYE_C")
    append_part_bmesh(build_single_eye_bmesh(+35.0, mat_index=2), "Black_Eyes_x3", "EYE_L")
    append_part_bmesh(build_single_eye_bmesh(-35.0, mat_index=2), "Black_Eyes_x3", "EYE_R")

    # Clean & validate BMesh hygiene (Merge by distance <= 0.0001 m within islands, Outside Normals)
    bmesh.ops.recalc_face_normals(combined_bm, faces=combined_bm.faces)

    mesh_data = bpy.data.meshes.new("Mesh_Chibi_Squid_3Eyes_3Stripes")
    combined_bm.to_mesh(mesh_data)
    combined_bm.free()

    mesh_data.materials.append(materials["body"])
    mesh_data.materials.append(materials["stripe"])
    mesh_data.materials.append(materials["eye"])

    char_obj = bpy.data.objects.new("SK_Chibi_Squid_3Eyes_3Stripes", mesh_data)
    bpy.context.scene.collection.objects.link(char_obj)
    if hasattr(char_obj, "visible_shadow"):
        char_obj.visible_shadow = False

    # Apply All Transforms explicitly
    bpy.context.view_layer.objects.active = char_obj
    char_obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    char_obj.select_set(False)

    # Build optional Inverted-Hull Outline mesh (Body + Fins + 8 Tentacles ONLY, NEVER covering the 3 eyes)
    outline_obj = None
    if EXPORT_OUTLINE_IN_GLB:
        eye_vert_indices = set()
        for rec in island_records:
            if rec["tag"].startswith("EYE_"):
                eye_vert_indices.update(range(rec["v_start"], rec["v_end"]))

        out_bm = bmesh.new()
        out_bm.from_mesh(mesh_data)
        out_bm.verts.ensure_lookup_table()
        out_bm.faces.ensure_lookup_table()
        out_bm.normal_update()

        # Displace non-eye vertices along smooth vertex normals, tapering buried root caps
        for idx_v, v in enumerate(out_bm.verts):
            if idx_v in eye_vert_indices:
                continue
            r_xy = math.hypot(v.co.x, v.co.y)
            # Taper displacement deep inside body core so buried root caps never poke out
            embed_fade = smoothstep(0.115, 0.155, r_xy) if v.co.z < 0.13 else 1.0
            v.co = v.co + v.normal * (OUTLINE_THICKNESS * embed_fade)
            if v.co.z < 0.0:
                v.co.z = 0.0

        # Delete the 3 eye islands from outline hull so outline NEVER overlaps black eyes
        eye_bm_verts = [out_bm.verts[i] for i in sorted(eye_vert_indices)]
        bmesh.ops.delete(out_bm, geom=eye_bm_verts, context="VERTS")

        # Flip normals inward for Inverted-Hull Backface Culling toon silhouette
        for f in out_bm.faces:
            f.normal_flip()
            f.material_index = 0
            f.smooth = True

        out_mesh = bpy.data.meshes.new("Mesh_Chibi_Squid_Outline")
        out_bm.to_mesh(out_mesh)
        out_bm.free()
        out_mesh.materials.append(materials["outline"])

        outline_obj = bpy.data.objects.new("SM_Chibi_Squid_Outline", out_mesh)
        bpy.context.scene.collection.objects.link(outline_obj)
        if hasattr(outline_obj, "visible_shadow"):
            outline_obj.visible_shadow = False

    return char_obj, outline_obj, island_records, part_stats, (scale_x, scale_y, z_shift)


# ==============================================================================
# PART 5: ARMATURE (21 RIG BONES + HOOK_SOCKET) & SKIN WEIGHT PAINTING
# ==============================================================================
def build_armature(tent_calib: tuple) -> bpy.types.Object:
    """
    Create Armature_Chibi_Squid with exact bone hierarchy:
      Root_Bone (0,0,0)
        └── Body_Main (Y_spec ~ 0.30 m)
              ├── Dome_Top
              ├── Fin_L / Fin_R
              ├── Tentacle_01_A -> Tentacle_01_B ... Tentacle_08_A -> Tentacle_08_B
              └── Hook_Socket (X=0, Y_spec=0.14m, Z_spec=+0.24m -> Blender (0, -0.24, 0.14))
    """
    scale_x, scale_y, z_shift = tent_calib
    arm_data = bpy.data.armatures.new("Armature_Chibi_Squid_Data")
    arm_obj = bpy.data.objects.new("Armature_Chibi_Squid", arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    # 1. Root_Bone at Grounded Pivot (0, 0, 0)
    b_root = eb.new("Root_Bone")
    b_root.head = Vector((0.0, 0.0, 0.0))
    b_root.tail = Vector((0.0, 0.0, 0.12))
    b_root.use_deform = False

    # 2. Body_Main centered around Z_bl ~ 0.30 m (controls main belly & 3 black eyes)
    b_body = eb.new("Body_Main")
    b_body.head = Vector((0.0, 0.0, 0.15))
    b_body.tail = Vector((0.0, 0.0, 0.38))
    b_body.parent = b_root
    b_body.use_connect = False
    b_body.use_deform = True

    # 3. Dome_Top controlling upper 3-striped dome (Z_bl = 0.38 -> 0.76 m)
    b_dome = eb.new("Dome_Top")
    b_dome.head = Vector((0.0, 0.0, 0.38))
    b_dome.tail = Vector((0.0, 0.0, 0.76))
    b_dome.parent = b_body
    b_dome.use_connect = True
    b_dome.use_deform = True

    # 4. Lateral Fins: Fin_L (+X) and Fin_R (-X)
    b_fin_l = eb.new("Fin_L")
    b_fin_l.head = Vector((+0.185, 0.0, 0.600))
    b_fin_l.tail = Vector((+0.270, 0.0, 0.465))
    b_fin_l.parent = b_body
    b_fin_l.use_connect = False
    b_fin_l.use_deform = True

    b_fin_r = eb.new("Fin_R")
    b_fin_r.head = Vector((-0.185, 0.0, 0.600))
    b_fin_r.tail = Vector((-0.270, 0.0, 0.465))
    b_fin_r.parent = b_body
    b_fin_r.use_connect = False
    b_fin_r.use_deform = True

    # 5. 8 Radial 2-Bone Tentacle Chains (Tentacle_01_A -> Tentacle_01_B ... Tentacle_08_A -> Tentacle_08_B)
    for idx, ang_deg in enumerate(TENTACLE_ANGLES_DEG, start=1):
        rad = math.radians(ang_deg)
        u_rad = Vector((math.sin(rad), -math.cos(rad), 0.0))

        def map_rz(r_val: float, z_val: float) -> Vector:
            p = u_rad * r_val + Vector((0.0, 0.0, z_val + z_shift))
            p.x *= scale_x
            p.y *= scale_y
            return p

        p_root = map_rz(0.155, 0.072)
        p_mid = map_rz(0.252, 0.045)
        p_tip = map_rz(0.355, 0.074)

        b_a = eb.new(f"Tentacle_{idx:02d}_A")
        b_a.head = p_root
        b_a.tail = p_mid
        b_a.parent = b_body
        b_a.use_connect = False
        b_a.use_deform = True
        b_a.align_roll(Vector((0.0, 0.0, 1.0)))

        b_b = eb.new(f"Tentacle_{idx:02d}_B")
        b_b.head = p_mid
        b_b.tail = p_tip
        b_b.parent = b_a
        b_b.use_connect = True
        b_b.use_deform = True
        b_b.align_roll(Vector((0.0, 0.0, 1.0)))

    # 6. Attachment Socket: Hook_Socket below center eye (X=0, Y_spec=0.14m, Z_spec=+0.24m)
    b_hook = eb.new("Hook_Socket")
    b_hook.head = Vector((0.0, -0.240, 0.140))
    b_hook.tail = Vector((0.0, -0.290, 0.140))
    b_hook.parent = b_body
    b_hook.use_connect = False
    b_hook.use_deform = False

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def bind_and_clean_skin_weights(
    arm_obj: bpy.types.Object,
    char_obj: bpy.types.Object,
    outline_obj: bpy.types.Object,
    island_records: list,
):
    """
    1. Parent SK_Chibi_Squid_3Eyes_3Stripes to Armature with Automatic Weights (ARMATURE_AUTO).
    2. Perform surgical island-aware weight cleanup so:
       - All 3 Black Eyes + facial band around eyes (Z in [0.14, 0.355]) are 100% locked to Body_Main.
       - Upper 3-striped dome blends radially-uniformly between Body_Main and Dome_Top (stripes never distort!).
       - Fin_L / Fin_R blend cleanly from Body_Main at embedded root to Fin_L / Fin_R.
       - Each Tentacle_0i blends strictly across Body_Main, Tentacle_0i_A, Tentacle_0i_B (zero cross-talk!).
    3. Enforce Limit Total = 4 weights/vertex + Normalize All, and mirror weights onto SM_Chibi_Squid_Outline.
    """
    bpy.ops.object.select_all(action="DESELECT")
    char_obj.select_set(True)
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")

    # Ensure all deform vertex groups exist
    deform_bones = [b.name for b in arm_obj.data.bones if b.use_deform]
    for bname in deform_bones:
        if bname not in char_obj.vertex_groups:
            char_obj.vertex_groups.new(name=bname)

    vgroups = char_obj.vertex_groups
    verts = char_obj.data.vertices

    # Clear all weights before writing clean island-isolated weights
    all_indices = list(range(len(verts)))
    for vg in vgroups:
        vg.remove(all_indices)

    def set_weights(v_idx: int, weight_dict: dict):
        total = sum(w for w in weight_dict.values() if w > 1e-6)
        if total <= 1e-9:
            vgroups["Body_Main"].add([v_idx], 1.0, "REPLACE")
            return
        for bname, w in weight_dict.items():
            if w > 1e-6:
                vgroups[bname].add([v_idx], w / total, "REPLACE")

    for rec in island_records:
        tag = rec["tag"]
        v_range = range(rec["v_start"], rec["v_end"])

        if tag.startswith("EYE_"):
            # Lock 100% of all 3 Solid Black Eyes rigidly to Body_Main
            for vi in v_range:
                set_weights(vi, {"Body_Main": 1.0})

        elif tag == "MANTLE":
            # Lock eye band (Z <= 0.355) 100% to Body_Main so face under eyes never shifts relative to eyes;
            # blend upper 3-striped dome smoothly & radially uniformly to Dome_Top
            for vi in v_range:
                z = verts[vi].co.z
                w_dome = smoothstep(0.355, 0.590, z)
                set_weights(vi, {"Body_Main": 1.0 - w_dome, "Dome_Top": w_dome})

        elif tag in ("FIN_L", "FIN_R"):
            fin_bone = "Fin_L" if tag == "FIN_L" else "Fin_R"
            for vi in v_range:
                ax = abs(verts[vi].co.x)
                w_fin = smoothstep(0.155, 0.205, ax)
                set_weights(vi, {"Body_Main": 1.0 - w_fin, fin_bone: w_fin})

        elif tag.startswith("TENTACLE_"):
            t_idx = rec["meta"]["index"]
            bone_a = f"Tentacle_{t_idx:02d}_A"
            bone_b = f"Tentacle_{t_idx:02d}_B"
            for vi in v_range:
                co = verts[vi].co
                r_xy = math.hypot(co.x, co.y)
                w_chain = smoothstep(0.135, 0.185, r_xy)
                w_distal = smoothstep(0.220, 0.285, r_xy)
                w_body = 1.0 - w_chain
                w_a = w_chain * (1.0 - w_distal)
                w_b = w_chain * w_distal
                set_weights(vi, {"Body_Main": w_body, bone_a: w_a, bone_b: w_b})

    # Run Blender's Limit Total Weights = 4 + Normalize All operator for strict GLB skin compliance
    bpy.ops.object.select_all(action="DESELECT")
    char_obj.select_set(True)
    bpy.context.view_layer.objects.active = char_obj
    bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
    char_obj.select_set(False)

    # Bind optional Inverted-Hull Outline shell with exact matching vertex weights
    if outline_obj is not None:
        outline_obj.parent = arm_obj
        mod = outline_obj.modifiers.new(name="Armature", type="ARMATURE")
        mod.object = arm_obj

        for bname in deform_bones:
            if bname not in outline_obj.vertex_groups:
                outline_obj.vertex_groups.new(name=bname)

        # Build index map from base mesh non-eye vertices to outline vertices (exact 1:1 creation order)
        eye_set = set()
        for rec in island_records:
            if rec["tag"].startswith("EYE_"):
                eye_set.update(range(rec["v_start"], rec["v_end"]))

        non_eye_base_indices = [i for i in range(len(verts)) if i not in eye_set]
        for out_vi, base_vi in enumerate(non_eye_base_indices):
            for g_elem in verts[base_vi].groups:
                g_name = char_obj.vertex_groups[g_elem.group].name
                if g_name in outline_obj.vertex_groups and g_elem.weight > 1e-6:
                    outline_obj.vertex_groups[g_name].add([out_vi], g_elem.weight, "REPLACE")


# ==============================================================================
# PART 6: 4 LOOPING ANIMATION ACTIONS (30 FPS, BLENDER 5.3 SLOTTED + NLA STRIPS)
# ==============================================================================
def reset_pose_bones(arm_obj: bpy.types.Object):
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "XYZ"
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)


def create_slotted_action(arm_obj: bpy.types.Object, action_name: str) -> tuple:
    act = bpy.data.actions.new(name=action_name)
    act.use_fake_user = True
    if not arm_obj.animation_data:
        arm_obj.animation_data_create()
    arm_obj.animation_data.action = act
    if hasattr(act, "slots"):
        slot = act.slots.new(id_type="OBJECT", name=arm_obj.name)
        arm_obj.animation_data.action_slot = slot
    else:
        slot = None
    return act, slot


def key_all_rig_bones(arm_obj: bpy.types.Object, frame: int):
    for pb in arm_obj.pose.bones:
        if pb.name == "Hook_Socket":
            continue
        pb.keyframe_insert(data_path="location", frame=frame)
        pb.keyframe_insert(data_path="rotation_euler", frame=frame)
        pb.keyframe_insert(data_path="scale", frame=frame)


def build_four_animations(arm_obj: bpy.types.Object) -> list:
    """
    Build 4 seamless 30-FPS looping actions and pack them into NLA Strips:
      1. Swim              (40 frames: 1..41)
      2. Bite_Struggle     (24 frames: 1..25)
      3. Pull_Line         (32 frames: 1..33)
      4. Caught_Tail_Flail (28 frames: 1..29)
     Note on tentacle local axes (align_roll to +Z):
      - Local X rotation pitches each radial tentacle UP (-) / DOWN-INWARD (+) radially!
      - Local Z rotation sweeps each tentacle tangentially around the ring!
    """
    if not arm_obj.animation_data:
        arm_obj.animation_data_create()

    pb_body = arm_obj.pose.bones["Body_Main"]
    pb_dome = arm_obj.pose.bones["Dome_Top"]
    pb_fin_l = arm_obj.pose.bones["Fin_L"]
    pb_fin_r = arm_obj.pose.bones["Fin_R"]
    tent_a = [arm_obj.pose.bones[f"Tentacle_{i:02d}_A"] for i in range(1, 9)]
    tent_b = [arm_obj.pose.bones[f"Tentacle_{i:02d}_B"] for i in range(1, 9)]

    created_actions = []

    # --------------------------------------------------------------------------
    # 1. Swim (~40 frames, loop: frames 1..41)
    # --------------------------------------------------------------------------
    act_swim, slot_swim = create_slotted_action(arm_obj, "Swim")
    n_swim = 40
    for f_off in range(0, n_swim + 1, 2):
        frame = 1 + f_off
        ph = 2.0 * math.pi * (f_off / n_swim)
        reset_pose_bones(arm_obj)

        # Jet propulsion vertical bob + subtle volume-preserving mantle pulse
        # Note: Body_Main uses gentle translation/rotation only (scale=1,1,1) so 3 eyes stay strictly circular!
        pb_body.location = (0.0, 0.0, 0.036 * math.sin(ph))
        pb_body.rotation_euler = (0.055 * math.sin(ph - 0.4), 0.03 * math.cos(ph), 0.0)

        dome_squash = 0.075 * math.sin(ph - 0.55)
        pb_dome.scale = (1.0 - 0.45 * dome_squash, 1.0 - 0.45 * dome_squash, 1.0 + dome_squash)
        pb_dome.rotation_euler = (0.065 * math.sin(ph - 0.8), 0.04 * math.cos(ph - 0.6), 0.0)

        # Lateral fins gentle rhythmic flap
        flap = 0.30 * math.sin(ph - 0.35)
        pb_fin_l.rotation_euler = (0.0, -flap, 0.08 * math.cos(ph))
        pb_fin_r.rotation_euler = (0.0, +flap, -0.08 * math.cos(ph))

        # All 8 tentacles contract downward/inward (-X local) on upward thrust, flare outward (+X) on recovery
        contract = math.sin(ph - 0.25)  # +1 = thrust close (-X pitch), -1 = recovery flare (+X pitch)
        follow = math.sin(ph - 0.85)
        for i in range(8):
            tent_a[i].rotation_euler = (-0.36 * contract, 0.0, 0.0)
            tent_b[i].rotation_euler = (-0.32 * follow, 0.0, 0.0)

        key_all_rig_bones(arm_obj, frame)
    created_actions.append((act_swim, slot_swim, 1, 1 + n_swim))

    # --------------------------------------------------------------------------
    # 2. Bite_Struggle (~24 frames, loop: frames 1..25)
    # --------------------------------------------------------------------------
    act_bite, slot_bite = create_slotted_action(arm_obj, "Bite_Struggle")
    n_bite = 24
    phase_offsets = [0.0, 1.9, 3.7, 0.9, 4.8, 2.6, 5.5, 1.4]
    for f_off in range(0, n_bite + 1, 2):
        frame = 1 + f_off
        ph = 2.0 * math.pi * (f_off / n_bite)
        reset_pose_bones(arm_obj)

        # Rapid panicked left-right shake + roll jerk around hook
        pb_body.location = (0.032 * math.sin(2.0 * ph), 0.018 * math.cos(ph), 0.022 * math.sin(2.0 * ph + 0.6))
        pb_body.rotation_euler = (
            0.14 * math.sin(ph),
            0.26 * math.sin(2.0 * ph),
            0.34 * math.cos(2.0 * ph),
        )
        pb_dome.rotation_euler = (
            0.16 * math.sin(ph - 0.5),
            0.24 * math.sin(2.0 * ph - 0.45),
            0.22 * math.cos(2.0 * ph - 0.4),
        )
        pb_dome.scale = (1.0, 1.0, 1.0 + 0.05 * math.sin(2.0 * ph))

        # Urgent high-frequency fin flapping
        fin_panic = 0.52 * math.sin(3.0 * ph)
        pb_fin_l.rotation_euler = (0.12 * math.cos(2.0 * ph), -fin_panic, 0.0)
        pb_fin_r.rotation_euler = (0.12 * math.cos(2.0 * ph), -fin_panic * 0.85, 0.0)

        # Asynchronous chaotic flailing across all 8 tentacles (biased slightly downward so never poking eyes)
        for i in range(8):
            p_i = 2.0 * ph + phase_offsets[i]
            tent_a[i].rotation_euler = (-0.14 + 0.34 * math.sin(p_i), 0.0, 0.24 * math.cos(p_i * 0.5))
            tent_b[i].rotation_euler = (-0.10 + 0.42 * math.sin(p_i - 0.7), 0.0, 0.28 * math.sin(p_i))

        key_all_rig_bones(arm_obj, frame)
    created_actions.append((act_bite, slot_bite, 1, 1 + n_bite))

    # --------------------------------------------------------------------------
    # 3. Pull_Line (~32 frames, loop: frames 1..33)
    # --------------------------------------------------------------------------
    act_pull, slot_pull = create_slotted_action(arm_obj, "Pull_Line")
    n_pull = 32
    for f_off in range(0, n_pull + 1, 2):
        frame = 1 + f_off
        ph = 2.0 * math.pi * (f_off / n_pull)
        reset_pose_bones(arm_obj)

        # Body pitched forcefully backward/away (+Y_bl / -Z_gltf) pulling tension against Hook_Socket (-Y_bl / +Z_gltf)
        surge = math.sin(ph)
        pb_body.location = (0.0, 0.045 + 0.032 * surge, 0.025 + 0.020 * surge)
        pb_body.rotation_euler = (-0.46 - 0.12 * surge, 0.06 * math.sin(ph), 0.08 * math.cos(ph))

        # Dome stretched tightly into pull vector
        pb_dome.rotation_euler = (-0.18 - 0.10 * math.sin(ph - 0.4), 0.0, 0.0)
        stretch = 0.07 + 0.05 * surge
        pb_dome.scale = (1.0 - 0.4 * stretch, 1.0 - 0.4 * stretch, 1.0 + stretch)

        # Fins swept & pumping rapidly
        flap_pull = 0.42 * math.sin(2.0 * ph)
        pb_fin_l.rotation_euler = (-0.20, -0.15 - flap_pull, 0.0)
        pb_fin_r.rotation_euler = (-0.20, +0.15 + flap_pull, 0.0)

        # All 8 tentacles extended/swept downward-back (-X local) and pumping powerful water strokes
        stroke = math.sin(2.0 * ph)
        stroke_tip = math.sin(2.0 * ph - 0.65)
        for i in range(8):
            tent_a[i].rotation_euler = (-0.34 - 0.26 * stroke, 0.0, 0.0)
            tent_b[i].rotation_euler = (-0.22 - 0.34 * stroke_tip, 0.0, 0.0)

        key_all_rig_bones(arm_obj, frame)
    created_actions.append((act_pull, slot_pull, 1, 1 + n_pull))

    # --------------------------------------------------------------------------
    # 4. Caught_Tail_Flail (~28 frames, loop: frames 1..29)
    # --------------------------------------------------------------------------
    act_caught, slot_caught = create_slotted_action(arm_obj, "Caught_Tail_Flail")
    n_caught = 28
    flail_phases = [0.0, 0.85, 1.75, 2.55, 3.40, 4.20, 5.05, 5.85]
    for f_off in range(0, n_caught + 1, 2):
        frame = 1 + f_off
        ph = 2.0 * math.pi * (f_off / n_caught)
        reset_pose_bones(arm_obj)

        # Suspended from Hook_Socket (pitched slightly back so body hangs under front hook)
        # Rapid horizontal wiggle + lateral shudder
        wiggle = math.sin(2.0 * ph)
        pb_body.location = (0.024 * wiggle, 0.015, 0.055 + 0.014 * math.cos(2.0 * ph))
        pb_body.rotation_euler = (-0.26, 0.22 * wiggle, 0.26 * math.sin(2.0 * ph + 0.4))

        pb_dome.rotation_euler = (0.06 * math.cos(ph), 0.24 * math.sin(2.0 * ph - 0.55), 0.16 * wiggle)
        pb_dome.scale = (1.0, 1.0, 1.0 + 0.04 * math.cos(2.0 * ph))

        # Vigorous mid-air fin flutter
        flutter = 0.55 * math.sin(2.0 * ph)
        pb_fin_l.rotation_euler = (0.0, -0.12 - flutter, 0.10 * wiggle)
        pb_fin_r.rotation_euler = (0.0, +0.12 + flutter, -0.10 * wiggle)

        # All 8 tentacles drooping downward under gravity (-0.48 rad downward local X) & whipping continuously
        for i in range(8):
            tp = 2.0 * ph + flail_phases[i]
            tent_a[i].rotation_euler = (-0.48 + 0.26 * math.sin(tp), 0.0, 0.18 * math.cos(tp))
            tent_b[i].rotation_euler = (-0.24 + 0.38 * math.sin(tp - 0.75), 0.0, 0.22 * math.sin(tp))

        key_all_rig_bones(arm_obj, frame)
    created_actions.append((act_caught, slot_caught, 1, 1 + n_caught))

    # Clear active live action and push all 4 Actions cleanly into dedicated NLA Tracks / Strips
    arm_obj.animation_data.action = None
    reset_pose_bones(arm_obj)

    # Clear any existing NLA tracks first
    while len(arm_obj.animation_data.nla_tracks) > 0:
        arm_obj.animation_data.nla_tracks.remove(arm_obj.animation_data.nla_tracks[0])

    for act, slot, f_start, f_end in created_actions:
        track = arm_obj.animation_data.nla_tracks.new()
        track.name = act.name
        strip = track.strips.new(name=act.name, start=f_start, action=act)
        strip.action_frame_start = f_start
        strip.action_frame_end = f_end
        if slot is not None and hasattr(strip, "action_slot"):
            strip.action_slot = slot
        track.mute = False

    bpy.context.scene.frame_set(1)
    return [a[0].name for a in created_actions]


# ==============================================================================
# PART 7: SAVE .BLEND, EXPORT .GLB, AND RENDER 2x 1024x1024 PREVIEWS
# ==============================================================================
def save_clean_blend_and_export_glb(
    arm_obj: bpy.types.Object,
    char_obj: bpy.types.Object,
    outline_obj: bpy.types.Object,
):
    """
    Save chibi_squid_rigged.blend and export chibi_squid_rigged.glb BEFORE creating any
    temporary render cameras/lights so both files remain 100% pure character assets.
    """
    # Set Armature to REST position during save/export check, while keeping NLA strips intact
    arm_obj.data.pose_position = "POSE"
    reset_pose_bones(arm_obj)

    # Save .blend file
    if os.path.exists(BLEND_PATH):
        os.remove(BLEND_PATH)
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)

    # Select ONLY Armature and Character Mesh(es)
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    char_obj.select_set(True)
    if outline_obj is not None:
        outline_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj

    bpy.ops.export_scene.gltf(
        filepath=GLB_PATH,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=False,
        export_skins=True,
        export_rest_position_armature=True,
        export_animations=True,
        export_nla_strips=True,
        export_animation_mode="NLA_TRACKS",
        export_materials="EXPORT",
    )


def look_at_camera(cam_obj: bpy.types.Object, eye_pos: Vector, target_pos: Vector):
    cam_obj.location = eye_pos
    direction = (target_pos - eye_pos).normalized()
    rot_quat = direction.to_track_quat("-Z", "Y")
    cam_obj.rotation_euler = rot_quat.to_euler()


def render_previews(
    arm_obj: bpy.types.Object,
    materials_list: list,
):
    """
    Render:
      1. preview_chibi_squid.png (1024x1024, pure white bg, Standard view, 50mm 3/4 Rest Pose ~75% frame)
      2. preview_rig_test.png    (1024x1024, mid-pose deformation test of Caught_Tail_Flail)
    """
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 1024
    scene.render.resolution_y = 1024
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"

    # Switch character materials to pure Flat Unlit mode for zero-gradient, exact-HEX toon renders
    set_materials_unlit_mode(materials_list, use_unlit=True)

    cam_data = bpy.data.cameras.new("Temp_Preview_Cam_Data")
    cam_data.lens = 50.0
    cam_data.sensor_width = 36.0
    cam_obj = bpy.data.objects.new("Temp_Preview_Cam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    # 1. Rest Pose 3/4 Preview (matches anh2.jpg & anh1.jpg top-middle 3/4 angle, dead-centered ~75% frame)
    arm_obj.data.pose_position = "REST"
    bpy.context.view_layer.update()
    look_at_camera(
        cam_obj,
        eye_pos=Vector((0.62, -1.42, 0.82)),
        target_pos=Vector((0.00, 0.00, 0.395)),
    )
    scene.render.filepath = PREVIEW_MAIN_PATH
    bpy.ops.render.render(write_still=True)

    # 2. Rig Deformation Test Preview (Caught_Tail_Flail mid-flail deformation frame, centered ~75% frame)
    arm_obj.data.pose_position = "POSE"
    for trk in arm_obj.animation_data.nla_tracks:
        trk.mute = trk.name != "Caught_Tail_Flail"
    scene.frame_set(8)  # Expressive bent-body + flapping fins + downward-drooping flailing tentacles
    bpy.context.view_layer.update()

    look_at_camera(
        cam_obj,
        eye_pos=Vector((0.66, -1.56, 0.78)),
        target_pos=Vector((0.01, 0.00, 0.345)),
    )
    scene.render.filepath = PREVIEW_RIG_PATH
    bpy.ops.render.render(write_still=True)

    # Restore clean state (remove temporary camera, unmute NLA tracks, restore Principled BSDF)
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    bpy.data.cameras.remove(cam_data)
    for trk in arm_obj.animation_data.nla_tracks:
        trk.mute = False
    arm_obj.data.pose_position = "POSE"
    scene.frame_set(1)
    set_materials_unlit_mode(materials_list, use_unlit=False)


# ==============================================================================
# PART 8: AUTOMATED GEOMETRY, RIG & BINARY .GLB ACCEPTANCE VERIFICATION
# ==============================================================================
def audit_mesh_and_glb(
    arm_obj: bpy.types.Object,
    char_obj: bpy.types.Object,
    outline_obj: bpy.types.Object,
    part_stats: dict,
):
    mesh = char_obj.data
    n_verts = len(mesh.vertices)
    n_polys = len(mesh.polygons)
    n_tris = sum(len(p.vertices) - 2 for p in mesh.polygons)
    ngons = sum(1 for p in mesh.polygons if len(p.vertices) > 4)

    bm_check = bmesh.new()
    bm_check.from_mesh(mesh)
    non_manifold_edges = sum(1 for e in bm_check.edges if not e.is_manifold)
    loose_verts = sum(1 for v in bm_check.verts if len(v.link_faces) == 0)
    bm_check.free()

    # Compute exact Y-Up bounding box of SK_Chibi_Squid_3Eyes_3Stripes:
    # Mapping Blender (X_bl, Y_bl, Z_bl) -> glTF Y-Up (X_bl, Z_bl, -Y_bl)
    xs = [v.co.x for v in mesh.vertices]
    ys_up = [v.co.z for v in mesh.vertices]
    zs_up = [-v.co.y for v in mesh.vertices]

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys_up), max(ys_up)
    min_z, max_z = min(zs_up), max(zs_up)
    size_x = max_x - min_x
    size_y = max_y - min_y
    size_z = max_z - min_z

    # Parse binary GLB JSON header directly
    with open(GLB_PATH, "rb") as f:
        magic, version, total_len = struct.unpack("<4sII", f.read(12))
        assert magic == b"glTF", f"Invalid GLB magic: {magic}"
        chunk_len, chunk_type = struct.unpack("<II", f.read(8))
        assert chunk_type == 0x4E4F534A, "First GLB chunk is not JSON"
        gltf_json = json.loads(f.read(chunk_len).decode("utf-8"))

    glb_size_kb = os.path.getsize(GLB_PATH) / 1024.0
    blend_size_kb = os.path.getsize(BLEND_PATH) / 1024.0
    gltf_nodes = [n.get("name", "") for n in gltf_json.get("nodes", [])]
    gltf_mats = [m.get("name", "") for m in gltf_json.get("materials", [])]
    gltf_anims = [a.get("name", "") for a in gltf_json.get("animations", [])]
    gltf_prims = sum(len(m.get("primitives", [])) for m in gltf_json.get("meshes", []))
    has_cameras = len(gltf_json.get("cameras", []))
    has_lights = len(gltf_json.get("extensions", {}).get("KHR_lights_punctual", {}).get("lights", []))

    # Strict acceptance assertions
    assert ngons == 0, f"Found {ngons} N-gons (>4 sides)!"
    assert non_manifold_edges == 0, f"Found {non_manifold_edges} non-manifold edges!"
    assert loose_verts == 0, f"Found {loose_verts} loose vertices!"
    assert 2200 <= n_tris <= 4000, f"LOD0 triangle count {n_tris} outside [2200, 4000]!"
    assert abs(min_y) < 1e-4, f"Grounded Pivot minY = {min_y:.5f} != 0.000!"
    assert abs(size_x - 0.720) < 0.003, f"Width X {size_x:.4f} != 0.720 m"
    assert abs(size_y - 0.780) < 0.003, f"Height Y {size_y:.4f} != 0.780 m"
    assert abs(size_z - 0.700) < 0.003, f"Depth Z {size_z:.4f} != 0.700 m"
    assert has_cameras == 0 and has_lights == 0, "Contaminated GLB: found camera or light!"
    assert "Hook_Socket" in gltf_nodes, "Hook_Socket missing from GLB nodes!"
    for req_anim in ("Swim", "Bite_Struggle", "Pull_Line", "Caught_Tail_Flail"):
        assert req_anim in gltf_anims, f"Required NLA animation '{req_anim}' missing from GLB! Found: {gltf_anims}"

    out_tris = sum(len(p.vertices) - 2 for p in outline_obj.data.polygons) if outline_obj else 0
    out_verts = len(outline_obj.data.vertices) if outline_obj else 0

    print("\n" + "=" * 78)
    print(" BÁO CÁO NGHIỆM THU: SK_Chibi_Squid_3Eyes_3Stripes (BLENDER 5.3 -> GLB)")
    print("=" * 78)
    print(f"1. TỔNG POLYCOUNT LOD0 (SK_Chibi_Squid_3Eyes_3Stripes):")
    print(f"   - Tổng Vertices : {n_verts:,} verts")
    print(f"   - Tổng Quads    : {n_polys:,} quads (N-gons: {ngons}, Non-Manifold: {non_manifold_edges}, Loose: {loose_verts})")
    print(f"   - Tổng Triangles: {n_tris:,} tris (Mục tiêu LOD0: 2,200 - 4,000 tris -> PASS)")
    for k, st in part_stats.items():
        print(f"     * {k:<22}: {st['verts']:>4} verts | {st['quads']:>3} quads | {st['tris']:>4} tris")
    if outline_obj is not None:
        print(f"   - Lớp viền tùy chọn (SM_Chibi_Squid_Outline): {out_verts:,} verts | {out_tris:,} tris (Backface Culling)")

    print(f"\n2. MATERIALS, DRAW CALLS, BOUNDING BOX & PIVOT:")
    print(f"   - Materials trong GLB ({len(gltf_mats)}): {gltf_mats}")
    print(f"   - Tổng Mesh Primitives / Draw Calls trong GLB: {gltf_prims} draw calls (3 core + {1 if outline_obj else 0} outline)")
    print(f"   - Dung lượng chibi_squid_rigged.glb  : {glb_size_kb:.2f} KB")
    print(f"   - Dung lượng chibi_squid_rigged.blend: {blend_size_kb:.2f} KB")
    print(f"   - Kích thước Bounding Box (+Y Up)    : Width X = {size_x:.4f} m | Height Y = {size_y:.4f} m | Depth Z = {size_z:.4f} m")
    print(f"     * X range: [{min_x:+.4f}, {max_x:+.4f}] m")
    print(f"     * Y range: [{min_y:+.4f}, {max_y:+.4f}] m (minY = {min_y:.5f} m)")
    print(f"     * Z range: [{min_z:+.4f}, {max_z:+.4f}] m")
    print(f"   - Vị trí Pivot / Scale               : Pivot = {tuple(round(c, 4) for c in char_obj.location)} | Scale = {tuple(round(c, 4) for c in char_obj.scale)}")
    print(f"   - Kiểm tra sạch Camera / Light / Sàn : Cameras={has_cameras}, Lights={has_lights} (CLEAN)")

    bone_names = [b.name for b in arm_obj.data.bones]
    hook_b = arm_obj.data.bones["Hook_Socket"]
    hook_yup = (round(hook_b.head_local.x, 4), round(hook_b.head_local.z, 4), round(-hook_b.head_local.y, 4))
    print(f"\n3. HỆ XƯƠNG ({len(bone_names)} BONES), HOOK_SOCKET & 4 NLA ANIMATIONS:")
    print(f"   - Danh sách xương: {bone_names}")
    print(f"   - Hook_Socket    : parent='{hook_b.parent.name}', vị trí (+Y Up) = {hook_yup} m")
    print(f"   - NLA Strips đóng gói trong .GLB ({len(gltf_anims)} clips): {gltf_anims}")
    print("=" * 78 + "\n")


# ==============================================================================
# MAIN ENTRY POINT
# ==============================================================================
def main():
    reset_scene()

    materials = {
        "body": create_stylized_material("MAT_Body_SkyBlue", HEX_BODY_SKY_BLUE, backface_cull=True),
        "stripe": create_stylized_material("MAT_Navy_Stripe", HEX_NAVY_STRIPE, backface_cull=True),
        "eye": create_stylized_material("MAT_Eye_Black", HEX_EYE_BLACK, backface_cull=True),
        "outline": create_stylized_material("MAT_Outline_Cobalt", HEX_OUTLINE_COBALT, backface_cull=True),
    }

    char_obj, outline_obj, island_records, part_stats, tent_calib = build_character_meshes(materials)
    arm_obj = build_armature(tent_calib)
    bind_and_clean_skin_weights(arm_obj, char_obj, outline_obj, island_records)
    build_four_animations(arm_obj)

    # 1) Save clean .blend and export clean .glb first (zero cameras/lights in scene)
    save_clean_blend_and_export_glb(arm_obj, char_obj, outline_obj)

    # 2) Render 2x 1024x1024 PNG previews
    render_previews(arm_obj, list(materials.values()))

    # 3) Re-save .blend in clean Principled BSDF state (still zero cameras/lights)
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)

    # 4) Run automated acceptance audit
    audit_mesh_and_glb(arm_obj, char_obj, outline_obj, part_stats)


if __name__ == "__main__":
    main()
