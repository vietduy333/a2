"""
build_geometric_fish.py
=======================
Procedural Blender 5.3 (background mode) builder for:
    Ca Bong Gach Ong / Geometric_Fish_Toy

Generates and exports the complete 5-file deliverable suite into the script directory:
    1. build_geometric_fish.py          (this script)
    2. geometric_fish_rigged.blend      (full scene with meshes, Armature, NLA actions)
    3. geometric_fish_rigged.glb        (WebGL / Three.js Y-Up GLB with Rig + 4 NLA animations)
    4. preview_geometric_fish.png       (1024x1024 pure white BG, Standard VT, 3/4 + Side 1/2)
    5. preview_rig_test.png             (1024x1024 pure white BG, Swim + Caught_Tail_Flail peak pose)

Run command (Windows PowerShell):
    & 'C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe' -b --factory-startup --python 'd:\\down\\cabonggachong\\build_geometric_fish.py'
"""

import json
import math
import os
import struct
import sys

import bmesh
import bpy
import numpy as np
from bpy_extras import anim_utils
from mathutils import Euler, Matrix, Vector

# =============================================================================
# GLOBAL CONFIGURATION
# =============================================================================
# Set GLOBAL_SCALE = 1.0 for normalized H_box = 1.00 (length ~3.45, height ~1.70)
# Set GLOBAL_SCALE = 0.3 for ~1.035m game-world scale
GLOBAL_SCALE = 1.0

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_BLEND = os.path.join(SCRIPT_DIR, "geometric_fish_rigged.blend")
OUT_GLB = os.path.join(SCRIPT_DIR, "geometric_fish_rigged.glb")
OUT_PREVIEW = os.path.join(SCRIPT_DIR, "preview_geometric_fish.png")
OUT_RIG_TEST = os.path.join(SCRIPT_DIR, "preview_rig_test.png")

# Optional extra 6-view turnaround render path via env var (keeps workspace clean)
OUT_6VIEWS = os.environ.get("FISH_VERIFY_6VIEWS_PATH", "")

# Box dimensions in Blender Z-Up (Nose = -Y, Tail = +Y, Up = +Z, Left = +X)
BOX_X = 1.04   # width
BOX_Y = 1.63   # length (front = -0.815, rear = +0.815)
BOX_Z = 1.00   # height (H_box = 1.00)
HOLE_R = 0.19  # diameter = 0.38
HOLE_Y = 0.33  # centers at Y = -0.33 and Y = +0.33
HEAD_LEN = 0.79
TAIL_LEN = 1.03

# Single Source of Truth Color Palette (anh2.jpg / Prompt)
PALETTE = {
    "Mat_Box_Body":  ("#D95D32", 0.78, 0.0),
    "Mat_Head_Tail": ("#E2705B", 0.75, 0.0),
    "Mat_Lower_Jaw": ("#F08B73", 0.75, 0.0),
    "Mat_Fins":      ("#F2BE42", 0.72, 0.0),
    "Mat_Eye_White": ("#FFFFFF", 0.50, 0.0),
    "Mat_Eye_Pupil": ("#1E1E1E", 0.30, 0.0),
}


# =============================================================================
# COLOR & SCENE UTILITIES
# =============================================================================
def srgb_channel_to_linear(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear_rgba(hex_str: str):
    h = hex_str.lstrip("#")
    r = int(h[0:2], 16) / 255.0
    g = int(h[2:4], 16) / 255.0
    b = int(h[4:6], 16) / 255.0
    return (
        srgb_channel_to_linear(r),
        srgb_channel_to_linear(g),
        srgb_channel_to_linear(b),
        1.0,
    )


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def ensure_collection(name: str, parent=None):
    col = bpy.data.collections.new(name)
    if parent is None:
        bpy.context.scene.collection.children.link(col)
    else:
        parent.children.link(col)
    return col


def link_object(obj, col):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)


def create_materials():
    mats = {}
    for mat_name, (hex_col, roughness, metallic) in PALETTE.items():
        mat = bpy.data.materials.new(name=mat_name)
        mat.use_backface_culling = True
        nodes = mat.node_tree.nodes
        bsdf = nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba(hex_col)
        bsdf.inputs["Metallic"].default_value = metallic
        bsdf.inputs["Roughness"].default_value = roughness
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.32
        mats[mat_name] = mat
    return mats


def finalize_bmesh_to_object(bm, name: str, col, mat, smooth=True, apply_weighted_normal=False):
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0005)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # Remove any loose vertices or loose edges
    loose_verts = [v for v in bm.verts if not v.link_faces]
    if loose_verts:
        bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")

    for f in bm.faces:
        f.smooth = smooth

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    link_object(obj, col)
    obj.data.materials.append(mat)

    if apply_weighted_normal:
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        mod = obj.modifiers.new(name="WeightedNormal", type="WEIGHTED_NORMAL")
        mod.mode = "FACE_AREA"
        mod.weight = 80
        mod.keep_sharp = False
        bpy.ops.object.modifier_apply(modifier=mod.name)
        obj.select_set(False)

    return obj


def mirror_mesh_object_x(src_obj, new_name: str, col):
    """Create exact X-mirrored copy across X=0 with recalculated outward normals."""
    bm = bmesh.new()
    bm.from_mesh(src_obj.data)
    for v in bm.verts:
        v.co.x = -v.co.x
    bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new(new_name)
    bm.to_mesh(mesh)
    bm.free()

    dst_obj = bpy.data.objects.new(new_name, mesh)
    link_object(dst_obj, col)
    for m in src_obj.data.materials:
        dst_obj.data.materials.append(m)
    dst_obj.visible_shadow = src_obj.visible_shadow
    return dst_obj


# =============================================================================
# 1. BOX_BODY: ANALYTICAL QUAD DUAL-HOLE BRICK (ZERO BOOLEANS)
# =============================================================================
def build_box_body(col, mat):
    """
    Constructs Box_Body (1.04 x 1.63 x 1.00) with 2 circular through-holes
    along X (D = 0.38 at Y = +/-0.33, Z = 0) using an exact welded 2-tile
    polar-to-rectangular quad mesh. Zero Boolean operators, zero N-gons,
    crisp outer bevel (0.035) and hole rim bevel (0.018).
    """
    hx = BOX_X * 0.5  # 0.52
    hy = BOX_Y * 0.5  # 0.815
    hz = BOX_Z * 0.5  # 0.50

    n_side = 12       # 12 segments per tile edge -> 48 radial segments per hole
    n_rad = n_side * 4
    n_x_seg = 6       # segments across X depth (outer walls + inside bores)

    def make_tile_rings(y_min, y_max, y_hole):
        """Return 4 concentric rings (each length n_rad) of (y, z) coords for one tile."""
        # Outer rectangle CCW starting at (y_min, -hz)
        outer = []
        for i in range(n_side):
            t = i / n_side
            outer.append((y_min + (y_max - y_min) * t, -hz))
        for i in range(n_side):
            t = i / n_side
            outer.append((y_max, -hz + (2.0 * hz) * t))
        for i in range(n_side):
            t = i / n_side
            outer.append((y_max - (y_max - y_min) * t, hz))
        for i in range(n_side):
            t = i / n_side
            outer.append((y_min, hz - (2.0 * hz) * t))

        r0, r1, r2, r3 = [], [], [], []
        support_r = HOLE_R + 0.028
        for yo, zo in outer:
            dy = yo - y_hole
            dz = zo - 0.0
            dist = math.hypot(dy, dz)
            uy, uz = dy / dist, dz / dist

            p0 = (y_hole + HOLE_R * uy, HOLE_R * uz)
            p1 = (y_hole + support_r * uy, support_r * uz)
            # Intermediate quad ring well clear of both outer bevel (0.035) & hole bevel (0.018)
            mid_t = 0.52
            p2 = (p1[0] + (yo - p1[0]) * mid_t, p1[1] + (zo - p1[1]) * mid_t)
            p3 = (yo, zo)
            r0.append(p0)
            r1.append(p1)
            r2.append(p2)
            r3.append(p3)
        return [r0, r1, r2, r3]

    front_rings = make_tile_rings(-hy, 0.0, -HOLE_Y)
    rear_rings = make_tile_rings(0.0, hy, +HOLE_Y)

    bm = bmesh.new()

    def build_side_face(x_val, flip_winding):
        tile_outer_loops = []
        tile_hole_loops = []
        for rings in (front_rings, rear_rings):
            grid = []
            for ring in rings:
                v_ring = [bm.verts.new((x_val, y, z)) for (y, z) in ring]
                grid.append(v_ring)
            for rk in range(len(grid) - 1):
                for i in range(n_rad):
                    inext = (i + 1) % n_rad
                    v00 = grid[rk][i]
                    v01 = grid[rk][inext]
                    v11 = grid[rk + 1][inext]
                    v10 = grid[rk + 1][i]
                    verts = (v00, v10, v11, v01) if not flip_winding else (v00, v01, v11, v10)
                    bm.faces.new(verts)
            tile_hole_loops.append(grid[0])
            tile_outer_loops.append(grid[-1])
        return tile_outer_loops, tile_hole_loops

    # +X side face (outward normal = +X) and -X side face (outward normal = -X)
    pos_out, pos_holes = build_side_face(+hx, flip_winding=False)
    neg_out, neg_holes = build_side_face(-hx, flip_winding=True)

    # Weld shared midline vertices (Y = 0) on both sides BEFORE bridging outer perimeter
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # Build ordered outer perimeter loop on +X and -X sides from geometric coordinates
    # Front tile outer perimeter (excluding Y=0 shared edge):
    #   bottom: (-hy -> 0, -hz), rear bottom: (0 -> +hy, -hz),
    #   rear: (+hy, -hz -> +hz),
    #   rear top: (+hy -> 0, +hz), front top: (0 -> -hy, +hz),
    #   front: (-hy, +hz -> -hz)
    perim_coords = []
    for i in range(n_side):
        perim_coords.append((-hy + hy * (i / n_side), -hz))
    for i in range(n_side):
        perim_coords.append((0.0 + hy * (i / n_side), -hz))
    for i in range(n_side):
        perim_coords.append((+hy, -hz + (2.0 * hz) * (i / n_side)))
    for i in range(n_side):
        perim_coords.append((+hy - hy * (i / n_side), +hz))
    for i in range(n_side):
        perim_coords.append((0.0 - hy * (i / n_side), +hz))
    for i in range(n_side):
        perim_coords.append((-hy, +hz - (2.0 * hz) * (i / n_side)))

    def find_vert_near(x, y, z):
        target = Vector((x, y, z))
        best_v = None
        best_d = 1e9
        for v in bm.verts:
            d = (v.co - target).length_squared
            if d < best_d:
                best_d = d
                best_v = v
        assert best_d < 1e-6, f"Missing vertex near {target}, min dist={best_d}"
        return best_v

    def bridge_two_loops(loop_pos, loop_neg, flip_faces):
        n = len(loop_pos)
        rings = [loop_pos]
        for s in range(1, n_x_seg):
            t = s / n_x_seg
            x_cur = hx - (2.0 * hx) * t
            ring_mid = [bm.verts.new((x_cur, loop_pos[i].co.y, loop_pos[i].co.z)) for i in range(n)]
            rings.append(ring_mid)
        rings.append(loop_neg)

        for r in range(n_x_seg):
            a = rings[r]
            b = rings[r + 1]
            for i in range(n):
                inext = (i + 1) % n
                if not flip_faces:
                    bm.faces.new((a[i], a[inext], b[inext], b[i]))
                else:
                    bm.faces.new((a[i], b[i], b[inext], a[inext]))

    # Bridge outer brick walls (top, bottom, front, rear)
    perim_pos = [find_vert_near(+hx, y, z) for (y, z) in perim_coords]
    perim_neg = [find_vert_near(-hx, y, z) for (y, z) in perim_coords]
    bridge_two_loops(perim_pos, perim_neg, flip_faces=False)

    # Bridge both circular through-holes along X
    for h_idx in range(2):
        h_pos = [find_vert_near(+hx, y, z) for (y, z) in (front_rings[0] if h_idx == 0 else rear_rings[0])]
        h_neg = [find_vert_near(-hx, y, z) for (y, z) in (front_rings[0] if h_idx == 0 else rear_rings[0])]
        bridge_two_loops(h_pos, h_neg, flip_faces=True)

    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # --- Pass 1: Bevel all 4 circular hole rims (width 0.018, 3 segments) ---
    hole_edges = []
    for e in bm.edges:
        v1, v2 = e.verts[0].co, e.verts[1].co
        if abs(abs(v1.x) - hx) < 1e-4 and abs(abs(v2.x) - hx) < 1e-4 and (v1.x * v2.x > 0):
            # Check if both verts lie on either hole circle (radius = HOLE_R)
            d_front1 = math.hypot(v1.y - (-HOLE_Y), v1.z)
            d_front2 = math.hypot(v2.y - (-HOLE_Y), v2.z)
            d_rear1 = math.hypot(v1.y - (+HOLE_Y), v1.z)
            d_rear2 = math.hypot(v2.y - (+HOLE_Y), v2.z)
            if (abs(d_front1 - HOLE_R) < 1e-3 and abs(d_front2 - HOLE_R) < 1e-3) or (
                abs(d_rear1 - HOLE_R) < 1e-3 and abs(d_rear2 - HOLE_R) < 1e-3
            ):
                hole_edges.append(e)

    bmesh.ops.bevel(
        bm,
        geom=hole_edges,
        offset=0.018,
        offset_type="OFFSET",
        segments=3,
        profile=0.5,
        affect="EDGES",
        clamp_overlap=True,
    )

    # --- Pass 2: Bevel all 12 outer box edges (width 0.035, 4 segments) ---
    outer_edges = []
    eps = 1e-4
    for e in bm.edges:
        v1, v2 = e.verts[0].co, e.verts[1].co
        mx, my, mz = (v1.x + v2.x) * 0.5, (v1.y + v2.y) * 0.5, (v1.z + v2.z) * 0.5
        on_x = abs(abs(mx) - hx) < eps
        on_y = abs(abs(my) - hy) < eps
        on_z = abs(abs(mz) - hz) < eps
        if (on_x and on_y) or (on_x and on_z) or (on_y and on_z):
            outer_edges.append(e)

    bmesh.ops.bevel(
        bm,
        geom=outer_edges,
        offset=0.035,
        offset_type="OFFSET",
        segments=4,
        profile=0.5,
        affect="EDGES",
        clamp_overlap=True,
    )

    return finalize_bmesh_to_object(
        bm, "Box_Body", col, mat, smooth=True, apply_weighted_normal=True
    )


# =============================================================================
# 2. HEAD_UPPER & HEAD_LOWER_JAW (WATERTIGHT SPLIT WITH SMILE SEAM)
# =============================================================================
def head_profile(t: float):
    """
    Parametric head shape along t in [-0.09, 1.0]:
        t < 0  : embedded plug inside Box_Body (Y = -0.815 + 0.07)
        t = 0  : front face of Box_Body (Y = -0.815)
        t = 1  : rounded snout tip (Y = -1.605)
    Returns (y, rx, rz, z_center, alpha_seam).
    """
    hy = BOX_Y * 0.5
    y = -hy - HEAD_LEN * t

    if t <= 0.0:
        # Constant-ish plug slightly tapered inward inside the box
        rx = 0.445 * (1.0 + 0.25 * t)
        rz = 0.425 * (1.0 + 0.25 * t)
        zc = 0.0
        alpha = -0.18
        return y, rx, rz, zc, alpha

    # Plump rounded egg-cone matching anh1.jpg
    tt = min(t, 0.9999)
    # Soft bullet profile that stays full near cheeks and rounds gently at nose tip
    scale_x = (1.0 - tt ** 2.00) ** 0.54
    scale_z = (1.0 - tt ** 1.95) ** 0.54
    rx = 0.445 * scale_x
    rz = 0.428 * scale_z
    # Nose tip sits slightly below box centerline (matches anh1.jpg side view)
    zc = -0.055 * (tt ** 1.25)

    # Smile parting angle (radians, 0 = equator, negative = below equator)
    # Dips cleanly across cheeks (t ~ 0.42), rises smoothly to snout tip (t = 1.0)
    alpha = -0.18 * (1.0 - tt) - 0.36 * (math.sin(math.pi * tt) ** 1.15) * (1.0 - 0.30 * tt)
    return y, rx, rz, zc, alpha


def head_surface_point(t: float, theta: float):
    """
    Point on outer head surface at station t and cross-section angle theta:
        theta = 0      -> +X cheek (character left)
        theta = pi/2   -> +Z forehead
        theta = pi     -> -X cheek (character right)
        theta = 3*pi/2 -> -Z chin
    """
    y, rx, rz, zc, _ = head_profile(t)
    # Mild squircle blend near the box junction (p = 2.15 -> 2.0 at snout)
    p = 2.0 + 0.16 * max(0.0, 1.0 - max(0.0, t))
    ct = math.cos(theta)
    st = math.sin(theta)
    sx = math.copysign(abs(ct) ** (2.0 / p), ct)
    sz = math.copysign(abs(st) ** (2.0 / p), st)
    x = rx * sx
    z = zc + rz * sz
    return Vector((x, y, z))


def build_head_half(is_upper: bool, name: str, col, mat):
    """
    Builds either Head_Upper or Head_Lower_Jaw as an independent 100% watertight
    closed solid with a subtle recessed lip along the curved smile seam (zero Z-fighting).
    """
    # Longitudinal parameter samples (plug + body + dense rounding near snout tip)
    t_vals = [-0.085, -0.04, 0.0]
    n_body = 24
    for i in range(1, n_body + 1):
        u = i / n_body
        # Cosine spacing concentrates loops near the curved nose tip
        t_vals.append(math.sin(u * math.pi * 0.5))

    n_arc = 24       # segments around the curved outer shell (left cheek -> crown/chin -> right cheek)
    n_seam = 10      # segments across the internal flat/arched seam cap
    lip_gap = 0.0022 # half-gap between upper and lower internal caps -> zero Z-fighting
    lip_inset = 0.0045  # subtle toy parting bevel depth at mouth seam

    bm = bmesh.new()
    rings = []

    for idx, t in enumerate(t_vals[:-1]):  # all rings except the final tip apex
        y, rx, rz, zc, alpha = head_profile(t)
        # Outer shell arc from left seam to right seam
        if is_upper:
            th_start = alpha
            th_end = math.pi - alpha
        else:
            th_start = math.pi - alpha
            th_end = 2.0 * math.pi + alpha

        ring_verts = []
        # 1. Outer curved surface
        for j in range(n_arc + 1):
            frac = j / n_arc
            th = th_start + (th_end - th_start) * frac
            pt = head_surface_point(t, th)
            # Micro-chamfer right at the two seam lip edges (j==0 and j==n_arc)
            if j == 0 or j == n_arc:
                # Pull lip slightly inward & away from parting plane for crisp toy seam
                pt.x *= (1.0 - lip_inset / max(rx, 0.02))
                pt.z += (lip_gap if is_upper else -lip_gap)
            ring_verts.append(bm.verts.new(pt))

        # 2. Internal closing seam bridge (from end edge back to start edge)
        p_end = ring_verts[-1].co.copy()
        p_start = ring_verts[0].co.copy()
        for k in range(1, n_seam):
            frac = k / n_seam
            pt = p_end.lerp(p_start, frac)
            # Slight vertical offset keeps internal faces strictly separated
            pt.z += (lip_gap * 0.5 if is_upper else -lip_gap * 0.5)
            ring_verts.append(bm.verts.new(pt))

        rings.append(ring_verts)

    n_ring_verts = len(rings[0])

    # Connect consecutive rings
    for r in range(len(rings) - 1):
        a = rings[r]
        b = rings[r + 1]
        for i in range(n_ring_verts):
            inext = (i + 1) % n_ring_verts
            bm.faces.new((a[i], a[inext], b[inext], b[i]))

    # Cap snout tip cleanly to apex point (slightly offset along Z for upper vs lower)
    y_tip, _, _, zc_tip, _ = head_profile(1.0)
    tip_z = zc_tip + (lip_gap if is_upper else -lip_gap)
    tip_v = bm.verts.new((0.0, y_tip, tip_z))
    last_ring = rings[-1]
    for i in range(n_ring_verts):
        inext = (i + 1) % n_ring_verts
        bm.faces.new((last_ring[i], last_ring[inext], tip_v))

    # Cap rear plug inside Box_Body cleanly with a centroid fan
    first_ring = rings[0]
    rear_center = sum((v.co for v in first_ring), Vector()) / n_ring_verts
    rear_v = bm.verts.new(rear_center)
    for i in range(n_ring_verts):
        inext = (i + 1) % n_ring_verts
        bm.faces.new((first_ring[inext], first_ring[i], rear_v))

    return finalize_bmesh_to_object(bm, name, col, mat, smooth=True)


# =============================================================================
# 3. EYES: EYE_WHITE_L/R & EYE_PUPIL_L/R
# =============================================================================
def create_dome_disc_bmesh(radius: float, front_bulge: float, back_depth: float, n_seg=36, n_rings=6):
    """
    Creates a smooth watertight rounded button/lens centered at origin facing +Z
    (front dome at +Z up to front_bulge, back plug at -Z down to -back_depth).
    """
    bm = bmesh.new()
    rings = []

    # Back cap pole
    back_pole = bm.verts.new((0.0, 0.0, -back_depth))

    # Back rim ring (slightly beveled inward)
    r_back = [
        bm.verts.new((radius * 0.96 * math.cos(2 * math.pi * i / n_seg),
                      radius * 0.96 * math.sin(2 * math.pi * i / n_seg),
                      -back_depth))
        for i in range(n_seg)
    ]
    rings.append(r_back)

    # Outer cylindrical side shoulder (at z = 0)
    r_mid = [
        bm.verts.new((radius * math.cos(2 * math.pi * i / n_seg),
                      radius * math.sin(2 * math.pi * i / n_seg),
                      0.0))
        for i in range(n_seg)
    ]
    rings.append(r_mid)

    # Smooth convex front dome rings
    for k in range(1, n_rings):
        ang = (k / n_rings) * (math.pi * 0.5)
        rad = radius * math.cos(ang)
        z = front_bulge * math.sin(ang)
        ring = [
            bm.verts.new((rad * math.cos(2 * math.pi * i / n_seg),
                          rad * math.sin(2 * math.pi * i / n_seg),
                          z))
            for i in range(n_seg)
        ]
        rings.append(ring)

    front_pole = bm.verts.new((0.0, 0.0, front_bulge))

    # Connect back pole
    for i in range(n_seg):
        inext = (i + 1) % n_seg
        bm.faces.new((back_pole, rings[0][inext], rings[0][i]))

    # Connect rings
    for r in range(len(rings) - 1):
        a, b = rings[r], rings[r + 1]
        for i in range(n_seg):
            inext = (i + 1) % n_seg
            bm.faces.new((a[i], a[inext], b[inext], b[i]))

    # Connect front pole
    last = rings[-1]
    for i in range(n_seg):
        inext = (i + 1) % n_seg
        bm.faces.new((last[i], last[inext], front_pole))

    return bm


def build_eyes(col, mat_white, mat_pupil):
    """
    Build Eye_White_L & Eye_Pupil_L seated cleanly on Head_Upper's left cheek (+X),
    oriented outward + slightly forward (~38 deg), then mirror accurately to R (-X).
    """
    t_eye = 0.35
    th_eye = 0.36  # ~20.6 deg above equator on upper cheek

    p0 = head_surface_point(t_eye, th_eye)
    # Estimate local outward normal on Head_Upper via finite differences
    pt_t = head_surface_point(t_eye + 0.01, th_eye) - p0
    pt_th = head_surface_point(t_eye, th_eye + 0.01) - p0
    # Cross product pointing outward (+X, -Y, +Z)
    n_out = pt_th.cross(pt_t).normalized()
    if n_out.x < 0:
        n_out = -n_out
    # Blend slightly more forward/outward so eyes read super cleanly in Front + Side + 3/4 views
    n_eye = (n_out * 0.80 + Vector((0.74, -0.64, 0.16)).normalized() * 0.20).normalized()

    # Build orthonormal frame with +Z along n_eye
    up_ref = Vector((0.0, 0.0, 1.0))
    x_ax = up_ref.cross(n_eye).normalized()
    y_ax = n_eye.cross(x_ax).normalized()
    rot_mat = Matrix((
        (x_ax.x, y_ax.x, n_eye.x, 0.0),
        (x_ax.y, y_ax.y, n_eye.y, 0.0),
        (x_ax.z, y_ax.z, n_eye.z, 0.0),
        (0.0,    0.0,    0.0,     1.0),
    ))

    # Seat white sclera cleanly on Head_Upper so the white circle is 100% crisp & unclipped
    eye_center_white = p0 + n_eye * 0.002

    bm_w = create_dome_disc_bmesh(radius=0.165, front_bulge=0.032, back_depth=0.075, n_seg=36, n_rings=6)
    bmesh.ops.transform(bm_w, matrix=Matrix.Translation(eye_center_white) @ rot_mat, verts=bm_w.verts)
    eye_white_l = finalize_bmesh_to_object(bm_w, "Eye_White_L", col, mat_white, smooth=True)

    # Pupil concentric, protruding +0.011 above Eye_White front surface (spec: 0.008 - 0.015)
    pupil_offset = 0.011
    eye_center_pupil = eye_center_white + n_eye * pupil_offset
    bm_p = create_dome_disc_bmesh(radius=0.110, front_bulge=0.032, back_depth=0.032, n_seg=36, n_rings=6)
    bmesh.ops.transform(bm_p, matrix=Matrix.Translation(eye_center_pupil) @ rot_mat, verts=bm_p.verts)
    eye_pupil_l = finalize_bmesh_to_object(bm_p, "Eye_Pupil_L", col, mat_pupil, smooth=True)
    eye_pupil_l.visible_shadow = False  # Spec: disable Cast Shadow on pupil

    # Exact symmetry to Right (-X)
    eye_white_r = mirror_mesh_object_x(eye_white_l, "Eye_White_R", col)
    eye_pupil_r = mirror_mesh_object_x(eye_pupil_l, "Eye_Pupil_R", col)
    eye_pupil_r.visible_shadow = False

    return eye_white_l, eye_pupil_l, eye_white_r, eye_pupil_r


# =============================================================================
# 4. REUSABLE 3D PILLOW FIN BUILDER (WATERTIGHT, THICKNESS >= 0.04)
# =============================================================================
def build_pillow_fin(
    name: str,
    outline_yz,
    center_yz,
    half_thickness_fn,
    col,
    mat,
    n_face_rings=4,
    edge_bevel_steps=3,
):
    """
    Builds a plump, 100% watertight, smooth-edged 3D pillow/airfoil solid in the
    YZ plane (thickness along +/-X) from a closed star-shaped 2D outline `outline_yz`.
    Minimum full thickness is strictly >= 0.04 everywhere (no paper-thin edges).
    """
    n_pts = len(outline_yz)
    cy, cz = center_yz
    bm = bmesh.new()

    # Cross-section profile from center pole (r=0) -> outer face -> rounded rim -> -X face -> -X pole
    # Build sequence of (radial_scale_r, x_scale_factor) profiles
    # Note: to form a crisp semicircular rounded rim, outer face reaches r = 1 - rim_frac,
    # then wraps cleanly via cosine/sine over edge_bevel_steps to r = 1.0 (x = 0) and back.
    rim_frac = 0.08

    # Construct rings: first +X pole, then +X face rings, then rim rings, then -X face rings, then -X pole
    def eval_ring(r_scale, x_factor):
        verts = []
        for (oy, oz) in outline_yz:
            y = cy + (oy - cy) * r_scale
            z = cz + (oz - cz) * r_scale
            ht = half_thickness_fn(y, z, r_scale)
            x = ht * x_factor
            verts.append(bm.verts.new((x, y, z)))
        return verts

    pos_pole = bm.verts.new((half_thickness_fn(cy, cz, 0.0), cy, cz))
    neg_pole = bm.verts.new((-half_thickness_fn(cy, cz, 0.0), cy, cz))

    rings = []
    # +X face rings (r from ~0.2 to 1 - rim_frac)
    for k in range(1, n_face_rings + 1):
        frac = k / n_face_rings
        r = (1.0 - rim_frac) * frac
        # Gentle pillow dome profile across face
        xf = math.sqrt(max(0.15, 1.0 - 0.25 * (frac ** 2)))
        rings.append(eval_ring(r, +xf))

    # Rounded semicircular rim wrapping from +X shoulder -> X=0 crest -> -X shoulder
    edge_xf = math.sqrt(1.0 - 0.25)  # matches k = n_face_rings
    for s in range(1, edge_bevel_steps * 2):
        ang = (s / (edge_bevel_steps * 2)) * math.pi  # 0 (at +X) -> pi/2 (crest) -> pi (at -X)
        r = (1.0 - rim_frac) + rim_frac * math.sin(ang)
        xf = edge_xf * math.cos(ang)
        rings.append(eval_ring(r, xf))

    # -X face rings (mirror back toward -X pole)
    for k in range(n_face_rings, 0, -1):
        frac = k / n_face_rings
        r = (1.0 - rim_frac) * frac
        xf = math.sqrt(max(0.15, 1.0 - 0.25 * (frac ** 2)))
        rings.append(eval_ring(r, -xf))

    # Connect +X pole -> rings[0]
    for i in range(n_pts):
        inext = (i + 1) % n_pts
        bm.faces.new((pos_pole, rings[0][i], rings[0][inext]))

    # Connect consecutive rings
    for r_idx in range(len(rings) - 1):
        a = rings[r_idx]
        b = rings[r_idx + 1]
        for i in range(n_pts):
            inext = (i + 1) % n_pts
            bm.faces.new((a[i], b[i], b[inext], a[inext]))

    # Connect rings[-1] -> -X pole
    last = rings[-1]
    for i in range(n_pts):
        inext = (i + 1) % n_pts
        bm.faces.new((last[i], neg_pole, last[inext]))

    return finalize_bmesh_to_object(bm, name, col, mat, smooth=True)


# =============================================================================
# 5. TAIL_PEDUNCLE & TAIL_CAUDAL_FIN
# =============================================================================
def build_tail(col, mat):
    """
    Tail_Peduncle + Tail_Caudal_Fin attached cleanly to rear face of Box_Body (Y = +0.815),
    protruding 1.03 to Y = +1.845, rooted 0.06 inside Box_Body.
    """
    hy = BOX_Y * 0.5  # 0.815

    # --- A. Tail_Peduncle (lofted elliptical waist, Y = +0.755 -> +1.42) ---
    y_start = hy - 0.06   # +0.755 (embedded 0.06 inside Box_Body)
    y_end = hy + 0.60     # +1.415 (blends smoothly inside Caudal Fin core)
    n_len = 18
    n_rad = 32

    bm_p = bmesh.new()
    rings = []
    for i in range(n_len + 1):
        u = i / n_len
        y = y_start + (y_end - y_start) * u
        # Smooth waist taper: fuller at box rear, slimming smoothly to waist around y=1.30
        t_box = max(0.0, (y - hy) / 0.50)
        ease = 0.5 - 0.5 * math.cos(min(1.0, t_box) * math.pi)
        rx = 0.215 * (1.0 - ease) + 0.088 * ease
        rz = 0.315 * (1.0 - ease) + 0.162 * ease
        # Beyond waist (y > hy + 0.50), taper smoothly inside caudal fin so no ridge shows
        if t_box > 1.0:
            inside = (t_box - 1.0) / 0.20
            rx *= (1.0 - 0.35 * inside)
            rz *= (1.0 - 0.25 * inside)

        ring = []
        for j in range(n_rad):
            th = 2.0 * math.pi * (j / n_rad)
            ring.append(bm_p.verts.new((rx * math.cos(th), y, rz * math.sin(th))))
        rings.append(ring)

    for r in range(n_len):
        a, b = rings[r], rings[r + 1]
        for j in range(n_rad):
            jn = (j + 1) % n_rad
            bm_p.faces.new((a[j], b[j], b[jn], a[jn]))

    # Cap front & back ends watertight
    front_c = bm_p.verts.new((0.0, y_start, 0.0))
    back_c = bm_p.verts.new((0.0, y_end, 0.0))
    for j in range(n_rad):
        jn = (j + 1) % n_rad
        bm_p.faces.new((rings[0][jn], rings[0][j], front_c))
        bm_p.faces.new((rings[-1][j], rings[-1][jn], back_c))

    tail_peduncle = finalize_bmesh_to_object(bm_p, "Tail_Peduncle", col, mat, smooth=True)

    # --- B. Tail_Caudal_Fin (2-lobed rounded heart/fan solid, Y = +1.24 -> +1.845) ---
    y_waist = hy + 0.425  # +1.240 (embedded cleanly inside peduncle waist)
    y_tip = hy + TAIL_LEN # +1.845 (exact 1.03 protrusion behind box)
    y_notch = y_tip - 0.145  # +1.700 gentle V-notch center

    ctrl_pts = [
        (y_waist,        0.00),
        (y_waist + 0.05, 0.145),
        (y_waist + 0.16, 0.235),
        (y_waist + 0.32, 0.395),
        (y_tip - 0.13,   0.450),  # Upper lobe peak height
        (y_tip - 0.02,   0.375),  # Upper lobe rounded outer crest
        (y_tip,          0.235),  # Upper lobe rearmost tip (exact Y = +1.845)
        (y_tip - 0.04,   0.105),
        (y_notch,        0.000),  # Soft central V-notch
        (y_tip - 0.04,  -0.105),
        (y_tip,         -0.235),  # Lower lobe rearmost tip
        (y_tip - 0.02,  -0.375),  # Lower lobe rounded outer crest
        (y_tip - 0.13,  -0.450),  # Lower lobe peak height
        (y_waist + 0.32,-0.395),
        (y_waist + 0.16,-0.235),
        (y_waist + 0.05,-0.145),
    ]
    outline = sample_closed_catmull_rom(ctrl_pts, subs_per_seg=4)  # 64 smooth vertices

    def caudal_half_thick(y, z, r_scale):
        # Match peduncle waist thickness (~0.086) seamlessly and taper gently to >=0.032 half-thick (>=0.064 full)
        u = max(0.0, min(1.0, (y - y_waist) / (y_tip - y_waist)))
        base_ht = 0.058 * ((1.0 - u) ** 1.25) + 0.033
        return max(0.030, base_ht)

    tail_caudal = build_pillow_fin(
        "Tail_Caudal_Fin",
        outline_yz=outline,
        center_yz=(y_waist + 0.24, 0.0),
        half_thickness_fn=caudal_half_thick,
        col=col,
        mat=mat,
        n_face_rings=5,
        edge_bevel_steps=3,
    )

    return tail_peduncle, tail_caudal


def sample_closed_catmull_rom(pts, subs_per_seg=4):
    """Centripetal/uniform closed Catmull-Rom spline sampler for silky smooth outlines."""
    n = len(pts)
    out = []
    for i in range(n):
        p0 = pts[(i - 1) % n]
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        p3 = pts[(i + 2) % n]
        for s in range(subs_per_seg):
            t = s / subs_per_seg
            t2 = t * t
            t3 = t2 * t
            y = 0.5 * (
                (2.0 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3
            )
            z = 0.5 * (
                (2.0 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3
            )
            out.append((y, z))
    return out


# =============================================================================
# 6. YELLOW FINS & SUPPORT LEGS (ALL WATERTIGHT, ROOTED 0.04-0.06 INSIDE BOX)
# =============================================================================
def build_fins(col, mat):
    hy = BOX_Y * 0.5  # 0.815
    hz = BOX_Z * 0.5  # 0.50

    # --- A. Fin_Dorsal (peak +0.38 above box top -> Z_rel = +0.88, thickness ~0.08) ---
    # Strictly star-convex around center_yz=(+0.32, hz+0.16) so zero crease/fold ever occurs!
    dorsal_ctrl = [
        (-0.46, hz - 0.06),  # Front root embedded 0.06 inside box top
        (-0.36, hz + 0.14),
        (-0.12, hz + 0.31),
        (+0.18, hz + 0.38),  # Graceful peak (+0.38 above box top)
        (+0.52, hz + 0.36),
        (+0.82, hz + 0.25),
        (+1.03, hz + 0.08),
        (+1.08, hz - 0.06),  # Rounded rear overhang tucking cleanly above peduncle
        (+0.92, hz - 0.11),
        (+0.58, hz - 0.08),  # Smooth convex lower base buried inside box/peduncle
        (+0.15, hz - 0.06),
        (-0.20, hz - 0.06),
    ]
    dorsal_outline = sample_closed_catmull_rom(dorsal_ctrl, subs_per_seg=4)
    fin_dorsal = build_pillow_fin(
        "Fin_Dorsal",
        outline_yz=dorsal_outline,
        center_yz=(+0.32, hz + 0.16),
        half_thickness_fn=lambda y, z, r: 0.043 * (1.0 - 0.16 * r),  # thickness ~0.086 -> 0.072
        col=col,
        mat=mat,
        n_face_rings=6,
        edge_bevel_steps=3,
    )

    # --- B. Fin_Anal (centered at X=0 under rear bottom of box & peduncle) ---
    # Lowest point Z_rel ~ -0.735 (stays ~0.085 above minZ so pelvic legs alone stand on Y=0)
    anal_ctrl = [
        (+0.38, -hz + 0.06),  # Front root embedded 0.06 inside box bottom
        (+0.45, -hz - 0.09),
        (+0.62, -hz - 0.21),
        (+0.82, -hz - 0.235), # Rounded bottom crest
        (+1.00, -hz - 0.14),
        (+1.08, -hz + 0.03),  # Rear curl tucking into tail peduncle
        (+1.00, -hz + 0.16),
        (+0.82, -hz + 0.11),
        (+0.60, -hz + 0.06),
    ]
    anal_outline = sample_closed_catmull_rom(anal_ctrl, subs_per_seg=4)
    fin_anal = build_pillow_fin(
        "Fin_Anal",
        outline_yz=anal_outline,
        center_yz=(+0.74, -hz - 0.04),
        half_thickness_fn=lambda y, z, r: 0.040 * (1.0 - 0.16 * r),  # thickness ~0.080 -> 0.067
        col=col,
        mat=mat,
        n_face_rings=4,
        edge_bevel_steps=3,
    )

    # --- C. Fin_Pectoral_L (fan/teardrop fin at lower-front box side) & mirror to R ---
    # Built in local fin coordinates: root at (0,0,0), extends along +Y_loc (length 0.45),
    # vertical fan spread along Z_loc (height ~0.28), thickness along X_loc (~0.068).
    pec_ctrl = [
        (-0.04,  0.048),
        (+0.05,  0.105),
        (+0.22,  0.148),
        (+0.37,  0.128),
        (+0.45,  0.030),
        (+0.43, -0.082),
        (+0.32, -0.148),
        (+0.16, -0.128),
        (+0.03, -0.075),
        (-0.04, -0.042),
    ]
    pec_outline = sample_closed_catmull_rom(pec_ctrl, subs_per_seg=4)
    fin_pec_l = build_pillow_fin(
        "Fin_Pectoral_L",
        outline_yz=pec_outline,
        center_yz=(+0.21, 0.0),
        half_thickness_fn=lambda y, z, r: 0.035 * (1.0 - 0.20 * r),  # thickness ~0.070 -> 0.056
        col=col,
        mat=mat,
        n_face_rings=5,
        edge_bevel_steps=3,
    )
    # Orient & seat Fin_Pectoral_L: root embedded 0.045 inside box (+X side, lower-front corner)
    # Local +Y sweeps outward (+X) & backward (+Y) at ~44 deg from box wall, slight downward tilt
    pec_root = Vector((BOX_X * 0.5 - 0.042, -0.64, -0.29))
    pec_rot = Euler((math.radians(-13.0), math.radians(8.0), math.radians(-44.0)), "XYZ").to_matrix().to_4x4()
    pec_xform = Matrix.Translation(pec_root) @ pec_rot
    fin_pec_l.data.transform(pec_xform)
    fin_pec_l.data.update()
    fin_pec_r = mirror_mesh_object_x(fin_pec_l, "Fin_Pectoral_R", col)

    # --- D. Fin_Pelvic_L (grounded support peg/fin, splayed \ /) & mirror to R ---
    # Built as a buttery-smooth rounded paddle/capsule along -Z_loc with true ellipsoidal tip cap
    bm_pel = bmesh.new()
    n_seg = 28
    n_shaft = 10
    n_cap = 6
    shaft_len = 0.35
    tip_z_rad = 0.095  # smooth rounded hemispherical bottom tip (total len = 0.445)
    rings = []

    top_pole = bm_pel.verts.new((0.0, 0.0, +0.03))
    # Shaft rings
    for k in range(n_shaft + 1):
        u = k / n_shaft
        z_l = -shaft_len * u
        rx = 0.062 * (1.0 - 0.08 * u)
        ry = 0.118 * (1.0 - 0.10 * u)
        y_off = 0.012 * math.sin(u * math.pi * 0.8)
        ring = [
            bm_pel.verts.new((rx * math.cos(2 * math.pi * i / n_seg),
                              y_off + ry * math.sin(2 * math.pi * i / n_seg),
                              z_l))
            for i in range(n_seg)
        ]
        rings.append(ring)

    # Smooth ellipsoidal bottom cap (angles from 0 -> pi/2)
    rx_end = 0.062 * 0.92
    ry_end = 0.118 * 0.90
    y_off_end = 0.012 * math.sin(math.pi * 0.8)
    for c in range(1, n_cap):
        ang = (c / n_cap) * (math.pi * 0.5)
        ca = math.cos(ang)
        sa = math.sin(ang)
        z_l = -shaft_len - tip_z_rad * sa
        ring = [
            bm_pel.verts.new((rx_end * ca * math.cos(2 * math.pi * i / n_seg),
                              y_off_end + ry_end * ca * math.sin(2 * math.pi * i / n_seg),
                              z_l))
            for i in range(n_seg)
        ]
        rings.append(ring)

    bot_pole = bm_pel.verts.new((0.0, y_off_end, -shaft_len - tip_z_rad))

    for i in range(n_seg):
        inext = (i + 1) % n_seg
        bm_pel.faces.new((top_pole, rings[0][i], rings[0][inext]))
    for r in range(len(rings) - 1):
        a, b = rings[r], rings[r + 1]
        for i in range(n_seg):
            inext = (i + 1) % n_seg
            bm_pel.faces.new((a[i], b[i], b[inext], a[inext]))
    for i in range(n_seg):
        inext = (i + 1) % n_seg
        bm_pel.faces.new((rings[-1][i], bot_pole, rings[-1][inext]))

    fin_pel_l = finalize_bmesh_to_object(bm_pel, "Fin_Pelvic_L", col, mat, smooth=True)

    # Seat root 0.06 inside box underside, splay outward (+X ~22 deg) & sweep backward (+Y ~24 deg)
    # So legs form crisp "\ /" in Front/Back views and sweep backward in Side/Bottom views!
    pel_root = Vector((+0.22, -0.22, -hz + 0.06))
    # Rotate around X (+24 deg -> -Z tilts toward +Y backward) and around Y (-21 deg -> -Z tilts toward +X outward!)
    pel_rot = Euler((math.radians(+24.0), math.radians(-21.0), math.radians(-10.0)), "XYZ").to_matrix().to_4x4()
    fin_pel_l.data.transform(Matrix.Translation(pel_root) @ pel_rot)
    fin_pel_l.data.update()

    fin_pel_r = mirror_mesh_object_x(fin_pel_l, "Fin_Pelvic_R", col)

    return fin_dorsal, fin_anal, fin_pec_l, fin_pec_r, fin_pel_l, fin_pel_r


# =============================================================================
# 7. GLOBAL GROUNDING (EXACT minZ = 0.000) & OPTIONAL GLOBAL_SCALE
# =============================================================================
def ground_and_scale_meshes(meshes):
    """
    Shifts all mesh vertices vertically so exact global minZ == 0.000000
    (becomes minY == 0.000000 in glTF Y-Up), then applies GLOBAL_SCALE cleanly
    into mesh vertex coordinates so every object keeps Scale=(1,1,1), Loc=(0,0,0).
    Returns z_shift (in pre-scale units) and final box_center_z (in post-scale units).
    """
    min_z = min(v.co.z for obj in meshes for v in obj.data.vertices)
    z_shift = -min_z

    mat_xform = Matrix.Scale(GLOBAL_SCALE, 4) @ Matrix.Translation((0.0, 0.0, z_shift))
    for obj in meshes:
        obj.data.transform(mat_xform)
        obj.data.update()
        obj.location = (0.0, 0.0, 0.0)
        obj.rotation_euler = (0.0, 0.0, 0.0)
        obj.scale = (1.0, 1.0, 1.0)

    box_center_z = z_shift * GLOBAL_SCALE
    return z_shift, box_center_z


# =============================================================================
# 8. ARMATURE (Armature_GeometricFish), HOOK_SOCKET & EXACT WEIGHT PAINTING
# =============================================================================
def build_armature_and_weights(col, meshes_dict, z_shift):
    S = GLOBAL_SCALE

    def P(x, y, z_rel):
        return Vector((x * S, y * S, (z_rel + z_shift) * S))

    hy = BOX_Y * 0.5
    hz = BOX_Z * 0.5

    arm_data = bpy.data.armatures.new("Armature_GeometricFish_Data")
    arm_data.display_type = "OCTAHEDRAL"
    arm_obj = bpy.data.objects.new("Armature_GeometricFish", arm_data)
    link_object(arm_obj, col)

    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")

    eb = arm_data.edit_bones

    def add_bone(name, head, tail, parent=None, connect=False):
        b = eb.new(name)
        b.head = head
        b.tail = tail
        if parent is not None:
            b.parent = parent
            b.use_connect = connect
        b.use_deform = True
        return b

    # Exact requested hierarchy
    b_root = add_bone("Root_Bone", Vector((0, 0, 0)), Vector((0, -0.35 * S, 0)))
    b_body = add_bone("Box_Body_Bone", P(0, 0, 0), P(0, -0.45, 0), parent=b_root)

    # Head_Bone: from front box face to snout tip
    y_tip, _, _, zc_tip, _ = head_profile(1.0)
    snout_tip_pos = P(0.0, y_tip, zc_tip)
    b_head = add_bone("Head_Bone", P(0, -hy, 0), snout_tip_pos, parent=b_body)

    # Tail chain: Tail_01 (box rear -> waist) -> Tail_02 (waist -> caudal tip)
    b_tail1 = add_bone("Tail_01", P(0, +hy, 0), P(0, +hy + 0.48, 0), parent=b_body)
    b_tail2 = add_bone("Tail_02", P(0, +hy + 0.48, 0), P(0, +hy + TAIL_LEN, 0), parent=b_tail1, connect=True)

    # Fins
    b_dorsal = add_bone("Fin_Dorsal_Bone", P(0, +0.18, +hz), P(0, +0.28, +hz + 0.38), parent=b_body)
    b_pec_l  = add_bone("Fin_Pectoral_L", P(+0.50, -0.64, -0.29), P(+0.82, -0.32, -0.38), parent=b_body)
    b_pec_r  = add_bone("Fin_Pectoral_R", P(-0.50, -0.64, -0.29), P(-0.82, -0.32, -0.38), parent=b_body)
    b_pel_l  = add_bone("Fin_Pelvic_L", P(+0.22, -0.22, -hz), P(+0.37, -0.04, -z_shift), parent=b_body)
    b_pel_r  = add_bone("Fin_Pelvic_R", P(-0.22, -0.22, -hz), P(-0.37, -0.04, -z_shift), parent=b_body)
    b_anal   = add_bone("Fin_Anal_Bone", P(0, +0.70, -hz), P(0, +0.86, -hz - 0.24), parent=b_body)

    # Align bone rolls cleanly (Z-up consistent for yaw/pitch/roll intuition)
    for b in eb:
        b.roll = 0.0

    bpy.ops.object.mode_set(mode="OBJECT")

    # Set XYZ Euler rotation mode on all pose bones for clean animation curves
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "XYZ"

    # --- Attachment Socket: Hook_Socket at snout tip, bone-parented to Head_Bone ---
    hook_socket = bpy.data.objects.new("Hook_Socket", None)
    hook_socket.empty_display_type = "PLAIN_AXES"
    hook_socket.empty_display_size = 0.14 * S
    link_object(hook_socket, col)
    hook_socket.parent = arm_obj
    hook_socket.parent_type = "BONE"
    hook_socket.parent_bone = "Head_Bone"
    # In Blender BONE parenting, local origin is the bone's TAIL (which is exact snout_tip_pos!)
    hook_socket.matrix_parent_inverse = Matrix.Identity(4)
    hook_socket.location = (0.0, 0.0, 0.0)
    hook_socket.rotation_euler = (0.0, 0.0, 0.0)
    hook_socket.scale = (1.0, 1.0, 1.0)

    # --- Bind all character meshes to Armature with EXACT programmatic weights ---
    def cosine_ramp(val, a, b):
        if val <= a:
            return 0.0
        if val >= b:
            return 1.0
        t = (val - a) / (b - a)
        return 0.5 - 0.5 * math.cos(t * math.pi)

    def bind_mesh(obj, weight_fn):
        obj.parent = arm_obj
        obj.parent_type = "OBJECT"
        obj.matrix_parent_inverse = Matrix.Identity(4)
        mod = obj.modifiers.new(name="Armature", type="ARMATURE")
        mod.object = arm_obj
        mod.use_vertex_groups = True

        vgroups = {}
        def get_vg(bname):
            if bname not in vgroups:
                vgroups[bname] = obj.vertex_groups.new(name=bname)
            return vgroups[bname]

        for v in obj.data.vertices:
            # Evaluate in normalized pre-scale box-centered coords for crystal-clear math
            nx = v.co.x / S
            ny = v.co.y / S
            nz = (v.co.z / S) - z_shift
            w_map = weight_fn(nx, ny, nz)

            # Filter tiny weights, enforce max 4 influences, and normalize to sum = 1.0
            items = [(k, float(w)) for k, w in w_map.items() if w > 1e-6]
            items.sort(key=lambda kv: kv[1], reverse=True)
            items = items[:4]
            total = sum(w for _, w in items)
            assert total > 0.0, f"Zero weights on {obj.name} vertex {v.index}"
            for bname, w in items:
                get_vg(bname).add([v.index], w / total, "REPLACE")

    # 1. Box_Body: 100.0% RIGID LOCK to Box_Body_Bone (NEVER deforms box or 2 holes!)
    bind_mesh(meshes_dict["Box_Body"], lambda x, y, z: {"Box_Body_Bone": 1.0})

    # 2. Eyes: 100.0% RIGID LOCK to Head_Bone
    for ename in ("Eye_White_L", "Eye_Pupil_L", "Eye_White_R", "Eye_Pupil_R"):
        bind_mesh(meshes_dict[ename], lambda x, y, z: {"Head_Bone": 1.0})

    # 3. Head_Upper & Head_Lower_Jaw:
    #    100% Head_Bone ahead of Y = -0.94 (eyes & snout stay completely rigid),
    #    smooth collar transition into Box_Body_Bone across [-0.94, -0.80] so head shakes never gap!
    def head_weights(x, y, z):
        w_head = cosine_ramp(-y, hy - 0.01, hy + 0.13)
        return {"Head_Bone": w_head, "Box_Body_Bone": 1.0 - w_head}

    bind_mesh(meshes_dict["Head_Upper"], head_weights)
    bind_mesh(meshes_dict["Head_Lower_Jaw"], head_weights)

    # 4. Tail_Peduncle & Tail_Caudal_Fin:
    #    Smooth S-curve blend Box_Body_Bone -> Tail_01 -> Tail_02 across both meshes!
    def tail_weights(x, y, z):
        # Anchor deepest root inside box (y <= hy) to Box_Body_Bone -> Tail_01 by y = hy + 0.12
        w_t1_start = cosine_ramp(y, hy - 0.02, hy + 0.12)
        # Transition Tail_01 -> Tail_02 cleanly across waist y in [hy+0.34, hy+0.64]
        w_t2_frac = cosine_ramp(y, hy + 0.34, hy + 0.64)
        w_body = 1.0 - w_t1_start
        w_t1 = w_t1_start * (1.0 - w_t2_frac)
        w_t2 = w_t1_start * w_t2_frac
        return {"Box_Body_Bone": w_body, "Tail_01": w_t1, "Tail_02": w_t2}

    bind_mesh(meshes_dict["Tail_Peduncle"], tail_weights)
    bind_mesh(meshes_dict["Tail_Caudal_Fin"], tail_weights)

    # 5. Fin_Dorsal: smooth full-height gradient from box roof to crest (zero bend crease!)
    bind_mesh(
        meshes_dict["Fin_Dorsal"],
        lambda x, y, z: (lambda w: {"Fin_Dorsal_Bone": w, "Box_Body_Bone": 1.0 - w})(
            cosine_ramp(z, hz - 0.02, hz + 0.32)
        ),
    )

    # 6. Fin_Anal: smooth gradient from box underside to bottom crest
    bind_mesh(
        meshes_dict["Fin_Anal"],
        lambda x, y, z: (lambda w: {"Fin_Anal_Bone": w, "Box_Body_Bone": 1.0 - w})(
            cosine_ramp(-z, hz - 0.02, hz + 0.20)
        ),
    )

    # 7. Fin_Pectoral_L / R: anchor inside box wall (|x| <= 0.515) -> Fin_Pectoral_L/R outside
    bind_mesh(
        meshes_dict["Fin_Pectoral_L"],
        lambda x, y, z: (lambda w: {"Fin_Pectoral_L": w, "Box_Body_Bone": 1.0 - w})(
            cosine_ramp(x, BOX_X * 0.5 - 0.015, BOX_X * 0.5 + 0.12)
        ),
    )
    bind_mesh(
        meshes_dict["Fin_Pectoral_R"],
        lambda x, y, z: (lambda w: {"Fin_Pectoral_R": w, "Box_Body_Bone": 1.0 - w})(
            cosine_ramp(-x, BOX_X * 0.5 - 0.015, BOX_X * 0.5 + 0.12)
        ),
    )

    # 8. Fin_Pelvic_L / R: anchor inside box bottom (z >= -hz) -> Fin_Pelvic_L/R along peg
    bind_mesh(
        meshes_dict["Fin_Pelvic_L"],
        lambda x, y, z: (lambda w: {"Fin_Pelvic_L": w, "Box_Body_Bone": 1.0 - w})(
            cosine_ramp(-z, hz - 0.01, hz + 0.08)
        ),
    )
    bind_mesh(
        meshes_dict["Fin_Pelvic_R"],
        lambda x, y, z: (lambda w: {"Fin_Pelvic_R": w, "Box_Body_Bone": 1.0 - w})(
            cosine_ramp(-z, hz - 0.01, hz + 0.08)
        ),
    )

    arm_obj.select_set(False)
    return arm_obj, hook_socket


# =============================================================================
# 9. FOUR SEAMLESS LOOP ANIMATION ACTIONS (30 FPS, BLENDER 5.3 NLA STRIPS)
# =============================================================================
def reset_pose(arm_obj):
    for pb in arm_obj.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)


def create_action_and_nla(arm_obj, act_name: str, n_frames: int, pose_fn, step: int = 2):
    """
    Creates a Blender 5.3 Slotted Action with seamless cyclic keyframes on frames [0..n_frames],
    smooth Bezier tangents, and pushes it onto a dedicated identically named NLA track.
    """
    if arm_obj.animation_data is None:
        arm_obj.animation_data_create()

    act = bpy.data.actions.new(name=act_name)
    arm_obj.animation_data.action = act
    reset_pose(arm_obj)

    frames = list(range(0, n_frames, step))
    if frames[-1] != n_frames:
        frames.append(n_frames)

    for f in frames:
        # Phase in [0, 2*pi] — exact wrap so frame 0 == frame n_frames!
        phase = 2.0 * math.pi * ((f % n_frames) / float(n_frames))
        reset_pose(arm_obj)
        pose_fn(arm_obj.pose.bones, phase)
        for pb in arm_obj.pose.bones:
            if pb.name == "Root_Bone":
                continue
            pb.keyframe_insert(data_path="rotation_euler", frame=f)
            if pb.name == "Box_Body_Bone":
                pb.keyframe_insert(data_path="location", frame=f)

    slot = arm_obj.animation_data.action_slot
    cb = anim_utils.action_get_channelbag_for_slot(act, slot)
    if cb is not None:
        for fc in cb.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "BEZIER"
                kp.handle_left_type = "AUTO_CLAMPED"
                kp.handle_right_type = "AUTO_CLAMPED"
            fc.update()

    act.use_frame_range = True
    act.frame_start = 0
    act.frame_end = n_frames
    act.use_cyclic = True

    # Push onto dedicated NLA track named identically to the Action
    track = arm_obj.animation_data.nla_tracks.new()
    track.name = act_name
    track.mute = False
    strip = track.strips.new(act_name, 0, act)
    strip.name = act_name
    if hasattr(strip, "action_slot") and slot is not None:
        strip.action_slot = slot
    strip.action_frame_start = 0
    strip.action_frame_end = n_frames
    strip.frame_start = 0
    strip.frame_end = n_frames

    # Clear active action before next one
    arm_obj.animation_data.action = None
    reset_pose(arm_obj)
    return act, slot


def build_animations(arm_obj):
    S = GLOBAL_SCALE
    D = math.radians

    # NOTE ON POSE BONE LOCAL AXES (all bones roll = 0):
    # - Box_Body_Bone & Head_Bone point along world -Y:
    #     local +X = world +X -> +rot_x pitches nose (-Y) UP toward +Z; -rot_x pitches nose DOWN toward -Z!
    #     local +Y = world -Y -> rot_y rolls body left/right
    #     local +Z = world -Z -> rot_z yaws nose left/right
    # - Tail_01 / Tail_02 point along world +Y:
    #     local +X = world -X -> rot_x pitches tail up/down
    #     local +Z = world +Z -> rot_z yaws tail left/right horizontally!
    # - Fin_Pectoral_L points (+X, +Y, -Z); Fin_Pectoral_R points (-X, +Y, -Z):
    #     keep pectoral flaps strictly outward (never swinging inward into Box_Body wall!)

    # 1. Swim (40 frames, 30 FPS — smooth sinusoidal S-wave hover swim)
    def pose_swim(pb, ph):
        s1 = math.sin(ph)
        c1 = math.cos(ph)
        s2 = math.sin(2.0 * ph)

        # Gentle counter-yaw + subtle vertical bob + slight lateral sway & roll
        pb["Box_Body_Bone"].location = (0.025 * S * s1, 0.0, 0.025 * S * s2)
        pb["Box_Body_Bone"].rotation_euler = (D(2.0 * c1), D(3.0 * s1), D(5.5 * s1))

        # Subtle head counter-stabilization
        pb["Head_Bone"].rotation_euler = (D(-1.5 * c1), 0.0, D(-3.5 * s1))

        # S-wave tail propulsion (Tail_02 lags Tail_01 by ~70 deg)
        pb["Tail_01"].rotation_euler = (0.0, 0.0, D(22.0 * s1))
        pb["Tail_02"].rotation_euler = (0.0, 0.0, D(28.0 * math.sin(ph - 1.22)))

        # Rhythmic outward-biased sculling on pectoral fins (zero clipping into box side!)
        flap = 0.5 + 0.5 * s1  # [0..1]
        pb["Fin_Pectoral_L"].rotation_euler = (D(8.0 * c1), D(5.0 * s1), D(-2.0 - 16.0 * flap))
        pb["Fin_Pectoral_R"].rotation_euler = (D(8.0 * c1), D(-5.0 * s1), D(+2.0 + 16.0 * flap))

        # Gentle water-flow sway on dorsal, anal & pelvic fins
        pb["Fin_Dorsal_Bone"].rotation_euler = (0.0, D(5.5 * math.sin(ph - 0.5)), 0.0)
        pb["Fin_Anal_Bone"].rotation_euler = (0.0, D(-8.0 * math.sin(ph - 0.7)), 0.0)
        pb["Fin_Pelvic_L"].rotation_euler = (D(6.0 * s1), D(4.0 * c1), 0.0)
        pb["Fin_Pelvic_R"].rotation_euler = (D(-6.0 * s1), D(-4.0 * c1), 0.0)

    # 2. Bite_Struggle (24 frames, 30 FPS — frantic hook bite thrashing)
    def pose_bite_struggle(pb, ph):
        s1 = math.sin(ph)
        s2 = math.sin(2.0 * ph)
        c2 = math.cos(2.0 * ph)

        # Vigorous side-to-side & up-down jerks on body & head
        pb["Box_Body_Bone"].location = (0.038 * S * s2, 0.025 * S * c2, 0.030 * S * s1)
        pb["Box_Body_Bone"].rotation_euler = (D(8.0 * s1), D(11.0 * s2), D(-14.0 * s2))
        pb["Head_Bone"].rotation_euler = (D(9.0 * c2), D(5.0 * s1), D(12.0 * s2))

        # Rapid wide-amplitude tail thrashing (2 strokes per loop)
        pb["Tail_01"].rotation_euler = (D(6.0 * s1), 0.0, D(-32.0 * s2))
        pb["Tail_02"].rotation_euler = (0.0, 0.0, D(-38.0 * math.sin(2.0 * ph - 1.1)))

        # Frantic outward paddling on pectoral & pelvic fins
        flap_l = 0.5 + 0.5 * c2
        flap_r = 0.5 - 0.5 * c2
        pb["Fin_Pectoral_L"].rotation_euler = (D(18.0 * s2), D(10.0 * c2), D(-4.0 - 24.0 * flap_l))
        pb["Fin_Pectoral_R"].rotation_euler = (D(-18.0 * s2), D(10.0 * c2), D(+4.0 + 24.0 * flap_r))
        pb["Fin_Pelvic_L"].rotation_euler = (D(16.0 * s2), D(10.0 * c2), 0.0)
        pb["Fin_Pelvic_R"].rotation_euler = (D(-16.0 * s2), D(-10.0 * c2), 0.0)
        pb["Fin_Dorsal_Bone"].rotation_euler = (0.0, D(10.0 * s2), 0.0)
        pb["Fin_Anal_Bone"].rotation_euler = (0.0, D(-12.0 * s2), 0.0)

    # 3. Pull_Line (32 frames, 30 FPS — diving & pulling hard against Hook_Socket)
    def pose_pull_line(pb, ph):
        s2 = math.sin(2.0 * ph)
        c2 = math.cos(2.0 * ph)
        s1 = math.sin(ph)

        # Negative rot_x pitches nose (-Y) DOWN (-18 deg) diving hard away from Hook_Socket!
        pb["Box_Body_Bone"].location = (0.018 * S * s2, 0.045 * S * (0.5 + 0.5 * s1), 0.14 * S)
        pb["Box_Body_Bone"].rotation_euler = (D(-18.0 + 3.0 * s1), D(5.0 * s2), D(7.5 * s2))

        # Head braces slightly upward pulling against taut fishing line
        pb["Head_Bone"].rotation_euler = (D(6.0 + 2.0 * c2), 0.0, D(-4.0 * s2))

        # High-frequency powerful double tail strokes
        pb["Tail_01"].rotation_euler = (0.0, 0.0, D(28.0 * s2))
        pb["Tail_02"].rotation_euler = (0.0, 0.0, D(36.0 * math.sin(2.0 * ph - 1.15)))

        # Pectoral fins swept outward-back with rapid power pulses (never clipping wall)
        flap = 0.5 + 0.5 * c2
        pb["Fin_Pectoral_L"].rotation_euler = (D(10.0 * s2), D(6.0 * c2), D(-2.0 - 14.0 * flap))
        pb["Fin_Pectoral_R"].rotation_euler = (D(10.0 * s2), D(-6.0 * c2), D(+2.0 + 14.0 * flap))
        pb["Fin_Pelvic_L"].rotation_euler = (D(-12.0 + 8.0 * s2), 0.0, 0.0)
        pb["Fin_Pelvic_R"].rotation_euler = (D(-12.0 - 8.0 * s2), 0.0, 0.0)
        pb["Fin_Dorsal_Bone"].rotation_euler = (0.0, D(7.0 * s2), 0.0)
        pb["Fin_Anal_Bone"].rotation_euler = (0.0, D(-9.0 * s2), 0.0)

    # 4. Caught_Tail_Flail (28 frames, 30 FPS — dangling nose-UP by Hook_Socket, frantic tail flail)
    def pose_caught_tail_flail(pb, ph):
        s2 = math.sin(2.0 * ph)
        c2 = math.cos(2.0 * ph)
        s1 = math.sin(ph)

        # Positive rot_x (+54 deg) pitches nose (-Y) UP toward Hook_Socket, tail hanging DOWN!
        # Elevate cleanly so hanging tail stays above Z=0
        pb["Box_Body_Bone"].location = (0.032 * S * s2, 0.0, 0.62 * S + 0.025 * S * c2)
        pb["Box_Body_Bone"].rotation_euler = (D(54.0 + 4.0 * s1), D(13.0 * s2), D(-11.0 * c2))

        # Head strains upward toward hook line with tremor
        pb["Head_Bone"].rotation_euler = (D(10.0 + 3.0 * c2), D(4.0 * s2), D(6.0 * c2))

        # Intense rapid midair tail slapping (2 full whips per 28 frames)
        pb["Tail_01"].rotation_euler = (D(5.0 * s1), 0.0, D(35.0 * s2))
        pb["Tail_02"].rotation_euler = (0.0, 0.0, D(44.0 * math.sin(2.0 * ph - 1.05)))

        # All fins flailing outward rapidly in midair
        flap = 0.5 + 0.5 * s2
        pb["Fin_Pectoral_L"].rotation_euler = (D(20.0 * s2), D(12.0 * c2), D(-5.0 - 25.0 * flap))
        pb["Fin_Pectoral_R"].rotation_euler = (D(20.0 * s2), D(-12.0 * c2), D(+5.0 + 25.0 * flap))
        pb["Fin_Pelvic_L"].rotation_euler = (D(20.0 * s2), D(12.0 * c2), 0.0)
        pb["Fin_Pelvic_R"].rotation_euler = (D(-20.0 * s2), D(-12.0 * c2), 0.0)
        pb["Fin_Dorsal_Bone"].rotation_euler = (0.0, D(11.0 * s2), 0.0)
        pb["Fin_Anal_Bone"].rotation_euler = (0.0, D(-14.0 * s2), 0.0)

    bpy.context.scene.render.fps = 30
    actions_info = {}
    # Order tracks so Swim is on top (clean horizontal default in Blender viewport)
    for name, n_frames, fn, step in (
        ("Caught_Tail_Flail", 28, pose_caught_tail_flail, 2),
        ("Pull_Line",         32, pose_pull_line,         2),
        ("Bite_Struggle",     24, pose_bite_struggle,     2),
        ("Swim",              40, pose_swim,              2),
    ):
        act, slot = create_action_and_nla(arm_obj, name, n_frames, fn, step=step)
        actions_info[name] = (act, slot, n_frames)

    return actions_info


# =============================================================================
# 10. STUDIO LIGHTING, RENDERING & COMPOSITING (1024x1024, PURE WHITE, STANDARD)
# =============================================================================
def setup_studio(col_studio, box_center_z):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 2

    # View Transform = Standard (exact matte color accuracy matching anh2.jpg!)
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False

    # Pure White (#FFFFFF) camera background + soft neutral studio ambient for non-camera rays
    world = bpy.data.worlds.new("Studio_World")
    scene.world = world
    wn = world.node_tree.nodes
    wl = world.node_tree.links
    wn.clear()

    n_lp = wn.new("ShaderNodeLightPath")
    n_bg_cam = wn.new("ShaderNodeBackground")
    n_bg_cam.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    n_bg_cam.inputs["Strength"].default_value = 1.0

    n_bg_env = wn.new("ShaderNodeBackground")
    n_bg_env.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    n_bg_env.inputs["Strength"].default_value = 0.52

    n_mix = wn.new("ShaderNodeMixShader")
    n_out = wn.new("ShaderNodeOutputWorld")
    wl.new(n_lp.outputs["Is Camera Ray"], n_mix.inputs["Fac"])
    wl.new(n_bg_env.outputs["Background"], n_mix.inputs[1])
    wl.new(n_bg_cam.outputs["Background"], n_mix.inputs[2])
    wl.new(n_mix.outputs["Shader"], n_out.inputs["Surface"])

    S = GLOBAL_SCALE
    target = Vector((0.0, 0.05 * S, box_center_z))

    def add_area_light(name, loc, energy, size):
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy * (S * S)
        ldata.size = size * S
        ldata.color = (1.0, 1.0, 1.0)
        lobj = bpy.data.objects.new(name, ldata)
        link_object(lobj, col_studio)
        lobj.location = Vector(loc) * S + Vector((0, 0, box_center_z))
        direction = target - lobj.location
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return lobj

    # Balanced soft 3-point + hole-clarity studio rig (keeps matte colors crisp & true to anh2.jpg)
    add_area_light("Key_Light",  ( 4.2, -4.5,  3.8), energy=220.0, size=5.0)
    add_area_light("Fill_Light", (-4.5, -3.2,  1.8), energy=120.0, size=6.0)
    add_area_light("Rim_Light",  (-1.8,  5.0,  3.2), energy=140.0, size=4.5)
    add_area_light("Under_Fill", ( 0.0, -1.5, -3.8), energy= 45.0, size=5.5)

    # Studio Camera (50mm lens per spec)
    cdata = bpy.data.cameras.new("Preview_Camera")
    cdata.lens = 50.0
    cdata.sensor_width = 36.0
    cam = bpy.data.objects.new("Preview_Camera", cdata)
    link_object(cam, col_studio)
    scene.camera = cam
    return cam


def aim_camera(cam, eye_pos: Vector, target_pos: Vector, ortho=False, ortho_scale=4.2):
    cam.data.type = "ORTHO" if ortho else "PERSP"
    if ortho:
        cam.data.ortho_scale = ortho_scale
    else:
        cam.data.lens = 50.0
    cam.location = eye_pos
    direction = target_pos - eye_pos
    # Handle straight-up / straight-down camera directions safely
    if abs(direction.normalized().z) > 0.999:
        up_axis = "Y"
        # Look straight down (-Z): top of image should be +X or -Y
        rot = direction.to_track_quat("-Z", "X")
        cam.rotation_euler = rot.to_euler()
    else:
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def render_to_numpy(cam, width: int, height: int, tmp_path: str) -> np.ndarray:
    scene = bpy.context.scene
    scene.camera = cam
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.filepath = tmp_path
    bpy.ops.render.render(write_still=True)

    img = bpy.data.images.load(tmp_path)
    arr = np.array(img.pixels[:], dtype=np.float32).reshape((height, width, 4))
    bpy.data.images.remove(img)
    try:
        os.remove(tmp_path)
    except OSError:
        pass
    return arr


def save_numpy_png(arr_rgba: np.ndarray, out_path: str):
    h, w, _ = arr_rgba.shape
    img = bpy.data.images.new("Composite_Out", width=w, height=h, alpha=False)
    img.pixels.foreach_set(arr_rgba.ravel())
    img.filepath_raw = out_path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def render_all_previews(cam, arm_obj, actions_info, box_center_z):
    S = GLOBAL_SCALE
    center = Vector((0.0, 0.12 * S, box_center_z + 0.04 * S))
    tmp_png = os.path.join(SCRIPT_DIR, "_tmp_panel.png")

    # -------------------------------------------------------------------------
    # 1. preview_geometric_fish.png (1024x1024: Top = 3/4 Hero, Bottom = Side 1/2)
    # -------------------------------------------------------------------------
    # Force pure REST pose so unmuted NLA tracks do NOT tilt rest renders!
    arm_obj.data.pose_position = "REST"
    arm_obj.animation_data.action = None
    bpy.context.view_layer.update()

    # Top panel (1024x512): 3/4 Front-Right view matching anh2.jpg top (fills ~75% cleanly!)
    eye_34 = center + Vector((-5.50 * S, -3.95 * S, 1.35 * S))
    aim_camera(cam, eye_34, center, ortho=False)
    panel_top = render_to_numpy(cam, 1024, 512, tmp_png)

    # Bottom panel (1024x512): Straight Side 1/2 view (-X looking +X -> pure white through BOTH holes!)
    eye_side = center + Vector((-6.75 * S, 0.0, 0.0))
    aim_camera(cam, eye_side, center, ortho=False)
    panel_bot = render_to_numpy(cam, 1024, 512, tmp_png)

    # Subtle 2px light-gray divider line between panels for clean studio presentation
    combined_preview = np.vstack([panel_bot, panel_top])
    combined_preview[511:513, :, :3] = 0.90
    save_numpy_png(combined_preview, OUT_PREVIEW)

    # -------------------------------------------------------------------------
    # 2. preview_rig_test.png (1024x1024: Top = Swim peak, Bottom = Caught_Tail_Flail peak)
    # -------------------------------------------------------------------------
    arm_obj.data.pose_position = "POSE"
    arm_obj.animation_data.use_nla = False

    # Top panel: Swim peak tail flex (frame 10 of 40) from elevated 3/4 angle showing crisp holes & bent tail
    swim_act, swim_slot, _ = actions_info["Swim"]
    arm_obj.animation_data.action = swim_act
    if swim_slot is not None:
        arm_obj.animation_data.action_slot = swim_slot
    bpy.context.scene.frame_set(10)
    bpy.context.view_layer.update()

    eye_rig_swim = center + Vector((-5.55 * S, -3.20 * S, 1.85 * S))
    aim_camera(cam, eye_rig_swim, center, ortho=False)
    panel_swim = render_to_numpy(cam, 1024, 512, tmp_png)

    # Bottom panel: Caught_Tail_Flail peak (frame 4 of 28) showing nose-UP dangle + extreme tail whip + rigid box!
    flail_act, flail_slot, _ = actions_info["Caught_Tail_Flail"]
    arm_obj.animation_data.action = flail_act
    if flail_slot is not None:
        arm_obj.animation_data.action_slot = flail_slot
    bpy.context.scene.frame_set(4)
    bpy.context.view_layer.update()

    center_flail = Vector((0.0, 0.14 * S, box_center_z + 0.56 * S))
    eye_rig_flail = center_flail + Vector((-7.60 * S, -3.40 * S, 0.85 * S))
    aim_camera(cam, eye_rig_flail, center_flail, ortho=False)
    panel_flail = render_to_numpy(cam, 1024, 512, tmp_png)

    combined_rig = np.vstack([panel_flail, panel_swim])
    combined_rig[511:513, :, :3] = 0.90
    save_numpy_png(combined_rig, OUT_RIG_TEST)

    # -------------------------------------------------------------------------
    # 3. Optional 6-view turnaround verification sheet (for internal QA vs anh1.jpg)
    # -------------------------------------------------------------------------
    arm_obj.data.pose_position = "REST"
    arm_obj.animation_data.action = None
    bpy.context.scene.frame_set(0)
    bpy.context.view_layer.update()

    if OUT_6VIEWS:
        w, h = 512, 512
        # Row 1 (top): Front, Side (-X -> nose right), 3/4 Front-Right
        aim_camera(cam, center + Vector((0.0, -5.0 * S, 0.0)), center, ortho=True, ortho_scale=2.35 * S)
        v_front = render_to_numpy(cam, w, h, tmp_png)

        aim_camera(cam, center + Vector((-5.5 * S, 0.0, 0.0)), center, ortho=True, ortho_scale=4.2 * S)
        v_side = render_to_numpy(cam, w, h, tmp_png)

        aim_camera(cam, center + Vector((-4.8 * S, -3.5 * S, 1.2 * S)), center, ortho=False)
        v_34 = render_to_numpy(cam, w, h, tmp_png)

        # Row 2 (bottom): Back, Bottom, Top
        aim_camera(cam, center + Vector((0.0, +5.0 * S, 0.0)), center, ortho=True, ortho_scale=2.35 * S)
        v_back = render_to_numpy(cam, w, h, tmp_png)

        # Bottom view (nose UP in image -> cam below looking +Z)
        cam.data.type = "ORTHO"
        cam.data.ortho_scale = 4.2 * S
        cam.location = center + Vector((0.0, 0.0, -5.5 * S))
        cam.rotation_euler = Euler((math.radians(180.0), 0.0, math.radians(180.0)), "XYZ")
        v_bot = render_to_numpy(cam, w, h, tmp_png)

        # Top view (nose RIGHT in image -> cam above looking -Z)
        cam.location = center + Vector((0.0, 0.0, +5.5 * S))
        cam.rotation_euler = Euler((0.0, 0.0, math.radians(-90.0)), "XYZ")
        v_top = render_to_numpy(cam, w, h, tmp_png)

        row_top = np.hstack([v_front, v_side, v_34])
        row_bot = np.hstack([v_back, v_bot, v_top])
        grid_6 = np.vstack([row_bot, row_top])
        os.makedirs(os.path.dirname(OUT_6VIEWS), exist_ok=True)
        save_numpy_png(grid_6, OUT_6VIEWS)

    # Restore POSE + NLA enabled for audit & export
    arm_obj.data.pose_position = "POSE"
    arm_obj.animation_data.use_nla = True
    bpy.context.view_layer.update()


# =============================================================================
# 11. EXPORT & AUTOMATED QA AUDIT (RIGID BOX TEST + TOPOLOGY + GLB PARSER)
# =============================================================================
def run_qa_audit(arm_obj, hook_socket, meshes_dict, actions_info):
    print("\n" + "=" * 72)
    print("GEOMETRIC FISH TOY — AUTOMATED QUALITY & ACCEPTANCE AUDIT")
    print("=" * 72)

    total_tris = 0
    total_verts = 0
    total_non_manifold = 0
    total_loose = 0
    total_zero_area = 0
    global_min_z = 1e9
    global_max_z = -1e9
    global_min_x, global_max_x = 1e9, -1e9
    global_min_y, global_max_y = 1e9, -1e9

    print(f"{'Mesh Name':<20} {'Verts':>8} {'Tris':>8} {'NonManif':>9} {'Loose':>6} {'ZeroArea':>9} {'MaxInf':>7}")
    print("-" * 72)

    for name, obj in meshes_dict.items():
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        verts_cnt = len(bm.verts)
        tris_cnt = sum(len(f.verts) - 2 for f in bm.faces)
        non_manif = sum(1 for e in bm.edges if not e.is_manifold)
        loose = sum(1 for v in bm.verts if not v.link_faces)
        zero_area = sum(1 for f in bm.faces if f.calc_area() < 1e-10)

        for v in bm.verts:
            global_min_x = min(global_min_x, v.co.x)
            global_max_x = max(global_max_x, v.co.x)
            global_min_y = min(global_min_y, v.co.y)
            global_max_y = max(global_max_y, v.co.y)
            global_min_z = min(global_min_z, v.co.z)
            global_max_z = max(global_max_z, v.co.z)
        bm.free()

        max_inf = max((len(v.groups) for v in obj.data.vertices), default=0)

        total_verts += verts_cnt
        total_tris += tris_cnt
        total_non_manifold += non_manif
        total_loose += loose
        total_zero_area += zero_area

        print(f"{name:<20} {verts_cnt:>8} {tris_cnt:>8} {non_manif:>9} {loose:>6} {zero_area:>9} {max_inf:>7}")

        assert non_manif == 0, f"Non-manifold edges found on {name}: {non_manif}"
        assert loose == 0, f"Loose vertices found on {name}: {loose}"
        assert max_inf <= 4, f"Too many bone influences on {name}: {max_inf}"
        assert tuple(round(s, 5) for s in obj.scale) == (1.0, 1.0, 1.0), f"Unapplied scale on {name}"

    print("-" * 72)
    print(f"{'TOTAL':<20} {total_verts:>8} {total_tris:>8} {total_non_manifold:>9} {total_loose:>6} {total_zero_area:>9}")
    print(f"\nBounding Box (Blender Z-Up / glTF Y-Up equivalent):")
    print(f"  Width  X : {global_max_x - global_min_x:.4f}  [{global_min_x:.4f}, {global_max_x:.4f}]")
    print(f"  Length Y : {global_max_y - global_min_y:.4f}  [{global_min_y:.4f}, {global_max_y:.4f}]  (glTF Z: [{-global_max_y:.4f}, {-global_min_y:.4f}])")
    print(f"  Height Z : {global_max_z - global_min_z:.4f}  [minZ={global_min_z:.6f}, maxZ={global_max_z:.4f}]  (glTF minY={global_min_z:.6f})")

    assert 8000 <= total_tris <= 25000, f"Polycount {total_tris} outside [8000, 25000] budget!"
    assert abs(global_min_z) < 1e-5, f"Grounded pivot failed: minZ = {global_min_z}"

    # Verify Box_Body is 100% locked to Box_Body_Bone
    box_obj = meshes_dict["Box_Body"]
    vg_names = [vg.name for vg in box_obj.vertex_groups]
    assert vg_names == ["Box_Body_Bone"], f"Box_Body has unexpected vertex groups: {vg_names}"
    for v in box_obj.data.vertices:
        assert len(v.groups) == 1 and abs(v.groups[0].weight - 1.0) < 1e-6

    # Rigid-box invariance test during peak Swim & Caught_Tail_Flail deformation
    arm_obj.data.pose_position = "POSE"
    arm_obj.animation_data.use_nla = False
    depsgraph = bpy.context.evaluated_depsgraph_get()
    rest_coords = [v.co.copy() for v in box_obj.data.vertices]
    sample_pairs = [(0, len(rest_coords) // 3), (10, len(rest_coords) // 2), (25, len(rest_coords) - 10)]
    rest_dists = [(rest_coords[a] - rest_coords[b]).length for a, b in sample_pairs]

    max_box_distortion = 0.0
    for test_act_name, test_frame in (("Swim", 10), ("Caught_Tail_Flail", 4)):
        act, slot, _ = actions_info[test_act_name]
        arm_obj.animation_data.action = act
        if slot is not None:
            arm_obj.animation_data.action_slot = slot
        bpy.context.scene.frame_set(test_frame)
        bpy.context.view_layer.update()
        eval_obj = box_obj.evaluated_get(depsgraph)
        eval_mesh = eval_obj.to_mesh()
        for idx, (a, b) in enumerate(sample_pairs):
            d = (eval_mesh.vertices[a].co - eval_mesh.vertices[b].co).length
            max_box_distortion = max(max_box_distortion, abs(d - rest_dists[idx]))
        eval_obj.to_mesh_clear()

    # Check Hook_Socket exact REST world position (snout tip!)
    arm_obj.data.pose_position = "REST"
    arm_obj.animation_data.action = None
    bpy.context.scene.frame_set(0)
    bpy.context.view_layer.update()
    hook_rest_pos = hook_socket.matrix_world.translation.copy()

    # Restore POSE + NLA enabled for export
    arm_obj.data.pose_position = "POSE"
    arm_obj.animation_data.use_nla = True
    reset_pose(arm_obj)
    bpy.context.view_layer.update()

    print(f"  Rigid Box_Body Max Distortion Under Peak Rig Bend: {max_box_distortion:.8f} (PASS)")
    assert max_box_distortion < 1e-5, f"Box_Body distorted by {max_box_distortion}!"

    print(f"\nArmature Bones ({len(arm_obj.data.bones)}):")
    for b in arm_obj.data.bones:
        p = b.parent.name if b.parent else "None"
        print(f"  - {b.name:<18} (parent: {p})")
    print(f"Attachment Socket: {hook_socket.name} -> bone-parented to {hook_socket.parent_bone}, rest world pos = {tuple(round(c, 4) for c in hook_rest_pos)}")
    assert abs(hook_rest_pos.x) < 1e-4, f"Hook_Socket off symmetry plane X={hook_rest_pos.x}"
    assert abs(hook_rest_pos.y - (-1.605 * GLOBAL_SCALE)) < 1e-3, f"Hook_Socket Y mismatch: {hook_rest_pos.y}"


def export_blend_and_glb(arm_obj, hook_socket, meshes_dict):
    # Ensure clean rest state before saving & exporting
    arm_obj.animation_data.action = None
    reset_pose(arm_obj)
    bpy.context.scene.frame_set(0)
    bpy.context.view_layer.update()

    # 1. Save .blend
    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)

    # 2. Export .glb — select ONLY Armature, character meshes, and Hook_Socket
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    hook_socket.select_set(True)
    for obj in meshes_dict.values():
        obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj

    bpy.ops.export_scene.gltf(
        filepath=OUT_GLB,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=False,
        export_normals=True,
        export_materials="EXPORT",
        export_skins=True,
        export_influence_nb=4,
        export_all_influences=False,
        export_animations=True,
        export_animation_mode="NLA_TRACKS",
        export_nla_strips=True,
        export_rest_position_armature=True,
        export_force_sampling=True,
        export_frame_range=False,
        export_lights=False,
        export_cameras=False,
    )

    # Inspect exported GLB JSON header directly
    glb_size = os.path.getsize(OUT_GLB)
    with open(OUT_GLB, "rb") as f:
        magic, version, length = struct.unpack("<4sII", f.read(12))
        chunk_len, chunk_type = struct.unpack("<I4s", f.read(8))
        gltf_json = json.loads(f.read(chunk_len).decode("utf-8"))

    node_names = [n.get("name", "") for n in gltf_json.get("nodes", [])]
    anim_names = [a.get("name", "") for a in gltf_json.get("animations", [])]
    cams = gltf_json.get("cameras", [])
    lights = gltf_json.get("extensions", {}).get("KHR_lights_punctual", {}).get("lights", [])

    print("\n" + "=" * 72)
    print("GLB EXPORT VERIFICATION")
    print("=" * 72)
    print(f"  File:       {OUT_GLB}")
    print(f"  Size:       {glb_size:,} bytes ({glb_size / 1024.0:.1f} KB)")
    print(f"  Cameras:    {len(cams)} (expected 0)")
    print(f"  Lights:     {len(lights)} (expected 0)")
    print(f"  Skins:      {len(gltf_json.get('skins', []))}")
    print(f"  Meshes:     {len(gltf_json.get('meshes', []))}")
    print(f"  Hook_Socket in nodes: {'Hook_Socket' in node_names}")
    print(f"  Animations ({len(anim_names)}): {anim_names}")

    assert len(cams) == 0, "GLB contains cameras!"
    assert len(lights) == 0, "GLB contains lights!"
    assert "Hook_Socket" in node_names, "Hook_Socket missing from GLB nodes!"
    for req_anim in ("Swim", "Bite_Struggle", "Pull_Line", "Caught_Tail_Flail"):
        assert req_anim in anim_names, f"Missing animation {req_anim} in GLB!"
    print("  ALL GLB CHECKS PASSED!\n")


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================
def main():
    clear_scene()
    col_char = ensure_collection("Geometric_Fish_Toy")
    col_studio = ensure_collection("Studio_Preview")

    mats = create_materials()

    # 1. Build all watertight 3D meshes around local Box_Center = (0, 0, 0)
    box_body = build_box_body(col_char, mats["Mat_Box_Body"])
    head_upper = build_head_half(True, "Head_Upper", col_char, mats["Mat_Head_Tail"])
    head_jaw = build_head_half(False, "Head_Lower_Jaw", col_char, mats["Mat_Lower_Jaw"])
    eye_wl, eye_pl, eye_wr, eye_pr = build_eyes(col_char, mats["Mat_Eye_White"], mats["Mat_Eye_Pupil"])
    tail_ped, tail_fin = build_tail(col_char, mats["Mat_Head_Tail"])
    fin_dorsal, fin_anal, fin_pec_l, fin_pec_r, fin_pel_l, fin_pel_r = build_fins(col_char, mats["Mat_Fins"])

    meshes_dict = {
        "Box_Body":        box_body,
        "Head_Upper":      head_upper,
        "Head_Lower_Jaw":  head_jaw,
        "Eye_White_L":     eye_wl,
        "Eye_Pupil_L":     eye_pl,
        "Eye_White_R":     eye_wr,
        "Eye_Pupil_R":     eye_pr,
        "Tail_Peduncle":   tail_ped,
        "Tail_Caudal_Fin": tail_fin,
        "Fin_Dorsal":      fin_dorsal,
        "Fin_Pectoral_L":  fin_pec_l,
        "Fin_Pectoral_R":  fin_pec_r,
        "Fin_Pelvic_L":    fin_pel_l,
        "Fin_Pelvic_R":    fin_pel_r,
        "Fin_Anal":        fin_anal,
    }

    # 2. Ground exact minZ = 0.000000 and apply GLOBAL_SCALE
    z_shift, box_center_z = ground_and_scale_meshes(list(meshes_dict.values()))

    # 3. Build Armature, Hook_Socket, and exact programmatic Skin Weights
    arm_obj, hook_socket = build_armature_and_weights(col_char, meshes_dict, z_shift)

    # 4. Create 4 seamless loop Actions & push to NLA tracks
    actions_info = build_animations(arm_obj)

    # 5. Setup pure-white Standard studio & render previews
    cam = setup_studio(col_studio, box_center_z)
    render_all_previews(cam, arm_obj, actions_info, box_center_z)

    # 6. Run automated topology, grounded-pivot & rigid-box QA audit
    run_qa_audit(arm_obj, hook_socket, meshes_dict, actions_info)

    # 7. Save .blend & export clean .glb + inspect GLB JSON
    export_blend_and_glb(arm_obj, hook_socket, meshes_dict)


if __name__ == "__main__":
    main()
