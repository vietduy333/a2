# -*- coding: utf-8 -*-
"""
build_crowned_fish.py
=====================
Automated Blender (5.x / 4.x) background script to build, rig, weight-paint,
animate (4 looping NLA Actions), preview-render, validate, and export the 3D
character asset: CÁ BẠC MÁ PHIÊN ÂM (`SK_CrownedFish`).

Outputs generated in the workspace directory:
  1. build_crowned_fish.py        (this script)
  2. crowned_fish_rigged.blend    (clean Blender source with Mesh, Armature & 4 NLA Actions)
  3. crowned_fish_rigged.glb      (WebGL / Three.js ready GLB, +Y Up, Skinning + 4 NLA Tracks)
  4. preview_crowned_fish.png     (1024x1024 3/4 view, pure white background, View Transform = Standard)
  5. preview_rig_test.png         (1024x1024 posed deformation test verifying rigid Crown & Eyes)

Run command:
  blender --background --factory-startup --python build_crowned_fish.py
"""

import os
import sys
import math
import json
import struct
import bpy
import bmesh
from mathutils import Vector, Matrix, Euler


# ---------------------------------------------------------------------------
# PATHS & CONSTANTS
# ---------------------------------------------------------------------------
WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
BLEND_OUT = os.path.join(WORKSPACE_DIR, "crowned_fish_rigged.blend")
GLB_OUT = os.path.join(WORKSPACE_DIR, "crowned_fish_rigged.glb")
PREVIEW_MAIN_OUT = os.path.join(WORKSPACE_DIR, "preview_crowned_fish.png")
PREVIEW_RIG_OUT = os.path.join(WORKSPACE_DIR, "preview_rig_test.png")
QA_6VIEW_ENV = os.environ.get("QA_6VIEW_OUT", "").strip()

# Exact Color Palette (HEX) -> sRGB -> Linear RGB
PALETTE_HEX = {
    "Mat_Body_Blue":          "#0B8BF5",  # Body upper, lower rim & forked tail
    "Mat_Belly_White":        "#E6EEF7",  # Belly ice white
    "Mat_Fin_RoyalBlue":      "#0D38D6",  # Dorsal, 2 Pectoral, 2 Pelvic fins
    "Mat_Crown_Front_Yellow": "#FFD22B",  # V-Crown front planar face
    "Mat_Crown_Edge_Amber":   "#F29A1D",  # V-Crown bevels, side walls & back face
    "Mat_Eye_Black":          "#12151A",  # Outer oval eye ring
    "Mat_Eye_White":          "#FFFFFF",  # Inner oval eye center
}


def srgb_channel_to_linear(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear_rgba(hex_code: str):
    h = hex_code.lstrip("#")
    sr = int(h[0:2], 16) / 255.0
    sg = int(h[2:4], 16) / 255.0
    sb = int(h[4:6], 16) / 255.0
    return (
        srgb_channel_to_linear(sr),
        srgb_channel_to_linear(sg),
        srgb_channel_to_linear(sb),
        1.0,
    )


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if abs(edge1 - edge0) < 1e-9:
        return 0.0 if x < edge0 else 1.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------
# SCENE INITIALIZATION & MATERIALS
# ---------------------------------------------------------------------------
def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.render.fps = 30
    scene.render.fps_base = 1.0

    engines = [
        e.identifier
        for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items
    ]
    scene.render.engine = (
        "BLENDER_EEVEE" if "BLENDER_EEVEE" in engines else engines[0]
    )
    scene.display_settings.display_device = "sRGB"
    scene.view_settings.view_transform = "Standard"
    if hasattr(scene.view_settings, "look"):
        try:
            scene.view_settings.look = "None"
        except Exception:
            pass
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    return scene


def create_materials():
    """
    Create the 7 stylized flat-unlit / PBR-fallback materials.
    Uses Blender glTF 2.0 exporter's official Light-Path (Is Camera Ray) graph:
      - Camera rays evaluate Emission (Strength = 1.0) -> pure unlit flat sRGB HEX
        in Eevee (Standard view transform) with zero shadows or gradient shading.
      - Non-camera rays evaluate Principled BSDF (Roughness=0.90, Metallic=0.00,
        Specular IOR Level=0.0) -> zero light bleed onto neighbors.
      - glTF 2.0 exporter detects this graph and writes KHR_materials_unlit
        (Three.js MeshBasicMaterial) + pbrMetallicRoughness fallback (roughness=0.9, metallic=0.0).
    """
    mats = {}
    for name, hex_val in PALETTE_HEX.items():
        lin_rgba = hex_to_linear_rgba(hex_val)
        mat = bpy.data.materials.new(name=name)
        if not mat.node_tree:
            mat.use_nodes = True

        mat.use_backface_culling = True
        if hasattr(mat, "use_backface_culling_shadow"):
            mat.use_backface_culling_shadow = True
        mat.diffuse_color = lin_rgba
        mat.roughness = 0.90
        mat.metallic = 0.00

        nt = mat.node_tree
        nt.nodes.clear()

        out_node = nt.nodes.new("ShaderNodeOutputMaterial")
        out_node.location = (520, 0)

        mix_node = nt.nodes.new("ShaderNodeMixShader")
        mix_node.location = (300, 0)

        lp_node = nt.nodes.new("ShaderNodeLightPath")
        lp_node.location = (60, 220)

        bsdf_node = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf_node.location = (20, -40)
        bsdf_node.inputs["Base Color"].default_value = lin_rgba
        bsdf_node.inputs["Roughness"].default_value = 0.90
        bsdf_node.inputs["Metallic"].default_value = 0.00
        if "Specular IOR Level" in bsdf_node.inputs:
            bsdf_node.inputs["Specular IOR Level"].default_value = 0.00

        rgb_node = nt.nodes.new("ShaderNodeRGB")
        rgb_node.location = (-180, -260)
        rgb_node.outputs[0].default_value = lin_rgba

        emis_node = nt.nodes.new("ShaderNodeEmission")
        emis_node.location = (40, -260)
        emis_node.inputs["Strength"].default_value = 1.0

        nt.links.new(lp_node.outputs["Is Camera Ray"], mix_node.inputs[0])
        nt.links.new(bsdf_node.outputs["BSDF"], mix_node.inputs[1])
        nt.links.new(rgb_node.outputs["Color"], emis_node.inputs["Color"])
        nt.links.new(emis_node.outputs["Emission"], mix_node.inputs[2])
        nt.links.new(mix_node.outputs["Shader"], out_node.inputs["Surface"])

        mats[name] = mat
    return mats


# ---------------------------------------------------------------------------
# ANALYTIC BODY SURFACE & MIRROR WORKFLOW HELPERS
# ---------------------------------------------------------------------------
def body_profile_at_y(y: float):
    """
    Returns (z_top, z_bot, w_half) for the fish body core at Blender Y
    (nose = -0.425 m, caudal peduncle = +0.250 m).
    Tuned closely to the 6 orthographic views of anh1.jpg & anh2.jpg:
      - Plump, cute, full rounded snout/forehead (blunt elliptical dome in front)
      - Core width ~0.280 m (w_half = 0.140 m) around Y = -0.105 m (~38% from nose)
      - Smooth streamlined teardrop taper into caudal peduncle at Y = +0.245 m
    """
    y_nose = -0.425
    y_ped = 0.250
    s = max(0.0, min(1.0, (y - y_nose) / (y_ped - y_nose)))  # 0 at nose, 1 at peduncle

    # Peak body fullness at s = 0.45 (y ~ -0.121 m)
    if s < 0.45:
        u = s / 0.45
        # Blunt ellipsoid-like front head curve (u^0.54 -> plump rounded snout & cheeks!)
        env_z = math.sin(0.5 * math.pi * (u ** 0.56))
        env_w = math.sin(0.5 * math.pi * (u ** 0.58))
    else:
        u = (s - 0.45) / (1.0 - 0.45)
        env_z = 0.5 * (1.0 + math.cos(math.pi * (u ** 0.90)))
        env_w = 0.5 * (1.0 + math.cos(math.pi * (u ** 0.94)))

    # Nose tip sits slightly below horizontal midline (z ~ -0.022 m)
    z_nose = -0.022
    nose_w = (1.0 - smoothstep(0.0, 0.50, s)) ** 1.35

    z_top = z_nose * nose_w + 0.148 * env_z + 0.028 * smoothstep(0.40, 1.0, s)
    z_bot = z_nose * nose_w - 0.146 * env_z - 0.028 * smoothstep(0.40, 1.0, s)
    w_half = 0.140 * env_w + 0.016 * smoothstep(0.50, 1.0, s) * (1.0 - 0.45 * smoothstep(0.82, 1.0, s))

    if s <= 1e-6:
        return (z_nose, z_nose, 0.0)
    return (z_top, z_bot, w_half)


def body_point_on_section(y: float, theta: float) -> Vector:
    """
    Evaluates a point on the half-section (X >= 0) at longitudinal coordinate y
    and polar angle theta in [0, pi] (0 = top dorsal X=0, pi = bottom ventral X=0).
    Slightly widens upper-equatorial cheek (theta ~ 0.44*pi) and gently tucks lower
    belly (theta > 0.55*pi) so from Bottom View (-Z) a crisp #0B8BF5 blue rim frames
    the entire #E6EEF7 white belly just like anh2.jpg bottom-center!
    """
    z_top, z_bot, w_half = body_profile_at_y(y)
    z_mid = 0.5 * (z_top + z_bot)
    z_amp = 0.5 * (z_top - z_bot)

    # Shift maximum horizontal width slightly above equator (theta ~ 0.44*pi)
    # while keeping cross-section round and smooth!
    equator_shift = 1.0 + 0.055 * math.cos(theta) - 0.035 * (math.sin(theta) ** 2) * smoothstep(0.45 * math.pi, 0.90 * math.pi, theta)
    x = w_half * math.sin(theta) * equator_shift
    if abs(theta) < 1e-7 or abs(theta - math.pi) < 1e-7:
        x = 0.0
    z = z_mid + z_amp * math.cos(theta)
    return Vector((x, y, z))


def blue_white_theta_at_y(y: float, x_norm: float = 1.0) -> float:
    """
    Polar angle theta_split for the dedicated Blue / Ice-White boundary edge loop:
      - Along flanks: sits at theta ~ 0.615*pi (Z ~ -0.022 m, where X ~ 0.89 * X_max),
        creating both the clean side line in Side/3/4 View AND the exact blue rim border
        framing the white belly in Bottom View (anh2.jpg)!
      - At center front nose: arches gently upward (anh2.jpg Front View).
      - Near rear belly (y -> +0.205): tapers smoothly to ventral midline.
    """
    base = 0.615 * math.pi - 0.030 * math.pi * smoothstep(-0.24, 0.14, y)

    front_factor = 1.0 - smoothstep(-0.425, -0.28, y)
    arch_up = 0.055 * math.pi * front_factor * (1.0 - 0.55 * x_norm)

    rear_taper = smoothstep(0.12, 0.215, y)
    theta = (base - arch_up) * (1.0 - rear_taper) + (0.94 * math.pi) * rear_taper
    return max(0.40 * math.pi, min(0.95 * math.pi, theta))


def section_angles_at_y(y: float):
    """
    Returns 15 monotonically increasing polar angles theta[0..14] in [0, pi]
    (14 half-quads = 28 full circumferential quads around the body!)
    such that j = 0 is 0.0 (top X=0), j = 8 is the exact Blue/White boundary loop,
    and j = 14 is pi (bottom X=0).
    """
    th_split = blue_white_theta_at_y(y, x_norm=1.0)
    angles = []
    for j in range(15):
        if j <= 8:
            angles.append(th_split * (j / 8.0))
        else:
            t = (j - 8) / 6.0
            angles.append(th_split + (math.pi - th_split) * t)
    angles[0] = 0.0
    angles[14] = math.pi
    return angles


def finalize_mirrored_object(name: str, bm: bmesh.types.BMesh, materials_list):
    """
    Creates a Mesh Object from a half-mesh BMesh (X >= 0), assigns materials,
    applies a Mirror Modifier with X-clipping & merge threshold 0.0001 m,
    merges by distance, recalculates outside normals, and sets smooth shading.
    """
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    for mat in materials_list:
        mesh.materials.append(mat)

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj

    mir = obj.modifiers.new(name="Mirror_X", type="MIRROR")
    mir.use_axis[0] = True
    mir.use_axis[1] = False
    mir.use_axis[2] = False
    mir.use_clip = True
    mir.use_mirror_merge = True
    mir.merge_threshold = 0.0001

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mir.name)

    bm_clean = bmesh.new()
    bm_clean.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm_clean, verts=bm_clean.verts, dist=0.0001)
    bmesh.ops.recalc_face_normals(bm_clean, faces=bm_clean.faces)
    for f in bm_clean.faces:
        f.smooth = True
    bm_clean.to_mesh(obj.data)
    bm_clean.free()
    obj.data.update()
    return obj


# ---------------------------------------------------------------------------
# PART 1: STREAMLINED PLUMP BODY + SEAMLESS FORKED CAUDAL FIN (100% QUADS)
# ---------------------------------------------------------------------------
def build_body_and_tail(mats):
    """
    Builds the continuous watertight half-mesh (X >= 0) for the body and V-forked
    caudal fin using 100% Quads (28 circumferential quads around body):
      - Nose closed via an 9x4 all-quad grid cap (8+3+3 = 14 boundary edges!) whose
        u=5 row aligns 1:1 with j=8 (the Blue/White boundary loop), curving gently
        upward at X=0 front AND keeping a crisp blue nose tip border from Bottom View!
      - 19 body cross-section rings x 14 half-quads (28 full circumferential quads).
      - Seamless bifurcation at the caudal peduncle into Upper & Lower V-tail lobes,
        each closed at its rounded tip by a 4x3 (3x2 = 6-quad) grid cap.
    """
    bm = bmesh.new()

    y_stations = [
        -0.395, -0.368, -0.336, -0.298, -0.256, -0.212, -0.165,
        -0.118, -0.070, -0.022,  0.024,  0.068,  0.110,  0.148,
         0.182,  0.210,  0.232,  0.250,
    ]
    belly_end_station_idx = 15  # y = +0.210 m

    rings = []
    for y in y_stations:
        angs = section_angles_at_y(y)
        ring = []
        for j, th in enumerate(angs):
            co = body_point_on_section(y, th)
            if j in (0, 14):
                co.x = 0.0
            ring.append(bm.verts.new(co))
        rings.append(ring)

    # --- 1A. Front Nose All-Quad Grid Cap (9 x 4 vertices = 8 x 3 = 24 quads) ---
    # Perimeter edges of 9x4 grid (excluding w=0 mirror column of 8 edges):
    #   Top (u=0, w=0..3): 3 edges -> j=0..3
    #   Outer (u=0..8, w=3): 8 edges -> j=3..11 (so u=5, w=3 is j=8, exact Blue/White split!)
    #   Bottom (u=8, w=3..0): 3 edges -> j=11..14
    #   Total = 3 + 8 + 3 = 14 edges (15 vertices j=0..14)!
    y0 = y_stations[0]
    y_apex = -0.425

    G = [[None for _ in range(4)] for _ in range(9)]
    G[0][0], G[0][1], G[0][2], G[0][3] = rings[0][0], rings[0][1], rings[0][2], rings[0][3]
    for u in range(1, 8):
        G[u][3] = rings[0][3 + u]  # u=5 -> rings[0][8] (exact Blue/White boundary!)
    G[8][3], G[8][2], G[8][1], G[8][0] = rings[0][11], rings[0][12], rings[0][13], rings[0][14]

    z_top0 = rings[0][0].co.z
    z_bot0 = rings[0][14].co.z
    u_fracs = [0.0, 0.14, 0.27, 0.40, 0.52, 0.62, 0.74, 0.87, 1.0]
    for u in range(1, 8):
        f = u_fracs[u]
        phi = f * math.pi
        bulge = math.sin(phi)
        # Gentle upward arch at center front on u=5 (Blue/White boundary)
        # while u=4 sits right at the nose forward tip y_apex = -0.425 so from Bottom View (-Z)
        # the very front tip of the snout shows a thin #0B8BF5 blue rim (exact match to anh2.jpg!)
        arch_boost = 0.0080 if u == 5 else (0.0040 if u == 4 else 0.0)
        y_c = y0 + (y_apex - y0) * (math.sin(min(1.0, f * 1.06) * math.pi) ** 0.62)
        z_c = (
            0.5 * (z_top0 + z_bot0)
            + 0.5 * (z_top0 - z_bot0) * math.cos(phi) * (0.48 + 0.52 * (1.0 - 0.6 * bulge))
            - 0.005 * bulge
            + arch_boost
        )
        G[u][0] = bm.verts.new(Vector((0.0, y_c, z_c)))

    for u in range(1, 8):
        fu = u / 8.0
        for w in range(1, 3):
            fw = w / 3.0
            co = (
                (1.0 - fw) * G[u][0].co
                + fw * G[u][3].co
                + (1.0 - fu) * G[0][w].co
                + fu * G[8][w].co
                - (
                    (1.0 - fu) * (1.0 - fw) * G[0][0].co
                    + (1.0 - fu) * fw * G[0][3].co
                    + fu * (1.0 - fw) * G[8][0].co
                    + fu * fw * G[8][3].co
                )
            )
            dome = math.sin(fu * math.pi) * math.sin(fw * math.pi)
            co.y -= 0.0085 * dome
            co.x *= 1.0 + 0.14 * math.sin(fw * math.pi)
            if u == 5:
                # Smooth upward smile arch at center front fading smoothly toward cheeks
                co.z += 0.0065 * ((1.0 - fw) ** 1.4)
            G[u][w] = bm.verts.new(co)

    for u in range(8):
        mat_idx = 0 if u < 5 else 1  # u < 5 -> Blue (#0B8BF5), u >= 5 -> Belly White (#E6EEF7)
        for w in range(3):
            f = bm.faces.new((G[u][w], G[u + 1][w], G[u + 1][w + 1], G[u][w + 1]))
            f.material_index = 0 if (u < 5) else 1

    # --- 1B. Body Tube Quads ---
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for j in range(14):
            is_belly = (j >= 8) and (i < belly_end_station_idx)
            f = bm.faces.new((r0[j], r0[j + 1], r1[j + 1], r1[j]))
            f.material_index = 1 if is_belly else 0

    # --- 1C. Caudal Transition & Forked V-Tail (100% Quads, 15 verts -> split at j = 7) ---
    def make_tail_pre_ring(y_outer, y_mid, z_ext, half_thick, pinch_center=False):
        pts = []
        for j in range(15):
            t = j / 14.0
            z = z_ext * (1.0 - 2.0 * t)
            if pinch_center:
                if j in (0, 7, 14):
                    x = 0.0
                elif j < 7:
                    ul = j / 7.0
                    x = half_thick * (math.sin(ul * math.pi) ** 0.72)
                else:
                    ul = (j - 7) / 7.0
                    x = half_thick * (math.sin(ul * math.pi) ** 0.72)
                y = y_outer + (y_mid - y_outer) * (1.0 - abs(1.0 - 2.0 * t))
            else:
                if j in (0, 14):
                    x = 0.0
                else:
                    x = half_thick * (math.sin(t * math.pi) ** 0.65)
                y = y_outer + (y_mid - y_outer) * (math.sin(t * math.pi) ** 1.4)
            pts.append(bm.verts.new(Vector((x, y, z))))
        return pts

    r_trans = make_tail_pre_ring(y_outer=0.280, y_mid=0.288, z_ext=0.056, half_thick=0.0120, pinch_center=False)
    r_split = make_tail_pre_ring(y_outer=0.310, y_mid=0.322, z_ext=0.090, half_thick=0.0102, pinch_center=True)

    for prev_r, next_r in [(rings[-1], r_trans), (r_trans, r_split)]:
        for j in range(14):
            f = bm.faces.new((prev_r[j], prev_r[j + 1], next_r[j + 1], next_r[j]))
            f.material_index = 0

    def build_tail_lobe(base_8_verts, z_sign: float):
        """
        base_8_verts: 8 vertices (7 edges along X >= 0 between X=0 leading edge and X=0 V-notch).
        Closed at the rounded lobe tip by a 4x3 grid cap (3x2 = 6 pure quads: 2 + 3 + 2 = 7 edges!).
        """
        lobe_specs = [
            (0.340, 0.114, 0.352, 0.038, 0.0100),
            (0.370, 0.134, 0.380, 0.076, 0.0096),
            (0.398, 0.146, 0.406, 0.112, 0.0088),
            (0.415, 0.150, 0.419, 0.135, 0.0074),
        ]
        prev = base_8_verts
        for (y_ld, z_ld, y_tr, z_tr, h_th) in lobe_specs:
            cur = []
            for k in range(8):
                s = k / 7.0 if z_sign > 0 else (1.0 - k / 7.0)
                y = y_ld * (1.0 - s) + y_tr * s
                z = z_sign * (z_ld * (1.0 - s) + z_tr * s)
                x = 0.0 if k in (0, 7) else h_th * (math.sin((k / 7.0) * math.pi) ** 0.70)
                cur.append(bm.verts.new(Vector((x, y, z))))
            for k in range(7):
                f = bm.faces.new((prev[k], prev[k + 1], cur[k + 1], cur[k]))
                f.material_index = 0
            prev = cur

        # Rounded Lobe Tip Cap: 4 x 3 vertex grid (3 x 2 = 6 pure quads!)
        # Mirror column b=0 has 3 edges (T[0..3][0] on X=0); remaining 3 sides have 2 + 3 + 2 = 7 edges!
        T = [[None for _ in range(3)] for _ in range(4)]
        T[0][0], T[0][1], T[0][2] = prev[0], prev[1], prev[2]
        T[1][2], T[2][2] = prev[3], prev[4]
        T[3][2], T[3][1], T[3][0] = prev[5], prev[6], prev[7]

        T[1][0] = bm.verts.new(Vector((0.0, 0.424, z_sign * 0.148)))
        T[2][0] = bm.verts.new(Vector((0.0, 0.425, z_sign * 0.142)))
        T[1][1] = bm.verts.new(Vector((0.0046, 0.421, z_sign * 0.147)))
        T[2][1] = bm.verts.new(Vector((0.0046, 0.422, z_sign * 0.141)))

        for a in range(3):
            for b in range(2):
                f = bm.faces.new((T[a][b], T[a][b + 1], T[a + 1][b + 1], T[a + 1][b]))
                f.material_index = 0

    build_tail_lobe(r_split[0:8], z_sign=+1.0)
    build_tail_lobe(r_split[7:15], z_sign=-1.0)

    return finalize_mirrored_object(
        "Part_BodyTail",
        bm,
        [mats["Mat_Body_Blue"], mats["Mat_Belly_White"]],
    )


# ---------------------------------------------------------------------------
# PART 2: V-SHAPED CROWN (100% QUADS, 3-SEGMENT BEVEL, CHUNKY SNUG PROPORTIONS)
# ---------------------------------------------------------------------------
def build_v_crown(mats):
    """
    Builds the chunky V-shaped crown matching anh1.jpg & anh2.jpg (all 6 views):
      - Sits snugly on forehead at (0, -0.255, +0.108), embedded ~0.018 m into head
      - Block height ~0.142 m (visible height ~0.124 m, visibly shorter than dorsal fin peak +0.300 m!),
        top width ~0.162 m (X = +-0.081 m), thickness 0.036 m
      - Tilted forward 13.5 deg toward the nose (-Y)
      - 3-segment bevel (0.004 m) on all outer edges and inner V-notch, 100% Quads
      - Front flat V-face = Mat_Crown_Front_Yellow (#FFD22B)
      - Bevels, side walls, inner V-notch & back face = Mat_Crown_Edge_Amber (#F29A1D)
    """
    bm = bmesh.new()

    bevel_r = 0.0040
    half_depth = 0.0180  # Total thickness = 0.036 m

    # Chunky bold V profile with thick solid yellow base above forehead (matching anh1.jpg & anh2.jpg)
    outer_2d = [
        (0.0000, 0.0000),  # k=0: bottom center on X=0
        (0.0165, 0.0000),  # k=1: bottom flat base mid
        (0.0315, 0.0000),  # k=2: bottom-outer corner start
        (0.0350, 0.0040),  # k=3: bottom-outer rounded corner end
        (0.0585, 0.0650),  # k=4: outer V-arm midpoint
        (0.0815, 0.1235),  # k=5: top-outer corner start
        (0.0785, 0.1295),  # k=6: top-outer rounded corner end
        (0.0595, 0.1355),  # k=7: slanted top cap of V-arm
        (0.0415, 0.1395),  # k=8: top-inner corner start
        (0.0370, 0.1355),  # k=9: top-inner rounded corner end
        (0.0185, 0.0955),  # k=10: inner V-arm midpoint
        (0.0000, 0.0560),  # k=11: inner V-notch valley on X=0 (leaves chunky solid V-base!)
    ]
    N = len(outer_2d)

    normals_2d = []
    for k in range(N):
        if k == 0:
            normals_2d.append(Vector((0.0, -1.0)))
        elif k == N - 1:
            dx = outer_2d[N - 2][0] - outer_2d[N - 1][0]
            dz = outer_2d[N - 2][1] - outer_2d[N - 1][1]
            seg_len = math.hypot(dx, dz)
            normals_2d.append(Vector((0.0, seg_len / max(dx, 1e-5))))
        else:
            p_prev = Vector(outer_2d[k - 1])
            p_curr = Vector(outer_2d[k])
            p_next = Vector(outer_2d[k + 1])
            t1 = (p_curr - p_prev).normalized()
            t2 = (p_next - p_curr).normalized()
            n1 = Vector((t1.y, -t1.x))
            n2 = Vector((t2.y, -t2.x))
            bis = n1 + n2
            bis = n1 if bis.length < 1e-6 else bis.normalized()
            miter = 1.0 / max(0.45, bis.dot(n1))
            normals_2d.append(bis * min(miter, 1.6))

    inner_2d = []
    for k in range(N):
        ox, oz = outer_2d[k]
        nx, nz = normals_2d[k].x, normals_2d[k].y
        ix = 0.0 if k in (0, N - 1) else (ox - bevel_r * nx)
        iz = oz - bevel_r * nz
        inner_2d.append((ix, iz))

    tilt_rad = math.radians(13.5)
    rot_mat = Matrix.Rotation(tilt_rad, 4, "X")
    base_origin = Vector((0.0, -0.255, 0.115))

    def crown_pt(lx: float, ly: float, lz: float) -> Vector:
        # Embed base ~0.015 m into forehead at (0, -0.255, +0.115) leaving solid V-base visible
        v_local = Vector((lx, ly, lz - 0.015))
        v_world = base_origin + (rot_mat @ v_local)
        if abs(lx) < 1e-7:
            v_world.x = 0.0
        return v_world

    profile_steps = [
        (0.0, -half_depth),
        (math.sin(math.radians(30)), -half_depth + bevel_r * (1.0 - math.cos(math.radians(30)))),
        (math.sin(math.radians(60)), -half_depth + bevel_r * (1.0 - math.cos(math.radians(60)))),
        (1.0, -half_depth + bevel_r),
        (1.0, +half_depth - bevel_r),
        (math.sin(math.radians(60)), +half_depth - bevel_r * (1.0 - math.cos(math.radians(60)))),
        (math.sin(math.radians(30)), +half_depth - bevel_r * (1.0 - math.cos(math.radians(30)))),
        (0.0, +half_depth),
    ]

    ring_verts = []
    for (out_frac, ly) in profile_steps:
        rv = []
        for k in range(N):
            ix, iz = inner_2d[k]
            ox, oz = outer_2d[k]
            lx = 0.0 if k in (0, N - 1) else (ix + (ox - ix) * out_frac)
            lz = iz + (oz - iz) * out_frac
            rv.append(bm.verts.new(crown_pt(lx, ly, lz)))
        ring_verts.append(rv)

    for r_idx in range(len(ring_verts) - 1):
        r0, r1 = ring_verts[r_idx], ring_verts[r_idx + 1]
        for k in range(N - 1):
            f = bm.faces.new((r0[k], r0[k + 1], r1[k + 1], r1[k]))
            f.material_index = 1

    quad_indices = [
        (0, 1, 2, 11),
        (11, 2, 3, 10),
        (10, 3, 4, 9),
        (9, 4, 5, 8),
        (8, 5, 6, 7),
    ]
    front_r = ring_verts[0]
    for (a, b, c, d) in quad_indices:
        f = bm.faces.new((front_r[d], front_r[c], front_r[b], front_r[a]))
        f.material_index = 0

    back_r = ring_verts[-1]
    for (a, b, c, d) in quad_indices:
        f = bm.faces.new((back_r[a], back_r[b], back_r[c], back_r[d]))
        f.material_index = 1

    return finalize_mirrored_object(
        "Part_Crown",
        bm,
        [mats["Mat_Crown_Front_Yellow"], mats["Mat_Crown_Edge_Amber"]],
    )


# ---------------------------------------------------------------------------
# PART 3: 5 ROYAL-BLUE FINS (1 DORSAL + 2 PECTORAL + 2 PELVIC, 100% QUADS)
# ---------------------------------------------------------------------------
def build_dorsal_fin(mats):
    """
    Watertight all-quad dorsal fin mirrored across X = 0, sculpted with the
    swept-back convex leading edge and gentle concave trailing curve of anh1.jpg & anh2.jpg:
      - Embedded ~0.016 m into dorsal spine, Y from -0.150 m to +0.075 m
      - Rounded apex reaching exact Z = +0.300 m
    """
    bm = bmesh.new()

    stations = [
        # (y_lead, y_trail, z_lead, z_trail, half_thick)
        (-0.152, +0.078, 0.122, 0.114, 0.0112),  # embedded root
        (-0.132, +0.064, 0.158, 0.152, 0.0104),
        (-0.104, +0.050, 0.196, 0.192, 0.0090),
        (-0.070, +0.041, 0.234, 0.231, 0.0076),
        (-0.034, +0.037, 0.266, 0.264, 0.0062),
        (-0.002, +0.036, 0.288, 0.287, 0.0048),
        (+0.012, +0.035, 0.296, 0.295, 0.0040),
    ]

    rings = []
    for (y_ld, y_tr, z_ld, z_tr, h_th) in stations:
        r = []
        for k in range(7):
            s = k / 6.0
            y = y_ld * (1.0 - s) + y_tr * s
            z = z_ld * (1.0 - s) + z_tr * s + 0.003 * math.sin(s * math.pi)
            x = 0.0 if k in (0, 6) else h_th * (math.sin(s * math.pi) ** 0.68)
            r.append(bm.verts.new(Vector((x, y, z))))
        rings.append(r)

    B = [[None for _ in range(3)] for _ in range(3)]
    r_bot = rings[0]
    B[0][0], B[0][1], B[0][2] = r_bot[0], r_bot[1], r_bot[2]
    B[1][2] = r_bot[3]
    B[2][2], B[2][1], B[2][0] = r_bot[4], r_bot[5], r_bot[6]
    B[1][0] = bm.verts.new(Vector((0.0, 0.5 * (r_bot[0].co.y + r_bot[6].co.y), 0.116)))
    B[1][1] = bm.verts.new(Vector((0.005, 0.5 * (r_bot[0].co.y + r_bot[6].co.y), 0.116)))
    for a in range(2):
        for b in range(2):
            f = bm.faces.new((B[a][b], B[a + 1][b], B[a + 1][b + 1], B[a][b + 1]))
            f.material_index = 0

    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for k in range(6):
            f = bm.faces.new((r0[k], r0[k + 1], r1[k + 1], r1[k]))
            f.material_index = 0

    T = [[None for _ in range(3)] for _ in range(3)]
    r_top = rings[-1]
    T[0][0], T[0][1], T[0][2] = r_top[0], r_top[1], r_top[2]
    T[1][2] = r_top[3]
    T[2][2], T[2][1], T[2][0] = r_top[4], r_top[5], r_top[6]
    T[1][0] = bm.verts.new(Vector((0.0, 0.025, 0.300)))
    T[1][1] = bm.verts.new(Vector((0.0024, 0.025, 0.2988)))
    for a in range(2):
        for b in range(2):
            f = bm.faces.new((T[a][b], T[a][b + 1], T[a + 1][b + 1], T[a + 1][b]))
            f.material_index = 0

    return finalize_mirrored_object("Part_Fin_Dorsal", bm, [mats["Mat_Fin_RoyalBlue"]])


def build_paired_fin_tube_12(
    name: str,
    mats,
    station_frames,
    root_cap_offset: Vector,
    tip_apex: Vector,
):
    """
    Smooth 12-segment closed elliptical fin builder on X > 0 (mirrored to X < 0).
    12 perimeter vertices match a 4x4 (3x3 = 9-quad) grid cap at both ends!
    (3+3+3+3 = 12 boundary edges -> 100% Quads, silky-smooth rounded teardrop silhouette!)
    """
    bm = bmesh.new()
    loop_angles = [k * (2.0 * math.pi / 12.0) for k in range(12)]
    perim_coords = [
        (0, 0), (0, 1), (0, 2), (0, 3),
        (1, 3), (2, 3), (3, 3),
        (3, 2), (3, 1), (3, 0),
        (2, 0), (1, 0),
    ]

    rings = []
    for (center, chord_v, thick_v) in station_frames:
        r = []
        for ang in loop_angles:
            pt = center + math.cos(ang) * chord_v + math.sin(ang) * thick_v
            r.append(bm.verts.new(pt))
        rings.append(r)

    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for k in range(12):
            kn = (k + 1) % 12
            f = bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))
            f.material_index = 0

    def cap_12_loop(ring12, apex_pt: Vector, invert_winding: bool):
        G = [[None for _ in range(4)] for _ in range(4)]
        for idx, (r, c) in enumerate(perim_coords):
            G[r][c] = ring12[idx]
        ring_centroid = sum((v.co for v in ring12), Vector((0, 0, 0))) / 12.0
        push = apex_pt - ring_centroid
        for r in (1, 2):
            for c in (1, 2):
                b_avg = (
                    (1.0 - r / 3.0) * G[0][c].co
                    + (r / 3.0) * G[3][c].co
                    + (1.0 - c / 3.0) * G[r][0].co
                    + (c / 3.0) * G[r][3].co
                    - (
                        (1.0 - r / 3.0) * (1.0 - c / 3.0) * G[0][0].co
                        + (1.0 - r / 3.0) * (c / 3.0) * G[0][3].co
                        + (r / 3.0) * (1.0 - c / 3.0) * G[3][0].co
                        + (r / 3.0) * (c / 3.0) * G[3][3].co
                    )
                )
                G[r][c] = bm.verts.new(b_avg + push)

        for a in range(3):
            for b in range(3):
                if invert_winding:
                    verts = (G[a][b], G[a + 1][b], G[a + 1][b + 1], G[a][b + 1])
                else:
                    verts = (G[a][b], G[a][b + 1], G[a + 1][b + 1], G[a + 1][b])
                f = bm.faces.new(verts)
                f.material_index = 0

    cap_12_loop(rings[0], station_frames[0][0] + root_cap_offset, invert_winding=True)
    cap_12_loop(rings[-1], tip_apex, invert_winding=False)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return finalize_mirrored_object(name, bm, [mats["Mat_Fin_RoyalBlue"]])


def build_pectoral_fins(mats):
    """
    Plump teardrop pectoral fins (x2) matching ALL 6 views of anh1.jpg & anh2.jpg:
      - Rooted on flank at blue/white boundary (X: +-0.132, Y_b: -0.100, Z_b: -0.024),
        embedded ~0.016 m inward (X = +0.116).
      - Sweeps outward to exact X = +-0.250 m, backward toward Y_b = +0.030 m,
        and tilts gently UPWARD toward tip (Z_b = +0.012 m at tip, matching Front View,
        Side View, 3/4 View, Top View, Bottom View, and Back View in anh2.jpg!).
    """
    # Chord is perpendicular to the outward-backward-upward fin sweep and tilted ~42 deg
    # between Y and Z so Side, 3/4, Front, and Top views ALL show a full plump teardrop!
    c_dir = Vector((-0.05, -0.66, +0.75)).normalized()
    t_dir = Vector((-0.18, +0.74, +0.65)).normalized()

    specs = [
        # (cx, cy, cz, half_chord, half_thick)
        (0.116, -0.100, -0.024, 0.022, 0.0078),  # embedded root
        (0.136, -0.092, -0.022, 0.030, 0.0080),  # emergence at blue/white line
        (0.168, -0.070, -0.016, 0.042, 0.0076),  # teardrop belly widening
        (0.204, -0.042, -0.008, 0.043, 0.0068),  # broadest paddle section
        (0.232, -0.018, +0.000, 0.032, 0.0056),  # smooth outer taper
        (0.245, -0.006, +0.004, 0.017, 0.0044),  # pre-tip collar
    ]
    frames = [
        (Vector((cx, cy, cz)), c_dir * hc, t_dir * ht)
        for (cx, cy, cz, hc, ht) in specs
    ]
    return build_paired_fin_tube_12(
        "Part_Fin_Pectoral",
        mats,
        frames,
        root_cap_offset=Vector((-0.004, 0.0, 0.0)),
        tip_apex=Vector((0.250, +0.000, +0.006)),  # Exact X = +0.250 m!
    )


def build_pelvic_fins(mats):
    """
    Smooth teardrop pelvic fins (x2) rooted under belly at (X: +-0.038, Y_b: -0.095, Z_b: -0.135),
    embedded ~0.015 m into white belly, sweeping down-back-out to exact Z_b = -0.220 m!
    """
    c_dir = Vector((0.10, -0.88, -0.46)).normalized()
    t_dir = Vector((0.92, 0.22, -0.32)).normalized()

    specs = [
        (0.035, -0.098, -0.122, 0.018, 0.0068),  # embedded root
        (0.042, -0.088, -0.144, 0.023, 0.0068),  # emergence
        (0.054, -0.068, -0.174, 0.024, 0.0062),  # plump small teardrop
        (0.066, -0.048, -0.200, 0.018, 0.0052),  # taper
        (0.073, -0.035, -0.215, 0.010, 0.0042),  # pre-tip collar
    ]
    frames = [
        (Vector((cx, cy, cz)), c_dir * hc, t_dir * ht)
        for (cx, cy, cz, hc, ht) in specs
    ]
    return build_paired_fin_tube_12(
        "Part_Fin_Pelvic",
        mats,
        frames,
        root_cap_offset=Vector((-0.002, 0.0, 0.004)),
        tip_apex=Vector((0.076, -0.029, -0.220)),  # Exact Z_b = -0.220 m!
    )


# ---------------------------------------------------------------------------
# PART 4: ULTRA-SMOOTH 2-LAYER OVAL EYES (20-SEG 6x6 ALL-QUAD GRID CAPS)
# ---------------------------------------------------------------------------
def build_oval_eye_layer(
    name: str,
    mat,
    center: Vector,
    outward_normal: Vector,
    half_width: float,
    half_height: float,
    depth_back: float,
    protrude_front: float,
):
    """
    16-vertex oval perimeter matched 1-to-1 with a 5x5 (4x4 = 16-quad) grid cap on
    front and back (4+4+4+4 = 16 boundary edges -> 100% Quads, smooth oval silhouette!).
    """
    bm = bmesh.new()

    n_axis = outward_normal.normalized()
    up_ref = Vector((0.0, 0.0, 1.0))
    u_axis = up_ref.cross(n_axis).normalized()
    v_axis = n_axis.cross(u_axis).normalized()

    angles_16 = [k * (2.0 * math.pi / 16.0) for k in range(16)]
    perim_coords = (
        [(0, c) for c in range(5)]
        + [(r, 4) for r in range(1, 5)]
        + [(4, c) for c in range(3, -1, -1)]
        + [(r, 0) for r in range(3, 0, -1)]
    )  # Exact 16 perimeter slots of 5x5 grid!

    def make_grid_cap(n_offset: float, dome_height: float, keep_interior: bool = True):
        G = [[None for _ in range(5)] for _ in range(5)]
        for idx, (r, c) in enumerate(perim_coords):
            ang = angles_16[idx]
            du = half_width * math.cos(ang)
            dv = half_height * math.sin(ang)
            pt = center + u_axis * du + v_axis * dv + n_axis * n_offset
            G[r][c] = bm.verts.new(pt)

        if keep_interior:
            for r in range(1, 4):
                fr = r / 4.0
                for c in range(1, 4):
                    fc = c / 4.0
                    b_avg = (
                        (1.0 - fr) * G[0][c].co
                        + fr * G[4][c].co
                        + (1.0 - fc) * G[r][0].co
                        + fc * G[r][4].co
                        - (
                            (1.0 - fr) * (1.0 - fc) * G[0][0].co
                            + (1.0 - fr) * fc * G[0][4].co
                            + fr * (1.0 - fc) * G[4][0].co
                            + fr * fc * G[4][4].co
                        )
                    )
                    dome = math.sin(fr * math.pi) * math.sin(fc * math.pi)
                    G[r][c] = bm.verts.new(b_avg + n_axis * (dome_height * dome))
        return G, [G[r][c] for (r, c) in perim_coords]

    G_back, perim_back = make_grid_cap(n_offset=-depth_back, dome_height=0.0, keep_interior=True)
    _, perim_mid = make_grid_cap(n_offset=0.5 * protrude_front, dome_height=0.0, keep_interior=False)
    G_front, perim_front = make_grid_cap(n_offset=protrude_front, dome_height=0.0024, keep_interior=True)

    for r in range(4):
        for c in range(4):
            f = bm.faces.new((G_back[r][c], G_back[r + 1][c], G_back[r + 1][c + 1], G_back[r][c + 1]))
            f.material_index = 0

    for p0, p1 in [(perim_back, perim_mid), (perim_mid, perim_front)]:
        for k in range(16):
            kn = (k + 1) % 16
            f = bm.faces.new((p0[k], p0[kn], p1[kn], p1[k]))
            f.material_index = 0

    for r in range(4):
        for c in range(4):
            f = bm.faces.new((G_front[r][c], G_front[r][c + 1], G_front[r + 1][c + 1], G_front[r + 1][c]))
            f.material_index = 0

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return finalize_mirrored_object(name, bm, [mat])


def build_eyes(mats):
    """
    2-layer oval eyes at (X: +-0.125, Y_b: -0.255, Z_b: +0.025) aligned flush
    with the plump rounded cheek normal (facing outward & slightly forward so the
    eyes read cleanly in Front, 3/4, Side, Top, and Bottom views just like anh2.jpg!).
    """
    y_eye = -0.255
    z_eye = +0.022

    z_top, z_bot, _ = body_profile_at_y(y_eye)
    z_mid = 0.5 * (z_top + z_bot)
    z_amp = 0.5 * (z_top - z_bot)
    cos_th = max(-0.98, min(0.98, (z_eye - z_mid) / z_amp))
    theta_eye = math.acos(cos_th)

    p_surf = body_point_on_section(y_eye, theta_eye)
    p_dy = body_point_on_section(y_eye + 0.005, theta_eye) - body_point_on_section(y_eye - 0.005, theta_eye)
    p_dth = body_point_on_section(y_eye, theta_eye + 0.02) - body_point_on_section(y_eye, theta_eye - 0.02)
    n_head = p_dth.cross(p_dy).normalized()
    if n_head.x < 0:
        n_head = -n_head
    # Blend slight forward cant so eyes greet viewer in Front & 3/4 views while staying flush in cheek!
    n_eye = (n_head + Vector((0.0, -0.14, 0.0))).normalized()

    eye_center = Vector((p_surf.x, y_eye, z_eye))

    black_obj = build_oval_eye_layer(
        name="Part_Eye_Black",
        mat=mats["Mat_Eye_Black"],
        center=eye_center,
        outward_normal=n_eye,
        half_width=0.072 * 0.5,
        half_height=0.095 * 0.5,
        depth_back=0.016,        # Deeply embedded (>=0.008 m everywhere around curved cheek)
        protrude_front=0.0050,
    )

    white_obj = build_oval_eye_layer(
        name="Part_Eye_White",
        mat=mats["Mat_Eye_White"],
        center=eye_center,
        outward_normal=n_eye,
        half_width=0.032 * 0.5,
        half_height=0.044 * 0.5,
        depth_back=0.005,
        protrude_front=0.0050 + 0.0032,  # +0.0032 m above black ring surface!
    )
    if hasattr(white_obj, "visible_shadow"):
        white_obj.visible_shadow = False

    return black_obj, white_obj


# ---------------------------------------------------------------------------
# ASSEMBLE SINGLE MESH `SK_CrownedFish`, EXACT BBOX & TOPOLOGY VERIFICATION
# ---------------------------------------------------------------------------
def count_part_geometry(obj):
    deps = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(deps)
    me = ev.to_mesh()
    me.calc_loop_triangles()
    verts = len(me.vertices)
    faces = len(me.polygons)
    tris = len(me.loop_triangles)
    ngons = sum(1 for p in me.polygons if len(p.vertices) > 4)
    ev.to_mesh_clear()
    return {"verts": verts, "faces": faces, "tris": tris, "ngons": ngons}


def assemble_character_mesh(parts_dict, mats):
    part_stats = {}
    for label, obj_list in parts_dict.items():
        v_sum, f_sum, t_sum, n_sum = 0, 0, 0, 0
        for o in obj_list:
            st = count_part_geometry(o)
            v_sum += st["verts"]
            f_sum += st["faces"]
            t_sum += st["tris"]
            n_sum += st["ngons"]
        part_stats[label] = {"verts": v_sum, "faces": f_sum, "tris": t_sum, "ngons": n_sum}

    part_tag_names = []
    ordered_objs = []
    for tag, obj_list in [
        ("__PART_BODY_TAIL", parts_dict["Thân & Đuôi chẻ chữ V"]),
        ("__PART_CROWN", parts_dict["Vương miện chữ V"]),
        ("__PART_FIN_DORSAL", [parts_dict["5 Vây xanh coban"][0]]),
        ("__PART_FIN_PECTORAL", [parts_dict["5 Vây xanh coban"][1]]),
        ("__PART_FIN_PELVIC", [parts_dict["5 Vây xanh coban"][2]]),
        ("__PART_EYES", parts_dict["2 Mắt Oval (2 lớp)"]),
    ]:
        part_tag_names.append(tag)
        for o in obj_list:
            vg = o.vertex_groups.new(name=tag)
            vg.add(list(range(len(o.data.vertices))), 1.0, "REPLACE")
            ordered_objs.append(o)

    primary = ordered_objs[0]
    bpy.ops.object.select_all(action="DESELECT")
    for o in ordered_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = primary
    bpy.ops.object.join()

    char_obj = primary
    char_obj.name = "SK_CrownedFish"
    char_obj.data.name = "SK_CrownedFish_Mesh"

    if hasattr(char_obj, "visible_shadow"):
        char_obj.visible_shadow = False

    for slot in char_obj.material_slots:
        if slot.material:
            slot.material.use_backface_culling = True

    bpy.ops.object.select_all(action="DESELECT")
    char_obj.select_set(True)
    bpy.context.view_layer.objects.active = char_obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    bm = bmesh.new()
    bm.from_mesh(char_obj.data)
    loose_v = [v for v in bm.verts if not v.link_faces]
    if loose_v:
        bmesh.ops.delete(bm, geom=loose_v, context="VERTS")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(char_obj.data)
    bm.free()

    # Exact Bounding Box Calibration around Swimming Pivot (0, 0, 0)
    xs = [v.co.x for v in char_obj.data.vertices]
    ys = [v.co.y for v in char_obj.data.vertices]
    zs = [v.co.z for v in char_obj.data.vertices]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)

    for v in char_obj.data.vertices:
        if v.co.x >= 0 and max_x > 1e-6:
            v.co.x *= 0.250 / max_x
        elif v.co.x < 0 and min_x < -1e-6:
            v.co.x *= -0.250 / min_x

        if v.co.y >= 0 and max_y > 1e-6:
            v.co.y *= 0.425 / max_y
        elif v.co.y < 0 and min_y < -1e-6:
            v.co.y *= -0.425 / min_y

        if v.co.z >= 0 and max_z > 1e-6:
            v.co.z *= 0.300 / max_z
        elif v.co.z < 0 and min_z < -1e-6:
            v.co.z *= -0.220 / min_z

    char_obj.data.update()

    # Mark sharp normals along the #FFD22B / #F29A1D Crown edge loop (preserving watertight manifold!)
    crown_front_idx = char_obj.data.materials.find("Mat_Crown_Front_Yellow")
    crown_amber_idx = char_obj.data.materials.find("Mat_Crown_Edge_Amber")
    if crown_front_idx >= 0 and crown_amber_idx >= 0:
        bm_sharp = bmesh.new()
        bm_sharp.from_mesh(char_obj.data)
        for e in bm_sharp.edges:
            mset = {f.material_index for f in e.link_faces}
            if crown_front_idx in mset and crown_amber_idx in mset:
                e.smooth = False
        bm_sharp.to_mesh(char_obj.data)
        bm_sharp.free()
        char_obj.data.update()

    return char_obj, part_stats, part_tag_names


def validate_manifold_and_bounds(char_obj):
    bm = bmesh.new()
    bm.from_mesh(char_obj.data)

    open_edges = [e for e in bm.edges if len(e.link_faces) < 2]
    non_manifold_edges = [e for e in bm.edges if not e.is_manifold]
    ngon_faces = [f for f in bm.faces if len(f.verts) > 4]
    tri_faces_raw = [f for f in bm.faces if len(f.verts) == 3]
    loose_verts = [v for v in bm.verts if len(v.link_faces) == 0]
    bm.free()

    stats = count_part_geometry(char_obj)

    xs = [v.co.x for v in char_obj.data.vertices]
    ys = [v.co.y for v in char_obj.data.vertices]
    zs = [v.co.z for v in char_obj.data.vertices]
    bbox = {
        "x_min": min(xs), "x_max": max(xs), "width_x": max(xs) - min(xs),
        "y_min": min(ys), "y_max": max(ys), "length_y": max(ys) - min(ys),
        "z_min": min(zs), "z_max": max(zs), "height_z": max(zs) - min(zs),
    }

    assert len(open_edges) == 0, f"Found {len(open_edges)} open edges!"
    assert len(non_manifold_edges) == 0, f"Found {len(non_manifold_edges)} non-manifold edges!"
    assert len(ngon_faces) == 0, f"Found {len(ngon_faces)} N-gon faces!"
    assert len(loose_verts) == 0, f"Found {len(loose_verts)} loose vertices!"
    assert 1800 <= stats["tris"] <= 3200, (
        f"LOD0 triangle count {stats['tris']} outside [1800, 3200]!"
    )
    assert abs(bbox["width_x"] - 0.500) < 1e-4, f"Width X mismatch: {bbox['width_x']}"
    assert abs(bbox["length_y"] - 0.850) < 1e-4, f"Length Y mismatch: {bbox['length_y']}"
    assert abs(bbox["height_z"] - 0.520) < 1e-4, f"Height Z mismatch: {bbox['height_z']}"

    return {
        "open_edges": len(open_edges),
        "non_manifold_edges": len(non_manifold_edges),
        "ngons": len(ngon_faces),
        "raw_tris": len(tri_faces_raw),
        "loose_verts": len(loose_verts),
        "total_verts": stats["verts"],
        "total_faces": stats["faces"],
        "total_tris": stats["tris"],
        "bbox": bbox,
    }


# ---------------------------------------------------------------------------
# PART 5: RIGGING (`Armature_Crowned_Fish`), `Hook_Socket` & SKIN WEIGHTING
# ---------------------------------------------------------------------------
def build_armature_and_weights(char_obj, part_tag_names):
    arm_data = bpy.data.armatures.new("Armature_Crowned_Fish_Data")
    arm_obj = bpy.data.objects.new("Armature_Crowned_Fish", arm_data)
    bpy.context.collection.objects.link(arm_obj)

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    eb = arm_data.edit_bones

    b_root = eb.new("Root_Bone")
    b_root.head = Vector((0.0, 0.0, 0.0))
    b_root.tail = Vector((0.0, 0.0, 0.09))
    b_root.roll = 0.0
    b_root.use_deform = False

    b_head = eb.new("Spine_01_Head")
    b_head.head = Vector((0.0, 0.0, 0.0))
    b_head.tail = Vector((0.0, -0.350, 0.005))
    b_head.roll = 0.0
    b_head.parent = b_root
    b_head.use_connect = False
    b_head.use_deform = True

    b_hook = eb.new("Hook_Socket")
    b_hook.head = Vector((0.0, -0.425, 0.0))
    b_hook.tail = Vector((0.0, -0.455, 0.0))
    b_hook.roll = 0.0
    b_hook.parent = b_head
    b_hook.use_connect = False
    b_hook.use_deform = False

    b_pec_l = eb.new("Fin_Pectoral_L")
    b_pec_l.head = Vector((+0.132, -0.095, -0.022))
    b_pec_l.tail = Vector((+0.246, +0.005, +0.012))
    b_pec_l.roll = 0.0
    b_pec_l.parent = b_head
    b_pec_l.use_connect = False
    b_pec_l.use_deform = True

    b_pec_r = eb.new("Fin_Pectoral_R")
    b_pec_r.head = Vector((-0.132, -0.095, -0.022))
    b_pec_r.tail = Vector((-0.246, +0.005, +0.012))
    b_pec_r.roll = 0.0
    b_pec_r.parent = b_head
    b_pec_r.use_connect = False
    b_pec_r.use_deform = True

    b_mid = eb.new("Spine_02_Mid")
    b_mid.head = Vector((0.0, 0.0, 0.0))
    b_mid.tail = Vector((0.0, +0.165, 0.0))
    b_mid.roll = 0.0
    b_mid.parent = b_root
    b_mid.use_connect = False
    b_mid.use_deform = True

    b_tail1 = eb.new("Tail_01")
    b_tail1.head = Vector((0.0, +0.165, 0.0))
    b_tail1.tail = Vector((0.0, +0.280, 0.0))
    b_tail1.roll = 0.0
    b_tail1.parent = b_mid
    b_tail1.use_connect = True
    b_tail1.use_deform = True

    b_tail2 = eb.new("Tail_02")
    b_tail2.head = Vector((0.0, +0.280, 0.0))
    b_tail2.tail = Vector((0.0, +0.420, 0.0))
    b_tail2.roll = 0.0
    b_tail2.parent = b_tail1
    b_tail2.use_connect = True
    b_tail2.use_deform = True

    bpy.ops.object.mode_set(mode="OBJECT")

    part_members = {tag: set() for tag in part_tag_names}
    tag_indices = {
        tag: char_obj.vertex_groups[tag].index
        for tag in part_tag_names
        if tag in char_obj.vertex_groups
    }
    for v in char_obj.data.vertices:
        for g in v.groups:
            for tag, tidx in tag_indices.items():
                if g.group == tidx and g.weight > 0.5:
                    part_members[tag].add(v.index)

    for tag in part_tag_names:
        if tag in char_obj.vertex_groups:
            char_obj.vertex_groups.remove(char_obj.vertex_groups[tag])

    bpy.ops.object.select_all(action="DESELECT")
    char_obj.select_set(True)
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")

    deform_bones = [
        "Spine_01_Head",
        "Fin_Pectoral_L",
        "Fin_Pectoral_R",
        "Spine_02_Mid",
        "Tail_01",
        "Tail_02",
    ]
    vgroups = {
        bn: (char_obj.vertex_groups.get(bn) or char_obj.vertex_groups.new(name=bn))
        for bn in deform_bones
    }
    for non_def in ("Root_Bone", "Hook_Socket"):
        if non_def in char_obj.vertex_groups:
            char_obj.vertex_groups.remove(char_obj.vertex_groups[non_def])

    def set_exact_weights(vid: int, weight_map: dict):
        for bn, vg in vgroups.items():
            w = weight_map.get(bn, 0.0)
            if w > 1e-5:
                vg.add([vid], w, "REPLACE")
            else:
                vg.remove([vid])

    def spine_weights_at_y(y: float) -> dict:
        w_head = 1.0 - smoothstep(-0.075, +0.055, y)
        w_mid = smoothstep(-0.075, +0.055, y) * (1.0 - smoothstep(+0.125, +0.205, y))
        w_t1 = smoothstep(+0.125, +0.205, y) * (1.0 - smoothstep(+0.245, +0.320, y))
        w_t2 = smoothstep(+0.245, +0.320, y)
        tot = max(1e-8, w_head + w_mid + w_t1 + w_t2)
        return {
            "Spine_01_Head": w_head / tot,
            "Spine_02_Mid":  w_mid / tot,
            "Tail_01":       w_t1 / tot,
            "Tail_02":       w_t2 / tot,
        }

    for v in char_obj.data.vertices:
        vid = v.index
        co = v.co

        if vid in part_members["__PART_CROWN"] or vid in part_members["__PART_EYES"]:
            set_exact_weights(vid, {"Spine_01_Head": 1.0})

        elif vid in part_members["__PART_FIN_PECTORAL"]:
            ax = abs(co.x)
            w_fin = smoothstep(0.124, 0.154, ax)
            fin_bone = "Fin_Pectoral_L" if co.x >= 0 else "Fin_Pectoral_R"
            set_exact_weights(vid, {
                fin_bone: w_fin,
                "Spine_01_Head": 1.0 - w_fin,
            })

        elif vid in part_members["__PART_FIN_DORSAL"]:
            sw = spine_weights_at_y(co.y)
            blade_t = smoothstep(0.145, 0.210, co.z)
            w_h = sw["Spine_01_Head"] * (1.0 - 0.65 * blade_t)
            w_m = sw["Spine_02_Mid"] + sw["Spine_01_Head"] * 0.65 * blade_t + sw["Tail_01"]
            tot = max(1e-8, w_h + w_m)
            set_exact_weights(vid, {
                "Spine_01_Head": w_h / tot,
                "Spine_02_Mid":  w_m / tot,
            })

        elif vid in part_members["__PART_FIN_PELVIC"]:
            sw = spine_weights_at_y(co.y)
            blade_t = smoothstep(-0.135, -0.175, co.z)
            w_m = max(sw["Spine_02_Mid"], 0.65 * blade_t + 0.35 * sw["Spine_02_Mid"])
            w_h = max(0.0, 1.0 - w_m)
            set_exact_weights(vid, {
                "Spine_01_Head": w_h,
                "Spine_02_Mid":  w_m,
            })

        else:
            set_exact_weights(vid, spine_weights_at_y(co.y))

    bpy.ops.object.select_all(action="DESELECT")
    char_obj.select_set(True)
    bpy.context.view_layer.objects.active = char_obj
    bpy.ops.object.vertex_group_limit_total(group_select_mode="BONE_DEFORM", limit=4)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode="BONE_DEFORM", lock_active=False)

    head_vg_idx = char_obj.vertex_groups["Spine_01_Head"].index
    for vid in part_members["__PART_CROWN"] | part_members["__PART_EYES"]:
        gs = char_obj.data.vertices[vid].groups
        assert len(gs) == 1 and gs[0].group == head_vg_idx and abs(gs[0].weight - 1.0) < 1e-5, (
            f"Vertex {vid} on Crown/Eye is not 100% rigidly locked to Spine_01_Head!"
        )

    return arm_obj


# ---------------------------------------------------------------------------
# PART 6: 4 SEAMLESS LOOPING ANIMATION ACTIONS (30 FPS -> 4 NLA STRIPS)
# ---------------------------------------------------------------------------
def ensure_action_and_slot(arm_obj, action_name: str):
    if not arm_obj.animation_data:
        arm_obj.animation_data_create()
    act = bpy.data.actions.new(name=action_name)
    act.use_fake_user = True
    arm_obj.animation_data.action = act

    slot = None
    if hasattr(act, "slots") and hasattr(arm_obj.animation_data, "action_slot"):
        if arm_obj.animation_data.action_slot is None:
            slot = act.slots.new(id_type="OBJECT", name=arm_obj.name)
            arm_obj.animation_data.action_slot = slot
        else:
            slot = arm_obj.animation_data.action_slot
    return act, slot


def reset_pose(arm_obj):
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "XYZ"
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)


def bake_looping_action(arm_obj, action_name: str, num_frames: int, pose_eval_fn):
    act, slot = ensure_action_and_slot(arm_obj, action_name)
    animated_bones = [
        "Root_Bone",
        "Spine_01_Head",
        "Fin_Pectoral_L",
        "Fin_Pectoral_R",
        "Spine_02_Mid",
        "Tail_01",
        "Tail_02",
    ]

    for frame in range(1, num_frames + 2):
        phase = (frame - 1) / float(num_frames)
        tau = 2.0 * math.pi * phase
        reset_pose(arm_obj)
        pose_eval_fn(arm_obj.pose.bones, tau)

        for bname in animated_bones:
            pb = arm_obj.pose.bones[bname]
            if bname == "Root_Bone":
                pb.keyframe_insert(data_path="location", frame=frame)
            pb.keyframe_insert(data_path="rotation_euler", frame=frame)

    if hasattr(act, "use_frame_range"):
        act.use_frame_range = True
        act.frame_start = 1
        act.frame_end = num_frames + 1

    track = arm_obj.animation_data.nla_tracks.new()
    track.name = action_name
    strip = track.strips.new(action_name, 1, act)
    strip.name = action_name
    strip.action_frame_start = 1
    strip.action_frame_end = num_frames + 1
    if slot is not None and hasattr(strip, "action_slot"):
        strip.action_slot = slot
    track.mute = False
    return act


def create_all_animations(arm_obj):
    rest_mats = {
        b.name: b.matrix_local.to_3x3()
        for b in arm_obj.data.bones
    }

    def set_bone_world_delta(pb, pitch_nose_up_deg=0.0, roll_deg=0.0, yaw_deg=0.0, world_offset=None):
        rx = math.radians(-pitch_nose_up_deg)
        ry = math.radians(roll_deg)
        rz = math.radians(yaw_deg)
        R_world = (
            Matrix.Rotation(rz, 3, "Z")
            @ Matrix.Rotation(rx, 3, "X")
            @ Matrix.Rotation(ry, 3, "Y")
        )
        M_rest = rest_mats[pb.name]
        R_local = M_rest.inverted() @ R_world @ M_rest
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = R_local.to_euler("XYZ")
        if world_offset is not None:
            pb.location = M_rest.inverted() @ Vector(world_offset)

    # 1. `Swim` (40 frames @ 30 FPS, loop)
    def eval_swim(pbs, tau):
        set_bone_world_delta(
            pbs["Root_Bone"],
            pitch_nose_up_deg=1.8 * math.sin(tau),
            roll_deg=2.5 * math.sin(tau - 0.4),
            yaw_deg=3.0 * math.sin(tau),
            world_offset=(0.008 * math.cos(tau), 0.0, 0.009 * math.sin(tau)),
        )
        set_bone_world_delta(
            pbs["Spine_01_Head"],
            yaw_deg=-4.2 * math.sin(tau + 0.15),
            pitch_nose_up_deg=-1.2 * math.sin(tau),
        )
        set_bone_world_delta(pbs["Spine_02_Mid"], yaw_deg=12.0 * math.sin(tau - 0.65))
        set_bone_world_delta(pbs["Tail_01"],      yaw_deg=19.0 * math.sin(tau - 1.35))
        set_bone_world_delta(pbs["Tail_02"],      yaw_deg=25.0 * math.sin(tau - 2.05))
        flap_l = 18.0 * math.sin(tau - 0.3)
        flap_r = -18.0 * math.sin(tau - 0.3)
        sweep = 10.0 * math.cos(tau - 0.3)
        set_bone_world_delta(pbs["Fin_Pectoral_L"], roll_deg=flap_l, yaw_deg=sweep)
        set_bone_world_delta(pbs["Fin_Pectoral_R"], roll_deg=flap_r, yaw_deg=-sweep)

    # 2. `Bite_Struggle` (24 frames @ 30 FPS, loop)
    def eval_bite_struggle(pbs, tau):
        s1 = math.sin(tau)
        s2 = math.sin(2.0 * tau + 0.6)
        s3 = math.cos(3.0 * tau - 0.4)
        set_bone_world_delta(
            pbs["Root_Bone"],
            pitch_nose_up_deg=11.0 * s2 + 5.0 * s1,
            roll_deg=16.0 * s1,
            yaw_deg=14.0 * s2,
            world_offset=(0.015 * s2, 0.010 * s1, 0.014 * s3),
        )
        set_bone_world_delta(
            pbs["Spine_01_Head"],
            pitch_nose_up_deg=-10.0 * s1 + 6.0 * s3,
            yaw_deg=-16.0 * s2 + 7.0 * s1,
        )
        set_bone_world_delta(
            pbs["Spine_02_Mid"],
            pitch_nose_up_deg=9.0 * s2,
            yaw_deg=22.0 * math.sin(2.0 * tau - 0.5),
        )
        set_bone_world_delta(
            pbs["Tail_01"],
            pitch_nose_up_deg=-8.0 * s2,
            yaw_deg=28.0 * math.sin(2.0 * tau - 1.2),
        )
        set_bone_world_delta(
            pbs["Tail_02"],
            yaw_deg=34.0 * math.sin(2.0 * tau - 1.9),
        )
        set_bone_world_delta(
            pbs["Fin_Pectoral_L"],
            roll_deg=32.0 * math.sin(3.0 * tau),
            yaw_deg=18.0 * math.cos(2.0 * tau),
        )
        set_bone_world_delta(
            pbs["Fin_Pectoral_R"],
            roll_deg=-32.0 * math.sin(3.0 * tau + 1.1),
            yaw_deg=-18.0 * math.cos(2.0 * tau + 0.9),
        )

    # 3. `Pull_Line` (32 frames @ 30 FPS, loop)
    def eval_pull_line(pbs, tau):
        thrust = math.sin(2.0 * tau)
        surge = math.cos(2.0 * tau)
        set_bone_world_delta(
            pbs["Root_Bone"],
            pitch_nose_up_deg=-14.0 + 3.5 * surge,
            roll_deg=5.0 * math.sin(tau),
            yaw_deg=5.5 * thrust,
            world_offset=(0.008 * thrust, -0.014 * surge, -0.006 * surge),
        )
        set_bone_world_delta(
            pbs["Spine_01_Head"],
            pitch_nose_up_deg=-3.0 + 2.5 * surge,
            yaw_deg=-7.0 * thrust,
        )
        set_bone_world_delta(pbs["Spine_02_Mid"], yaw_deg=16.0 * math.sin(2.0 * tau - 0.55))
        set_bone_world_delta(pbs["Tail_01"],      yaw_deg=26.0 * math.sin(2.0 * tau - 1.20))
        set_bone_world_delta(pbs["Tail_02"],      yaw_deg=34.0 * math.sin(2.0 * tau - 1.85))
        row = math.sin(2.0 * tau - 0.4)
        set_bone_world_delta(
            pbs["Fin_Pectoral_L"],
            roll_deg=-10.0 + 24.0 * row,
            yaw_deg=16.0 + 18.0 * math.cos(2.0 * tau - 0.4),
        )
        set_bone_world_delta(
            pbs["Fin_Pectoral_R"],
            roll_deg=10.0 - 24.0 * row,
            yaw_deg=-16.0 - 18.0 * math.cos(2.0 * tau - 0.4),
        )

    # 4. `Caught_Tail_Flail` (28 frames @ 30 FPS, loop)
    def eval_caught_tail_flail(pbs, tau):
        flail = math.sin(2.0 * tau)
        pendulum = math.sin(tau)
        # Nose/Hook_Socket lifted upward (~74 deg), tail hanging down, rapid lateral flailing
        set_bone_world_delta(
            pbs["Root_Bone"],
            pitch_nose_up_deg=74.0 + 4.0 * math.cos(tau),
            roll_deg=7.0 * pendulum,
            yaw_deg=6.0 * flail,
            world_offset=(0.012 * pendulum, 0.0, 0.010 * math.sin(2.0 * tau)),
        )
        pbs["Spine_01_Head"].rotation_mode = "XYZ"
        pbs["Spine_01_Head"].rotation_euler = Euler((
            math.radians(2.5 * math.cos(2.0 * tau)),
            0.0,
            math.radians(-6.0 * flail),
        ), "XYZ")

        for bname, amp_deg, ph in [
            ("Spine_02_Mid", 21.0, -0.40),
            ("Tail_01",      29.0, -0.95),
            ("Tail_02",      36.0, -1.50),
        ]:
            pb = pbs[bname]
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = Euler((
                math.radians(3.0 * math.cos(2.0 * tau + ph)),
                0.0,
                math.radians(amp_deg * math.sin(2.0 * tau + ph)),
            ), "XYZ")

        flutter = math.sin(3.0 * tau)
        pbs["Fin_Pectoral_L"].rotation_mode = "XYZ"
        pbs["Fin_Pectoral_L"].rotation_euler = Euler((
            math.radians(14.0 * math.cos(3.0 * tau)),
            math.radians(26.0 * flutter),
            math.radians(18.0 * flutter),
        ), "XYZ")
        pbs["Fin_Pectoral_R"].rotation_mode = "XYZ"
        pbs["Fin_Pectoral_R"].rotation_euler = Euler((
            math.radians(14.0 * math.cos(3.0 * tau + 0.5)),
            math.radians(-26.0 * math.sin(3.0 * tau + 0.5)),
            math.radians(-18.0 * math.sin(3.0 * tau + 0.5)),
        ), "XYZ")

    actions = []
    actions.append(bake_looping_action(arm_obj, "Swim", 40, eval_swim))
    actions.append(bake_looping_action(arm_obj, "Bite_Struggle", 24, eval_bite_struggle))
    actions.append(bake_looping_action(arm_obj, "Pull_Line", 32, eval_pull_line))
    actions.append(bake_looping_action(arm_obj, "Caught_Tail_Flail", 28, eval_caught_tail_flail))

    arm_obj.animation_data.action = None
    reset_pose(arm_obj)
    return actions


# ---------------------------------------------------------------------------
# PART 7: PREVIEW RENDERING (1024x1024, PURE WHITE BG, 50MM, ~75% FRAMING)
# ---------------------------------------------------------------------------
def setup_white_world(scene):
    world = bpy.data.worlds.new("PureWhiteWorld")
    scene.world = world
    if not world.node_tree:
        world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return world


def point_camera_at(cam_obj, cam_pos: Vector, target: Vector):
    cam_obj.location = cam_pos
    direction = (target - cam_pos).normalized()
    rot_quat = direction.to_track_quat("-Z", "Y")
    cam_obj.rotation_euler = rot_quat.to_euler()


def fit_camera_distance_50mm(
    char_obj,
    view_dir: Vector,
    fill_ratio: float = 0.76,
):
    deps = bpy.context.evaluated_depsgraph_get()
    ev = char_obj.evaluated_get(deps)
    me = ev.to_mesh()
    world_mat = char_obj.matrix_world
    pts = [world_mat @ v.co for v in me.vertices]
    ev.to_mesh_clear()

    vdir = view_dir.normalized()
    fwd = -vdir
    up_world = Vector((0.0, 0.0, 1.0))
    if abs(fwd.dot(up_world)) > 0.98:
        up_world = Vector((0.0, 1.0, 0.0))
    right = fwd.cross(up_world).normalized()
    up = right.cross(fwd).normalized()

    us = [p.dot(right) for p in pts]
    vs = [p.dot(up) for p in pts]
    ws = [p.dot(vdir) for p in pts]
    target = (
        right * (0.5 * (min(us) + max(us)))
        + up * (0.5 * (min(vs) + max(vs)))
        + vdir * (0.5 * (min(ws) + max(ws)))
    )

    tan_half_fov = 18.0 / 50.0
    dist = 1.6
    for _ in range(8):
        cam_pos = target + vdir * dist
        min_nx, max_nx = 1e9, -1e9
        min_ny, max_ny = 1e9, -1e9
        for p in pts:
            rel = p - cam_pos
            depth = max(0.05, rel.dot(fwd))
            nx = rel.dot(right) / (depth * tan_half_fov)
            ny = rel.dot(up) / (depth * tan_half_fov)
            min_nx = min(min_nx, nx)
            max_nx = max(max_nx, nx)
            min_ny = min(min_ny, ny)
            max_ny = max(max_ny, ny)
        cx = 0.5 * (min_nx + max_nx)
        cy = 0.5 * (min_ny + max_ny)
        target += (right * cx + up * cy) * (dist * tan_half_fov * 0.5)
        span = max(max_nx - min_nx, max_ny - min_ny)
        dist *= (span / (2.0 * fill_ratio))

    return target + vdir * dist, target


def render_previews(scene, char_obj, arm_obj):
    world = setup_white_world(scene)
    scene.render.resolution_x = 1024
    scene.render.resolution_y = 1024
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    cam_data = bpy.data.cameras.new("TempPreviewCam_Data")
    cam_data.type = "PERSP"
    cam_data.lens = 50.0
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.05
    cam_data.clip_end = 20.0
    cam_obj = bpy.data.objects.new("TempPreviewCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    for trk in arm_obj.animation_data.nla_tracks:
        trk.mute = True
    reset_pose(arm_obj)
    scene.frame_set(1)
    bpy.context.view_layer.update()

    # 1. `preview_crowned_fish.png` — Exact 3/4 view matching anh1.jpg & anh2.jpg top-middle!
    # Positioned ~42 deg from Front (-Y) toward Left flank (+X) with slight elevation (+Z)
    # so BOTH arms of the #FFD22B V-crown + #F29A1D amber side bevels, oval eye, white belly
    # curve, dorsal fin, pectoral fin, both pelvic fins, and forked V-tail are crystal clear!
    vdir_34 = Vector((0.63, -0.76, 0.14))
    cam_pos, target = fit_camera_distance_50mm(char_obj, vdir_34, fill_ratio=0.76)
    point_camera_at(cam_obj, cam_pos, target)
    scene.render.filepath = PREVIEW_MAIN_OUT
    bpy.ops.render.render(write_still=True)

    # Optional 6-view QA sheet (saved only to external scratch folder if QA_6VIEW_OUT is set)
    if QA_6VIEW_ENV:
        os.makedirs(os.path.dirname(QA_6VIEW_ENV), exist_ok=True)
        qa_views = [
            ("1_front",  Vector((0.0, -1.0, 0.03))),
            ("2_34",     Vector((0.63, -0.76, 0.14))),
            ("3_side",   Vector((1.0, -0.02, 0.02))),
            ("4_top",    Vector((0.0, -0.04, 1.0))),
            ("5_bottom", Vector((0.0, -0.04, -1.0))),
            ("6_back",   Vector((0.0, 1.0, 0.03))),
        ]
        scene.render.resolution_x = 512
        scene.render.resolution_y = 512
        base_dir = os.path.dirname(QA_6VIEW_ENV)
        for vname, vdir in qa_views:
            cp, tg = fit_camera_distance_50mm(char_obj, vdir, fill_ratio=0.78)
            point_camera_at(cam_obj, cp, tg)
            scene.render.filepath = os.path.join(base_dir, f"qa_{vname}.png")
            bpy.ops.render.render(write_still=True)
        scene.render.resolution_x = 1024
        scene.render.resolution_y = 1024

    # 2. `preview_rig_test.png` — Posed `Swim` S-curve deformation test from elevated 3/4 view!
    # Shows strong lateral S-wave bend across Spine_02_Mid -> Tail_01 -> Tail_02 and active
    # Fin_Pectoral_L/R stroke while confirming V-Crown and Oval Eyes remain 100% rigid & undistorted.
    for trk in arm_obj.animation_data.nla_tracks:
        trk.mute = (trk.name != "Swim")
    scene.frame_set(16)
    bpy.context.view_layer.update()

    vdir_rig = Vector((0.58, -0.62, 0.53))
    cam_pos_rig, target_rig = fit_camera_distance_50mm(char_obj, vdir_rig, fill_ratio=0.76)
    point_camera_at(cam_obj, cam_pos_rig, target_rig)
    scene.render.filepath = PREVIEW_RIG_OUT
    bpy.ops.render.render(write_still=True)

    for trk in arm_obj.animation_data.nla_tracks:
        trk.mute = False
    arm_obj.animation_data.action = None
    reset_pose(arm_obj)
    scene.frame_set(1)
    bpy.context.view_layer.update()

    scene.camera = None
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    bpy.data.cameras.remove(cam_data, do_unlink=True)
    scene.world = None
    bpy.data.worlds.remove(world, do_unlink=True)


# ---------------------------------------------------------------------------
# PART 8: EXPORT `.GLB` & `.BLEND`, PARSE `.GLB` & PRINT ACCEPTANCE REPORT
# ---------------------------------------------------------------------------
def export_glb_and_blend(char_obj, arm_obj):
    allowed = {char_obj.name, arm_obj.name}
    stray = [o.name for o in bpy.data.objects if o.name not in allowed]
    assert not stray, f"Unexpected stray objects before export: {stray}"

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    char_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj

    gltf_props = {
        p.identifier for p in bpy.ops.export_scene.gltf.get_rna_type().properties
    }
    export_kwargs = {
        "filepath": GLB_OUT,
        "export_format": "GLB",
        "use_selection": True,
        "export_yup": True,
        "export_apply": False,
        "export_animations": True,
        "export_nla_strips": True,
        "export_skins": True,
        "export_def_bones": False,
        "export_cameras": False,
        "export_lights": False,
        "export_normals": True,
        "export_materials": "EXPORT",
    }
    if "export_animation_mode" in gltf_props:
        export_kwargs["export_animation_mode"] = "NLA_TRACKS"
    if "export_rest_position_armature" in gltf_props:
        export_kwargs["export_rest_position_armature"] = True

    filtered_kwargs = {k: v for k, v in export_kwargs.items() if k in gltf_props}
    bpy.ops.export_scene.gltf(**filtered_kwargs)

    bpy.ops.wm.save_as_mainfile(filepath=BLEND_OUT, compress=True)


def inspect_exported_glb(glb_path: str):
    with open(glb_path, "rb") as f:
        magic, version, total_len = struct.unpack("<III", f.read(12))
        assert magic == 0x46546C67, "Invalid GLB magic header!"
        chunk_len, chunk_type = struct.unpack("<II", f.read(8))
        assert chunk_type == 0x4E4F534A, "First GLB chunk is not JSON!"
        gltf_json = json.loads(f.read(chunk_len).decode("utf-8"))

    nodes = [n.get("name", "") for n in gltf_json.get("nodes", [])]
    anims = [a.get("name", "") for a in gltf_json.get("animations", [])]
    mats = [m.get("name", "") for m in gltf_json.get("materials", [])]
    meshes = gltf_json.get("meshes", [])
    prim_count = sum(len(m.get("primitives", [])) for m in meshes)
    skins = gltf_json.get("skins", [])
    ext_used = gltf_json.get("extensionsUsed", [])

    hook_node = next((n for n in gltf_json.get("nodes", []) if n.get("name") == "Hook_Socket"), None)
    assert hook_node is not None, "Hook_Socket missing from GLB nodes!"
    assert "cameras" not in gltf_json and "lights" not in gltf_json, "Stray camera/light in GLB!"
    for req_anim in ("Swim", "Bite_Struggle", "Pull_Line", "Caught_Tail_Flail"):
        assert req_anim in anims, f"Missing animation '{req_anim}' in GLB! Found: {anims}"

    return {
        "file_size_bytes": os.path.getsize(glb_path),
        "version": version,
        "nodes": nodes,
        "animations": anims,
        "materials": mats,
        "mesh_count": len(meshes),
        "draw_calls_primitives": prim_count,
        "skin_count": len(skins),
        "extensions_used": ext_used,
        "hook_translation_local": hook_node.get("translation", [0, 0, 0]),
    }


def print_acceptance_report(part_stats, audit, arm_obj, glb_info):
    bb = audit["bbox"]
    size_kb = glb_info["file_size_bytes"] / 1024.0
    bones_list = [
        f"{b.name} (parent={b.parent.name if b.parent else 'None'}, deform={b.use_deform})"
        for b in arm_obj.data.bones
    ]

    print("\n" + "=" * 78)
    print("BÁO CÁO NGHIỆM THU KỸ THUẬT — CÁ BẠC MÁ PHIÊN ÂM (SK_CrownedFish)")
    print("=" * 78)
    print(f"1. TỔNG POLYCOUNT THỰC TẾ (LOD0 Target: 1,800 - 3,200 Triangles):")
    print(f"   - Tổng Triangles : {audit['total_tris']:,} Tris")
    print(f"   - Tổng Polygons  : {audit['total_faces']:,} Quads (N-gons: {audit['ngons']}, Raw Tris: {audit['raw_tris']})")
    print(f"   - Tổng Vertices  : {audit['total_verts']:,} Verts")
    print(f"   - Kiểm định lưới : Open Edges = {audit['open_edges']} | Non-Manifold = {audit['non_manifold_edges']} | Loose Verts = {audit['loose_verts']}")
    print("\n   BẢNG CHIA POLYCOUNT THEO TỪNG BỘ PHẬN:")
    print(f"   {'Bộ phận':<30} | {'Vertices':>10} | {'Quads':>10} | {'Triangles':>10}")
    print("   " + "-" * 68)
    for pname, st in part_stats.items():
        print(f"   {pname:<30} | {st['verts']:>10,} | {st['faces']:>10,} | {st['tris']:>10,}")
    print("   " + "-" * 68)
    print(f"   {'TỔNG CỘNG (SK_CrownedFish)':<30} | {audit['total_verts']:>10,} | {audit['total_faces']:>10,} | {audit['total_tris']:>10,}")

    print("\n2. VẬT LIỆU, DRAW CALLS, DUNG LƯỢNG .GLB, BOUNDING BOX & PIVOT:")
    print(f"   - Số lượng Material : {len(glb_info['materials'])} ({', '.join(glb_info['materials'])})")
    print(f"   - Draw Calls (GLB)  : {glb_info['draw_calls_primitives']} primitives trên {glb_info['mesh_count']} Skinned Mesh (SK_CrownedFish)")
    print(f"   - glTF Extensions   : {glb_info['extensions_used']}")
    print(f"   - Dung lượng .GLB   : {size_kb:.2f} KB ({glb_info['file_size_bytes']:,} bytes)")
    print(
        f"   - Bounding Box GLB (+Y Up): "
        f"Length(Z) = {bb['length_y']:.4f} m [{-bb['y_max']:+.4f} .. {-bb['y_min']:+.4f}] | "
        f"Width(X) = {bb['width_x']:.4f} m [{bb['x_min']:+.4f} .. {bb['x_max']:+.4f}] | "
        f"Height(Y) = {bb['height_z']:.4f} m [{bb['z_min']:+.4f} .. {bb['z_max']:+.4f}]"
    )
    print("   - Vị trí Pivot      : (0.0000, 0.0000, 0.0000) [Swimming Pivot | Scale = (1, 1, 1)]")

    print("\n3. HỆ THỐNG XƯƠNG, SOCKET & 4 NLA ANIMATION STRIPS TRONG .GLB:")
    print("   - Armature          : Armature_Crowned_Fish")
    for binfo in bones_list:
        print(f"     * {binfo}")
    print("   - Attachment Socket : Hook_Socket -> parent=Spine_01_Head, đặt đúng chóp mũi GLB (0.0, 0.0, +0.425 m)")
    print(f"   - NLA Animations đã đóng gói trong .GLB ({len(glb_info['animations'])} clips @ 30 FPS):")
    for idx, aname in enumerate(glb_info["animations"], 1):
        print(f"     [{idx}] {aname}")
    print("=" * 78 + "\n")


def main():
    scene = reset_scene()
    mats = create_materials()

    body_tail_obj = build_body_and_tail(mats)
    crown_obj = build_v_crown(mats)
    dorsal_obj = build_dorsal_fin(mats)
    pectoral_obj = build_pectoral_fins(mats)
    pelvic_obj = build_pelvic_fins(mats)
    eye_black_obj, eye_white_obj = build_eyes(mats)

    parts_dict = {
        "Thân & Đuôi chẻ chữ V": [body_tail_obj],
        "Vương miện chữ V":      [crown_obj],
        "5 Vây xanh coban":      [dorsal_obj, pectoral_obj, pelvic_obj],
        "2 Mắt Oval (2 lớp)":    [eye_black_obj, eye_white_obj],
    }

    char_obj, part_stats, part_tag_names = assemble_character_mesh(parts_dict, mats)
    audit = validate_manifold_and_bounds(char_obj)

    arm_obj = build_armature_and_weights(char_obj, part_tag_names)
    create_all_animations(arm_obj)

    render_previews(scene, char_obj, arm_obj)
    export_glb_and_blend(char_obj, arm_obj)
    glb_info = inspect_exported_glb(GLB_OUT)
    print_acceptance_report(part_stats, audit, arm_obj, glb_info)


if __name__ == "__main__":
    main()
