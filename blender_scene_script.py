import sys
import os
import json
import math
import hashlib
import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
config_path = argv[0]
with open(config_path, "r", encoding="utf-8-sig") as f:
    cfg = json.load(f)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_material(name: str, rgba: tuple, roughness: float = 0.48, emission: float = 0.0):
    mat = bpy.data.materials.new(name=name)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = roughness
        if emission > 0:
            bsdf.inputs["Emission Color"].default_value = rgba
            bsdf.inputs["Emission Strength"].default_value = emission
    return mat


def add_sculpted_part(name: str, shape: str, size: tuple, location: tuple, mat, parent=None, bevel_width: float = 0.08):
    if shape == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.5, location=location)
    elif shape == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.5, depth=1.0, location=location)
    else:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)

    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    if shape == "box" and bevel_width > 0:
        bev = obj.modifiers.new(name="Bevel", type="BEVEL")
        bev.width = bevel_width
        bev.segments = 4

    bpy.ops.object.shade_smooth()
    obj.data.materials.append(mat)
    if parent:
        obj.parent = parent
    return obj


def get_role_profile(role: str) -> dict:
    presets = {
        "hero": {
            "skin": (0.96, 0.68, 0.48, 1.0), "top": (0.10, 0.40, 0.94, 1.0),
            "pants": (0.12, 0.15, 0.22, 1.0), "hair": (0.10, 0.07, 0.05, 1.0),
            "shoe": (0.92, 0.18, 0.22, 1.0), "scale": 1.0, "hair_style": "spiky"
        },
        "brother": {
            "skin": (0.98, 0.72, 0.52, 1.0), "top": (0.14, 0.74, 0.38, 1.0),
            "pants": (0.14, 0.24, 0.44, 1.0), "hair": (0.28, 0.15, 0.06, 1.0),
            "shoe": (0.96, 0.74, 0.10, 1.0), "scale": 0.90, "hair_style": "tuft"
        },
        "bully": {
            "skin": (0.90, 0.62, 0.44, 1.0), "top": (0.86, 0.12, 0.16, 1.0),
            "pants": (0.09, 0.09, 0.12, 1.0), "hair": (0.42, 0.18, 0.05, 1.0),
            "shoe": (0.10, 0.10, 0.12, 1.0), "scale": 1.12, "hair_style": "cap"
        },
        "mom": {
            "skin": (0.96, 0.70, 0.52, 1.0), "top": (0.70, 0.20, 0.66, 1.0),
            "pants": (0.16, 0.20, 0.34, 1.0), "hair": (0.28, 0.12, 0.05, 1.0),
            "shoe": (0.90, 0.40, 0.62, 1.0), "scale": 0.98, "hair_style": "long"
        },
        "dad": {
            "skin": (0.92, 0.64, 0.46, 1.0), "top": (0.15, 0.48, 0.30, 1.0),
            "pants": (0.24, 0.20, 0.15, 1.0), "hair": (0.16, 0.12, 0.08, 1.0),
            "shoe": (0.20, 0.15, 0.10, 1.0), "scale": 1.08, "hair_style": "neat"
        },
    }
    if role in presets:
        return presets[role]

    h = int(hashlib.md5(role.encode("utf-8")).hexdigest()[:8], 16)
    skins = [(0.96, 0.68, 0.48, 1.0), (0.82, 0.54, 0.36, 1.0), (0.58, 0.36, 0.22, 1.0), (0.94, 0.74, 0.58, 1.0)]
    tops = [(0.94, 0.46, 0.10, 1.0), (0.14, 0.62, 0.72, 1.0), (0.56, 0.22, 0.84, 1.0), (0.18, 0.66, 0.32, 1.0)]
    shoes = [(0.92, 0.22, 0.22, 1.0), (0.14, 0.52, 0.92, 1.0), (0.92, 0.78, 0.14, 1.0), (0.20, 0.20, 0.24, 1.0)]
    styles = ["spiky", "tuft", "cap", "neat"]
    return {
        "skin": skins[h % len(skins)],
        "top": tops[(h >> 4) % len(tops)],
        "pants": (0.14, 0.17, 0.25, 1.0),
        "hair": (0.14, 0.10, 0.08, 1.0),
        "shoe": shoes[(h >> 8) % len(shoes)],
        "scale": 0.96 + ((h >> 12) % 12) * 0.01,
        "hair_style": styles[(h >> 16) % len(styles)]
    }


def build_stylized_human(char_id: str, role: str, location: tuple):
    root = bpy.data.objects.new(f"Char_{char_id}", None)
    root.location = location
    bpy.context.collection.objects.link(root)

    p = get_role_profile(role)
    s = p["scale"]
    root.scale = (s, s, s)

    m_skin = make_material(f"{char_id}_skin", p["skin"], roughness=0.55)
    m_top = make_material(f"{char_id}_top", p["top"], roughness=0.55)
    m_pants = make_material(f"{char_id}_pants", p["pants"], roughness=0.60)
    m_hair = make_material(f"{char_id}_hair", p["hair"], roughness=0.68)
    m_shoe = make_material(f"{char_id}_shoe", p["shoe"], roughness=0.38)
    m_white = make_material(f"{char_id}_white", (0.98, 0.98, 1.0, 1.0), roughness=0.2)
    m_pupil = make_material(f"{char_id}_pupil", (0.02, 0.02, 0.04, 1.0), roughness=0.1)
    m_mouth = make_material(f"{char_id}_mouth", (0.16, 0.03, 0.04, 1.0), roughness=0.4)
    m_tongue = make_material(f"{char_id}_tongue", (0.92, 0.35, 0.40, 1.0), roughness=0.4)
    m_tear = make_material(f"{char_id}_tear", (0.20, 0.72, 1.0, 1.0), roughness=0.1, emission=0.4)

    add_sculpted_part(f"{char_id}_Torso", "box", (0.66, 0.38, 0.80), (0, 0, 1.30), m_top, parent=root, bevel_width=0.12)
    add_sculpted_part(f"{char_id}_Collar", "cylinder", (0.34, 0.34, 0.10), (0, 0, 1.71), m_white, parent=root)
    add_sculpted_part(f"{char_id}_Belt", "box", (0.68, 0.40, 0.10), (0, 0, 0.93), m_pupil, parent=root, bevel_width=0.03)
    add_sculpted_part(f"{char_id}_Neck", "cylinder", (0.20, 0.20, 0.18), (0, 0, 1.76), m_skin, parent=root)

    head_pivot = bpy.data.objects.new(f"{char_id}_HeadPivot", None)
    head_pivot.location = (0, 0, 1.82)
    head_pivot.parent = root
    bpy.context.collection.objects.link(head_pivot)

    add_sculpted_part(f"{char_id}_Head", "box", (0.68, 0.64, 0.68), (0, 0, 0.36), m_skin, parent=head_pivot, bevel_width=0.18)
    add_sculpted_part(f"{char_id}_EarL", "sphere", (0.12, 0.10, 0.16), (-0.35, 0.0, 0.35), m_skin, parent=head_pivot)
    add_sculpted_part(f"{char_id}_EarR", "sphere", (0.12, 0.10, 0.16), (0.35, 0.0, 0.35), m_skin, parent=head_pivot)

    hs = p["hair_style"]
    add_sculpted_part(f"{char_id}_HairBase", "box", (0.72, 0.68, 0.26), (0, 0.03, 0.64), m_hair, parent=head_pivot, bevel_width=0.11)
    if hs == "spiky":
        for sx in (-0.18, 0.0, 0.18):
            add_sculpted_part(f"{char_id}_Spike_{sx}", "sphere", (0.24, 0.28, 0.26), (sx, -0.05, 0.76), m_hair, parent=head_pivot)
    elif hs == "tuft":
        add_sculpted_part(f"{char_id}_Tuft", "sphere", (0.36, 0.36, 0.28), (0.05, -0.10, 0.76), m_hair, parent=head_pivot)
    elif hs == "long":
        add_sculpted_part(f"{char_id}_HairBack", "box", (0.74, 0.24, 0.62), (0, 0.26, 0.42), m_hair, parent=head_pivot, bevel_width=0.09)
    elif hs == "cap":
        add_sculpted_part(f"{char_id}_CapDome", "sphere", (0.74, 0.72, 0.34), (0, 0.0, 0.66), m_shoe, parent=head_pivot)
        add_sculpted_part(f"{char_id}_CapBrim", "box", (0.58, 0.34, 0.05), (0, -0.38, 0.58), m_shoe, parent=head_pivot, bevel_width=0.02)

    eyes = {}
    for side, xp in [("L", -0.16), ("R", 0.16)]:
        eye_grp = bpy.data.objects.new(f"{char_id}_EyeGrp_{side}", None)
        eye_grp.location = (xp, -0.31, 0.37)
        eye_grp.parent = head_pivot
        bpy.context.collection.objects.link(eye_grp)
        add_sculpted_part(f"{char_id}_Sclera_{side}", "sphere", (0.17, 0.06, 0.19), (0, 0, 0), m_white, parent=eye_grp)
        add_sculpted_part(f"{char_id}_Pupil_{side}", "sphere", (0.09, 0.06, 0.11), (0, -0.02, 0), m_pupil, parent=eye_grp)
        add_sculpted_part(f"{char_id}_Glint_{side}", "sphere", (0.03, 0.05, 0.03), (0.02, -0.03, 0.03), m_white, parent=eye_grp)
        eyes[side] = eye_grp

    brow_l = add_sculpted_part(f"{char_id}_BrowL", "box", (0.19, 0.06, 0.05), (-0.16, -0.33, 0.50), m_hair, parent=head_pivot, bevel_width=0.02)
    brow_r = add_sculpted_part(f"{char_id}_BrowR", "box", (0.19, 0.06, 0.05), (0.16, -0.33, 0.50), m_hair, parent=head_pivot, bevel_width=0.02)

    # Multi-part expressive 3D Mouth (center + left/right corners for real smiles, laughs & frowns)
    mouth_mid = add_sculpted_part(f"{char_id}_MouthMid", "box", (0.15, 0.03, 0.04), (0, -0.305, 0.15), m_mouth, parent=head_pivot, bevel_width=0.01)
    mouth_l = add_sculpted_part(f"{char_id}_MouthL", "box", (0.06, 0.03, 0.035), (-0.09, -0.305, 0.16), m_mouth, parent=head_pivot, bevel_width=0.01)
    mouth_r = add_sculpted_part(f"{char_id}_MouthR", "box", (0.06, 0.03, 0.035), (0.09, -0.305, 0.16), m_mouth, parent=head_pivot, bevel_width=0.01)
    teeth = add_sculpted_part(f"{char_id}_Teeth", "box", (0.12, 0.032, 0.03), (0, -0.306, 0.175), m_white, parent=head_pivot, bevel_width=0.005)
    tongue = add_sculpted_part(f"{char_id}_Tongue", "box", (0.10, 0.02, 0.02), (0, -0.31, 0.18), m_tongue, parent=head_pivot, bevel_width=0.005)

    tear_l = add_sculpted_part(f"{char_id}_TearL", "sphere", (0.06, 0.05, 0.14), (-0.18, -0.33, 0.24), m_tear, parent=head_pivot)
    tear_r = add_sculpted_part(f"{char_id}_TearR", "sphere", (0.06, 0.05, 0.14), (0.18, -0.33, 0.24), m_tear, parent=head_pivot)

    arms = {}
    for side, x_pos in [("L", -0.46), ("R", 0.46)]:
        piv = bpy.data.objects.new(f"{char_id}_ArmPiv_{side}", None)
        piv.location = (x_pos, 0, 1.62)
        piv.parent = root
        bpy.context.collection.objects.link(piv)
        add_sculpted_part(f"{char_id}_Sleeve_{side}", "cylinder", (0.24, 0.24, 0.42), (0, 0, -0.20), m_top, parent=piv)
        add_sculpted_part(f"{char_id}_Forearm_{side}", "cylinder", (0.19, 0.19, 0.30), (0, 0, -0.48), m_skin, parent=piv)
        add_sculpted_part(f"{char_id}_Hand_{side}", "sphere", (0.22, 0.22, 0.22), (0, 0, -0.64), m_skin, parent=piv)
        arms[side] = piv

    legs = {}
    for side, x_pos in [("L", -0.18), ("R", 0.18)]:
        piv = bpy.data.objects.new(f"{char_id}_LegPiv_{side}", None)
        piv.location = (x_pos, 0, 0.88)
        piv.parent = root
        bpy.context.collection.objects.link(piv)
        add_sculpted_part(f"{char_id}_Leg_{side}", "cylinder", (0.26, 0.26, 0.68), (0, 0, -0.34), m_pants, parent=piv)
        add_sculpted_part(f"{char_id}_ShoeTop_{side}", "box", (0.28, 0.42, 0.16), (0, -0.06, -0.74), m_shoe, parent=piv, bevel_width=0.06)
        add_sculpted_part(f"{char_id}_ShoeSole_{side}", "box", (0.30, 0.44, 0.06), (0, -0.06, -0.83), m_white, parent=piv, bevel_width=0.02)
        legs[side] = piv
    return {
        "root": root, "head": head_pivot, "eyes": eyes,
        "brow_L": brow_l, "brow_R": brow_r,
        "mouth_mid": mouth_mid, "mouth_l": mouth_l, "mouth_r": mouth_r,
        "teeth": teeth, "tear_l": tear_l, "tear_r": tear_r,
        "arms": arms, "legs": legs, "type": "human"
    }
def apply_expression(rig: dict, expr: str, frame: int):
    """Applies expressive 3D facial poses: happy, laughing, shocked, angry, crying, numb."""
    if rig["type"] != "human":
        return

    # Defaults (numb / neutral)
    brow_z, brow_ang = 0.50, 0.0
    eye_scale_z = 1.0
    m_mid_z, m_mid_sz, m_mid_sx = 0.15, 0.7, 0.9
    corner_dz = 0.0
    teeth_vis = 0.001
    tear_vis = 0.001

    if expr == "happy":
        brow_z, brow_ang = 0.52, 6.0
        m_mid_z, m_mid_sz, m_mid_sx = 0.14, 0.85, 1.15
        corner_dz = 0.045
    elif expr == "laughing":
        brow_z, brow_ang = 0.53, 10.0
        eye_scale_z = 0.45
        m_mid_z, m_mid_sz, m_mid_sx = 0.14, 2.3, 1.35
        corner_dz = 0.055
        teeth_vis = 1.0
    elif expr == "shocked":
        brow_z, brow_ang = 0.56, 14.0
        eye_scale_z = 1.45
        m_mid_z, m_mid_sz, m_mid_sx = 0.14, 2.5, 0.95
        corner_dz = -0.02
    elif expr == "angry":
        brow_z, brow_ang = 0.47, -24.0
        eye_scale_z = 0.85
        m_mid_z, m_mid_sz, m_mid_sx = 0.16, 1.2, 1.2
        corner_dz = -0.045
        teeth_vis = 0.9
    elif expr == "crying":
        brow_z, brow_ang = 0.52, 22.0
        eye_scale_z = 0.55
        m_mid_z, m_mid_sz, m_mid_sx = 0.15, 1.8, 1.15
        corner_dz = -0.05
        tear_vis = 1.0

    rig["brow_L"].location.z = brow_z
    rig["brow_R"].location.z = brow_z
    rig["brow_L"].rotation_euler.y = math.radians(brow_ang)
    rig["brow_R"].rotation_euler.y = math.radians(-brow_ang)

    for s in ("L", "R"):
        rig["eyes"][s].scale.z = eye_scale_z
        rig["eyes"][s].keyframe_insert(data_path="scale", frame=frame)

    rig["mouth_mid"].location.z = m_mid_z
    rig["mouth_mid"].scale = (m_mid_sx, 1.0, m_mid_sz)
    rig["mouth_l"].location.z = m_mid_z + corner_dz
    rig["mouth_r"].location.z = m_mid_z + corner_dz
    rig["teeth"].scale = (1.0, 1.0, teeth_vis)
    rig["tear_l"].scale = (tear_vis, tear_vis, tear_vis)
    rig["tear_r"].scale = (tear_vis, tear_vis, tear_vis)

    for key in ("brow_L", "brow_R", "mouth_mid", "mouth_l", "mouth_r", "teeth", "tear_l", "tear_r"):
        rig[key].keyframe_insert(data_path="location", frame=frame)
        rig[key].keyframe_insert(data_path="rotation_euler", frame=frame)
        rig[key].keyframe_insert(data_path="scale", frame=frame)


def build_prop(prop_type: str):
    """Builds interactive 3D props & vehicles with attachment sockets."""
    piv = bpy.data.objects.new(f"Prop_{prop_type}", None)
    bpy.context.collection.objects.link(piv)

    if prop_type == "bike":
        m_fr = make_material("BikeFrame", (0.92, 0.18, 0.14, 1.0), roughness=0.25)
        m_wh = make_material("BikeWheel", (0.07, 0.07, 0.09, 1.0))
        m_seat = make_material("BikeSeat", (0.15, 0.15, 0.18, 1.0))
        add_sculpted_part("BikeBody", "box", (0.18, 1.35, 0.36), (0, 0, 0.55), m_fr, parent=piv, bevel_width=0.05)
        add_sculpted_part("BikeSeat", "box", (0.28, 0.36, 0.12), (0, 0.15, 0.78), m_seat, parent=piv, bevel_width=0.04)
        bar = add_sculpted_part("BikeBar", "cylinder", (0.08, 0.08, 0.85), (0, -0.52, 1.02), m_wh, parent=piv)
        bar.rotation_euler.y = math.radians(90)
        for wy in (-0.56, 0.56):
            w = add_sculpted_part(f"Wheel_{wy}", "cylinder", (0.64, 0.64, 0.15), (0, wy, 0.32), m_wh, parent=piv)
            w.rotation_euler.y = math.radians(90)

    elif prop_type in ("table", "fire_table"):
        m_tb = make_material("TableWood", (0.58, 0.34, 0.16, 1.0))
        add_sculpted_part("TableTop", "box", (2.1, 1.1, 0.14), (0, 0, 0.85), m_tb, parent=piv, bevel_width=0.03)
        for lx, ly in [(-0.88, -0.42), (0.88, -0.42), (-0.88, 0.42), (0.88, 0.42)]:
            add_sculpted_part(f"TLeg_{lx}_{ly}", "cylinder", (0.14, 0.14, 0.85), (lx, ly, 0.42), m_tb, parent=piv)
        if prop_type == "fire_table":
            m_fl1 = make_material("FlameOuter", (1.0, 0.32, 0.02, 1.0), emission=3.5)
            m_fl2 = make_material("FlameCore", (1.0, 0.85, 0.10, 1.0), emission=4.5)
            add_sculpted_part("FireOuter", "sphere", (0.65, 0.65, 0.85), (0, -0.1, 1.25), m_fl1, parent=piv)
            add_sculpted_part("FireInner", "sphere", (0.38, 0.38, 0.55), (0, -0.15, 1.18), m_fl2, parent=piv)

    elif prop_type == "car":
        m_c = make_material("CarPaint", (0.16, 0.42, 0.90, 1.0), roughness=0.25)
        m_t = make_material("CarTire", (0.07, 0.07, 0.09, 1.0))
        add_sculpted_part("CarLow", "box", (1.8, 3.2, 0.68), (0, 0, 0.52), m_c, parent=piv, bevel_width=0.10)
        add_sculpted_part("CarTop", "box", (1.5, 1.7, 0.58), (0, 0.15, 1.10), m_c, parent=piv, bevel_width=0.10)
        for wx, wy in [(-0.85, -0.95), (0.85, -0.95), (-0.85, 0.95), (0.85, 0.95)]:
            w = add_sculpted_part(f"CW_{wx}_{wy}", "cylinder", (0.62, 0.62, 0.26), (wx, wy, 0.31), m_t, parent=piv)
            w.rotation_euler.y = math.radians(90)

    elif prop_type == "pool":
        m_w = make_material("PoolWat", (0.06, 0.64, 0.96, 1.0), roughness=0.1, emission=0.2)
        m_r = make_material("PoolRim", (0.88, 0.90, 0.94, 1.0))
        add_sculpted_part("PoolRim", "box", (6.8, 7.6, 0.22), (0, 0, 0.02), m_r, parent=piv, bevel_width=0.04)
        add_sculpted_part("PoolWat", "box", (6.0, 6.8, 0.25), (0, 0, 0.04), m_w, parent=piv, bevel_width=0.02)

    elif prop_type == "bed":
        m_fr = make_material("BedFr", (0.45, 0.26, 0.12, 1.0))
        m_mt = make_material("BedMt", (0.92, 0.94, 0.98, 1.0))
        add_sculpted_part("BedBase", "box", (1.6, 2.6, 0.4), (0, 0, 0.2), m_fr, parent=piv)
        add_sculpted_part("BedMat", "box", (1.5, 2.5, 0.25), (0, 0, 0.5), m_mt, parent=piv)

    elif prop_type == "tree":
        m_tr = make_material("TreeTr", (0.40, 0.22, 0.09, 1.0))
        m_lf = make_material("TreeLf", (0.14, 0.54, 0.20, 1.0))
        add_sculpted_part("Trunk", "cylinder", (0.45, 0.45, 1.8), (0, 0, 0.9), m_tr, parent=piv)
        add_sculpted_part("Canopy", "sphere", (2.1, 2.1, 1.9), (0, 0, 2.3), m_lf, parent=piv)

    return piv


def setup_stage_and_camera(room_mode: str, camera_shot: str, stunt_event: str, total_frames: int):
    world = bpy.data.worlds.new("StudioWorld")
    bpy.context.scene.world = world
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.42, 0.68, 0.98, 1.0)
        bg.inputs["Strength"].default_value = 0.85

    sun_data = bpy.data.lights.new(name="KeySun", type="SUN")
    sun_data.energy = 1.85
    sun_obj = bpy.data.objects.new(name="KeySun", object_data=sun_data)
    sun_obj.rotation_euler = (math.radians(46), math.radians(18), math.radians(-32))
    bpy.context.collection.objects.link(sun_obj)

    fill_data = bpy.data.lights.new(name="SoftFill", type="AREA")
    fill_data.energy = 75.0
    fill_data.size = 6.0
    fill_obj = bpy.data.objects.new(name="SoftFill", object_data=fill_data)
    fill_obj.location = (0, -4.5, 4.2)
    fill_obj.rotation_euler = (math.radians(55), 0, 0)
    bpy.context.collection.objects.link(fill_obj)

    m_cloud = make_material("CloudWhite", (0.98, 0.99, 1.0, 1.0), roughness=0.9)

    if room_mode == "street":
        m_road = make_material("Asphalt", (0.18, 0.20, 0.24, 1.0), roughness=0.75)
        m_walk = make_material("Sidewalk", (0.64, 0.66, 0.70, 1.0), roughness=0.75)
        m_line = make_material("RoadLine", (0.94, 0.80, 0.18, 1.0))
        m_bldg = make_material("CityBldg", (0.34, 0.40, 0.50, 1.0))
        m_win = make_material("CityWin", (1.0, 0.90, 0.48, 1.0), emission=0.8)

        add_sculpted_part("Road", "box", (28.0, 28.0, 0.4), (0, 2.0, -0.2), m_road, bevel_width=0.02)
        add_sculpted_part("WalkL", "box", (4.0, 28.0, 0.18), (-4.0, 2.0, 0.09), m_walk, bevel_width=0.02)
        add_sculpted_part("WalkR", "box", (4.0, 28.0, 0.18), (4.0, 2.0, 0.09), m_walk, bevel_width=0.02)
        for sy in (-3.0, 0.5, 4.0, 7.5):
            add_sculpted_part(f"Line_{sy}", "box", (0.18, 1.6, 0.02), (0, sy, 0.01), m_line, bevel_width=0.005)
        # Background city buildings so horizon is never empty
        for bx, by, bh in [(-4.8, 1.0, 6.5), (4.8, 1.5, 7.2), (-4.8, 6.5, 8.0), (4.8, 6.5, 6.8)]:
            add_sculpted_part(f"Bldg_{bx}_{by}", "box", (2.6, 3.0, bh), (bx, by, bh / 2), m_bldg, bevel_width=0.06)
            add_sculpted_part(f"Win_{bx}_{by}", "box", (2.68, 1.6, 0.8), (bx, by, bh * 0.6), m_win, bevel_width=0.02)
        add_sculpted_part("Cloud1", "sphere", (2.8, 1.4, 1.1), (-2.2, 11.0, 6.2), m_cloud)
        add_sculpted_part("Cloud2", "sphere", (3.2, 1.5, 1.2), (2.4, 12.0, 6.8), m_cloud)

    elif room_mode == "outdoor":
        m_grass = make_material("Grass", (0.20, 0.56, 0.22, 1.0), roughness=0.7)
        m_tr = make_material("BgTrunk", (0.40, 0.22, 0.09, 1.0))
        m_lf = make_material("BgLeaf", (0.14, 0.54, 0.20, 1.0))
        add_sculpted_part("ParkGrass", "box", (28.0, 28.0, 0.4), (0, 2.0, -0.2), m_grass, bevel_width=0.02)
        for tx, ty in [(-3.6, 3.5), (3.8, 4.0), (-2.5, 8.5), (3.0, 8.0)]:
            add_sculpted_part(f"BgTr_{tx}_{ty}", "cylinder", (0.4, 0.4, 1.6), (tx, ty, 0.8), m_tr)
            add_sculpted_part(f"BgLf_{tx}_{ty}", "sphere", (1.9, 1.9, 1.7), (tx, ty, 2.1), m_lf)
        add_sculpted_part("Cloud1", "sphere", (2.8, 1.4, 1.1), (-2.0, 11.0, 6.0), m_cloud)
        add_sculpted_part("Cloud2", "sphere", (3.2, 1.5, 1.2), (2.2, 12.0, 6.5), m_cloud)

    else:
        m_floor = make_material("WoodFloor", (0.50, 0.34, 0.20, 1.0), roughness=0.55)
        m_wall = make_material("WarmWall", (0.86, 0.80, 0.70, 1.0), roughness=0.75)
        m_trim = make_material("Trim", (0.95, 0.95, 0.95, 1.0))
        add_sculpted_part("Floor", "box", (28.0, 28.0, 0.4), (0, 2.0, -0.2), m_floor, bevel_width=0.02)
        add_sculpted_part("BackWall", "box", (14.0, 0.4, 7.0), (0, 5.5, 3.5), m_wall, bevel_width=0.02)
        add_sculpted_part("LeftWall", "box", (0.4, 14.0, 7.0), (-5.5, 0, 3.5), m_wall, bevel_width=0.02)
        add_sculpted_part("RightWall", "box", (0.4, 14.0, 7.0), (5.5, 0, 3.5), m_wall, bevel_width=0.02)
        add_sculpted_part("Trim", "box", (13.8, 0.46, 0.24), (0, 5.48, 0.12), m_trim, bevel_width=0.01)

    cam_data = bpy.data.cameras.new("MovieCam")
    cam_data.lens = 35.0
    cam = bpy.data.objects.new("MovieCam", cam_data)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam

    presets = {
        "wide_action": ((0.0, -6.4, 2.15), (math.radians(82), 0, 0)),
        "dramatic_closeup": ((0.20, -3.4, 2.05), (math.radians(87), 0, math.radians(4))),
        "low_angle_hero": ((-1.0, -4.6, 0.95), (math.radians(101), 0, math.radians(-12))),
        "side_chase": ((-4.6, -2.0, 1.85), (math.radians(84), 0, math.radians(-58))),
    }
    start_pos, start_rot = presets.get(camera_shot, presets["wide_action"])
    sx, sy, sz = start_pos
    cam.location = (sx, sy, sz)
    cam.rotation_euler = start_rot
    cam.keyframe_insert(data_path="location", frame=1)

    if stunt_event in ("bike_crash", "table_slam", "punch_hit", "fall_down"):
        impact_f = int(total_frames * 0.45)
        for df in range(0, 7):
            f_shake = min(total_frames, impact_f + df)
            cam.location = (sx + math.sin(df * 2.5) * 0.14, sy + 0.35, sz + math.cos(df * 3.0) * 0.12)
            cam.keyframe_insert(data_path="location", frame=f_shake)

    cam.location = (sx * 0.92, sy + 0.50, sz)
    cam.keyframe_insert(data_path="location", frame=total_frames)


def choreograph_scene(rigs: list, actors_cfg: list, prop_obj, prop_name: str, stunt_event: str, total_frames: int, fps: int):
    if prop_name == "bike" and len(rigs) >= 2:
        stunt_event = "bike_crash"
    elif prop_name == "fire_table":
        stunt_event = "fire_burn"
    
    impact_f = int(total_frames * 0.45)

    if len(rigs) == 1:
        rigs[0]["root"].location = (0.0, 0.0, 0.0)
    elif len(rigs) >= 2:
        rigs[0]["root"].location = (-0.85, 0.0, 0.0)
        rigs[1]["root"].location = (0.85, 0.0, 0.0)

    if prop_obj:
        prop_obj.location = (0.0, 1.6, 0.0)

    # Setup special props
    if stunt_event == "bike_crash" and prop_obj and len(rigs) >= 2:
        victim, rider = rigs[0], rigs[1]
        victim["root"].location = (0.0, -0.5, 0.0)
        rider["root"].parent = prop_obj
        rider["root"].location = (0.0, 0.15, 0.32)
        rider["arms"]["L"].rotation_euler.x = math.radians(-80)
        rider["arms"]["R"].rotation_euler.x = math.radians(-80)

    elif prop_name == "car" and prop_obj:
        prop_obj.rotation_euler.z = math.radians(90)  # Orient car horizontally across the street
        prop_obj.location = (-6.5, 0.5, 0.0)

    elif prop_name == "tree" and prop_obj:
        prop_obj.location = (-1.1, 0.6, 0.0)

    elif stunt_event == "fire_burn" and prop_obj:
        prop_obj.location = (0.0, 0.5, 0.0)
        rigs[0]["root"].location = (-0.65, -0.25, 0.0)
        rigs[0]["arms"]["R"].rotation_euler = (math.radians(-85), math.radians(25), 0)
        if len(rigs) >= 2:
            rigs[1]["root"].location = (1.15, 0.1, 0.0)
            rigs[1]["root"].rotation_euler.z = math.radians(-55)

    elif stunt_event == "hug" and len(rigs) >= 2:
        rigs[0]["root"].location = (-0.48, 0.0, 0.0)
        rigs[1]["root"].location = (0.48, 0.0, 0.0)
        rigs[0]["root"].rotation_euler.z = math.radians(88)
        rigs[1]["root"].rotation_euler.z = math.radians(-88)
        for r in (rigs[0], rigs[1]):
            r["arms"]["L"].rotation_euler = (math.radians(-85), math.radians(-20), 0)
            r["arms"]["R"].rotation_euler = (math.radians(-85), math.radians(20), 0)

    for f in range(1, total_frames + 1):
        t = (f - 1) / fps
        prog = (f - 1) / max(1, total_frames - 1)
        bpy.context.scene.frame_set(f)

        for idx, rig in enumerate(rigs):
            ac = actors_cfg[idx] if idx < len(actors_cfg) else {}
            expr = ac.get("impact_face", "happy") if f >= impact_f else ac.get("start_face", "happy")
            apply_expression(rig, expr, f)

        # 1. Speeding Car Across Street (oncoming car / rescue push)
        if prop_name == "car" and prop_obj:
            car_x = -6.5 + prog * 13.0
            prop_obj.location = (car_x, 0.6, 0.0)
            prop_obj.keyframe_insert(data_path="location", frame=f)

            if len(rigs) >= 2 and stunt_event in ("punch_hit", "fall_down", "run"):
                # Hero dives from right to push victim safely onto sidewalk
                dive = min(1.0, prog * 1.4)
                rigs[0]["root"].location = (-0.5 - dive * 1.4, -0.4, abs(math.sin(dive * math.pi)) * 0.35)
                rigs[1]["root"].location = (0.8 - dive * 2.1, -0.4, abs(math.sin(dive * math.pi)) * 0.45)
                rigs[1]["arms"]["L"].rotation_euler.x = math.radians(-85)
                rigs[1]["arms"]["R"].rotation_euler.x = math.radians(-85)
                rigs[0]["root"].keyframe_insert(data_path="location", frame=f)
                rigs[1]["root"].keyframe_insert(data_path="location", frame=f)

        # 2. Tree Fall Stunt
        elif prop_name == "tree" and stunt_event == "fall_down":
            drop = min(1.0, prog * 1.5)
            z_h = max(0.0, 2.2 * (1.0 - drop * drop))
            rigs[0]["root"].location = (-0.3, -0.2, z_h)
            rigs[0]["root"].rotation_euler = (math.radians(min(85, drop * 110)) if drop < 0.75 else 0.0, 0.0, 0.0)
            rigs[0]["root"].keyframe_insert(data_path="location", frame=f)
            rigs[0]["root"].keyframe_insert(data_path="rotation_euler", frame=f)

        # 3. Bike Crash From Behind
        elif stunt_event == "bike_crash" and prop_obj and len(rigs) >= 2:
            victim = rigs[0]
            bike_y = 3.0 - prog * 3.8
            prop_obj.location = (0.0, bike_y, 0.0)
            prop_obj.keyframe_insert(data_path="location", frame=f)

            if prog < 0.45:
                victim["root"].location = (0.0, -0.5 - prog * 0.4, abs(math.sin(t * 7)) * 0.08)
                victim["root"].rotation_euler = (0.0, 0.0, 0.0)
            else:
                p2 = (prog - 0.45) / 0.55
                victim["root"].location = (0.0, -0.7 - p2 * 1.4, max(0.0, math.sin(p2 * math.pi) * 0.6))
                victim["root"].rotation_euler = (math.radians(-p2 * 85), 0.0, 0.0)
            victim["root"].keyframe_insert(data_path="location", frame=f)
            victim["root"].keyframe_insert(data_path="rotation_euler", frame=f)

        # 4. Bully Shove / Knockdown & Bounce Back Up
        elif stunt_event in ("fall_down", "table_slam", "punch_hit"):
            v = rigs[0]
            if prog < 0.35:
                v["root"].location = (-0.65, 0.0, 0.0)
                v["root"].rotation_euler = (0.0, 0.0, 0.0)
            elif prog < 0.72:
                p_fall = (prog - 0.35) / 0.37
                v["root"].location = (-0.65 - p_fall * 0.6, 0.0, -p_fall * 0.42)
                v["root"].rotation_euler = (0.0, math.radians(-p_fall * 86), 0.0)
            else:
                p_up = (prog - 0.72) / 0.28
                v["root"].location = (-1.25, 0.0, -0.42 * (1.0 - p_up))
                v["root"].rotation_euler = (0.0, math.radians(-86 * (1.0 - p_up)), 0.0)
            v["root"].keyframe_insert(data_path="location", frame=f)
            v["root"].keyframe_insert(data_path="rotation_euler", frame=f)

            if len(rigs) >= 2:
                att = rigs[1]
                att["root"].rotation_euler.z = math.radians(-88)
                lunge = math.sin(min(1.0, prog * 2.5) * math.pi) * 0.55
                att["root"].location = (0.65 - lunge, 0.0, 0.0)
                att["arms"]["L"].rotation_euler.x = math.radians(-85)
                att["arms"]["R"].rotation_euler.x = math.radians(-85)
                att["root"].keyframe_insert(data_path="location", frame=f)
                att["arms"]["L"].keyframe_insert(data_path="rotation_euler", frame=f)
                att["arms"]["R"].keyframe_insert(data_path="rotation_euler", frame=f)

        # 5. Walk / Run
        elif stunt_event in ("walk", "run"):
            spd = 11.0 if stunt_event == "run" else 6.0
            amp = 0.80 if stunt_event == "run" else 0.45
            phase = math.sin(t * spd)
            for idx, r in enumerate(rigs):
                bx = -0.75 if (len(rigs) > 1 and idx == 0) else (0.75 if len(rigs) > 1 else 0.0)
                r["root"].location = (bx, 0.8 - prog * (2.2 if stunt_event == "run" else 1.1), abs(phase) * 0.12)
                r["legs"]["L"].rotation_euler.x = phase * amp
                r["legs"]["R"].rotation_euler.x = -phase * amp
                r["arms"]["L"].rotation_euler.x = -phase * amp * 0.8
                r["arms"]["R"].rotation_euler.x = phase * amp * 0.8
                r["root"].keyframe_insert(data_path="location", frame=f)
                r["legs"]["L"].keyframe_insert(data_path="rotation_euler", frame=f)
                r["legs"]["R"].keyframe_insert(data_path="rotation_euler", frame=f)
                r["arms"]["L"].keyframe_insert(data_path="rotation_euler", frame=f)
                r["arms"]["R"].keyframe_insert(data_path="rotation_euler", frame=f)

        else:
            for idx, r in enumerate(rigs):
                r["head"].rotation_euler.z = math.sin(t * 2.8 + idx) * 0.10
                r["head"].keyframe_insert(data_path="rotation_euler", frame=f)


def main():
    clear_scene()
    fps = cfg.get("fps", 24)
    duration = float(cfg.get("duration", 3.0))
    total_frames = max(1, int(math.ceil(duration * fps)))

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 16
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "Medium High Contrast"
    scene.render.resolution_x = 768
    scene.render.resolution_y = 1344
    scene.render.resolution_percentage = 100
    scene.render.fps = fps
    scene.frame_start = 1
    scene.frame_end = total_frames

    frames_dir = os.path.abspath(cfg["frames_dir"])
    os.makedirs(frames_dir, exist_ok=True)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.filepath = os.path.join(frames_dir, "frame_")

    stunt_event = cfg.get("stunt_event", "talk")
    prop_name = cfg.get("prop", "none")

    setup_stage_and_camera(
        room_mode=cfg.get("room_mode", "indoor"),
        camera_shot=cfg.get("camera_shot", "wide_action"),
        stunt_event=stunt_event,
        total_frames=total_frames,
    )

    prop_obj = build_prop(prop_name) if prop_name and prop_name != "none" else None

    actors_cfg = cfg.get("actors", [{"role": "hero", "start_face": "happy", "impact_face": "shocked"}])
    rigs = []
    for idx, ac in enumerate(actors_cfg):
        role = ac.get("role", "hero")
        rigs.append(build_stylized_human(f"{role}_{idx}", role, (0.0, 0.0, 0.0)))

    choreograph_scene(rigs, actors_cfg, prop_obj, prop_name, stunt_event, total_frames, fps)
    bpy.ops.render.render(animation=True)


if __name__ == "__main__":
    main()




def main():
    clear_scene()
    fps = cfg.get("fps", 24)
    duration = float(cfg.get("duration", 3.0))
    total_frames = max(1, int(math.ceil(duration * fps)))

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 16
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "Medium High Contrast"
    scene.render.resolution_x = 768
    scene.render.resolution_y = 1344
    scene.render.resolution_percentage = 100
    scene.render.fps = fps
    scene.frame_start = 1
    scene.frame_end = total_frames

    frames_dir = os.path.abspath(cfg["frames_dir"])
    os.makedirs(frames_dir, exist_ok=True)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.filepath = os.path.join(frames_dir, "frame_")

    stunt_event = cfg.get("stunt_event", "talk")
    prop_name = cfg.get("prop", "none")

    setup_stage_and_camera(
        room_mode=cfg.get("room_mode", "indoor"),
        camera_shot=cfg.get("camera_shot", "wide_action"),
        stunt_event=stunt_event,
        total_frames=total_frames,
    )

    prop_obj = build_prop(prop_name) if prop_name and prop_name != "none" else None

    actors_cfg = cfg.get("actors", [{"role": "hero", "start_face": "happy", "impact_face": "shocked"}])
    rigs = []
    for idx, ac in enumerate(actors_cfg):
        role = ac.get("role", "hero")
        rigs.append(build_stylized_human(f"{role}_{idx}", role, (0.0, 0.0, 0.0)))

    choreograph_scene(rigs, actors_cfg, prop_obj, prop_name, stunt_event, total_frames, fps)
    bpy.ops.render.render(animation=True)


if __name__ == "__main__":
    main()
