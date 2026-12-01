import sys
import os
import json
import math
import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
config_path = argv[0]
with open(config_path, "r", encoding="utf-8-sig") as f:
    cfg = json.load(f)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_material(name: str, rgba: tuple, roughness: float = 0.4, emission: float = 0.0):
    mat = bpy.data.materials.new(name=name)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = roughness
        if emission > 0:
            bsdf.inputs["Emission Color"].default_value = rgba
            bsdf.inputs["Emission Strength"].default_value = emission
    return mat


def add_beveled_block(name: str, size: tuple, location: tuple, mat, parent=None, bevel_width: float = 0.04):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    bev = obj.modifiers.new(name="Bevel", type="BEVEL")
    bev.width = bevel_width
    bev.segments = 3
    bpy.ops.object.shade_smooth()

    obj.data.materials.append(mat)
    if parent:
        obj.parent = parent
    return obj


def build_human_character(char_id: str, role: str, location: tuple):
    root = bpy.data.objects.new(f"Char_{char_id}", None)
    root.location = location
    bpy.context.collection.objects.link(root)

    profiles = {
        "hero": {
            "skin": (1.0, 0.72, 0.54, 1.0),
            "top": (0.08, 0.38, 0.95, 1.0),
            "pants": (0.10, 0.12, 0.18, 1.0),
            "hair": (0.08, 0.09, 0.14, 1.0),
            "accent": (0.0, 0.90, 1.0, 1.0),
            "scale": 1.0,
            "accessory": "visor"
        },
        "friend": {
            "skin": (0.82, 0.55, 0.36, 1.0),
            "top": (0.98, 0.45, 0.05, 1.0),
            "pants": (0.14, 0.22, 0.38, 1.0),
            "hair": (0.20, 0.10, 0.04, 1.0),
            "accent": (0.95, 0.15, 0.20, 1.0),
            "scale": 0.96,
            "accessory": "cap"
        },
        "villain": {
            "skin": (0.90, 0.70, 0.58, 1.0),
            "top": (0.08, 0.08, 0.11, 1.0),
            "pants": (0.05, 0.05, 0.08, 1.0),
            "hair": (0.22, 0.22, 0.26, 1.0),
            "accent": (0.95, 0.08, 0.12, 1.0),
            "scale": 1.14,
            "accessory": "shades"
        },
    }
    p = profiles.get(role, profiles["hero"])
    s = p["scale"]
    root.scale = (s, s, s)

    m_skin = make_material(f"{char_id}_skin", p["skin"], roughness=0.45)
    m_top = make_material(f"{char_id}_top", p["top"], roughness=0.5)
    m_pants = make_material(f"{char_id}_pants", p["pants"], roughness=0.55)
    m_hair = make_material(f"{char_id}_hair", p["hair"], roughness=0.65)
    m_acc = make_material(f"{char_id}_acc", p["accent"], roughness=0.25, emission=1.2 if p["accessory"] == "visor" else 0.0)
    m_eye = make_material(f"{char_id}_eye", (0.02, 0.02, 0.03, 1.0), roughness=0.1)
    m_white = make_material(f"{char_id}_white", (0.98, 0.98, 1.0, 1.0), roughness=0.2)
    m_mouth = make_material(f"{char_id}_mouth", (0.55, 0.08, 0.12, 1.0), roughness=0.3)

    add_beveled_block(f"{char_id}_Torso", (0.72, 0.42, 0.85), (0, 0, 1.32), m_top, parent=root)

    head_pivot = bpy.data.objects.new(f"{char_id}_HeadPivot", None)
    head_pivot.location = (0, 0, 1.80)
    head_pivot.parent = root
    bpy.context.collection.objects.link(head_pivot)

    add_beveled_block(f"{char_id}_Head", (0.68, 0.65, 0.68), (0, 0, 0.36), m_skin, parent=head_pivot, bevel_width=0.07)
    add_beveled_block(f"{char_id}_Hair", (0.73, 0.70, 0.24), (0, 0.02, 0.66), m_hair, parent=head_pivot, bevel_width=0.05)

    # Big expressive eyes + white sclera highlights
    add_beveled_block(f"{char_id}_EyeL", (0.13, 0.05, 0.16), (-0.16, -0.33, 0.36), m_eye, parent=head_pivot, bevel_width=0.01)
    add_beveled_block(f"{char_id}_EyeR", (0.13, 0.05, 0.16), (0.16, -0.33, 0.36), m_eye, parent=head_pivot, bevel_width=0.01)
    add_beveled_block(f"{char_id}_GlintL", (0.04, 0.06, 0.05), (-0.13, -0.34, 0.40), m_white, parent=head_pivot, bevel_width=0.005)
    add_beveled_block(f"{char_id}_GlintR", (0.04, 0.06, 0.05), (0.19, -0.34, 0.40), m_white, parent=head_pivot, bevel_width=0.005)

    # Expressive Eyebrows
    brow_l = add_beveled_block(f"{char_id}_BrowL", (0.17, 0.06, 0.05), (-0.16, -0.34, 0.48), m_hair, parent=head_pivot, bevel_width=0.01)
    brow_r = add_beveled_block(f"{char_id}_BrowR", (0.17, 0.06, 0.05), (0.16, -0.34, 0.48), m_hair, parent=head_pivot, bevel_width=0.01)
    if role == "villain":
        brow_l.rotation_euler.y = math.radians(-18)
        brow_r.rotation_euler.y = math.radians(18)

    # Animated 3D Mouth block
    mouth = add_beveled_block(f"{char_id}_Mouth", (0.18, 0.05, 0.07), (0, -0.33, 0.16), m_mouth, parent=head_pivot, bevel_width=0.01)

    if p["accessory"] == "visor":
        # Positioned cleanly on forehead above eyebrows so eyes stay visible
        add_beveled_block(f"{char_id}_Visor", (0.64, 0.08, 0.11), (0, -0.35, 0.56), m_acc, parent=head_pivot, bevel_width=0.02)
    elif p["accessory"] == "cap":
        add_beveled_block(f"{char_id}_CapTop", (0.74, 0.72, 0.22), (0, 0, 0.68), m_acc, parent=head_pivot, bevel_width=0.05)
        add_beveled_block(f"{char_id}_CapBrim", (0.68, 0.35, 0.06), (0, -0.42, 0.58), m_acc, parent=head_pivot, bevel_width=0.02)
    elif p["accessory"] == "shades":
        add_beveled_block(f"{char_id}_Shades", (0.64, 0.07, 0.16), (0, -0.35, 0.37), m_eye, parent=head_pivot, bevel_width=0.01)
        add_beveled_block(f"{char_id}_Tie", (0.14, 0.06, 0.55), (0, -0.22, 1.38), m_acc, parent=root, bevel_width=0.01)

    arms = {}
    for side, x_pos in [("L", -0.52), ("R", 0.52)]:
        piv = bpy.data.objects.new(f"{char_id}_ArmPiv_{side}", None)
        piv.location = (x_pos, 0, 1.68)
        piv.parent = root
        bpy.context.collection.objects.link(piv)
        add_beveled_block(f"{char_id}_Sleeve_{side}", (0.28, 0.28, 0.48), (0, 0, -0.22), m_top, parent=piv)
        add_beveled_block(f"{char_id}_Hand_{side}", (0.24, 0.24, 0.32), (0, 0, -0.58), m_skin, parent=piv)
        arms[side] = piv

    legs = {}
    for side, x_pos in [("L", -0.20), ("R", 0.20)]:
        piv = bpy.data.objects.new(f"{char_id}_LegPiv_{side}", None)
        piv.location = (x_pos, 0, 0.90)
        piv.parent = root
        bpy.context.collection.objects.link(piv)
        add_beveled_block(f"{char_id}_Leg_{side}", (0.30, 0.32, 0.72), (0, 0, -0.36), m_pants, parent=piv)
        add_beveled_block(f"{char_id}_Shoe_{side}", (0.32, 0.44, 0.18), (0, -0.06, -0.78), m_white, parent=piv)
        legs[side] = piv

    return {"root": root, "head": head_pivot, "mouth": mouth, "arms": arms, "legs": legs, "type": "human"}


def build_animal_character(animal_type: str, location: tuple):
    root = bpy.data.objects.new(f"Animal_{animal_type}", None)
    root.location = location
    bpy.context.collection.objects.link(root)

    if animal_type == "gorilla":
        m_fur = make_material("gorilla_fur", (0.10, 0.11, 0.14, 1.0), roughness=0.7)
        m_chest = make_material("gorilla_chest", (0.28, 0.29, 0.34, 1.0), roughness=0.55)
        m_eye = make_material("gorilla_eye", (1.0, 0.12, 0.05, 1.0), emission=2.2)
        add_beveled_block("Gorilla_Body", (1.25, 0.95, 1.15), (0, 0, 1.25), m_fur, parent=root, bevel_width=0.08)
        add_beveled_block("Gorilla_Chest", (0.95, 0.20, 0.85), (0, -0.45, 1.25), m_chest, parent=root, bevel_width=0.05)
        head = add_beveled_block("Gorilla_Head", (0.82, 0.78, 0.78), (0, -0.25, 2.05), m_fur, parent=root, bevel_width=0.08)
        add_beveled_block("Gorilla_EyeL", (0.14, 0.06, 0.10), (-0.20, -0.40, 0.10), m_eye, parent=head, bevel_width=0.01)
        add_beveled_block("Gorilla_EyeR", (0.14, 0.06, 0.10), (0.20, -0.40, 0.10), m_eye, parent=head, bevel_width=0.01)
        arms, legs = {}, {}
        for side, xp in [("L", -0.82), ("R", 0.82)]:
            piv = bpy.data.objects.new(f"GorArm_{side}", None)
            piv.location = (xp, 0, 1.65)
            piv.parent = root
            bpy.context.collection.objects.link(piv)
            add_beveled_block(f"GorArmMesh_{side}", (0.42, 0.42, 1.25), (0, 0, -0.55), m_fur, parent=piv, bevel_width=0.06)
            arms[side] = piv
        for side, xp in [("L", -0.36), ("R", 0.36)]:
            piv = bpy.data.objects.new(f"GorLeg_{side}", None)
            piv.location = (xp, 0, 0.75)
            piv.parent = root
            bpy.context.collection.objects.link(piv)
            add_beveled_block(f"GorLegMesh_{side}", (0.44, 0.48, 0.75), (0, 0, -0.35), m_fur, parent=piv, bevel_width=0.05)
            legs[side] = piv
        return {"root": root, "head": head, "mouth": None, "arms": arms, "legs": legs, "type": "gorilla"}

    fur_col = (0.82, 0.48, 0.18, 1.0) if animal_type == "dog" else (0.18, 0.18, 0.22, 1.0)
    m_fur = make_material(f"{animal_type}_fur", fur_col, roughness=0.6)
    m_eye = make_material(f"{animal_type}_eye", (0.03, 0.03, 0.03, 1.0))
    add_beveled_block("Pet_Body", (0.48, 0.90, 0.44), (0, 0, 0.55), m_fur, parent=root, bevel_width=0.05)
    head = add_beveled_block("Pet_Head", (0.46, 0.46, 0.44), (0, -0.55, 0.85), m_fur, parent=root, bevel_width=0.05)
    add_beveled_block("Pet_EarL", (0.12, 0.10, 0.22), (-0.16, 0.05, 0.28), m_fur, parent=head, bevel_width=0.02)
    add_beveled_block("Pet_EarR", (0.12, 0.10, 0.22), (0.16, 0.05, 0.28), m_fur, parent=head, bevel_width=0.02)
    add_beveled_block("Pet_EyeL", (0.08, 0.04, 0.08), (-0.11, -0.24, 0.05), m_eye, parent=head, bevel_width=0.01)
    add_beveled_block("Pet_EyeR", (0.08, 0.04, 0.08), (0.11, -0.24, 0.05), m_eye, parent=head, bevel_width=0.01)
    legs = {}
    for side, xp, yp in [("FL", -0.16, -0.30), ("FR", 0.16, -0.30), ("BL", -0.16, 0.30), ("BR", 0.16, 0.30)]:
        piv = bpy.data.objects.new(f"PetLeg_{side}", None)
        piv.location = (xp, yp, 0.40)
        piv.parent = root
        bpy.context.collection.objects.link(piv)
        add_beveled_block(f"PetLegMesh_{side}", (0.14, 0.14, 0.40), (0, 0, -0.20), m_fur, parent=piv, bevel_width=0.02)
        legs[side] = piv
    return {"root": root, "head": head, "mouth": None, "arms": {}, "legs": legs, "type": "quadruped"}


# def animate_rig(rig: dict, action: str, total_frames: int, fps: int):
#     root = rig["root"]
#     start_loc = root.location.copy()

#     for f in range(1, total_frames + 1):
#         t = (f - 1) / fps
#         bpy.context.scene.frame_set(f)

#         # Animate mouth chatter on human characters
#         if rig.get("mouth"):
#             mouth_open = 0.05 + abs(math.sin(t * 14.0)) * 0.09
#             rig["mouth"].scale.z = mouth_open / 0.07
#             rig["mouth"].keyframe_insert(data_path="scale", frame=f)

#         if action in ("walk", "run", "chase"):
#             speed = 11.5 if action in ("run", "chase") else 6.5
#             amp = 0.85 if action in ("run", "chase") else 0.50
#             phase = math.sin(t * speed)
#             dist = (1.6 if action in ("run", "chase") else 0.8) * t
#             root.location = (start_loc.x, start_loc.y - dist, start_loc.z + abs(phase) * 0.14)
#             root.keyframe_insert(data_path="location", frame=f)

#             if rig["type"] == "quadruped":
#                 for k, mult in [("FL", 1), ("BR", 1), ("FR", -1), ("BL", -1)]:
#                     rig["legs"][k].rotation_euler.x = phase * amp * mult
#                     rig["legs"][k].keyframe_insert(data_path="rotation_euler", frame=f)
#             else:
#                 rig["legs"]["L"].rotation_euler.x = phase * amp
#                 rig["legs"]["R"].rotation_euler.x = -phase * amp
#                 rig["legs"]["L"].keyframe_insert(data_path="rotation_euler", frame=f)
#                 rig["legs"]["R"].keyframe_insert(data_path="rotation_euler", frame=f)
#                 if rig["arms"]:
#                     rig["arms"]["L"].rotation_euler.x = -phase * amp * 0.9
#                     rig["arms"]["R"].rotation_euler.x = phase * amp * 0.9
#                     rig["arms"]["L"].keyframe_insert(data_path="rotation_euler", frame=f)
#                     rig["arms"]["R"].keyframe_insert(data_path="rotation_euler", frame=f)

#         elif action in ("excited", "jump", "punch"):
#             jump_h = abs(math.sin(t * 8.0)) * 0.50
#             root.location = (start_loc.x, start_loc.y, start_loc.z + jump_h)
#             root.keyframe_insert(data_path="location", frame=f)
#             if rig["arms"]:
#                 rig["arms"]["R"].rotation_euler.x = -2.4 + math.sin(t * 13.0) * 0.6
#                 rig["arms"]["L"].rotation_euler.x = -1.8 - math.sin(t * 11.0) * 0.5
#                 rig["arms"]["R"].keyframe_insert(data_path="rotation_euler", frame=f)
#                 rig["arms"]["L"].keyframe_insert(data_path="rotation_euler", frame=f)

#         else:  # 'talk' or 'idle'
#             root.location = (start_loc.x, start_loc.y, start_loc.z + math.sin(t * 2.8) * 0.04)
#             root.keyframe_insert(data_path="location", frame=f)
#             rig["head"].rotation_euler.z = math.sin(t * 3.2) * 0.14
#             rig["head"].rotation_euler.x = math.sin(t * 4.5) * 0.09
#             rig["head"].keyframe_insert(data_path="rotation_euler", frame=f)
#             if rig["arms"]:
#                 rig["arms"]["R"].rotation_euler.x = -0.6 + math.sin(t * 5.5) * 0.45
#                 rig["arms"]["R"].rotation_euler.y = 0.25
#                 rig["arms"]["R"].keyframe_insert(data_path="rotation_euler", frame=f)

def animate_rig(rig: dict, action: str, total_frames: int, fps: int, actor_idx: int = 0):
    """Full human choreography: fighting, wrestling, hugging, handshakes, pool dives, roof jumps."""
    root = rig["root"]
    start_loc = root.location.copy()
    is_second = (actor_idx == 1)

    # Face each other automatically during two-person interactions
    if action in ("fight", "wrestle", "hug", "handshake"):
        root.rotation_euler.z = math.radians(-85 if not is_second else 85)
        root.location.x = -0.55 if not is_second else 0.55
        start_loc = root.location.copy()

    for f in range(1, total_frames + 1):
        t = (f - 1) / fps
        prog = (f - 1) / max(1, total_frames - 1)
        bpy.context.scene.frame_set(f)

        if rig.get("mouth"):
            rig["mouth"].scale.z = (0.05 + abs(math.sin(t * 15.0)) * 0.09) / 0.07
            rig["mouth"].keyframe_insert(data_path="scale", frame=f)

        if action == "fight":
            if not is_second:  # Attacker throwing fast 1-2 punches
                lunge = math.sin(t * 10.0) * 0.25
                root.location = (start_loc.x + lunge, start_loc.y, start_loc.z)
                root.rotation_euler.y = math.sin(t * 10.0) * 0.18
                if rig["arms"]:
                    rig["arms"]["R"].rotation_euler.x = -1.55 + math.sin(t * 12.0) * 0.85
                    rig["arms"]["L"].rotation_euler.x = -1.55 - math.sin(t * 12.0) * 0.85
            else:  # Defender blocking, recoiling, and falling back at the end
                hit = max(0.0, math.sin(t * 10.0))
                fall = max(0.0, (prog - 0.65) / 0.35)
                root.location = (start_loc.x + hit * 0.2 + fall * 0.8, start_loc.y, start_loc.z - fall * 0.4)
                root.rotation_euler.y = hit * 0.3 + fall * math.radians(85)
                if rig["arms"]:
                    rig["arms"]["L"].rotation_euler.x = -1.9
                    rig["arms"]["R"].rotation_euler.x = -1.9

        elif action == "wrestle":
            # Locked grapple, twisting, and body-slam takedown
            spin = math.sin(t * 6.0) * 0.45
            slam = max(0.0, (prog - 0.6) / 0.4)
            offset_x = (-0.32 if not is_second else 0.32) * (1.0 - slam * 0.3)
            root.location = (offset_x + math.sin(t * 8.0) * 0.15, math.cos(t * 8.0) * 0.15, start_loc.z - (slam * 0.55 if is_second else 0.0))
            root.rotation_euler.z = math.radians(-90 if not is_second else 90) + spin
            root.rotation_euler.y = (slam * math.radians(88)) if is_second else (slam * math.radians(35))
            if rig["arms"]:
                rig["arms"]["L"].rotation_euler.x = -1.65
                rig["arms"]["R"].rotation_euler.x = -1.65
            if rig["legs"]:
                rig["legs"]["L"].rotation_euler.x = math.sin(t * 9.0) * 0.4
                rig["legs"]["R"].rotation_euler.x = -math.sin(t * 9.0) * 0.4

        elif action == "hug":
            # Step close and wrap both arms around each other
            close_x = -0.26 if not is_second else 0.26
            root.location = (close_x, start_loc.y, start_loc.z + math.sin(t * 3.0) * 0.03)
            root.rotation_euler.y = math.sin(t * 3.5) * 0.08
            if rig["arms"]:
                rig["arms"]["L"].rotation_euler.x = -1.45
                rig["arms"]["L"].rotation_euler.y = -0.45
                rig["arms"]["R"].rotation_euler.x = -1.45
                rig["arms"]["R"].rotation_euler.y = 0.45

        elif action == "handshake":
            # Face each other, extend right hands to clasp, and pump
            root.location = (-0.42 if not is_second else 0.42, start_loc.y, start_loc.z)
            if rig["arms"]:
                rig["arms"]["R"].rotation_euler.x = -1.35 + math.sin(t * 9.0) * 0.22
                rig["arms"]["R"].rotation_euler.y = -0.15

        elif action in ("dive_pool", "jump_building"):
            # Sprint -> Launch into high arc with 360-degree flip -> Splash/Land!
            if prog < 0.35:
                p = prog / 0.35
                root.location = (start_loc.x, start_loc.y - p * 1.4, start_loc.z + abs(math.sin(t * 12)) * 0.1)
                root.rotation_euler.x = 0.0
            else:
                p = (prog - 0.35) / 0.65
                arc_z = math.sin(p * math.pi) * 2.2 - (p * 1.8 if action == "jump_building" else p * 0.9)
                root.location = (start_loc.x, start_loc.y - 1.4 - p * 2.4, start_loc.z + arc_z)
                root.rotation_euler.x = -p * math.pi * 2.0  # Full mid-air flip!
            if rig["arms"]:
                rig["arms"]["L"].rotation_euler.x = -2.8
                rig["arms"]["R"].rotation_euler.x = -2.8

        elif action in ("walk", "run", "chase"):
            speed = 11.5 if action in ("run", "chase") else 6.5
            amp = 0.85 if action in ("run", "chase") else 0.50
            phase = math.sin(t * speed)
            dist = (1.6 if action in ("run", "chase") else 0.8) * t
            root.location = (start_loc.x, start_loc.y - dist, start_loc.z + abs(phase) * 0.14)
            if rig["type"] == "quadruped":
                for k, mult in [("FL", 1), ("BR", 1), ("FR", -1), ("BL", -1)]:
                    rig["legs"][k].rotation_euler.x = phase * amp * mult
                    rig["legs"][k].keyframe_insert(data_path="rotation_euler", frame=f)
            else:
                rig["legs"]["L"].rotation_euler.x = phase * amp
                rig["legs"]["R"].rotation_euler.x = -phase * amp
                if rig["arms"]:
                    rig["arms"]["L"].rotation_euler.x = -phase * amp * 0.9
                    rig["arms"]["R"].rotation_euler.x = phase * amp * 0.9

        else:  # 'talk', 'excited', 'idle'
            bob = abs(math.sin(t * 8.0)) * 0.45 if action == "excited" else math.sin(t * 2.8) * 0.04
            root.location = (start_loc.x, start_loc.y, start_loc.z + bob)
            rig["head"].rotation_euler.z = math.sin(t * 3.2) * 0.14
            rig["head"].rotation_euler.x = math.sin(t * 4.5) * 0.09
            rig["head"].keyframe_insert(data_path="rotation_euler", frame=f)
            if rig["arms"]:
                rig["arms"]["R"].rotation_euler.x = (-2.2 if action == "excited" else -0.6) + math.sin(t * 6.0) * 0.45

        root.keyframe_insert(data_path="location", frame=f)
        root.keyframe_insert(data_path="rotation_euler", frame=f)
        if rig["arms"]:
            rig["arms"]["L"].keyframe_insert(data_path="rotation_euler", frame=f)
            rig["arms"]["R"].keyframe_insert(data_path="rotation_euler", frame=f)
        if rig["legs"] and rig["type"] != "quadruped":
            rig["legs"]["L"].keyframe_insert(data_path="rotation_euler", frame=f)
            rig["legs"]["R"].keyframe_insert(data_path="rotation_euler", frame=f)



def setup_environment_and_camera(env_style: str, camera_shot: str, total_frames: int, bg_image_path: str = ""):
    world = bpy.data.worlds.new("StudioWorld")
    bpy.context.scene.world = world
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.30, 0.58, 0.96, 1.0)
        bg.inputs["Strength"].default_value = 1.0

    sun_data = bpy.data.lights.new(name="KeySun", type="SUN")
    sun_data.energy = 3.8
    sun_obj = bpy.data.objects.new(name="KeySun", object_data=sun_data)
    sun_obj.rotation_euler = (math.radians(48), math.radians(15), math.radians(-35))
    bpy.context.collection.objects.link(sun_obj)

    rim_data = bpy.data.lights.new(name="RimLight", type="AREA")
    rim_data.energy = 550.0
    rim_data.size = 4.0
    rim_obj = bpy.data.objects.new(name="RimLight", object_data=rim_data)
    rim_obj.location = (0, 3.5, 4.0)
    rim_obj.rotation_euler = (math.radians(-125), 0, 0)
    bpy.context.collection.objects.link(rim_obj)

    floor_colors = {
        "indoor": (0.62, 0.38, 0.20, 1.0),
        "street": (0.16, 0.18, 0.22, 1.0),
        "nature": (0.16, 0.62, 0.20, 1.0),
    }
    m_floor = make_material("StageFloor", floor_colors.get(env_style, floor_colors["nature"]), roughness=0.6)
    add_beveled_block("GroundStage", (22.0, 28.0, 0.4), (0, 0, -0.2), m_floor, bevel_width=0.02)

    # Procedural 3D side props for real movie parallax depth
    if env_style == "pool":
        m_tile = make_material("PoolTile", (0.85, 0.92, 0.98, 1.0), roughness=0.3)
        m_water = make_material("PoolWater", (0.05, 0.65, 0.98, 1.0), roughness=0.1, emission=0.35)
        m_board = make_material("DivingBoard", (0.95, 0.35, 0.15, 1.0))
        add_beveled_block("PoolDeck", (16.0, 20.0, 0.4), (0, 0, -0.2), m_tile)
        add_beveled_block("PoolWaterBox", (7.5, 9.0, 0.15), (0, -2.5, 0.02), m_water)
        add_beveled_block("DivingBoard", (1.2, 2.8, 0.15), (0, 1.4, 0.45), m_board)
    elif env_style == "rooftop":
        m_roof = make_material("RoofConcrete", (0.28, 0.30, 0.34, 1.0))
        m_ledge = make_material("RoofLedge", (0.85, 0.25, 0.20, 1.0))
        m_city = make_material("Skyscraper", (0.18, 0.22, 0.30, 1.0))
        m_win = make_material("CityWin", (1.0, 0.85, 0.35, 1.0), emission=1.4)
        add_beveled_block("MainRooftop", (8.0, 10.0, 6.0), (0, 2.5, -3.0), m_roof)
        add_beveled_block("RoofEdge", (8.2, 0.35, 0.35), (0, -2.4, 0.15), m_ledge)
        for bx, by, bh in [(-5.5, -4.0, 5.0), (5.5, -3.0, 6.5), (-6.0, 4.0, 8.0), (6.0, 5.0, 7.5)]:
            add_beveled_block(f"Tower_{bx}_{by}", (3.2, 3.2, bh), (bx, by, -4.5 + bh / 2), m_city)
            add_beveled_block(f"TowerWin_{bx}_{by}", (3.3, 2.0, 0.6), (bx, by, -2.5 + bh / 2), m_win)
    elif env_style == "boat":
        m_ocean = make_material("Ocean", (0.04, 0.42, 0.85, 1.0), roughness=0.15)
        m_wood = make_material("BoatWood", (0.55, 0.30, 0.12, 1.0), roughness=0.5)
        add_beveled_block("OceanPlane", (28.0, 28.0, 0.3), (0, 0, -0.35), m_ocean)
        add_beveled_block("BoatHull", (2.6, 5.2, 0.55), (0, 0, 0.05), m_wood, bevel_width=0.08)
        add_beveled_block("BoatSideL", (0.25, 5.2, 0.65), (-1.2, 0, 0.45), m_wood)
        add_beveled_block("BoatSideR", (0.25, 5.2, 0.65), (1.2, 0, 0.45), m_wood)

    elif env_style == "nature":
        m_trunk = make_material("Trunk", (0.38, 0.22, 0.10, 1.0))
        m_leaf = make_material("Leaf", (0.10, 0.52, 0.16, 1.0))
        for side_x in (-3.2, 3.2):
            for row_y in (-1.0, 2.5, 6.0):
                add_beveled_block(f"Trunk_{side_x}_{row_y}", (0.45, 0.45, 1.8), (side_x, row_y, 0.9), m_trunk)
                add_beveled_block(f"Canopy_{side_x}_{row_y}", (1.8, 1.8, 1.6), (side_x, row_y, 2.3), m_leaf, bevel_width=0.12)
    elif env_style == "street":
        m_bldg = make_material("Building", (0.35, 0.38, 0.46, 1.0))
        m_win = make_material("Window", (1.0, 0.85, 0.35, 1.0), emission=1.5)
        for side_x in (-4.2, 4.2):
            for row_y in (0.0, 4.5):
                add_beveled_block(f"Bldg_{side_x}_{row_y}", (2.4, 3.2, 7.0), (side_x, row_y, 3.5), m_bldg)
                add_beveled_block(f"Win_{side_x}_{row_y}", (2.46, 1.8, 0.8), (side_x, row_y, 4.2), m_win)
    else:  # indoor
        m_pillar = make_material("Pillar", (0.85, 0.80, 0.72, 1.0))
        for side_x in (-3.4, 3.4):
            for row_y in (-0.5, 3.0, 6.5):
                add_beveled_block(f"Pillar_{side_x}_{row_y}", (0.65, 0.65, 6.0), (side_x, row_y, 3.0), m_pillar)

    # Rich SDXL Scenery Backdrop Plane
    if bg_image_path and os.path.exists(bg_image_path):
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0, 9.0, 4.8))
        backdrop = bpy.context.active_object
        backdrop.scale = (11.5, 20.0, 1.0)
        backdrop.rotation_euler = (math.radians(90), 0, 0)
        mat_bg = bpy.data.materials.new("SDXLBackdrop")
        nt = mat_bg.node_tree
        nt.nodes.clear()
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(os.path.abspath(bg_image_path))
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Strength"].default_value = 0.95
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tex.outputs["Color"], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
        backdrop.data.materials.append(mat_bg)

    # Movie Camera Framing + Smooth Push-In
    cam_data = bpy.data.cameras.new("MovieCam")
    cam_data.lens = 35.0
    cam = bpy.data.objects.new("MovieCam", cam_data)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam

    presets = {
        "wide_action": ((0.0, -6.2, 2.1), (math.radians(82), 0, 0)),
        "dramatic_closeup": ((0.35, -3.2, 2.05), (math.radians(87), 0, math.radians(7))),
        "low_angle_hero": ((-1.1, -4.5, 0.90), (math.radians(101), 0, math.radians(-13))),
        "side_chase": ((-4.6, -2.5, 1.85), (math.radians(84), 0, math.radians(-60))),
    }
    start_pos, start_rot = presets.get(camera_shot, presets["wide_action"])
    sx, sy, sz = start_pos
    cam.location = (sx, sy, sz)
    cam.rotation_euler = start_rot
    cam.keyframe_insert(data_path="location", frame=1)

    cam.location = (sx * 0.92, sy + 0.55, sz)
    cam.keyframe_insert(data_path="location", frame=total_frames)



def main():
    clear_scene()
    fps = cfg.get("fps", 30)
    duration = float(cfg.get("duration", 3.0))
    total_frames = max(1, int(math.ceil(duration * fps)))

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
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

    setup_environment_and_camera(
        env_style=cfg.get("env_style", "nature"),
        camera_shot=cfg.get("camera_shot", "wide_action"),
        total_frames=total_frames,
        bg_image_path=cfg.get("bg_image_path", ""),
    )

    cast_list = cfg.get("cast", [{"role": "hero", "action": "talk", "x": 0.0, "y": 0.0}])
    for idx, actor in enumerate(cast_list):
        role = actor.get("role", "hero")
        pos = (float(actor.get("x", 0.0)), float(actor.get("y", 0.0)), 0.0)
        if role in ("gorilla", "dog", "cat"):
            rig = build_animal_character(role, pos)
        else:
            rig = build_human_character(f"{role}_{idx}", role, pos)
        animate_rig(rig, actor.get("action", "talk"), total_frames, fps)

    bpy.ops.render.render(animation=True)


if __name__ == "__main__":
    main()

