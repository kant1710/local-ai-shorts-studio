import os
import math
import random
import numpy as np
from scipy.io import wavfile
from PIL import Image, ImageDraw


class CharacterAnimator:
    """
    2D/2.5D Rigged Character Animation Engine for 9:16 Shorts.
    - 100% consistent character across all videos (sprite-based rig)
    - Natural randomized eye blinking
    - Real-time audio amplitude lip-sync from edge-tts WAV/MP3
    - Smooth procedural walking, running, talking, and idle physics
    """

    def __init__(self, rig_dir: str = "character_rig", scale: float = 1.0):
        self.rig_dir = rig_dir
        self.scale = scale
        self.ensure_default_rig()
        self.parts = self._load_parts()

    def ensure_default_rig(self):
        """Generates a crisp, clean default cartoon/block character rig if none exists."""
        os.makedirs(self.rig_dir, exist_ok=True)
        if os.path.exists(os.path.join(self.rig_dir, "head.png")):
            return

        print(f"[Animator] Creating default consistent character rig in '{self.rig_dir}/'...")

        # Palette: Clean modern flat-shaded character
        skin = (255, 214, 178, 255)
        skin_shadow = (232, 185, 148, 255)
        hair = (38, 42, 54, 255)
        shirt = (45, 118, 235, 255)
        shirt_dark = (32, 90, 190, 255)
        pants = (35, 40, 50, 255)
        shoe = (240, 242, 245, 255)
        outline = (22, 25, 32, 255)

        # 1. Head (220x240)
        head = Image.new("RGBA", (220, 240), (0, 0, 0, 0))
        d = ImageDraw.Draw(head)
        # Neck & Head block with rounded corners
        d.rounded_rectangle([88, 180, 132, 230], radius=10, fill=skin_shadow, outline=outline, width=4)
        d.rounded_rectangle([35, 35, 185, 195], radius=42, fill=skin, outline=outline, width=5)
        # Stylized Hair
        d.rounded_rectangle([30, 20, 190, 82], radius=28, fill=hair, outline=outline, width=5)
        d.polygon([(35, 65), (65, 92), (95, 68), (135, 90), (185, 62), (185, 45), (35, 45)], fill=hair)
        head.save(os.path.join(self.rig_dir, "head.png"))

        # 2. Eyes Open & Eyes Closed (220x240 overlay aligned to head)
        eyes_open = Image.new("RGBA", (220, 240), (0, 0, 0, 0))
        do = ImageDraw.Draw(eyes_open)
        # Eyebrows
        do.line([(62, 95), (92, 91)], fill=hair, width=6)
        do.line([(128, 91), (158, 95)], fill=hair, width=6)
        # Eyes + Pupils + Catchlight
        do.ellipse([66, 104, 92, 130], fill=(255, 255, 255, 255), outline=outline, width=3)
        do.ellipse([128, 104, 154, 130], fill=(255, 255, 255, 255), outline=outline, width=3)
        do.ellipse([74, 110, 86, 124], fill=outline)
        do.ellipse([136, 110, 148, 124], fill=outline)
        do.ellipse([76, 112, 80, 116], fill=(255, 255, 255, 255))
        do.ellipse([138, 112, 142, 116], fill=(255, 255, 255, 255))
        eyes_open.save(os.path.join(self.rig_dir, "eyes_open.png"))

        eyes_closed = Image.new("RGBA", (220, 240), (0, 0, 0, 0))
        dc = ImageDraw.Draw(eyes_closed)
        dc.line([(62, 98), (92, 95)], fill=hair, width=6)
        dc.line([(128, 95), (158, 98)], fill=hair, width=6)
        dc.arc([66, 110, 92, 126], start=10, end=170, fill=outline, width=4)
        dc.arc([128, 110, 154, 126], start=10, end=170, fill=outline, width=4)
        eyes_closed.save(os.path.join(self.rig_dir, "eyes_closed.png"))

        # 3. Mouth Shapes (Closed, Mid, Open)
        for state in ["closed", "mid", "open"]:
            m = Image.new("RGBA", (220, 240), (0, 0, 0, 0))
            dm = ImageDraw.Draw(m)
            if state == "closed":
                dm.arc([90, 148, 130, 166], start=15, end=165, fill=outline, width=4)
            elif state == "mid":
                dm.rounded_rectangle([92, 150, 128, 168], radius=8, fill=(165, 55, 65, 255), outline=outline, width=3)
            else:
                dm.rounded_rectangle([88, 146, 132, 178], radius=12, fill=(165, 55, 65, 255), outline=outline, width=4)
                dm.ellipse([96, 164, 124, 176], fill=(235, 110, 115, 255))  # Tongue
            m.save(os.path.join(self.rig_dir, f"mouth_{state}.png"))

        # 4. Torso (220x240)
        torso = Image.new("RGBA", (220, 240), (0, 0, 0, 0))
        dt = ImageDraw.Draw(torso)
        dt.rounded_rectangle([48, 10, 172, 195], radius=26, fill=shirt, outline=outline, width=5)
        # Collar detail
        dt.polygon([(88, 10), (110, 36), (132, 10)], fill=skin, outline=outline)
        torso.save(os.path.join(self.rig_dir, "torso.png"))

        # 5. Arms (90x210, pivot near top-center x=45, y=25)
        for side, col in [("L", shirt_dark), ("R", shirt)]:
            arm = Image.new("RGBA", (90, 210), (0, 0, 0, 0))
            da = ImageDraw.Draw(arm)
            da.rounded_rectangle([24, 10, 66, 145], radius=20, fill=col, outline=outline, width=5)
            da.ellipse([24, 135, 66, 178], fill=skin, outline=outline, width=4)
            arm.save(os.path.join(self.rig_dir, f"arm_{side}.png"))

        # 6. Legs (100x230, pivot near top-center x=50, y=20)
        for side in ["L", "R"]:
            leg = Image.new("RGBA", (100, 230), (0, 0, 0, 0))
            dl = ImageDraw.Draw(leg)
            dl.rounded_rectangle([26, 8, 74, 175], radius=18, fill=pants, outline=outline, width=5)
            dl.rounded_rectangle([20, 165, 86, 205], radius=14, fill=shoe, outline=outline, width=5)
            leg.save(os.path.join(self.rig_dir, f"leg_{side}.png"))
        

    def _load_parts(self) -> dict:
        names = [
            "head", "eyes_open", "eyes_closed",
            "mouth_closed", "mouth_mid", "mouth_open",
            "torso", "arm_L", "arm_R", "leg_L", "leg_R"
        ]
        parts = {}
        for name in names:
            img = Image.open(os.path.join(self.rig_dir, f"{name}.png")).convert("RGBA")
            if self.scale != 1.0:
                new_size = (int(img.width * self.scale), int(img.height * self.scale))
                img = img.resize(new_size, Image.Resampling.LANCZOS)
            parts[name] = img
        return parts

    def _rotate_around_pivot(self, img: Image.Image, angle_deg: float, pivot: tuple) -> tuple[Image.Image, tuple]:
        """Rotates an RGBA sprite around a specific joint pivot (shoulder/hip/neck)."""
        # Pad canvas so rotation never clips
        pad = max(img.width, img.height)
        canvas = Image.new("RGBA", (img.width + pad * 2, img.height + pad * 2), (0, 0, 0, 0))
        canvas.paste(img, (pad, pad))
        center = (pivot[0] + pad, pivot[1] + pad)
        rotated = canvas.rotate(angle_deg, resample=Image.Resampling.BICUBIC, center=center)
        return rotated, (pad, pad)

    def extract_mouth_envelope(self, audio_path: str, fps: int, duration: float) -> list[str]:
        """
        Analyzes speech audio (WAV) and returns a per-frame list of mouth states:
        'closed', 'mid', or 'open' for natural lip-sync.
        """
        total_frames = max(1, int(math.ceil(duration * fps)))
        if not audio_path or not os.path.exists(audio_path) or not audio_path.lower().endswith(".wav"):
            # Fallback natural cadence if MP3 is passed without WAV conversion
            return [
                "open" if (i % 7 in (1, 2, 4)) else ("mid" if i % 7 in (0, 3) else "closed")
                for i in range(total_frames)
            ]

        sample_rate, data = wavfile.read(audio_path)
        if data.ndim > 1:
            data = data.mean(axis=1)
        data = data.astype(np.float32)
        max_val = np.max(np.abs(data)) or 1.0
        data /= max_val

        samples_per_frame = max(1, int(sample_rate / fps))
        states = []
        for f in range(total_frames):
            start = f * samples_per_frame
            end = min(len(data), start + samples_per_frame)
            if start >= len(data):
                states.append("closed")
                continue
            rms = float(np.sqrt(np.mean(data[start:end] ** 2)))
            if rms < 0.04:
                states.append("closed")
            elif rms < 0.14:
                states.append("mid")
            else:
                states.append("open")
        return states

    def extract_mouth_from_clip(self, audio_clip, fps: int, duration: float) -> list[str]:
        """Reads any MoviePy AudioClip (MP3 or WAV) and returns per-frame mouth states."""
        total_frames = max(1, int(math.ceil(duration * fps)))
        if audio_clip is None:
            return ["closed"] * total_frames

        sr = 16000
        samples = audio_clip.to_soundarray(fps=sr)
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        max_val = float(np.max(np.abs(samples))) or 1.0
        samples = samples / max_val

        step = max(1, int(sr / fps))
        states = []
        for f in range(total_frames):
            chunk = samples[f * step : (f + 1) * step]
            if len(chunk) == 0:
                states.append("closed")
                continue
            rms = float(np.sqrt(np.mean(chunk ** 2)))
            states.append("closed" if rms < 0.04 else ("mid" if rms < 0.14 else "open"))
        return states
        
    def generate_blink_schedule(self, total_frames: int, fps: int, seed: int = 42) -> set[int]:
        """Creates natural, non-robotic eye blink intervals every 2.8 to 4.8 seconds."""
        rng = random.Random(seed)
        blink_frames = set()
        t_frame = int(fps * 1.2)
        blink_len = max(2, int(round(fps * 0.13)))  # ~130ms blink
        while t_frame < total_frames:
            for offset in range(blink_len):
                blink_frames.add(t_frame + offset)
            t_frame += int(fps * rng.uniform(2.8, 4.8))
        return blink_frames

    def render_character_frame(
        self,
        t: float,
        action: str = "talk",
        mouth_state: str = "closed",
        is_blinking: bool = False,
    ) -> Image.Image:
        """
        Renders a single transparent 500x680 RGBA frame of the character at timestamp `t`.
        Supported actions: 'idle', 'talk', 'walk', 'run', 'excited'
        """
        s = self.scale
        canvas = Image.new("RGBA", (int(500 * s), int(680 * s)), (0, 0, 0, 0))
        cx = int(250 * s)

        # Motion kinematics by action
        if action == "run":
            freq = 11.0
            leg_amp = 42.0
            arm_amp = 48.0
            bob_y = abs(math.sin(t * freq)) * 18.0 * s
            body_lean = -8.0
            head_nod = math.sin(t * freq * 2) * 4.0
        elif action == "walk":
            freq = 6.2
            leg_amp = 26.0
            arm_amp = 24.0
            bob_y = abs(math.sin(t * freq)) * 9.0 * s
            body_lean = -3.0
            head_nod = math.sin(t * freq * 2) * 2.5
        elif action == "excited":
            freq = 8.0
            leg_amp = 6.0
            arm_amp = 35.0
            bob_y = abs(math.sin(t * freq)) * 12.0 * s
            body_lean = 0.0
            head_nod = math.sin(t * 6.0) * 5.0
        
        else:  # 'talk' or 'idle'
            freq = 2.4
            leg_amp = 0.0
            arm_amp = 10.0 if action == "talk" else 3.0
            bob_y = math.sin(t * freq) * 3.5 * s
            body_lean = 0.0
            head_nod = math.sin(t * 3.1) * (3.0 if action == "talk" else 1.2)

        phase = math.sin(t * freq)
        leg_L_angle = phase * leg_amp
        leg_R_angle = -phase * leg_amp
        arm_L_angle = -phase * arm_amp - (12 if action in ("talk", "excited") else 0)
        arm_R_angle = phase * arm_amp + (18 * abs(math.sin(t * 3.5)) if action == "talk" else 0)

        # Ground contact shadow (scales subtly with jump/bob height)
        shadow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        sd = ImageDraw.Draw(shadow)
        sh_shrink = int(bob_y * 0.6)
        sd.ellipse(
            [cx - int(95 * s) + sh_shrink, int(580 * s), cx + int(95 * s) - sh_shrink, int(610 * s)],
            fill=(0, 0, 0, 85),
        )
        canvas = Image.alpha_composite(canvas, shadow)

        base_y = int(215 * s - bob_y)

        def paste_joint(part_img: Image.Image, angle: float, pivot_local: tuple, target_world: tuple):
            rot, pad = self._rotate_around_pivot(part_img, angle, pivot_local)
            paste_x = int(target_world[0] - pivot_local[0] - pad[0])
            paste_y = int(target_world[1] - pivot_local[1] - pad[1])
            canvas.alpha_composite(rot, (paste_x, paste_y))

        # Layer order (back to front): Back Arm -> Back Leg -> Torso -> Front Leg -> Head -> Front Arm
        paste_joint(self.parts["arm_L"], arm_L_angle, (int(45 * s), int(25 * s)), (cx - int(55 * s), base_y + int(32 * s)))
        paste_joint(self.parts["leg_L"], leg_L_angle, (int(50 * s), int(20 * s)), (cx - int(34 * s), base_y + int(175 * s)))

        # Torso
        torso_rot, t_pad = self._rotate_around_pivot(self.parts["torso"], body_lean, (int(110 * s), int(180 * s)))
        canvas.alpha_composite(torso_rot, (cx - int(110 * s) - t_pad[0], base_y - t_pad[1]))

        # Front Leg
        paste_joint(self.parts["leg_R"], leg_R_angle, (int(50 * s), int(20 * s)), (cx + int(34 * s), base_y + int(175 * s)))

        # Composite Head + Eyes + Mouth before rotating head as one unit
        head_comp = self.parts["head"].copy()
        head_comp.alpha_composite(self.parts["eyes_closed" if is_blinking else "eyes_open"])
        head_comp.alpha_composite(self.parts[f"mouth_{mouth_state}"])
        paste_joint(head_comp, head_nod + body_lean * 0.5, (int(110 * s), int(215 * s)), (cx, base_y + int(18 * s)))

        # Front Arm
        paste_joint(self.parts["arm_R"], arm_R_angle, (int(45 * s), int(25 * s)), (cx + int(55 * s), base_y + int(32 * s)))

        return canvas

        # else:  # 'talk' or 'idle'
        #     freq = 2.4
        #     leg_amp = 0.0
        #     arm_amp = 10.0 if action == "talk" else 3.0
        #     bob_y = math.sin(t * freq) * 3.5 * s
        #     body_lean = 0.0
        #     head_nod = math.sin(t * 3.1) * (3.0 if action == "talk" else 1.2)
        #     phase = math.sin(t * freq)
        #     leg_L_angle = phase * leg_amp
        #     leg_R_angle = -phase * leg_amp
        #     arm_L_angle = -phase * arm_amp - (12 if action in ("talk", "excited") else 0)
        #     arm_R_angle = phase * arm_amp + (18 * abs(math.sin(t * 3.5)) if action == "talk" else 0)
        