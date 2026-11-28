import gc
import os
import textwrap
import time
from moviepy import AudioFileClip, CompositeAudioClip, ImageClip, concatenate_videoclips
from PIL import Image, ImageDraw, ImageFont
import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

# Global cache so the model loads once per batch/server session
_SD_PIPE = None


def get_diffusion_pipeline():
    global _SD_PIPE
    if _SD_PIPE is not None:
        return _SD_PIPE

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Renderer] Loading DreamShaper-8 on {device.upper()}...")
    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = StableDiffusionPipeline.from_pretrained(
        "Lykon/dreamshaper-8",
        torch_dtype=dtype,
        safety_checker=None
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config,
        use_karras_sigmas=True,
        algorithm_type="dpmsolver++"
    )
    pipe.enable_attention_slicing()  # Keeps peak RAM usage well under 16GB
    pipe.to(device)
    _SD_PIPE = pipe
    return _SD_PIPE


def unload_diffusion_pipeline():
    """Frees RAM before Ollama runs again on the next batch job."""
    global _SD_PIPE
    if _SD_PIPE is not None:
        del _SD_PIPE
        _SD_PIPE = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def burn_viral_captions(img, text):
    draw = ImageDraw.Draw(img)
    w, h = img.size

    try:
        font = ImageFont.truetype("impact.ttf", 46)
    except Exception:
        try:
            font = ImageFont.truetype("arialbd.ttf", 44)
        except Exception:
            font = ImageFont.load_default()

    lines = textwrap.wrap(text.upper(), width=18)
    y_text = int(h * 0.67)

    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        left, top, right, bottom = bbox
        text_w = right - left
        text_h = bottom - top
        x_text = (w - text_w) // 2

        # Thick black outline
        for dx in range(-4, 5):
            for dy in range(-4, 5):
                draw.text((x_text + dx, y_text + dy), line, font=font, fill=(0, 0, 0))

        # Highlight punchlines in yellow, regular narration in crisp white
        is_punchline = any(mark in line for mark in ["!", "?", "CRACK", "OW", "BOOM"])
        fill_color = (255, 230, 0) if is_punchline else (255, 255, 255)
        draw.text((x_text, y_text), line, font=font, fill=fill_color)
        y_text += text_h + 10

    return img


def render_scene_frame(prompt, caption_text, out_path, scene_idx, total_scenes):
    if os.path.exists(out_path):
        print(f"  [Cache] Reusing existing frame {scene_idx}/{total_scenes}")
        return

    t0 = time.time()
    pipe = get_diffusion_pipeline()

    neg_prompt = (
        "deformed, extra limbs, extra arms, mutated hands, extra eyes, ugly, blurry, "
        "bad anatomy, disfigured, text, watermark, split screen, multiple heads"
    )
    styled_prompt = (
        f"3D Pixar animation movie still, single centered subject, {prompt[:160]}, "
        "expressive face, soft studio rim lighting, vibrant colors, sharp focus, masterpiece"
    )

    result = pipe(
        prompt=styled_prompt,
        negative_prompt=neg_prompt,
        width=448,
        height=768,
        # num_inference_steps=20,
        num_inference_steps=10, #
        guidance_scale=7.0
    )
    img = result.images[0].convert("RGB").resize((576, 1024), Image.Resampling.LANCZOS)
    img = burn_viral_captions(img, caption_text)
    img.save(out_path)
    print(f"  [Renderer] Scene {scene_idx}/{total_scenes} finished in {round(time.time() - t0, 1)}s")


# def compile_final_video(scenes_assets, sfx_map, output_mp4_path):
#     """Combines frames, alternating zoom keyframes, voiceovers, and procedural SFX."""
#     video_clips = []
#     open_audio_clips = []

#     for i, asset in enumerate(scenes_assets, start=1):
#         voice_clip = AudioFileClip(asset["audio_path"])
#         open_audio_clips.append(voice_clip)
#         duration = voice_clip.duration

#         # Layer procedural SFX (boom, whoosh, pop) at the start of the cut
#         sfx_type = asset.get("sfx", "none")
#         if sfx_type in sfx_map and os.path.exists(sfx_map[sfx_type]):
#             sfx_clip = AudioFileClip(sfx_map[sfx_type]).with_volume_scaled(0.55)
#             open_audio_clips.append(sfx_clip)
#             final_audio = CompositeAudioClip([voice_clip, sfx_clip])
#         else:
#             final_audio = voice_clip

#         # Alternating smooth punch-zooms
#         if i % 2 == 1:
#             zoom_fn = lambda t, d=duration: 1.0 + 0.12 * (t / d)
#         else:
#             zoom_fn = lambda t, d=duration: 1.12 - 0.12 * (t / d)

#         img_clip = (
#             ImageClip(asset["image_path"])
#             .with_duration(duration)
#             .resized(zoom_fn)
#             .with_position(("center", "center"))
#             .with_audio(final_audio)
#         )
#         video_clips.append(img_clip)

#     print(f"[Compiler] Exporting final 30 FPS MP4 to {output_mp4_path}...")
#     final_video = concatenate_videoclips(video_clips, method="compose")
#     final_video.write_videofile(
#         output_mp4_path,
#         fps=30,
#         codec="libx264",
#         audio_codec="aac",
#         logger=None
#     )

#     # Clean up handles and free RAM
#     final_video.close()
#     for vc in video_clips:
#         vc.close()
#     for ac in open_audio_clips:
#         ac.close()

import math
import random

def compile_final_video(scenes_assets, sfx_map, output_mp4_path):
    """Combines frames with 4-way camera motion, impact screen shake, and layered SFX."""
    video_clips = []
    open_audio_clips = []
    TARGET_W, TARGET_H = 576, 1024

    for i, asset in enumerate(scenes_assets, start=1):
        voice_clip = AudioFileClip(asset["audio_path"])
        open_audio_clips.append(voice_clip)
        duration = voice_clip.duration

        sfx_type = asset.get("sfx", "none")
        if sfx_type in sfx_map and os.path.exists(sfx_map[sfx_type]):
            sfx_clip = AudioFileClip(sfx_map[sfx_type]).with_volume_scaled(0.60)
            open_audio_clips.append(sfx_clip)
            final_audio = CompositeAudioClip([voice_clip, sfx_clip])
        else:
            final_audio = voice_clip

        base_clip = ImageClip(asset["image_path"]).with_duration(duration)
        motion_mode = i % 4

        # 1. Camera Shake on heavy "boom" impacts
        if sfx_type == "boom":
            moving_clip = (
                base_clip
                .resized(1.14)
                .with_position(lambda t: (
                    "center" if t > 0.3 else int(-36 + 14 * math.sin(t * 55)),
                    "center" if t > 0.3 else int(-64 + 14 * math.cos(t * 55))
                ))
            )
        # 2. Fast Punch-In Zoom
        elif motion_mode == 1:
            moving_clip = (
                base_clip
                .resized(lambda t, d=duration: 1.0 + 0.15 * (t / d))
                .with_position(("center", "center"))
            )
        # 3. Smooth Pull-Out Zoom
        elif motion_mode == 2:
            moving_clip = (
                base_clip
                .resized(lambda t, d=duration: 1.15 - 0.15 * (t / d))
                .with_position(("center", "center"))
            )
        # 4. Horizontal Pan (Left to Right / Right to Left)
        else:
            direction = 1 if motion_mode == 3 else -1
            moving_clip = (
                base_clip
                .resized(1.14)
                .with_position(lambda t, d=duration, dir_=direction: (
                    int(-36 + dir_ * 30 * ((t / d) - 0.5)),
                    "center"
                ))
            )

        moving_clip = moving_clip.with_audio(final_audio)
        video_clips.append(moving_clip)

    print(f"[Compiler] Exporting final 30 FPS MP4 to {output_mp4_path}...")
    final_video = concatenate_videoclips(video_clips, method="compose", padding=-0.05)
    final_video.write_videofile(
        output_mp4_path,
        fps=30,
        codec="libx264",
        audio_codec="aac",
        logger=None
    )

    final_video.close()
    for vc in video_clips:
        vc.close()
    for ac in open_audio_clips:
        ac.close()
