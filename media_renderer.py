import gc
import math
import os
import textwrap
from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLPipeline
from moviepy import AudioFileClip, CompositeAudioClip, ImageClip, afx, concatenate_videoclips
from PIL import Image, ImageDraw, ImageFont
import torch

_SD_PIPE = None


def get_diffusion_pipeline():
    """Loads Juggernaut-XL-v9 in native bfloat16 on the RTX 5070 (12GB VRAM)."""
    global _SD_PIPE
    if _SD_PIPE is not None:
        return _SD_PIPE

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Renderer] Loading Juggernaut-XL-v9 (Full SDXL) on {device.upper()}...")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    pipe = StableDiffusionXLPipeline.from_pretrained(
        "RunDiffusion/Juggernaut-XL-v9",
        torch_dtype=dtype,
        variant="fp16", # without variant="fp16", diffusers looks for un-suffixed fp32 filenames and throws that Could not find the necessary safetensors weights error even when torch_dtype is set.
        use_safetensors=True
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config,
        use_karras_sigmas=True,
        algorithm_type="dpmsolver++"
    )
    if device == "cuda":
        pipe.enable_attention_slicing()
    pipe.to(device)
    _SD_PIPE = pipe
    return _SD_PIPE


def unload_diffusion_pipeline():
    """Frees GPU VRAM cleanly after batch rendering finishes."""
    global _SD_PIPE
    if _SD_PIPE is not None:
        del _SD_PIPE
        _SD_PIPE = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def add_viral_captions(image_path, text, output_path):
    """Burns high-contrast yellow/white Impact captions onto the 9:16 HD frame."""
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype("C:/Windows/Fonts/impact.ttf", int(h * 0.048))
    except Exception:
        font = ImageFont.load_default()

    lines = textwrap.wrap(text.upper(), width=18)
    y_text = int(h * 0.68)

    for idx, line in enumerate(lines):
        left, top, right, bottom = draw.textbbox((0, 0), line, font=font)
        x_text = (w - (right - left)) // 2

        # Thick black outline for readability
        for dx in range(-4, 5):
            for dy in range(-4, 5):
                draw.text((x_text + dx, y_text + dy), line, font=font, fill=(0, 0, 0))

        # Alternate bright yellow and crisp white lines
        fill_color = (255, 230, 0) if idx % 2 == 0 else (255, 255, 255)
        draw.text((x_text, y_text), line, font=font, fill=fill_color)
        y_text += (bottom - top) + 14

    img.save(output_path, quality=95)


def render_scene_frame(prompt, caption_text, out_path, scene_idx=1, total_scenes=1):
    """Renders a crisp 768x1344 SDXL frame in ~2 seconds on RTX 5070."""
    if os.path.exists(out_path):
        return out_path

    pipe = get_diffusion_pipeline()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    neg_prompt = (
        "deformed, extra limbs, extra fingers, mutated hands, extra eyes, ugly, blurry, "
        "bad anatomy, disfigured, text, watermark, split screen, crowd, lowres, worst quality"
    )
    styled_prompt = (
        f"{prompt[:180]}, Disney Pixar 3D animation movie still, soft volumetric studio lighting, "
        "subsurface scattering, octane render, expressive eyes, vivid colors, sharp focus, 8k"
    )

    generator = torch.Generator(device=device).manual_seed(42 + int(scene_idx))
    out = pipe(
        prompt=styled_prompt,
        negative_prompt=neg_prompt,
        width=768,
        height=1344,
        num_inference_steps=20,
        guidance_scale=6.5,
        generator=generator
    )
    raw_img = next(iter(out.images))
    raw_path = out_path.replace(".jpg", "_raw.jpg")
    raw_img.save(raw_path, quality=95)

    add_viral_captions(raw_path, caption_text, out_path)
    if os.path.exists(raw_path):
        os.remove(raw_path)

    return out_path


def compile_final_video(scenes_assets, sfx_map, output_mp4_path):
    """Stitches HD scenes with 4-way camera motion, impact screen shake, SFX, and BGM."""
    video_clips = []
    open_audio_clips = []

    for i, asset in enumerate(scenes_assets, start=1):
        voice_clip = AudioFileClip(asset["audio_path"])
        open_audio_clips.append(voice_clip)
        duration = voice_clip.duration

        sfx_type = asset.get("sfx", "none")
        if sfx_type in sfx_map and os.path.exists(sfx_map[sfx_type]):
            sfx_clip = AudioFileClip(sfx_map[sfx_type]).with_volume_scaled(0.55)
            open_audio_clips.append(sfx_clip)
            final_audio = CompositeAudioClip([voice_clip, sfx_clip])
        else:
            final_audio = voice_clip

        base_clip = ImageClip(asset["image_path"]).with_duration(duration)
        motion_mode = i % 4

        # 1. Camera shake on heavy "boom" impacts
        if sfx_type == "boom":
            moving_clip = (
                base_clip
                .resized(1.12)
                .with_position(lambda t: (
                    "center" if t > 0.3 else int(-45 + 16 * math.sin(t * 55)),
                    "center" if t > 0.3 else int(-80 + 16 * math.cos(t * 55))
                ))
            )
        # 2. Smooth punch-in zoom
        elif motion_mode == 1:
            moving_clip = (
                base_clip
                .resized(lambda t, d=duration: 1.0 + 0.14 * (t / d))
                .with_position(("center", "center"))
            )
        # 3. Smooth pull-out zoom
        elif motion_mode == 2:
            moving_clip = (
                base_clip
                .resized(lambda t, d=duration: 1.14 - 0.14 * (t / d))
                .with_position(("center", "center"))
            )
        # 4. Horizontal pan
        else:
            direction = 1 if motion_mode == 3 else -1
            moving_clip = (
                base_clip
                .resized(1.12)
                .with_position(lambda t, d=duration, dir_=direction: (
                    int(-45 + dir_ * 35 * ((t / d) - 0.5)),
                    "center"
                ))
            )

        moving_clip = moving_clip.with_audio(final_audio)
        video_clips.append(moving_clip)

    print(f"[Compiler] Exporting final 30 FPS HD MP4 to {output_mp4_path}...")
    final_video = concatenate_videoclips(video_clips, method="compose", padding=-0.05)

    # Mix subtle background music if bg_music.mp3 exists in the root folder
    if os.path.exists("bg_music.mp3") and os.path.getsize("bg_music.mp3") > 5000 and final_video.audio is not None:
        bg_music = AudioFileClip("bg_music.mp3").with_volume_scaled(0.12)
        if bg_music.duration < final_video.duration:
            bg_music = bg_music.with_effects([afx.AudioLoop(duration=final_video.duration)])
        else:
            bg_music = bg_music.subclipped(0, final_video.duration)
        open_audio_clips.append(bg_music)
        final_video = final_video.with_audio(CompositeAudioClip([final_video.audio, bg_music]))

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

