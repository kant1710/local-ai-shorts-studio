import gc
import math
import os
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from diffusers import DiffusionPipeline, LTXImageToVideoPipeline
from moviepy import (
    AudioFileClip,
    CompositeAudioClip,
    ImageSequenceClip,
    afx,
    concatenate_videoclips,
)

SDXL_MODEL_ID = "RunDiffusion/Juggernaut-XL-v9"
LTX_MODEL_ID = "Lightricks/LTX-Video-0.9.7-distilled"

_sdxl_pipe = None
_ltx_pipe = None


def get_diffusion_pipeline():
    global _sdxl_pipe
    if _sdxl_pipe is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        print(f"[Renderer] Loading Juggernaut-XL-v9 (Live-Action Keyframes) on {device.upper()}...")
        _sdxl_pipe = DiffusionPipeline.from_pretrained(
            SDXL_MODEL_ID,
            dtype=dtype,
            variant="fp16" if device == "cuda" else None,
            use_safetensors=True,
        )
        if device == "cuda":
            _sdxl_pipe.to("cuda")
    return _sdxl_pipe


def unload_diffusion_pipeline():
    global _sdxl_pipe
    if _sdxl_pipe is not None:
        del _sdxl_pipe
        _sdxl_pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def get_ltx_video_pipeline():
    global _ltx_pipe
    if _ltx_pipe is None:
        unload_diffusion_pipeline()
        print("[LTX-Video] Loading Lightricks/LTX-Video-0.9.7-distilled on RTX 5070...")
        _ltx_pipe = LTXImageToVideoPipeline.from_pretrained(
            LTX_MODEL_ID,
            dtype=torch.bfloat16,
        )
        # _ltx_pipe.enable_model_cpu_offload()
        _ltx_pipe.enable_sequential_cpu_offload()
        _ltx_pipe.vae.enable_tiling()
    return _ltx_pipe


def unload_ltx_video_pipeline():
    global _ltx_pipe
    if _ltx_pipe is not None:
        del _ltx_pipe
        _ltx_pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def get_impact_font(size=54):
    font_candidates = [
        "C:/Windows/Fonts/impact.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path in font_candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def draw_viral_captions_on_pil(img: Image.Image, text: str) -> Image.Image:
    """Renders bold yellow/white Impact captions with heavy black outline."""
    if not text:
        return img

    draw = ImageDraw.Draw(img)
    w, h = img.size
    font = get_impact_font(size=52)

    words = text.upper().split()
    lines, current_line = [], []
    for word in words:
        test_line = " ".join(current_line + [word])
        bbox = draw.textbbox((0, 0), test_line, font=font)
        if (bbox[2] - bbox[0]) <= w - 80:
            current_line.append(word)
        else:
            if current_line:
                lines.append(" ".join(current_line))
            current_line = [word]
    if current_line:
        lines.append(" ".join(current_line))

    line_height = 64
    total_text_h = len(lines) * line_height
    start_y = h - total_text_h - 140

    for idx, line in enumerate(lines):
        bbox = draw.textbbox((0, 0), line, font=font)
        text_w = bbox[2] - bbox[0]
        x = (w - text_w) // 2
        y = start_y + idx * line_height
        fill_color = (255, 230, 0) if idx % 2 == 0 else (255, 255, 255)

        draw.text(
            (x, y),
            line,
            font=font,
            fill=fill_color,
            stroke_width=5,
            stroke_fill=(0, 0, 0),
        )
    return img


def render_scene_frame(prompt, caption_text, out_path, scene_idx=1, total_scenes=1):
    """Renders a hyper-realistic 35mm live-action keyframe with Juggernaut-XL-v9."""
    if os.path.exists(out_path):
        return out_path

    pipe = get_diffusion_pipeline()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    neg_prompt = (
        "3d render, cartoon, anime, illustration, cgi, plastic skin, doll, toy, roblox, lego, "
        "deformed hands, extra fingers, mutated limbs, cross-eyed, blurry, out of focus, "
        "text, watermark, logo, signature, frame, border, split screen, lowres, jpeg artifacts"
    )
    styled_prompt = (
        f"Raw 35mm live-action movie still, {prompt[:220]}, "
        "shot on ARRI Alexa Mini LF, Kodak Vision3 500T film grain, natural realistic human skin texture, "
        "authentic lighting, cinematic shallow depth of field, photorealistic, 8k"
    )

    generator = torch.Generator(device=device).manual_seed(42 + int(scene_idx))
    with torch.inference_mode():
        out = pipe(
            prompt=styled_prompt,
            negative_prompt=neg_prompt,
            width=768,
            height=1344,
            num_inference_steps=22,
            guidance_scale=6.5,
            generator=generator,
        )
    raw_img = next(iter(out.images))
    raw_img.save(out_path, quality=95)
    return out_path


def animate_keyframe_with_ltx(asset: dict, duration: float, scene_index: int) -> ImageSequenceClip:
    """Animates a live-action keyframe into fluid 24 FPS video via LTX-Video Image-to-Video."""
    pipe = get_ltx_video_pipeline()
    fps = 24

    # LTX-Video requires width/height divisible by 32 and num_frames = 8*k + 1
    ltx_w, ltx_h = 512, 896
    target_frames = max(25, int(math.ceil(duration * fps)))
    num_frames = min(49, ((target_frames - 1) // 8) * 8 + 1)


    init_image = Image.open(asset["image_path"]).convert("RGB").resize((ltx_w, ltx_h), Image.Resampling.LANCZOS)
    motion_prompt = (
        f"Photorealistic 35mm live-action film footage, {asset.get('motion_prompt', asset.get('text', ''))}, "
        "natural realistic human movement and facial expression, smooth cinematic camera motion, authentic lighting"
    )
    neg_prompt = (
        "cartoon, 3d animation, plastic, morphing, distorted face, extra limbs, jittery, "
        "blurry, watermark, text, low quality, static freeze frame"
    )

    print(f"[LTX-Video] Animating Scene {scene_index} ({num_frames} frames @ {ltx_w}x{ltx_h})...")
    generator = torch.Generator(device="cuda").manual_seed(100 + scene_index)
    with torch.inference_mode():
        result = pipe(
            image=init_image,
            prompt=motion_prompt,
            negative_prompt=neg_prompt,
            width=ltx_w,
            height=ltx_h,
            num_frames=num_frames,
            num_inference_steps=12,
            guidance_scale=2.5,
            generator=generator,
        )

    raw_frames = result.frames[0]

    # Upscale cleanly to 768x1344 HD and burn viral captions onto every frame
    caption_text = asset.get("text", "")
    final_np_frames = []
    for pil_frame in raw_frames:
        hd_frame = pil_frame.convert("RGB").resize((768, 1344), Image.Resampling.LANCZOS)
        hd_frame = draw_viral_captions_on_pil(hd_frame, caption_text)
        final_np_frames.append(np.array(hd_frame))

    clip = ImageSequenceClip(final_np_frames, fps=fps)
    # Match exact voiceover duration cleanly
    if clip.duration < duration:
        speed_factor = clip.duration / max(duration, 0.1)
        clip = clip.with_speed_scaled(factor=speed_factor)
    else:
        clip = clip.subclipped(0, duration)
    return clip


def compile_final_video(scenes_assets, sfx_map, output_mp4_path):
    """Generates live-action video clips from keyframes and compiles the final Short."""
    unload_diffusion_pipeline()
    video_clips = []
    open_audio_clips = []

    for i, asset in enumerate(scenes_assets, start=1):
        voice_clip = AudioFileClip(asset["audio_path"])
        open_audio_clips.append(voice_clip)

        sfx_type = asset.get("sfx", "none")
        if sfx_type in sfx_map and os.path.exists(sfx_map[sfx_type]):
            sfx_clip = AudioFileClip(sfx_map[sfx_type]).with_volume_scaled(0.55)
            open_audio_clips.append(sfx_clip)
            final_audio = CompositeAudioClip([voice_clip, sfx_clip])
        else:
            final_audio = voice_clip

        scene_clip = animate_keyframe_with_ltx(asset, duration=voice_clip.duration, scene_index=i)
        scene_clip = scene_clip.with_audio(final_audio)
        video_clips.append(scene_clip)

    unload_ltx_video_pipeline()

    print(f"[Compiler] Exporting final 24 FPS HD Live-Action MP4 to {output_mp4_path}...")
    final_video = concatenate_videoclips(video_clips, method="chain")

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
        fps=24,
        codec="libx264",
        audio_codec="aac",
        logger=None,
    )

    final_video.close()
    for vc in video_clips:
        vc.close()
    for ac in open_audio_clips:
        ac.close()
