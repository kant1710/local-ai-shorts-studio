import gc
import math
import os
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from diffusers import AutoencoderKLWan, DiffusionPipeline, WanImageToVideoPipeline
from moviepy import (
    AudioFileClip,
    CompositeAudioClip,
    ImageSequenceClip,
    afx,
    concatenate_videoclips,
)

SDXL_MODEL_ID = "RunDiffusion/Juggernaut-XL-v9"
WAN_MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"

_sdxl_pipe = None
_wan_pipe = None


def get_diffusion_pipeline():
    global _sdxl_pipe
    if _sdxl_pipe is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        print(f"[Renderer] Loading Juggernaut-XL-v9 (3D Pixar Keyframes) on {device.upper()}...")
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


def get_wan_video_pipeline():
    global _wan_pipe
    if _wan_pipe is None:
        unload_diffusion_pipeline()
        print("[Wan 2.2] Loading Wan-AI/Wan2.2-TI2V-5B-Diffusers with sequential offload...")
        vae = AutoencoderKLWan.from_pretrained(
            WAN_MODEL_ID,
            subfolder="vae",
            torch_dtype=torch.float32,
        )
        _wan_pipe = WanImageToVideoPipeline.from_pretrained(
            WAN_MODEL_ID,
            vae=vae,
            torch_dtype=torch.bfloat16,
        )
        _wan_pipe.enable_sequential_cpu_offload()
        _wan_pipe.vae.enable_tiling()
    return _wan_pipe


def unload_wan_video_pipeline():
    global _wan_pipe
    if _wan_pipe is not None:
        del _wan_pipe
        _wan_pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def get_impact_font(size=52):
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
    """Renders a stylized 3D Pixar/Disney animated movie keyframe with Juggernaut-XL-v9."""
    if os.path.exists(out_path):
        return out_path

    pipe = get_diffusion_pipeline()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    neg_prompt = (
        "photorealistic, real photo, live action, uncanny skin pores, 2d flat sketch, anime, "
        "text, letters, words, logo, brand name, print on shirt, watermark, signature, "
        "deformed hands, extra fingers, mutated limbs, cross-eyed, blurry, lowres, jpeg artifacts"
    )
    styled_prompt = (
        f"3D Pixar and DreamWorks animated movie still, {prompt[:210]}, "
        "stylized 3D characters, plain solid-color clothing with zero text or logos, "
        "expressive big eyes, subsurface scattering, soft studio global illumination, 8k render"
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


def animate_keyframe_with_wan(asset: dict, duration: float, scene_index: int) -> ImageSequenceClip:
    """Animates a 3D Pixar keyframe with strong physics & character consistency via Wan 2.2 I2V."""
    pipe = get_wan_video_pipeline()
    fps = 24

    # Wan2.2-TI2V-5B requires dimensions divisible by 32 and num_frames = 4*k + 1
    wan_w, wan_h = 512, 896
    target_frames = max(25, int(math.ceil(duration * fps)))
    num_frames = min(49, ((target_frames - 1) // 4) * 4 + 1)

    init_image = Image.open(asset["image_path"]).convert("RGB").resize((wan_w, wan_h), Image.Resampling.LANCZOS)
    motion_prompt = (
        f"3D Pixar animated film footage, {asset.get('motion_prompt', asset.get('text', ''))}, "
        "fluid 3D character animation, natural physics, expressive facial acting, smooth cinema camera"
    )
    # neg_prompt = (
    #     "photorealistic, live action, morphing face, melted features, extra limbs, jittery, "
    #     "blurry, text, letters, watermark, low quality, static freeze frame"
    # )
    neg_prompt = (
        "photorealistic, live action, morphing face, melted features, extra limbs, spawning new people, "
        "jittery, blurry, text, letters, watermark, low quality, static freeze frame"
    )


    print(f"[Wan 2.2] Animating Scene {scene_index} ({num_frames} frames @ {wan_w}x{wan_h})...")
    generator = torch.Generator(device="cuda").manual_seed(100 + scene_index)
    with torch.inference_mode():
        result = pipe(
            image=init_image,
            prompt=motion_prompt,
            negative_prompt=neg_prompt,
            width=wan_w,
            height=wan_h,
            num_frames=num_frames,
            num_inference_steps=20,
            guidance_scale=5.0,
            generator=generator,
        )
    raw_frames = result.frames[0]

    caption_text = asset.get("text", "")
    final_np_frames = []
    for frame in raw_frames:
        if isinstance(frame, np.ndarray):
            if frame.dtype != np.uint8:
                frame = np.clip(frame * 255.0, 0, 255).astype(np.uint8)
            pil_frame = Image.fromarray(frame)
        else:
            pil_frame = frame
        hd_frame = pil_frame.convert("RGB").resize((768, 1344), Image.Resampling.LANCZOS)
        hd_frame = draw_viral_captions_on_pil(hd_frame, caption_text)
        final_np_frames.append(np.array(hd_frame))

    clip = ImageSequenceClip(final_np_frames, fps=fps)
    if clip.duration < duration:
        speed_factor = clip.duration / max(duration, 0.1)
        clip = clip.with_speed_scaled(factor=speed_factor)
    else:
        clip = clip.subclipped(0, duration)
    return clip


def compile_final_video(scenes_assets, sfx_map, output_mp4_path):
    """Generates 3D animated clips via Wan 2.2 I2V and compiles the final Short."""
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

        scene_clip = animate_keyframe_with_wan(asset, duration=voice_clip.duration, scene_index=i)
        scene_clip = scene_clip.with_audio(final_audio)
        video_clips.append(scene_clip)

    unload_wan_video_pipeline()

    print(f"[Compiler] Exporting final 24 FPS HD 3D Animated MP4 to {output_mp4_path}...")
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
