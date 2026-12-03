import gc
import math
import os
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoTokenizer, UMT5EncoderModel
from diffusers import (
    AutoencoderKLWan,
    BitsAndBytesConfig,
    DiffusionPipeline,
    WanImageToVideoPipeline,
    WanTransformer3DModel,
)

from moviepy import (
    AudioFileClip,
    CompositeAudioClip,
    ImageSequenceClip,
    afx,
    concatenate_videoclips,
)

SDXL_MODEL_ID = "RunDiffusion/Juggernaut-XL-v9"
WAN_MODEL_ID = "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"

_sdxl_pipe = None
_wan_pipe = None


def get_diffusion_pipeline():
    global _sdxl_pipe
    if _sdxl_pipe is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        print(f"[Renderer] Loading Juggernaut-XL-v9 + IP-Adapter Character Lock on {device.upper()}...")
        _sdxl_pipe = DiffusionPipeline.from_pretrained(
            SDXL_MODEL_ID,
            torch_dtype=dtype,
            variant="fp16" if device == "cuda" else None,
            use_safetensors=True,
        )
        _sdxl_pipe.load_ip_adapter(
            "h94/IP-Adapter",
            subfolder="sdxl_models",
            weight_name="ip-adapter_sdxl.safetensors",
        )
        _sdxl_pipe.set_ip_adapter_scale(0.50)
        if device == "cuda":
            _sdxl_pipe.enable_model_cpu_offload()
    return _sdxl_pipe


def unload_diffusion_pipeline():
    global _sdxl_pipe
    if _sdxl_pipe is not None:
        del _sdxl_pipe
        _sdxl_pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def encode_all_scene_prompts(motion_prompts, negative_prompt):
    """Phase 1: Encodes all scene prompts with UMT5 on CUDA, clones embeddings to CPU, and frees 100% of VRAM."""
    unload_diffusion_pipeline()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[Wan 2.1 14B] Phase 1: Encoding {len(motion_prompts)} scene prompts with UMT5...")
    tok = AutoTokenizer.from_pretrained(WAN_MODEL_ID, subfolder="tokenizer")
    enc = UMT5EncoderModel.from_pretrained(
        WAN_MODEL_ID,
        subfolder="text_encoder",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to("cuda")

    encoded_pairs = []
    with torch.inference_mode():
        neg_ids = tok(
            [negative_prompt],
            padding="max_length",
            max_length=512,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to("cuda")
        neg_embed_cpu = enc(neg_ids)[0].detach().cpu().clone()
        del neg_ids

        for p in motion_prompts:
            pos_ids = tok(
                [p],
                padding="max_length",
                max_length=512,
                truncation=True,
                return_tensors="pt",
            ).input_ids.to("cuda")
            pos_embed_cpu = enc(pos_ids)[0].detach().cpu().clone()
            encoded_pairs.append((pos_embed_cpu, neg_embed_cpu.clone()))
            del pos_ids

    del enc, tok, neg_embed_cpu
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[Wan 2.1 14B] UMT5 unloaded cleanly (VRAM: {round(torch.cuda.memory_allocated() / 1e9, 2)} GB)")
    return encoded_pairs


def get_wan_video_pipeline():
    """Phase 2: Loads 4-bit Wan 2.1 14B transformer (~9.36 GB VRAM) with VAE & image_encoder on CPU."""
    global _wan_pipe
    if _wan_pipe is None:
        unload_diffusion_pipeline()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(f"[Wan 2.1 14B] Phase 2: Loading 4-bit transformer ({WAN_MODEL_ID})...")
        vae = AutoencoderKLWan.from_pretrained(
            WAN_MODEL_ID,
            subfolder="vae",
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        vae.enable_tiling()

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        transformer = WanTransformer3DModel.from_pretrained(
            WAN_MODEL_ID,
            subfolder="transformer",
            quantization_config=bnb,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        _wan_pipe = WanImageToVideoPipeline.from_pretrained(
            WAN_MODEL_ID,
            vae=vae,
            transformer=transformer,
            text_encoder=None,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        _wan_pipe.enable_attention_slicing()
        print(f"[Wan 2.1 14B] Pipeline ready (VRAM: {round(torch.cuda.memory_allocated() / 1e9, 2)} GB)")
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
    max_width = w - 80
    for word in words:
        test_line = " ".join(current_line + [word])
        bbox = draw.textbbox((0, 0), test_line, font=font)
        line_w = bbox[2] - bbox[0]
        if not (line_w > max_width):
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


def render_scene_frame(prompt, caption_text, out_path, scene_idx=1, total_scenes=1, ref_image_path=None):
    """Renders a stylized 3D Pixar animated keyframe with IP-Adapter identity consistency."""
    if os.path.exists(out_path):
        return out_path

    pipe = get_diffusion_pipeline()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if ref_image_path and os.path.exists(ref_image_path) and int(scene_idx) != 1:
        ip_img = Image.open(ref_image_path).convert("RGB")
        pipe.set_ip_adapter_scale(0.50)
    else:
        ip_img = Image.new("RGB", (512, 512), (128, 128, 128))
        pipe.set_ip_adapter_scale(0.0)

    neg_prompt = (
        "photorealistic, real photo, live action, hybrid human-animal creature, anthropomorphic cat, "
        "text, letters, words, logo, print on shirt, watermark, signature, "
        "single solo duplicate figures, deformed hands, extra fingers, blurry, lowres"
    )
    styled_prompt = (
        f"3D Pixar and DreamWorks animated movie still, {prompt[:210]}, "
        "distinct separate characters, plain solid-color clothing with zero text or logos, "
        "expressive eyes, soft studio global illumination, 8k render"
    )

    generator = torch.Generator(device=device).manual_seed(42 + int(scene_idx))
    with torch.inference_mode():
        out = pipe(
            prompt=styled_prompt,
            negative_prompt=neg_prompt,
            ip_adapter_image=ip_img,
            width=768,
            height=1344,
            num_inference_steps=22,
            guidance_scale=6.5,
            generator=generator,
        )
    raw_img = next(iter(out.images))
    raw_img.save(out_path, quality=95)
    return out_path


def animate_keyframe_with_wan(
    asset: dict,
    duration: float,
    scene_index: int,
    prompt_embeds: torch.Tensor,
    negative_prompt_embeds: torch.Tensor,
) -> ImageSequenceClip:
    """Animates a 3D Pixar keyframe via 4-bit Wan 2.1 I2V 14B on 12 GB VRAM."""
    pipe = get_wan_video_pipeline()
    fps = 24

    # 25 frames keeps 3D attention activations well under 12 GB VRAM and runs fast
    wan_w, wan_h = 512, 896
    num_frames = 25

    init_image = Image.open(asset["image_path"]).convert("RGB").resize((wan_w, wan_h), Image.Resampling.LANCZOS)

    print(f"[Wan 2.1 14B] Animating Scene {scene_index} ({num_frames} frames @ {wan_w}x{wan_h})...")
    generator = torch.Generator(device="cuda").manual_seed(100 + scene_index)
    with torch.inference_mode():
        # Denoise to latents while VAE remains on CPU (keeps VRAM ~9.36 GB)
        latent_out = pipe(
            image=init_image,
            prompt_embeds=prompt_embeds.to("cuda"),
            negative_prompt_embeds=negative_prompt_embeds.to("cuda"),
            width=wan_w,
            height=wan_h,
            num_frames=num_frames,
            num_inference_steps=16,
            guidance_scale=5.0,
            generator=generator,
            output_type="latent",
        )
        latents = latent_out.frames

        # Briefly move VAE (0.51 GB) to CUDA for <1s GPU decode, then move back to CPU
        pipe.vae.to("cuda")
        latents_mean = (
            torch.tensor(pipe.vae.config.latents_mean)
            .view(1, pipe.vae.config.z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents_std = 1.0 / torch.tensor(pipe.vae.config.latents_std).view(1, pipe.vae.config.z_dim, 1, 1, 1).to(
            latents.device, latents.dtype
        )
        latents = latents / latents_std + latents_mean
        video = pipe.vae.decode(latents, return_dict=False)[0]
        raw_frames = pipe.video_processor.postprocess_video(video, output_type="pil")[0]
        del latents, video
        pipe.vae.to("cpu")
        torch.cuda.empty_cache()

    caption_text = asset.get("text", "")
    final_np_frames = []
    for pil_frame in raw_frames:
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
    """Generates 3D animated clips via 4-bit Wan 2.1 I2V 14B and compiles the final Short."""
    unload_diffusion_pipeline()

    neg_prompt = (
        "photorealistic, live action, morphing face, melted features, extra limbs, spawning new people, "
        "jittery, blurry, text, letters, watermark, low quality, static freeze frame"
    )
    motion_prompts = [
        (
            f"3D Pixar animated film footage, {asset.get('motion_prompt', asset.get('text', ''))}, "
            "fluid 3D character animation, natural physics, expressive facial acting, smooth cinema camera"
        )
        for asset in scenes_assets
    ]

    # Phase 1: Encode all prompts once with UMT5, then free VRAM completely
    encoded_prompts = encode_all_scene_prompts(motion_prompts, neg_prompt)

    # Phase 2: Animate all scenes with 4-bit Wan 2.1 14B transformer
    video_clips = []
    open_audio_clips = []

    for i, (asset, (pos_emb, neg_emb)) in enumerate(zip(scenes_assets, encoded_prompts), start=1):
        voice_clip = AudioFileClip(asset["audio_path"])
        open_audio_clips.append(voice_clip)

        sfx_type = asset.get("sfx", "none")
        if sfx_type in sfx_map and os.path.exists(sfx_map[sfx_type]):
            sfx_clip = AudioFileClip(sfx_map[sfx_type]).with_volume_scaled(0.55)
            open_audio_clips.append(sfx_clip)
            final_audio = CompositeAudioClip([voice_clip, sfx_clip])
        else:
            final_audio = voice_clip

        scene_clip = animate_keyframe_with_wan(
            asset,
            duration=voice_clip.duration,
            scene_index=i,
            prompt_embeds=pos_emb,
            negative_prompt_embeds=neg_emb,
        )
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
