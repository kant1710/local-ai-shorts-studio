import asyncio
import os
import re
import edge_tts
import numpy as np
import soundfile as sf

# Generate real procedural sound effects locally (zero external downloads needed)
def ensure_sfx_assets(sfx_dir="sfx_cache"):
    os.makedirs(sfx_dir, exist_ok=True)
    sr = 24000

    # 1. Bass Boom (for impacts like "Crack!" or "Ow!")
    boom_path = os.path.join(sfx_dir, "boom.wav")
    if not os.path.exists(boom_path):
        t = np.linspace(0, 0.45, int(sr * 0.45), endpoint=False)
        freq = np.linspace(130, 32, len(t))
        wave = 0.65 * np.sin(2 * np.pi * freq * t) * np.exp(-6 * t)
        sf.write(boom_path, wave.astype(np.float32), sr)

    # 2. Filtered Whoosh (for fast transitions)
    whoosh_path = os.path.join(sfx_dir, "whoosh.wav")
    if not os.path.exists(whoosh_path):
        t = np.linspace(0, 0.25, int(sr * 0.25), endpoint=False)
        noise = np.random.normal(0, 0.25, len(t))
        envelope = np.sin(np.pi * (t / 0.25)) ** 2
        # Simple low-pass smoothing
        kernel = np.ones(12) / 12
        smooth_noise = np.convolve(noise * envelope, kernel, mode="same")
        sf.write(whoosh_path, smooth_noise.astype(np.float32), sr)

    # 3. Cartoon Pop (for sudden appearances)
    pop_path = os.path.join(sfx_dir, "pop.wav")
    if not os.path.exists(pop_path):
        t = np.linspace(0, 0.12, int(sr * 0.12), endpoint=False)
        freq = np.linspace(300, 950, len(t))
        wave = 0.45 * np.sin(2 * np.pi * freq * t) * np.exp(-22 * t)
        sf.write(pop_path, wave.astype(np.float32), sr)

    return {"boom": boom_path, "whoosh": whoosh_path, "pop": pop_path}

async def synthesize_natural_voice(text, out_path):
    clean = re.sub(r"[^\w\s.,!?'-]", "", text).strip()
    if not clean:
        clean = "Boom!"

    # Uses Microsoft's most natural storyteller voice at energetic Shorts pacing
    # communicate = edge_tts.Communicate(clean, voice="en-US-", rate="+14%", pitch="+4Hz")
    communicate = edge_tts.Communicate(
        text,
        voice="en-US-SteffanNeural",  # Crisp, energetic young storyteller voice
        rate="+26%",                  # Fast viral Shorts pacing (no slow "guide" drag)
        pitch="+5Hz"
    )
    await communicate.save(out_path)
