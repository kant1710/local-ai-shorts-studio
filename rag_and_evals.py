import json
import math
import re
import requests

OLLAMA_BASE = "http://localhost:11434"
LLM_MODEL = "qwen2.5:14b"
EMBED_MODEL = "nomic-embed-text"

VIRAL_BLUEPRINTS = [
    {
        "category": "live_action_storytelling",
        "description": "Emotional, dramatic, or twist-filled live-action short story with consistent characters, realistic human reactions, and cinematic camera movement",
        "example_script": [
            {
                "text": "Leo was born completely unable to feel any physical pain.",
                "image_prompt": "Medium close-up 35mm film still of Leo, a 10-year-old boy with messy dark brown hair, light freckles, and a worn olive green hoodie, sitting at a warm sunlit kitchen table, natural skin pores, shallow depth of field, Kodak Vision3 500T",
                "motion_prompt": "Leo looks at his hands with a calm, innocent smile and gently flexes his fingers, warm morning sunlight streaming through the kitchen window, subtle handheld 35mm camera push-in, realistic human micro-expressions",
                "sfx": "boom"
            },
            {
                "text": "He accidentally touched a hot stove burner and just laughed.",
                "image_prompt": "Over-the-shoulder 35mm cinematic shot in a cozy home kitchen, Leo, a 10-year-old boy with messy dark brown hair and worn olive green hoodie, standing beside a gas stove with a glowing blue flame, natural indoor lighting, realistic film grain",
                "motion_prompt": "Leo pulls his hand back from the glowing stove burner and laughs cheerfully without flinching while his mother gasps in shock behind him, natural realistic movement, smooth camera focus shift",
                "sfx": "whoosh"
            },
            {
                "text": "Outside school, a speeding cyclist crashed straight into Leo's back.",
                "image_prompt": "Dynamic street-level 35mm action film still outside a brick school gate, Leo, a 10-year-old boy with messy dark brown hair and worn olive green hoodie, walking on the sidewalk as a teenage boy on a red mountain bike speeds behind him, overcast daylight",
                "motion_prompt": "The red bicycle collides with Leo from behind on the sidewalk, Leo stumbles forward onto the pavement while the cyclist brakes in panic, fast realistic motion, subtle handheld camera shake",
                "sfx": "boom"
            },
            {
                "text": "Leo stood right back up smiling while the bully ran away terrified.",
                "image_prompt": "Low-angle 35mm film still on a school sidewalk, Leo, a 10-year-old boy with messy dark brown hair and worn olive green hoodie, standing upright brushing dust off his sleeve with a calm confident smile, golden afternoon light, shallow depth of field",
                "motion_prompt": "Leo brushes dust off his green hoodie and smiles calmly while the startled teenager runs away in the blurred background, smooth cinematic slow-motion push-in, photorealistic lighting",
                "sfx": "pop"
            }
        ]
    }
]


def get_embedding(text):
    r = requests.post(
        f"{OLLAMA_BASE}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text, "keep_alive": 0},
        timeout=60
    )
    r.raise_for_status()
    return r.json()["embedding"]


def cosine_similarity(v1, v2):
    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(b * b for b in v2))
    return dot / (norm1 * norm2 + 1e-9)


def retrieve_best_blueprint(topic):
    topic_vec = get_embedding(topic)
    best_bp = VIRAL_BLUEPRINTS[0]
    best_score = cosine_similarity(topic_vec, get_embedding(best_bp["description"]))
    print(f"[RAG] Loaded live-action blueprint (similarity: {best_score:.2f})")
    return best_bp


def sanitize_scenes(raw_list):
    cleaned = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or item.get("voiceover") or "").strip(" .:")
        text = re.sub(r"[\s,\-\(\[]*(boom|whoosh|pop)[\)\]]*\.?$", "", text, flags=re.IGNORECASE).strip()

        img_prompt = str(item.get("image_prompt") or text).strip(" .:")
        motion_prompt = str(item.get("motion_prompt") or f"Realistic live-action scene: {text}, natural human movement, subtle 35mm camera motion").strip(" .:")

        sfx = str(item.get("sfx", "none")).strip().lower()
        if sfx not in ["boom", "whoosh", "pop", "none"]:
            sfx = "whoosh"

        if len(text.split()) >= 4:
            cleaned.append({
                "text": text,
                "image_prompt": img_prompt,
                "motion_prompt": motion_prompt,
                "sfx": sfx
            })
    return cleaned


def evaluate_script_with_llm(scenes, num_scenes=6):
    min_required = max(3, num_scenes - 1)
    if len(scenes) < min_required:
        return {"passed": False, "score": 2, "reason": f"Only {len(scenes)} valid scenes parsed (need {min_required})."}

    eval_prompt = f"""
    Grade this {len(scenes)}-scene live-action YouTube Shorts script from 1 to 10:
    {json.dumps(scenes)}

    Check if all scenes tell ONE continuous, emotional or gripping story (not random facts), keep identical character clothing/appearance in every image_prompt, and have clear physical actions in motion_prompt.
    Return ONLY a JSON object: {{"score": 8, "reason": "Strong continuous story with consistent visual descriptions"}}
    """
    r = requests.post(
        f"{OLLAMA_BASE}/api/chat",
        json={
            "model": LLM_MODEL,
            "messages": [{"role": "user", "content": eval_prompt}],
            "stream": False,
            "format": "json",
            "keep_alive": 0,
            "options": {"temperature": 0.3, "repeat_penalty": 1.05}
        },
        timeout=300
    )
    result = json.loads(r.json()["message"]["content"])
    score = int(result.get("score", 6))
    return {"passed": score >= 7, "score": score, "reason": result.get("reason", "OK")}


def generate_validated_script(topic, num_scenes=6, max_attempts=4):
    bp = retrieve_best_blueprint(topic)
    example_json = json.dumps(bp["example_script"], indent=2)
    eval_report = {"passed": False, "score": 0, "reason": "Failed to generate valid JSON."}

    for attempt in range(1, max_attempts + 1):
        print(f"[Generator] Writing {num_scenes}-scene live-action film script (Attempt {attempt}/{max_attempts})...")
        prompt = f"""
        You are an award-winning live-action film director creating a viral {num_scenes}-scene YouTube Short about: {topic}.
        Write ONE continuous, gripping story from Scene 1 to Scene {num_scenes} (Hook -> Escalating Tension -> Climax -> Emotional or Surprising Twist).
        Follow this exact JSON schema:
        {example_json}

        STRICT RULES:
        1. Output JSON with key "scenes" containing {num_scenes} objects. Never copy the example text.
        2. First invent exact, consistent physical details for your main characters (age, hair color/style, exact clothing color) and repeat those EXACT clothing & hair details in EVERY scene's "image_prompt" so the actors look identical across shots!
        3. Each scene MUST include:
           - "text": 7 to 12 spoken words for the narrator (NEVER include "boom", "whoosh", or "pop").
           - "image_prompt": Photorealistic 35mm movie still description (camera framing, exact character appearance/clothes, setting, lighting, Kodak Vision3 500T).
           - "motion_prompt": Detailed physical action & realistic human facial expression + camera motion for animating that exact frame (e.g. walking, turning around, laughing, gasping, subtle handheld camera push-in).
           - "sfx": "boom", "whoosh", "pop", or "none".
           - Give EACH character a completely different outfit (e.g. child in bright yellow shirt, mother in blue sweater, doctor in white lab coat) so secondary characters NEVER wear the main character's clothes!

        """
        r = requests.post(
            f"{OLLAMA_BASE}/api/chat",
            json={
                "model": LLM_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "format": "json",
                "keep_alive": 0,
                "options": {
                    "temperature": 0.75,
                    "repeat_penalty": 1.05,
                    "num_ctx": 4096,
                    "num_predict": 2400
                }
            },
            timeout=300
        )
        try:
            parsed = json.loads(r.json()["message"]["content"])
        except json.JSONDecodeError as je:
            print(f"[Generator] JSON invalid on attempt {attempt} ({je}), retrying...")
            continue

        raw_list = parsed if isinstance(parsed, list) else next((v for v in parsed.values() if isinstance(v, list)), [])
        scenes = sanitize_scenes(raw_list)

        eval_report = evaluate_script_with_llm(scenes, num_scenes=num_scenes)
        print(f"[Eval] Score: {eval_report['score']}/10 | Scenes: {len(scenes)} | Reason: {eval_report['reason']}")

        if eval_report["passed"]:
            return scenes[:num_scenes], eval_report

    raise RuntimeError(f"Script failed Eval after {max_attempts} attempts: {eval_report['reason']}")
