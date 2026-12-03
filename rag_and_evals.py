import json
import math
import re
import requests

OLLAMA_BASE = "http://localhost:11434"
LLM_MODEL = "qwen2.5:14b"
EMBED_MODEL = "nomic-embed-text"

VIRAL_BLUEPRINTS = [
    {
        "category": "universal_cinematic_3d",
        "description": "Any 3D animated short story: swimming underwater, jumping from buildings, flying into space, aliens, cats, elderly heroes, action stunts, emotional twists",
        "example_blueprint": {
            "cast_bible": {
                "Maya": "9-year-old stylized 3D girl with braided black hair and a plain yellow t-shirt",
                "Zorg": "small friendly green 3D alien with three glowing eyes and a silver spacesuit",
                "Whiskers": "fluffy orange tabby 3D cat with bright green eyes"
            },
            "scenes": [
                {
                    "text": "Maya leaped off the skyscraper edge into the night sky.",
                    "visible_cast": ["Maya"],
                    "image_prompt": "3D Pixar animation movie still, dramatic high-angle wide shot, Maya (9-year-old stylized 3D girl with braided black hair and a plain yellow t-shirt) suspended mid-air falling between glowing city skyscrapers at night, wind blowing her braids upward, determined fearless expression, cinematic moonlight",
                    "motion_prompt": "3D Pixar animated film shot, Maya plunges downward through the night air between tall glowing skyscrapers with arms outstretched and fearless expression, fast dynamic downward camera tracking",
                    "sfx": "whoosh"
                },
                {
                    "text": "A glowing alien tractor beam caught her and Whiskers mid-fall.",
                    "visible_cast": ["Maya", "Whiskers", "Zorg"],
                    "image_prompt": "3D Pixar animation movie still, low-angle dramatic shot, Maya (9-year-old stylized 3D girl with braided black hair and a plain yellow t-shirt) and Whiskers (fluffy orange tabby 3D cat with bright green eyes) floating weightlessly inside a bright cyan tractor beam below a hovering silver UFO piloted by Zorg (small friendly green 3D alien with three glowing eyes and a silver spacesuit)",
                    "motion_prompt": "3D Pixar animated film shot, Maya and Whiskers float upward inside the shimmering cyan beam toward the open UFO hatch while Zorg waves happily from the cockpit, wide-eyed amazement on Maya's face, smooth upward camera pan",
                    "sfx": "boom"
                }
            ]
        }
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
    print(f"[RAG] Loaded universal 3D storyboard engine (similarity: {best_score:.2f})")
    return best_bp


def sanitize_scenes(raw_list, cast_bible=None):
    cleaned = []
    cast_bible = cast_bible if isinstance(cast_bible, dict) else {}

    for item in raw_list:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or item.get("voiceover") or "").strip(" .:")
        text = re.sub(r"[\s,\-\(\[]*(boom|whoosh|pop)[\)\]]*\.?$", "", text, flags=re.IGNORECASE).strip()

        img_prompt = str(item.get("image_prompt") or text).strip(" .:")
        # Guarantee locked cast descriptions are always present in image_prompt
        visible_cast = item.get("visible_cast") if isinstance(item.get("visible_cast"), list) else []
        for char_name in visible_cast:
            desc = cast_bible.get(str(char_name))
            if desc and str(char_name).lower() not in img_prompt.lower():
                img_prompt = f"{img_prompt}, featuring {char_name} ({desc})"

        motion_prompt = str(item.get("motion_prompt") or f"3D Pixar animated film shot: {text}, expressive character acting").strip(" .:")

        sfx = str(item.get("sfx", "none")).strip().lower()
        if sfx not in ["boom", "whoosh", "pop", "none"]:
            sfx = "whoosh"

        if len(text.split()) >= 4:
            cleaned.append({
                "text": text,
                "visible_cast": visible_cast,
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
    Audit this {len(scenes)}-scene 3D animated YouTube Shorts storyboard from 1 to 10:
    {json.dumps(scenes)}

    STRICT AUDIT CRITERIA (deduct 4 points if ANY rule is violated):
    1. ACTION-POSE MATCH: Does every scene's "image_prompt" show the exact active physical pose from "text" (e.g. underwater for swimming, mid-air for jumping, inside spaceship for space—NEVER standing/sitting idly during an action)?
    2. NO UNSEEDED CHARACTERS: Is every person, animal, or creature in "motion_prompt" ALREADY explicitly described in "image_prompt"?
    3. EMOTION LOCK: Does the facial expression in "image_prompt" and "motion_prompt" match the exact emotion in "text"?
    4. STORY CONTINUITY: Do all scenes form ONE connected story with a strong hook and twist ending?

    Return ONLY a JSON object: {{"score": 8, "reason": "All poses, characters, and expressions match narration accurately"}}
    """
    r = requests.post(
        f"{OLLAMA_BASE}/api/chat",
        json={
            "model": LLM_MODEL,
            "messages": [{"role": "user", "content": eval_prompt}],
            "stream": False,
            "format": "json",
            "keep_alive": 0,
            "options": {"temperature": 0.25, "repeat_penalty": 1.05}
        },
        timeout=300
    )
    result = json.loads(r.json()["message"]["content"])
    score = int(result.get("score", 6))
    return {"passed": score >= 7, "score": score, "reason": result.get("reason", "OK")}


def generate_validated_script(topic, num_scenes=6, max_attempts=4):
    bp = retrieve_best_blueprint(topic)
    example_json = json.dumps(bp["example_blueprint"], indent=2)
    eval_report = {"passed": False, "score": 0, "reason": "Failed to generate valid JSON."}

    for attempt in range(1, max_attempts + 1):
        print(f"[Generator] Directing {num_scenes}-scene universal 3D storyboard (Attempt {attempt}/{max_attempts})...")
        prompt = f"""
        You are a master 3D animated film director (Pixar / DreamWorks / Xenost level).
        Create a complete {num_scenes}-scene 3D animated YouTube Short storyboard for ANY topic: {topic}.
        Follow this exact JSON structure:
        {example_json}

        UNIVERSAL VISUAL & STORY RULES:
        1. Output JSON with keys "cast_bible" (every human, child, elder, cat, dog, alien, or robot in the story with locked age/species/hair/plain solid-color outfit with NO text or logos) and "scenes" ({num_scenes} objects). Never copy the example story.
        2. LAW 1 — ACTIVE KEYFRAME POSE: Every "image_prompt" MUST depict the exact physical state in "text" at the moment of action (e.g., swimming underwater surrounded by bubbles, leaping mid-air off a rooftop, floating in zero-gravity space, climbing, running). NEVER depict a character sitting or standing calmly when "text" describes movement, danger, or stunts!
        3. LAW 2 — ALL ACTORS IN FRAME: Every character, animal, or creature mentioned in "text" or "motion_prompt" MUST already be listed in "visible_cast" and described in full inside "image_prompt". Never spawn new characters mid-clip!
        4. LAW 3 — EXPRESSION & CONTINUITY: Explicitly state the exact facial expression (e.g., "joyful grin", "wide-eyed shock", "determined focus", "sad tears") in BOTH "image_prompt" and "motion_prompt" so it matches "text" 100%.
        5. Narration "text" must be 7 to 12 spoken words (NEVER write "boom", "whoosh", or "pop"). "sfx" must be "boom", "whoosh", "pop", or "none".
        6. MULTI-CHARACTER SEPARATION & FRAMING: When two characters appear together, place them explicitly ("On the left, human Grandpa...; on the right, small four-legged orange cat...") so they never blend into one creature. Frame emotional/water shots as "medium waist-up shot".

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
                    "temperature": 0.72,
                    "repeat_penalty": 1.05,
                    "num_ctx": 4096,
                    "num_predict": 2800
                }
            },
            timeout=300
        )
        try:
            parsed = json.loads(r.json()["message"]["content"])
        except json.JSONDecodeError as je:
            print(f"[Generator] JSON invalid on attempt {attempt} ({je}), retrying...")
            continue

        cast_bible = parsed.get("cast_bible", {}) if isinstance(parsed, dict) else {}
        raw_list = parsed.get("scenes", []) if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])
        scenes = sanitize_scenes(raw_list, cast_bible=cast_bible)

        eval_report = evaluate_script_with_llm(scenes, num_scenes=num_scenes)
        print(f"[Eval] Score: {eval_report['score']}/10 | Scenes: {len(scenes)} | Reason: {eval_report['reason']}")

        if eval_report["passed"]:
            return scenes[:num_scenes], eval_report

    raise RuntimeError(f"Script failed Eval after {max_attempts} attempts: {eval_report['reason']}")
