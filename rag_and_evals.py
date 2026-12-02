import json
import math
import re
import requests

OLLAMA_BASE = "http://localhost:11434"
LLM_MODEL = "qwen2.5:14b"
EMBED_MODEL = "nomic-embed-text"

VIRAL_BLUEPRINTS = [
    {
        "category": "xenost_continuous_story",
        "description": "Brother who cannot feel pain, continuous story arc with bike crash, fire, table slam, bully confrontation, and emotional twist",
        "example_script": [
            {
                "text": "My little brother Leo was born completely unable to feel pain.",
                "sfx": "boom",
                "camera_shot": "dramatic_closeup",
                "room_mode": "indoor",
                "stunt_event": "talk",
                "prop": "table",
                "actors": [
                    {"role": "brother", "start_face": "happy", "impact_face": "happy"},
                    {"role": "hero", "start_face": "shocked", "impact_face": "shocked"}
                ]
            },
            {
                "text": "He accidentally touched a burning stove flame and just laughed.",
                "sfx": "whoosh",
                "camera_shot": "wide_action",
                "room_mode": "indoor",
                "stunt_event": "fire_burn",
                "prop": "fire_table",
                "actors": [
                    {"role": "brother", "start_face": "happy", "impact_face": "laughing"},
                    {"role": "mom", "start_face": "shocked", "impact_face": "crying"}
                ]
            },
            {
                "text": "Outside school, a bully sped a bicycle straight into Leo's back.",
                "sfx": "boom",
                "camera_shot": "side_chase",
                "room_mode": "street",
                "stunt_event": "bike_crash",
                "prop": "bike",
                "actors": [
                    {"role": "brother", "start_face": "happy", "impact_face": "numb"},
                    {"role": "bully", "start_face": "angry", "impact_face": "shocked"}
                ]
            },
            {
                "text": "Leo stood right back up smiling while the bully ran away terrified.",
                "sfx": "pop",
                "camera_shot": "low_angle_hero",
                "room_mode": "street",
                "stunt_event": "hero_stand",
                "prop": "none",
                "actors": [
                    {"role": "brother", "start_face": "numb", "impact_face": "laughing"},
                    {"role": "bully", "start_face": "shocked", "impact_face": "crying"}
                ]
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
    print(f"[RAG] Loaded Xenost continuous-story blueprint (similarity: {best_score:.2f})")
    return best_bp


def sanitize_scenes(raw_list):
    cleaned = []
    valid_faces = {"happy", "laughing", "shocked", "angry", "crying", "numb"}
    valid_events = {
        "talk", "walk", "run", "bike_crash", "fire_burn", "table_slam",
        "punch_hit", "hug", "fall_down", "hero_stand"
    }
    valid_props = {"none", "table", "fire_table", "bike", "car", "pool", "tree", "bed"}
    valid_animals = {"gorilla", "dog", "cat", "wolf"}

    for item in raw_list:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or item.get("voiceover") or "").strip(" .:")
        text = re.sub(r"[\s,\-\(\[]*(boom|whoosh|pop)[\)\]]*\.?$", "", text, flags=re.IGNORECASE).strip()

        sfx = str(item.get("sfx", "none")).strip().lower()
        if sfx not in ["boom", "whoosh", "pop", "none"]:
            sfx = "whoosh"

        camera_shot = str(item.get("camera_shot", "wide_action")).strip().lower()
        if camera_shot not in ["wide_action", "dramatic_closeup", "low_angle_hero", "side_chase"]:
            camera_shot = "wide_action"

        room_mode = str(item.get("room_mode", "indoor")).strip().lower()
        if room_mode not in ["indoor", "street", "outdoor"]:
            room_mode = "indoor"

        event = str(item.get("stunt_event", "talk")).strip().lower()
        if event not in valid_events:
            event = "talk"

        prop = str(item.get("prop", "none")).strip().lower()
        if prop not in valid_props:
            prop = "none"

        raw_actors = item.get("actors") or item.get("cast")
        actors = []
        if isinstance(raw_actors, list):
            for a in raw_actors[:2]:
                if isinstance(a, dict):
                    role = re.sub(r"[^a-z_]", "", str(a.get("role", "hero")).lower()) or "hero"
                    sf = str(a.get("start_face", "happy")).lower()
                    if sf not in valid_faces:
                        sf = "happy"
                    imf = str(a.get("impact_face", sf)).lower()
                    if imf not in valid_faces:
                        imf = sf
                    actors.append({
                        "role": role,
                        "is_animal": role in valid_animals,
                        "start_face": sf,
                        "impact_face": imf
                    })
        if not actors:
            actors = [{"role": "hero", "is_animal": False, "start_face": "happy", "impact_face": "shocked"}]

        if len(text.split()) >= 4:
            cleaned.append({
                "text": text,
                "sfx": sfx,
                "camera_shot": camera_shot,
                "room_mode": room_mode,
                "stunt_event": event,
                "prop": prop,
                "actors": actors
            })
    return cleaned


def evaluate_script_with_llm(scenes, num_scenes=6):
    min_required = max(3, num_scenes - 1)
    if len(scenes) < min_required:
        return {"passed": False, "score": 2, "reason": f"Only {len(scenes)} valid scenes parsed (need {min_required})."}

    eval_prompt = f"""
    Grade this {len(scenes)}-scene YouTube Shorts story from 1 to 10:
    {json.dumps(scenes)}

    Check if all scenes connect into ONE continuous story (NOT disconnected random examples) with a strong hook and twist ending.
    Return ONLY a JSON object: {{"score": 8, "reason": "Connected story arc with strong twist"}}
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
        print(f"[Generator] Writing {num_scenes}-scene continuous Xenost story (Attempt {attempt}/{max_attempts})...")
        prompt = f"""
        You are an elite YouTube Shorts 3D animation writer & director (like Xenost).
        Write ONE continuous, emotional, high-stakes {num_scenes}-scene story about: {topic}.
        CRITICAL: Every scene must directly continue the exact same plot and characters from Scene 1 to Scene {num_scenes} (Setup -> Escalating Danger -> Climax -> Twist Ending). Never write disconnected random examples!
        Follow this exact compact JSON schema:
        {example_json}

        STRICT RULES:
        1. Output JSON with key "scenes" containing {num_scenes} objects. Never copy the example text.
        2. Each scene MUST include:
           - "text": 7 to 12 spoken words for the off-screen narrator (NEVER write "boom", "whoosh", or "pop").
           - "sfx": "boom", "whoosh", "pop", or "none".
           - "camera_shot": "wide_action", "dramatic_closeup", "low_angle_hero", or "side_chase".
           - "room_mode": "indoor", "street", or "outdoor".
           - "stunt_event": MUST match the physical action in "text" from:
             ["talk", "walk", "run", "bike_crash", "fire_burn", "table_slam", "punch_hit", "hug", "fall_down", "hero_stand"].
           - "prop": MUST match the object in "text" from:
             ["none", "table", "fire_table", "bike", "car", "pool", "tree", "bed"].
           - "actors": array of 1 to 2 characters (e.g. "hero", "brother", "mom", "bully", "boss", "dog", "gorilla") with:
             {{"role": "brother", "start_face": "happy", "impact_face": "laughing"}}
             where "start_face" and "impact_face" are chosen from: ["happy", "laughing", "shocked", "angry", "crying", "numb"].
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
                    "num_predict": 2200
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
