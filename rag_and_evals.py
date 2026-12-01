import json
import math
import re
import requests

OLLAMA_BASE = "http://localhost:11434"
LLM_MODEL = "qwen2.5:14b"
EMBED_MODEL = "nomic-embed-text"

VIRAL_BLUEPRINTS = [
    {
        "category": "unstoppable_chaos",
        "example_script": [
            {"text": "A silverback gorilla in a tuxedo crashed my wedding.", "image_prompt": "3D Pixar style, grand church interior with wooden pews and stained glass, dramatic lighting", "sfx": "boom", "character_action": "excited"},
            {"text": "He sat on the front pew. The pew snapped in half.", "image_prompt": "3D Pixar style, broken wooden church bench inside a sunlit cathedral hall", "sfx": "boom", "character_action": "talk"},
            {"text": "The best man tried to stop him. The gorilla threw him into the fountain.", "image_prompt": "3D Pixar style, marble water fountain splashing in a sunny courtyard", "sfx": "whoosh", "character_action": "run"},
            {"text": "Then he marched straight toward our five-tier wedding cake.", "image_prompt": "3D Pixar style, tall five-tier white wedding cake with strawberries on a banquet table", "sfx": "whoosh", "character_action": "walk"},
            {"text": "He swallowed the entire cake in one single bite.", "image_prompt": "3D Pixar style, messy wedding banquet table covered in white frosting and cake crumbs", "sfx": "pop", "character_action": "excited"},
            {"text": "My mother-in-law walked up holding her giant wooden spoon.", "image_prompt": "3D Pixar style, dramatic spotlight on a shiny kitchen floor with dramatic shadows", "sfx": "whoosh", "character_action": "walk"},
            {"text": "One tap on the nose, and the gorilla started crying like a baby.", "image_prompt": "3D Pixar style, quiet wedding reception hall with confetti on the floor", "sfx": "boom", "character_action": "idle"},
            {"text": "Now he washes our dishes every Sunday to pay for the cake.", "image_prompt": "3D Pixar style, bright sunny kitchen with stacks of clean white plates by a window", "sfx": "pop", "character_action": "talk"}
        ]
    }
]


# VIRAL_BLUEPRINTS = [
#     {
#         "category": "unstoppable_chaos",
#         "example_script": [
#             {"text": "A silverback gorilla in a tuxedo crashed my wedding.", "image_prompt": "3D Pixar style, giant silverback gorilla wearing a black tuxedo bursting through church doors, shocked guests", "sfx": "boom"},
#             {"text": "He sat on the front pew. The pew snapped in half.", "image_prompt": "3D Pixar style, massive gorilla in tuxedo sitting on a wooden church bench that cracks in two pieces", "sfx": "boom"},
#             {"text": "The best man tried to stop him. The gorilla threw him into the fountain.", "image_prompt": "3D Pixar style, groom's best man splashing into a marble water fountain looking shocked, comedy scene", "sfx": "whoosh"},
#             {"text": "Then he marched straight toward our five-tier wedding cake.", "image_prompt": "3D Pixar style, giant gorilla in tuxedo staring hungrily at a tall white wedding cake, dramatic close-up", "sfx": "whoosh"},
#             {"text": "He swallowed the entire cake in one single bite.", "image_prompt": "3D Pixar style, silverback gorilla with giant puffed cheeks covered in white frosting and strawberries", "sfx": "pop"},
#             {"text": "My mother-in-law walked up holding her giant wooden spoon.", "image_prompt": "3D Pixar style, angry grandmother standing in front of a giant gorilla holding a wooden cooking spoon like a sword", "sfx": "whoosh"},
#             {"text": "One tap on the nose, and the gorilla started crying like a baby.", "image_prompt": "3D Pixar style, huge muscular gorilla sitting on the floor crying with big cartoon tears, funny expression", "sfx": "boom"},
#             {"text": "Now he washes our dishes every Sunday to pay for the cake.", "image_prompt": "3D Pixar style, giant gorilla wearing pink rubber gloves washing plates in a sunny kitchen, smiling", "sfx": "pop"}
#         ]
#     }
# ]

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
    best_bp = next(iter(VIRAL_BLUEPRINTS))
    best_score = cosine_similarity(topic_vec, get_embedding(topic))
    print(f"[RAG] Loaded viral cause-and-effect blueprint (similarity: {best_score:.2f})")
    return best_bp

def sanitize_scenes(raw_list):
    """Cleans mutated JSON keys like '. text:' or 'image_promt' from 3B models."""
    cleaned = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        norm = {re.sub(r"[^a-z_]", "", k.lower()): str(v).strip(" .:") for k, v in item.items()}
        text = norm.get("text") or norm.get("voiceover") or ""
        img_prompt = norm.get("image_prompt") or norm.get("image_promt") or norm.get("visual_prompt") or text
        sfx = norm.get("sfx", "none").lower()
        if sfx not in ["boom", "whoosh", "pop", "none"]:
            sfx = "whoosh"
        
        action = norm.get("character_action", "talk").lower()
        if action not in ["talk", "walk", "run", "excited", "idle"]:
            action = "talk"

        if len(text.split()) >= 4:
            cleaned.append({
                "text": text,
                "image_prompt": img_prompt,
                "sfx": sfx,
                "character_action": action
            })
    return cleaned

def evaluate_script_with_llm(scenes):
    if len(scenes) < 10:
        return {"passed": False, "score": 2, "reason": f"Only {len(scenes)} valid scenes parsed (need at least 10)."}

    prefixes = [" ".join(s["text"].lower().split()[:3]) for s in scenes]
    if len(set(prefixes)) < len(prefixes) * 0.8:
        return {"passed": False, "score": 3, "reason": "Repetitive sentence openings detected."}

    eval_prompt = f"""
    Grade this YouTube Shorts comedy script from 1 to 10:
    {json.dumps(scenes)}

    Does it have a strong hook in Scene 1, funny cause-and-effect escalation, and a punchline ending?
    Return ONLY a JSON object: {{"score": 8, "reason": "Funny escalation and clear ending"}}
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

def generate_validated_script(topic, max_attempts=4):
    bp = retrieve_best_blueprint(topic)
    example_json = json.dumps(bp["example_script"], indent=2)

    for attempt in range(1, max_attempts + 1):
        print(f"[Generator] Writing 12-scene cause-and-effect script (Attempt {attempt}/{max_attempts})...")
        prompt = f"""
        Write a hilarious, fast-paced 12-scene YouTube Shorts comedy script about: {topic}.
        Match the exact rapid cause-and-effect rhythm and JSON structure of this viral example:
        {example_json}

        STRICT RULES:
        1. Output a JSON object with a single key "scenes" containing an array of 12 objects.
        2. Use ONLY these exact four keys in every object: "text", "image_prompt", "sfx", "character_action".
        3. Every "text" must be 7 to 12 spoken words. Follow the pattern: Action -> Absurd Consequence -> Bigger Escalation -> Funny Twist Ending.
        4. Every "image_prompt" must start with "3D Pixar style," and describe ONLY the background location/environment (do NOT describe any people or main character, as our animated character is layered in front).
        5. "sfx" must be one of: "boom", "whoosh", "pop", or "none".
        6. "character_action" must be one of: "talk", "walk", "run", "excited", or "idle".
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
                    "repeat_penalty": 1.05,  # Low repeat_penalty prevents corrupted JSON keys!
                    "num_predict": 1100
                }
            },
            timeout=300
        )
        parsed = json.loads(r.json()["message"]["content"])
        raw_list = parsed if isinstance(parsed, list) else next((v for v in parsed.values() if isinstance(v, list)), [])
        scenes = sanitize_scenes(raw_list)

        eval_report = evaluate_script_with_llm(scenes)
        print(f"[Eval] Score: {eval_report['score']}/10 | Scenes: {len(scenes)} | Reason: {eval_report['reason']}")

        if eval_report["passed"]:
            return scenes[:12], eval_report

    raise RuntimeError(f"Script failed Eval after {max_attempts} attempts: {eval_report['reason']}")
