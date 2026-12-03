import asyncio
import json
import os
import uuid
from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel

from audio_sfx_engine import ensure_sfx_assets, synthesize_natural_voice
from media_renderer import compile_final_video, render_scene_frame, unload_diffusion_pipeline
from rag_and_evals import generate_validated_script

app = FastAPI(
    title="Local AI Shorts Studio API",
    description="RAG + LLM-as-a-Judge + SDXL + 3D Blender Short-Form Video Pipeline",
    version="2.0.0"
)

JOBS_DIR = "studio_jobs_updated1"
os.makedirs(JOBS_DIR, exist_ok=True)
JOBS = {}


class VideoRequest(BaseModel):
    topic: str = "my little brother cannot feel any physical pain and a bike hits him from behind"
    num_scenes: int = 6



class BatchRequest(BaseModel):
    topics: list[str]
    num_scenes: int = 12


async def run_video_pipeline(job_id: str, topic: str, num_scenes: int = 6):
    job_folder = os.path.join(JOBS_DIR, job_id)
    assets_folder = os.path.join(job_folder, "assets")
    os.makedirs(assets_folder, exist_ok=True)


    try:
        unload_diffusion_pipeline()

        JOBS[job_id]["status"] = "generating_and_evaluating_script"
        scenes, eval_report = generate_validated_script(topic, num_scenes=num_scenes)
        JOBS[job_id]["eval_report"] = eval_report

        with open(os.path.join(job_folder, "validated_script.json"), "w", encoding="utf-8") as f:
            json.dump({"topic": topic, "eval": eval_report, "scenes": scenes}, f, indent=2)

        sfx_map = ensure_sfx_assets()

        JOBS[job_id]["status"] = "rendering_audio_and_frames"
        rendered_assets = []
        total = len(scenes)

        for idx, scene in enumerate(scenes, start=1):
            text = scene.get("text", "").strip()
            img_prompt = scene.get("image_prompt", text).strip()
            motion_prompt = scene.get("motion_prompt", text).strip()
            sfx = scene.get("sfx", "none").strip().lower()

            if not text:
                continue

            audio_path = os.path.join(assets_folder, f"voice_{idx:02d}.mp3")
            image_path = os.path.join(assets_folder, f"frame_{idx:02d}.jpg")

            await synthesize_natural_voice(text, audio_path)
            first_frame_path = os.path.join(assets_folder, "frame_01.jpg")
            render_scene_frame(img_prompt, text, image_path, idx, total, ref_image_path=first_frame_path)

            # render_scene_frame(img_prompt, text, image_path, idx, total)

            rendered_assets.append({
                "assets_dir": assets_folder,
                "audio_path": audio_path,
                "image_path": image_path,
                "motion_prompt": motion_prompt,
                "sfx": sfx,
                "text": text
            })
            JOBS[job_id]["progress"] = f"{idx}/{total} scenes"



        JOBS[job_id]["status"] = "compiling_mp4"
        output_mp4 = os.path.join(job_folder, "final_short.mp4")
        compile_final_video(rendered_assets, sfx_map, output_mp4)

        JOBS[job_id]["status"] = "completed"
        JOBS[job_id]["output_file"] = output_mp4
        print(f"[Job {job_id}] COMPLETED -> {output_mp4}")

    except Exception as e:
        JOBS[job_id]["status"] = "failed"
        JOBS[job_id]["error"] = str(e)
        print(f"[Job {job_id}] FAILED: {e}")


def start_background_job(job_id: str, topic: str, num_scenes: int = 4):
    asyncio.run(run_video_pipeline(job_id, topic, num_scenes))


@app.post("/generate")
def create_video_job(req: VideoRequest, background_tasks: BackgroundTasks):
    job_id = str(uuid.uuid4())[:8]
    JOBS[job_id] = {
        "job_id": job_id,
        "topic": req.topic,
        "status": "queued",
        "progress": f"0/{req.num_scenes} scenes",
        "eval_report": None,
        "output_file": None
    }
    background_tasks.add_task(start_background_job, job_id, req.topic, req.num_scenes)
    return {"message": "Video generation started", "job_id": job_id, "status_url": f"/status/{job_id}"}


@app.post("/generate-batch")
def create_batch_jobs(req: BatchRequest, background_tasks: BackgroundTasks):
    created = []
    for topic in req.topics:
        job_id = str(uuid.uuid4())[:8]
        JOBS[job_id] = {
            "job_id": job_id,
            "topic": topic,
            "status": "queued",
            "progress": f"0/{req.num_scenes} scenes",
            "eval_report": None,
            "output_file": None
        }
        background_tasks.add_task(start_background_job, job_id, topic, req.num_scenes)
        created.append({"job_id": job_id, "topic": topic})
    return {"message": f"Queued {len(created)} videos", "jobs": created}


@app.get("/status/{job_id}")
def get_job_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job ID not found")
    return JOBS[job_id]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
