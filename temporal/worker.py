import asyncio
import json
import os
from pathlib import Path

from temporalio import activity
from temporalio.client import Client
from temporalio.worker import Worker

from workflow import DocumentWorkflow, TASK_QUEUE

ROOT = Path(__file__).resolve().parent.parent
APP_PYTHON = Path(os.getenv("YADAK_APP_PYTHON", r"D:\nextgo\PaddleOCR-test\.venv\Scripts\python.exe"))


@activity.defn
async def process_document(request: dict) -> dict:
    source, output = Path(request["source"]), Path(request["output"])
    if not source.is_file() or output.exists():
        raise ValueError("Source must exist and output must be new")
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK": "True"}
    process = await asyncio.create_subprocess_exec(
        str(APP_PYTHON), str(ROOT / "desktop_process.py"), str(source), str(output), "--route", request["route"], cwd=str(ROOT), env=env,
    )
    try:
        code = await process.wait()
    except asyncio.CancelledError:
        process.terminate()
        await process.wait()
        raise
    if code != 0:
        raise RuntimeError(f"Pipeline exited with code {code}")
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    return {"output": str(output), "status": summary["status"], "accepted": summary["accepted"], "route": summary["route"]}


async def main():
    if not APP_PYTHON.is_file():
        raise FileNotFoundError(APP_PYTHON)
    client = await Client.connect("127.0.0.1:7233")
    worker = Worker(client, task_queue=TASK_QUEUE, workflows=[DocumentWorkflow], activities=[process_document], max_concurrent_activities=1)
    print(f"Worker ready: {TASK_QUEUE}", flush=True)
    await worker.run()


if __name__ == "__main__":
    asyncio.run(main())
