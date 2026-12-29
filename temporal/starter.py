import argparse
import asyncio
import json
import uuid
from pathlib import Path

from temporalio.client import Client

from workflow import DocumentWorkflow, TASK_QUEUE


async def main(args):
    source, output = args.source.resolve(), args.output.resolve()
    if not source.is_file() or output.exists():
        raise ValueError("Source must exist and output must be new")
    client = await Client.connect("127.0.0.1:7233")
    workflow_id = f"yadak-document-{uuid.uuid4()}"
    print(f"Workflow ID: {workflow_id}", flush=True)
    result = await client.execute_workflow(DocumentWorkflow.run, {"source": str(source), "output": str(output), "route": args.route}, id=workflow_id, task_queue=TASK_QUEUE)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--route", default="auto", choices=("auto", "fold_mesh_case", "page_boundary_case", "boundary_mesh_case", "curved_case", "screen_document_case", "screen_axis_case", "full_frame_case", "cascade"))
    asyncio.run(main(parser.parse_args()))
