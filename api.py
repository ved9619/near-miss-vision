"""Single-worker studio for trusted local recordings."""

import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Literal
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import JSON, Column, MetaData, String, Table, create_engine, select

BASE = Path(__file__).resolve().parent
ROOT = Path(os.getenv("RUN_DIR", BASE / "results/studio")).resolve()
ROOT.mkdir(parents=True, exist_ok=True)
db = create_engine(os.getenv("DATABASE_URL", f"sqlite:///{ROOT / 'history.db'}"))
runs = Table(
    "runs",
    MetaData(),
    Column("id", String, primary_key=True),
    Column("name", String),
    Column("created", String),
    Column("engine", String),
    Column("status", String),
    Column("metrics", JSON),
    Column("events", JSON),
)
runs.metadata.create_all(db)
with db.begin() as conn:
    conn.execute(
        runs.update().where(runs.c.status == "running").values(status="interrupted")
    )
app = FastAPI(title="Near-Miss Vision")
busy = Lock()


def process(key, path, engine, gap, horizon, confidence, flow, lanes):
    import csv

    folder = ROOT / key
    args = [
        sys.executable,
        str(BASE / "vision.py"),
        str(path),
        "--out",
        str(folder),
        "--engine",
        engine,
        "--gap",
        str(gap),
        "--horizon",
        str(horizon),
        "--confidence",
        str(confidence),
    ]
    if engine != "tensorflow":
        args.append("--bytetrack")
    if flow:
        args.append("--flow")
    if lanes:
        args.append("--lanes")
    result = {"status": "failed"}
    try:
        with (folder / "analysis.log").open("w") as output:
            subprocess.run(
                args,
                cwd=BASE,
                check=True,
                stdout=output,
                stderr=subprocess.STDOUT,
                timeout=1800,
            )
        with (folder / "events.csv").open() as stream:
            events = list(csv.DictReader(stream))
        result = dict(
            status="ready",
            metrics=json.loads((folder / "metrics.json").read_text()),
            events=events,
        )
    finally:
        try:
            if path.parent == folder:
                path.unlink(missing_ok=True)
            with db.begin() as conn:
                conn.execute(runs.update().where(runs.c.id == key).values(**result))
        finally:
            busy.release()


@app.get("/api/runs")
def history():
    with db.connect() as conn:
        query = (
            select(*[c for c in runs.c if c.name != "events"])
            .order_by(runs.c.created.desc())
            .limit(100)
        )
        return {
            "runs": [dict(row) for row in conn.execute(query).mappings()],
            "coreml": platform.system() == "Darwin",
            "busy": busy.locked(),
        }


@app.post("/api/runs", status_code=202)
def submit(
    request: Request,
    tasks: BackgroundTasks,
    video: UploadFile | None = None,
    engine: Literal["tensorflow", "yolo", "coreml"] = Form("yolo"),
    gap: float = Form(18, gt=0, le=500),
    horizon: float = Form(0.8, gt=0, le=5),
    confidence: float = Form(0.3, ge=0.1, le=0.89),
    flow: bool = Form(False),
    lanes: bool = Form(False),
):
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "Use the local dashboard")
    if engine == "coreml" and platform.system() != "Darwin":
        raise HTTPException(422, "Core ML requires macOS")
    if video and (video.size is None or not 0 < video.size <= 100 * 1024**2):
        raise HTTPException(413, "Choose a nonempty MP4 under 100 MiB")
    if not busy.acquire(blocking=False):
        raise HTTPException(409, "An analysis is already running")
    key = uuid4().hex
    folder = ROOT / key
    path = BASE / "docs/a40-input.mp4"
    try:
        folder.mkdir()
        if video:
            path = folder / "input.mp4"
            if video.file.read(12)[4:8] != b"ftyp":
                raise HTTPException(422, "Expected an MP4 recording")
            video.file.seek(0)
            with path.open("wb") as out:
                while chunk := video.file.read(1024**2):
                    out.write(chunk)
        with db.begin() as conn:
            conn.execute(
                runs.insert().values(
                    id=key,
                    name=Path(video.filename or "video.mp4").name
                    if video
                    else "A40 motorway",
                    engine=engine,
                    created=datetime.now(timezone.utc).isoformat(),
                    status="running",
                )
            )
        tasks.add_task(
            process, key, path, engine, gap, horizon, confidence, flow, lanes
        )
        return {"id": key}
    except Exception:
        if path.parent == folder:
            path.unlink(missing_ok=True)
        busy.release()
        raise


@app.get("/reports/{key}/{name}")
def asset(key: str, name: str):
    if not re.fullmatch("[0-9a-f]{32}", key) or not re.fullmatch(
        r"index\.html|review\.mp4|heatmap\.jpg|metrics\.json|(?:tracks|contacts|zones|events|lines)\.csv|event-\d+\.mp4(?:\.js)?",
        name,
    ):
        raise HTTPException(404)
    path = ROOT / key / name
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)


if (BASE / "web/dist").is_dir():
    app.mount("/", StaticFiles(directory=BASE / "web/dist", html=True), name="studio")
