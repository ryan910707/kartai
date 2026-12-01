"""KartSim AI training dashboard (FastAPI). Serves the page and a small JSON API.

    cd kartai && poetry run python dashboard/server.py        → http://127.0.0.1:8790

Jobs are ordinary `train/train.py` processes writing into runs/<name>/. One job
runs at a time; further jobs wait in runs/_queue.json and start when the
current one ends. Stopping a job writes runs/<name>/STOP, which train.py
honours at its next step and then saves its models.
"""
from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

KARTAI_DIR = Path(__file__).resolve().parents[1]
RUNS_DIR = KARTAI_DIR / "runs"
STATIC_DIR = Path(__file__).resolve().parent / "static"
KARTSIM_DIR = KARTAI_DIR.parent / "KartSim"
CLIENT_DIR = KARTSIM_DIR / "client"
TRACK_NAMES_FILE = CLIENT_DIR / "src/i18n/catalogs/tracks.ts"
ITEM_NAMES_FILE = CLIENT_DIR / "src/i18n/catalogs/item-name-sources.json"
DEFAULT_KART_ID = 1587
_kart_names: dict[str, str] | None = None


def kart_name(kart_id: int | None) -> str:
    """Kart title from the game's item names (category 3 = karts)."""
    global _kart_names
    if _kart_names is None:
        _kart_names = read_json(ITEM_NAMES_FILE, {})
    return _kart_names.get(f"3:{kart_id}", f"#{kart_id}") if kart_id else "—"
MIRROR_DIR = KARTSIM_DIR / "mirror/p3553"
QUEUE_FILE = RUNS_DIR / "_queue.json"
TRACK_CHECKS_FILE = RUNS_DIR / "_tracks.json"
SETTINGS_FILE = RUNS_DIR / "_settings.json"
KARTSIM_WEB = "http://localhost:8780/"
# Tracks a person has watched and confirmed to have no moving obstacles.
CONFIRMED_TRACKS = {"village_I04"}

RUNS_DIR.mkdir(exist_ok=True)
lock = threading.Lock()
app = FastAPI(title="KartSim AI 訓練面板")


# ---------------------------------------------------------------- files

def read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write_json(path: Path, value: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


PROCESSES: dict[int, subprocess.Popen] = {}
PROCESSES_AUX: list[subprocess.Popen] = []   # caffeinate helpers; polled so they get reaped


def reap_helpers() -> None:
    PROCESSES_AUX[:] = [p for p in PROCESSES_AUX if p.poll() is None]


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    # Our own children must be reaped, or a finished job would linger as a zombie that still "exists".
    process = PROCESSES.get(pid)
    if process is not None:
        return process.poll() is None
    if sys.platform == "win32":
        return windows_pid_alive(pid)
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def windows_pid_alive(pid: int) -> bool:
    """On Windows os.kill(pid, 0) terminates the process, so ask the kernel instead."""
    import ctypes
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        return bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259   # STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


# ---------------------------------------------------------------- tracks

def track_catalog() -> list[dict[str, Any]]:
    """Every official track with a resource pack in the mirror, with its Chinese name."""
    names: dict[str, str] = {}
    pattern = re.compile(r'^\s*"([^"]+)":\s*\["([^"]*)"')
    for line in TRACK_NAMES_FILE.read_text(encoding="utf-8").splitlines():
        match = pattern.match(line)
        if match:
            names[match.group(1)] = match.group(2)
    checks = read_json(TRACK_CHECKS_FILE, {})
    tracks = []
    for track_id, name in names.items():
        if not (MIRROR_DIR / f"track_{track_id}.rho").exists():
            continue
        check = checks.get(track_id)
        if track_id in CONFIRMED_TRACKS and check and check.get("ok"):
            trainable = "confirmed"
        elif check is None:
            trainable = "unchecked"
        else:
            trainable = "decoded" if check.get("ok") else "no"
        kind = "道具" if re.search(r"_I\d", track_id) else "竞速" if re.search(r"_R\d", track_id) else ""
        tracks.append({"id": track_id, "name": name, "kind": kind, "trainable": trainable,
                       "laps": (check or {}).get("laps"), "lapLength": (check or {}).get("lapLength"),
                       "issue": (check or {}).get("error")})
    tracks.sort(key=lambda t: (t["trainable"] != "confirmed", t["id"]))
    return tracks


def check_tracks(track_ids: list[str]) -> dict[str, Any]:
    """Run sim/check-track.ts for the given tracks and cache the results."""
    out = subprocess.run(
        ["node", "--no-warnings", "--import", "./src/physics/node-raw-test-hook.mjs", "--import", "tsx",
         str(KARTAI_DIR / "sim/check-track.ts"), *track_ids],
        cwd=CLIENT_DIR, capture_output=True, text=True, timeout=600,
    )
    checks = read_json(TRACK_CHECKS_FILE, {})
    obs_size = None
    for line in out.stdout.splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "obsSize" in row:
            obs_size = row["obsSize"]
        elif "track" in row:
            row["checked"] = datetime.now().isoformat(timespec="seconds")
            checks[row.pop("track")] = row
    write_json(TRACK_CHECKS_FILE, checks)
    if obs_size:
        settings = read_json(SETTINGS_FILE, {})
        settings["obsSize"] = obs_size
        write_json(SETTINGS_FILE, settings)
    return {k: checks.get(k) for k in track_ids}


# ---------------------------------------------------------------- runs

def run_summary(run_dir: Path) -> dict[str, Any] | None:
    config = read_json(run_dir / "config.json", None)
    status = read_json(run_dir / "status.json", {})
    if config is None and not status:
        return None
    rows = read_metrics(run_dir)
    finished = [r["eval"]["finishTimeMs"] for r in rows if r["eval"].get("finishTimeMs")]
    last = rows[-1] if rows else None
    # Runs from before status.json existed: treat a run with results as finished.
    state = status.get("state", "finished" if rows else "unknown")
    if state in ("starting", "running") and not pid_alive(status.get("pid")):
        state = "interrupted"
    best_row = min((r for r in rows if r["eval"].get("finishTimeMs")),
                   key=lambda r: r["eval"]["finishTimeMs"], default=None)
    config = config or {}
    # Runs from before the kart was configurable all used kart 373.
    kart_id = config.get("kartId", 373 if config else None)
    return {
        "name": run_dir.name,
        "track": config.get("track"),
        "kartId": kart_id,
        "kartName": kart_name(kart_id),
        "state": state,
        "error": status.get("error"),
        "started": status.get("started") or config.get("created"),
        "ended": status.get("ended"),
        "note": config.get("note", ""),
        "parent": (config.get("parent") or {}).get("model"),
        "hours": config.get("hours"),
        "elapsedSec": last["elapsedSec"] if last else 0,
        "rounds": len(rows),
        "timesteps": last["timesteps"] if last else 0,
        "simSpeedX": last.get("simSpeedX") if last else None,
        "bestMs": min(finished) if finished else None,
        "median10Ms": statistics.median(finished[-10:]) if finished else None,
        "evalFinishRate10": (sum(1 for r in rows[-10:] if r["eval"].get("finishTimeMs")) / min(10, len(rows)))
        if rows else None,
        "lastEval": last["eval"] if last else None,
        "shapingScale": last.get("shapingScale") if last else None,
        "annealGate": last.get("annealGate") if last else None,
        "bestEval": best_row["eval"] if best_row else None,
        "trainFinishRate": (last["train"].get("officialFinishRate") if last else None),
        "env": config.get("env"),
        "ppo": config.get("ppo"),
        "obsSize": config.get("obsSize"),
        "hasModel": (run_dir / "best.zip").exists(),
        "hasReplay": (run_dir / "replays/best.ksv").exists(),
    }


def read_metrics(run_dir: Path) -> list[dict[str, Any]]:
    rows = []
    try:
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    except FileNotFoundError:
        pass
    return rows


def all_runs() -> list[dict[str, Any]]:
    runs = []
    for run_dir in RUNS_DIR.iterdir():
        if run_dir.is_dir() and not run_dir.name.startswith("_"):
            summary = run_summary(run_dir)
            if summary:
                runs.append(summary)
    runs.sort(key=lambda r: r.get("started") or "", reverse=True)
    return runs


def running_job() -> dict[str, Any] | None:
    return next((r for r in all_runs() if r["state"] in ("starting", "running")), None)


def best_model_for(track: str, kart_id: int) -> dict[str, Any] | None:
    """The fastest finished model on this track and kart that still matches the current observation size."""
    obs_size = read_json(SETTINGS_FILE, {}).get("obsSize")
    candidates = [r for r in all_runs() if r["track"] == track and r["kartId"] == kart_id
                  and r["bestMs"] and r["hasModel"] and (obs_size is None or r["obsSize"] == obs_size)]
    return min(candidates, key=lambda r: r["bestMs"], default=None)


class JobRequest(BaseModel):
    track: str = "village_I04"
    kartId: int = DEFAULT_KART_ID
    mode: str = "custom"               # scratch | continue | custom
    hours: float = 1.0
    initFrom: str | None = None        # run name whose best.zip to continue from
    lr: float | None = None
    ent: float | None = None
    wallPenalty: float | None = None
    gaugeReward: float | None = None
    miniBoostReward: float | None = None
    officialStart: float | None = None
    # Skill shaping and practice starts (M3.6); None = train.py default (off)
    nitroReward: float | None = None
    gaugeLive: bool | None = None
    gaugeContext: bool | None = None
    straightDriftPenalty: float | None = None
    cornerDriftReward: float | None = None
    cornerStart: float | None = None
    practiceNitros: int | None = None
    practiceSpeed: float | None = None
    shapingAnneal: list[float] | None = None     # [start, end] as shares of the run time
    # Training optimisation (2026-11-30); None = train.py default
    wallEnd: float | None = None
    nitroCancelPenalty: float | None = None
    driftStartCost: float | None = None
    driftRepressCost: float | None = None
    driftWidthReward: float | None = None
    startDrill: float | None = None
    firstGaugeReward: float | None = None
    firstNitroReward: float | None = None
    cornerLeadIn: float | None = None
    entFinal: float | None = None
    seed: int | None = None
    workers: int | None = None
    note: str = ""


STEP_DEFAULTS = {
    # Step 1 uses train.py's defaults. Step 2 (continue from the best model)
    # keeps them and lowers every skill reward smoothly to 0 between 50% and
    # 90% of its time, so it ends on lap time alone (the user's choice,
    # 2026-11-30; it used to switch the gauge reward off at once).
    "scratch": {},
    "continue": {"shapingAnneal": [0.5, 0.9]},
    "custom": {},
}


def job_command(job: dict[str, Any]) -> list[str]:
    args = [sys.executable, str(KARTAI_DIR / "train/train.py"),
            "--name", job["name"], "--track", job["track"], "--hours", str(job["hours"]),
            "--kart-id", str(job.get("kartId", DEFAULT_KART_ID))]
    flags = {"lr": "--lr", "ent": "--ent", "wallPenalty": "--wall-penalty", "gaugeReward": "--gauge-reward",
             "miniBoostReward": "--mini-boost-reward", "officialStart": "--official-start",
             "nitroReward": "--nitro-reward", "cornerDriftReward": "--corner-drift-reward",
             "cornerStart": "--corner-start", "practiceNitros": "--practice-nitros",
             "practiceSpeed": "--practice-speed", "entFinal": "--ent-final",
             "straightDriftPenalty": "--straight-drift-penalty",
             "wallEnd": "--wall-end", "nitroCancelPenalty": "--nitro-cancel-penalty",
             "driftStartCost": "--drift-start-cost", "driftRepressCost": "--drift-repress-cost",
             "driftWidthReward": "--drift-width-reward", "startDrill": "--start-drill",
             "firstGaugeReward": "--first-gauge-reward",
             "firstNitroReward": "--first-nitro-reward",
             "cornerLeadIn": "--corner-lead-in", "cornerLeadOut": "--corner-lead-out",
             "slidePressLimit": "--slide-press-limit", "slideExtraPressPenalty": "--slide-extra-press-penalty",
             "seed": "--seed", "workers": "--workers"}
    for key, flag in flags.items():
        if job.get(key) is not None:
            args += [flag, str(job[key])]
    if job.get("gaugeLive") is False:
        args += ["--no-gauge-live"]
    if job.get("gaugeContext") is False:
        args += ["--no-gauge-context"]
    if job.get("shapingAnneal"):
        start, end = job["shapingAnneal"]
        args += ["--shaping-anneal", str(start), str(end)]
    if job.get("initFrom"):
        args += ["--init-from", str(RUNS_DIR / job["initFrom"] / "best.zip")]
    if job.get("note"):
        args += ["--note", job["note"]]
    return args


def start_job(job: dict[str, Any]) -> None:
    run_dir = RUNS_DIR / job["name"]
    run_dir.mkdir(exist_ok=True)
    write_json(run_dir / "job.json", job)
    log = open(run_dir / "log.txt", "ab")
    # The job is the venv's own Python running train.py, so this pid is the trainer's pid.
    process = subprocess.Popen(job_command(job), cwd=KARTAI_DIR, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True)
    PROCESSES[process.pid] = process
    # macOS: keep the machine from idle-sleeping while the job runs (closing the lid still sleeps it).
    if sys.platform == "darwin":
        PROCESSES_AUX.append(subprocess.Popen(["caffeinate", "-i", "-w", str(process.pid)]))
    # train.py rewrites status.json itself; mark it now so the queue never starts two jobs.
    write_json(run_dir / "status.json", {"state": "starting", "pid": process.pid,
                                         "started": datetime.now().isoformat(timespec="seconds")})


def scheduler() -> None:
    """Start the next queued job whenever nothing is running."""
    while True:
        try:
            reap_helpers()
            with lock:
                queue = read_json(QUEUE_FILE, [])
                busy = any(r["state"] in ("starting", "running") for r in all_runs())
                if not busy and queue:
                    job = queue.pop(0)
                    write_json(QUEUE_FILE, queue)
                    start_job(job)
        except Exception as error:  # keep the scheduler alive
            print("scheduler:", error, file=sys.stderr)
        time.sleep(3)


# ---------------------------------------------------------------- API

@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


def kartsim_web_up() -> bool:
    try:
        with urllib.request.urlopen(KARTSIM_WEB, timeout=0.5) as response:
            return response.status == 200
    except Exception:
        return False


@app.get("/api/state")
def state() -> dict[str, Any]:
    runs = all_runs()
    settings = read_json(SETTINGS_FILE, {})
    return {
        "tracks": track_catalog(),
        "runs": runs,
        "queue": read_json(QUEUE_FILE, []),
        "running": next((r["name"] for r in runs if r["state"] in ("starting", "running")), None),
        "myRecords": settings.get("myRecords", {}),
        "obsSize": settings.get("obsSize"),
        "defaultKart": {"id": DEFAULT_KART_ID, "name": kart_name(DEFAULT_KART_ID)},
        "kartsimWeb": kartsim_web_up(),
        "cpus": os.cpu_count(),
        "now": datetime.now().isoformat(timespec="seconds"),
    }


@app.get("/api/runs/{name}/metrics")
def metrics(name: str) -> list[dict[str, Any]]:
    run_dir = safe_run_dir(name)
    return [{"elapsedSec": r["elapsedSec"], "round": r["round"], "timesteps": r["timesteps"],
             "finishTimeMs": r["eval"].get("finishTimeMs"), "endReason": r["eval"].get("endReason"),
             "progress": r["eval"].get("progress"), "wallHits": r["eval"].get("wallHits"),
             "miniBoosts": r["eval"].get("miniBoosts"), "startBoost": r["eval"].get("startBoost"),
             "driftStarts": r["eval"].get("driftStarts"), "gaugeFills": r["eval"].get("gaugeFills"),
             "boostUses": r["eval"].get("boostUses"),
             "bestMs": r.get("bestMs"), "simSpeedX": r.get("simSpeedX"),
             "meanProgress": r["train"].get("meanProgress")} for r in read_metrics(run_dir)]


@app.get("/api/runs/{name}/log")
def log(name: str, lines: int = 80) -> dict[str, str]:
    path = safe_run_dir(name) / "log.txt"
    text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
    return {"log": "\n".join(text.splitlines()[-lines:])}


@app.get("/api/runs/{name}/replay")
def replay(name: str) -> FileResponse:
    path = safe_run_dir(name) / "replays/best.ksv"
    if not path.exists():
        raise HTTPException(404, "這個任務還沒有完賽的回放")
    return FileResponse(path, media_type="application/octet-stream", filename=f"{name}-best.ksv")


@app.post("/api/runs")
def create_job(request: JobRequest) -> dict[str, Any]:
    job = request.model_dump()
    job.update({k: v for k, v in STEP_DEFAULTS.get(request.mode, {}).items() if job.get(k) is None})
    if request.mode == "continue" and not job.get("initFrom"):
        best = best_model_for(request.track, request.kartId)
        if not best:
            raise HTTPException(400, f"這張地圖還沒有 {kart_name(request.kartId)} 完賽過的模型，請先跑第一步")
        job["initFrom"] = best["name"]
    if job.get("initFrom") and not (RUNS_DIR / job["initFrom"] / "best.zip").exists():
        raise HTTPException(400, f"{job['initFrom']} 沒有 best.zip")
    anneal = job.get("shapingAnneal")
    if anneal is not None and not (len(anneal) == 2 and 0 <= anneal[0] < anneal[1] <= 1):
        raise HTTPException(400, "技巧獎勵遞減要填兩個 0 到 1 的比例，前小後大，例如 0.5 0.9")
    if not 0.01 <= job["hours"] <= 24:
        raise HTTPException(400, "訓練時數要在 0.01 到 24 小時之間")
    if request.note and not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", request.note):
        raise HTTPException(400, "備註只能用英文字母和數字，並以字母開頭")
    step = {"scratch": "s1", "continue": "s2"}.get(request.mode, "custom")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    job["name"] = "-".join(p for p in [request.track, step, request.note, stamp] if p)
    job["queued"] = datetime.now().isoformat(timespec="seconds")
    with lock:
        queue = read_json(QUEUE_FILE, [])
        queue.append(job)
        write_json(QUEUE_FILE, queue)
    return {"name": job["name"], "position": len(queue)}


@app.post("/api/runs/{name}/stop")
def stop(name: str) -> dict[str, str]:
    with lock:
        queue = read_json(QUEUE_FILE, [])
        if any(j["name"] == name for j in queue):
            write_json(QUEUE_FILE, [j for j in queue if j["name"] != name])
            return {"result": "已從排隊中移除"}
    run_dir = safe_run_dir(name)
    (run_dir / "STOP").write_text(datetime.now().isoformat(timespec="seconds"))
    return {"result": "已要求停止，目前這一步結束後會存檔並停止"}


class RecordRequest(BaseModel):
    track: str
    ms: int | None


@app.post("/api/my-record")
def my_record(request: RecordRequest) -> dict[str, Any]:
    settings = read_json(SETTINGS_FILE, {})
    records = settings.setdefault("myRecords", {})
    if request.ms:
        records[request.track] = request.ms
    else:
        records.pop(request.track, None)
    write_json(SETTINGS_FILE, settings)
    return records


class CheckRequest(BaseModel):
    tracks: list[str]


@app.post("/api/tracks/check")
def tracks_check(request: CheckRequest) -> dict[str, Any]:
    if not request.tracks or len(request.tracks) > 400:
        raise HTTPException(400, "請指定 1 到 400 張地圖")
    return check_tracks(request.tracks)


def safe_run_dir(name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_.\-]+", name) or name.startswith("_"):
        raise HTTPException(400, "任務名稱不正確")
    run_dir = RUNS_DIR / name
    if not run_dir.is_dir():
        raise HTTPException(404, "找不到這個任務")
    return run_dir


if __name__ == "__main__":
    import uvicorn

    if not read_json(SETTINGS_FILE, {}).get("obsSize"):
        check_tracks(sorted(CONFIRMED_TRACKS))
    threading.Thread(target=scheduler, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("KARTAI_PORT", "8790")), log_level="warning")
