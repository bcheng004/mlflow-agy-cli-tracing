"""Antigravity (agy) CLI Stop hook handler and detached export worker."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, TextIO

from mlflow_agy.config import get_default_brain_dir, get_state_dir, resolve_config
from mlflow_agy.state import ConversationStateStore
from mlflow_agy.tracer import export_transcript


def configure_hook_logging(state_dir: Path | None = None) -> logging.Logger:
    """Configure file logging for hook and background worker runs."""
    target_dir = state_dir or get_state_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    log_path = target_dir / "mlflow-agy.log"

    root_logger = logging.getLogger("mlflow_agy")
    root_logger.setLevel(logging.INFO)
    if not any(
        isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_path
        for h in root_logger.handlers
    ):
        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        root_logger.addHandler(handler)
    root_logger.propagate = False
    return root_logger


def resolve_transcript_path(payload: dict[str, Any]) -> Path | None:
    """Resolve the transcript.jsonl path from a Stop hook payload."""
    raw_path = payload.get("transcriptPath")
    if isinstance(raw_path, str) and raw_path.strip():
        candidate = Path(raw_path).expanduser()
        if candidate.exists():
            return candidate

    conv_id = payload.get("conversationId")
    if isinstance(conv_id, str) and conv_id.strip():
        fallback = get_default_brain_dir() / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
        if fallback.exists():
            return fallback

    return None


def process_hook_payload(
    payload: dict[str, Any],
    state_dir: Path | None = None,
) -> list[str]:
    """Synchronously process a Stop hook payload and export untraced turns to MLflow."""
    log = configure_hook_logging(state_dir)

    conversation_id = str(payload.get("conversationId") or "").strip()
    if not conversation_id:
        log.warning("Stop hook payload missing conversationId; skipping.")
        return []

    cwd_str = payload.get("cwd")
    if not cwd_str:
        ws_paths = payload.get("workspacePaths")
        if isinstance(ws_paths, list) and ws_paths:
            cwd_str = ws_paths[0]
    cwd_path = Path(cwd_str) if isinstance(cwd_str, str) and cwd_str else None

    config = resolve_config(cwd=cwd_path)
    if not config.enabled:
        log.info("Tracing disabled in config for conversation %s; skipping.", conversation_id)
        return []

    transcript_path = resolve_transcript_path(payload)
    if transcript_path is None:
        log.warning(
            "Transcript file not found for conversation %s (payload transcriptPath=%r).",
            conversation_id,
            payload.get("transcriptPath"),
        )
        return []

    store = ConversationStateStore(state_dir=state_dir)
    termination_reason = payload.get("terminationReason")
    hook_model_name = payload.get("modelName")
    stop_time_ns = payload.get("_stopTimeNs")
    return export_transcript(
        transcript_path=transcript_path,
        conversation_id=conversation_id,
        config=config,
        state_store=store,
        cwd=cwd_str,
        termination_reason=str(termination_reason) if termination_reason else None,
        hook_model_name=str(hook_model_name) if hook_model_name else None,
        stop_time_ns=int(stop_time_ns) if isinstance(stop_time_ns, int) else None,
    )


def spawn_background_worker(payload: dict[str, Any], state_dir: Path | None = None) -> Path:
    """Persist hook payload to a job file and spawn a detached export worker."""
    target_dir = state_dir or get_state_dir()
    jobs_dir = target_dir / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)

    job_file = jobs_dir / f"job-{uuid.uuid4().hex}.json"
    with open(job_file, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)

    cmd = [sys.executable, "-m", "mlflow_agy.cli", "worker", "--payload-file", str(job_file)]
    subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )
    return job_file


def run_stop_hook(
    sync: bool = False,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    state_dir: Path | None = None,
) -> dict[str, str]:
    """Entrypoint executed by Antigravity CLI on the Stop lifecycle event.

    Always prints a valid Stop hook JSON response (``{"decision": "allow"}``) to
    stdout and swallows errors into the log file so the agent loop is never disrupted.
    """
    log = configure_hook_logging(state_dir)
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout
    response = {"decision": "allow"}

    try:
        raw_input = in_stream.read()
        if not raw_input or not raw_input.strip():
            log.debug("Empty stdin received by stop-hook; exiting cleanly.")
        else:
            payload = json.loads(raw_input)
            if not isinstance(payload, dict):
                log.warning("Stop hook payload is not a JSON object; skipping.")
            else:
                payload.setdefault("_stopTimeNs", time.time_ns())
                cwd_str = payload.get("cwd")
                cwd_path = Path(cwd_str) if isinstance(cwd_str, str) and cwd_str else None
                config = resolve_config(cwd=cwd_path)

                if not config.enabled:
                    log.info("Tracing disabled; skipping stop-hook export.")
                elif sync or config.sync:
                    process_hook_payload(payload, state_dir=state_dir)
                else:
                    job_file = spawn_background_worker(payload, state_dir=state_dir)
                    log.info(
                        "Dispatched background trace export worker (%s) for conversation %s",
                        job_file.name,
                        payload.get("conversationId"),
                    )
    except Exception as exc:
        log.error("Unhandled error in stop-hook: %s", exc, exc_info=True)

    out_stream.write(json.dumps(response) + "\n")
    out_stream.flush()
    return response


def run_worker(payload_file: Path, state_dir: Path | None = None) -> list[str]:
    """Execute a background export job from a serialized hook payload file."""
    log = configure_hook_logging(state_dir)
    try:
        with open(payload_file, encoding="utf-8") as fh:
            payload = json.load(fh)
        if not isinstance(payload, dict):
            log.warning("Worker job file %s did not contain a JSON object.", payload_file)
            return []
        return process_hook_payload(payload, state_dir=state_dir)
    except Exception as exc:
        log.error("Background worker failed for %s: %s", payload_file, exc, exc_info=True)
        return []
    finally:
        try:
            payload_file.unlink(missing_ok=True)
        except OSError:
            pass
