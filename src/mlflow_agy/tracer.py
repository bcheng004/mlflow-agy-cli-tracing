"""MLflow Trace builder for Antigravity (agy) CLI (mirroring @mlflow/codex)."""

from __future__ import annotations

import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Any

import mlflow
from mlflow.entities import SpanStatus, SpanStatusCode, SpanType
from mlflow.tracing.constant import SpanAttributeKey, TraceMetadataKey
from mlflow.tracing.trace_manager import InMemoryTraceManager

from mlflow_agy.config import TracingConfig, parse_trace_location
from mlflow_agy.parser import (
    ConversationTurn,
    LlmStep,
    ToolExecution,
    load_transcript_steps,
    parse_effort_from_model_string,
    parse_turns,
)
from mlflow_agy.state import ConversationStateStore

logger = logging.getLogger(__name__)

MAX_PREVIEW_LENGTH = 1000
MAX_CONTEXT_MESSAGES = 30


def _get_current_user() -> str:
    return (
        os.environ.get("MLFLOW_AGY_USER")
        or os.environ.get("USER")
        or os.environ.get("USERNAME")
        or ""
    )


def infer_model_provider(model: str | None) -> str:
    """Infer model provider name for MLflow span metadata."""
    if not model:
        return "unknown"
    lower = model.lower()
    if "gemini" in lower or "palm" in lower:
        return "google"
    if "claude" in lower:
        return "anthropic"
    if any(prefix in lower for prefix in ("gpt-", "o1", "o3", "o4")):
        return "openai"
    if "deepseek" in lower:
        return "deepseek"
    if "llama" in lower:
        return "meta"
    return "unknown"


def detect_harness(transcript_path: Path | None) -> str:
    """Infer the Antigravity harness name from the transcript path."""
    if transcript_path is not None:
        parts = set(transcript_path.parts)
        if "antigravity-cli" in parts:
            return "antigravity-cli"
        if "antigravity-ide" in parts:
            return "antigravity-ide"
        if "antigravity" in parts:
            return "antigravity"
    return "antigravity-cli"


def _read_effort_from_agy_settings(harness: str) -> str | None:
    """Fallback lookup for effort level in ~/.gemini/<harness>/settings.json."""
    settings_path = Path.home() / ".gemini" / harness / "settings.json"
    if not settings_path.exists():
        return None
    try:
        with open(settings_path, encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            return None
        if isinstance(data.get("effort"), str) and data["effort"].strip():
            return data["effort"].strip().lower()
        if isinstance(data.get("model"), str):
            return parse_effort_from_model_string(data["model"])
    except (OSError, json.JSONDecodeError):
        return None
    return None


def get_git_metadata(cwd: str | None) -> dict[str, str]:
    """Collect standard ``mlflow.source.git.*`` metadata when running inside a git repo.

    Mirrors ``@mlflow/codex`` git provenance tracking.
    """
    if not cwd or not Path(cwd).exists():
        return {}

    def _run_git(*args: str) -> str | None:
        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if proc.returncode == 0:
                val = proc.stdout.strip()
                return val or None
        except (OSError, subprocess.SubprocessError):
            pass
        return None

    metadata: dict[str, str] = {}
    if repo_url := _run_git("config", "--get", "remote.origin.url"):
        metadata["mlflow.source.git.repoURL"] = repo_url
    if commit := _run_git("rev-parse", "HEAD"):
        metadata["mlflow.source.git.commit"] = commit
    if branch := _run_git("rev-parse", "--abbrev-ref", "HEAD"):
        metadata["mlflow.source.git.branch"] = branch
    return metadata


def configure_mlflow(config: TracingConfig) -> str | None:
    """Configure MLflow tracking URI, experiment, and optional UC trace destination.

    Returns the resolved experiment ID if available.
    """
    tracking_uri = config.effective_tracking_uri()
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    experiment_id: str | None = None
    if config.experiment_id:
        experiment = mlflow.set_experiment(experiment_id=config.experiment_id)
        experiment_id = experiment.experiment_id
    elif config.experiment_name:
        experiment = mlflow.set_experiment(experiment_name=config.experiment_name)
        experiment_id = experiment.experiment_id

    if config.trace_location:
        uc_loc = parse_trace_location(config.trace_location)
        if uc_loc is None:
            raise ValueError(
                "MLFLOW_TRACE_LOCATION must be in 'catalog.schema.table_prefix' format, "
                f"got '{config.trace_location}'"
            )
        from mlflow.entities.trace_location import UnityCatalogLocation

        mlflow.tracing.set_destination(
            UnityCatalogLocation(
                catalog_name=uc_loc.catalog_name,
                schema_name=uc_loc.schema_name,
                table_prefix=uc_loc.table_prefix,
            )
        )

    return experiment_id


def _build_llm_output(llm_step: LlmStep) -> dict[str, Any]:
    """Build an OpenAI-compatible assistant response payload for MLflow Chat UI."""
    message: dict[str, Any] = {
        "role": "assistant",
        "content": llm_step.content or "",
    }
    if llm_step.thinking:
        message["reasoning_content"] = llm_step.thinking
    if llm_step.tool_calls:
        message["tool_calls"] = [
            {
                "id": tc["id"],
                "type": "function",
                "function": {
                    "name": tc["name"],
                    "arguments": json.dumps(tc["args"]),
                },
            }
            for tc in llm_step.tool_calls
        ]
    return {
        "model": llm_step.model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if llm_step.tool_calls else "stop",
            }
        ],
    }


def _record_tool_span(parent_span: Any, tool: ToolExecution) -> None:
    """Create and end a TOOL child span under ``parent_span`` (mirroring @mlflow/codex)."""
    attributes: dict[str, Any] = {
        "tool_name": tool.name,
        "tool_id": tool.call_id,
        "agy.status": tool.status,
    }
    if tool.step_index is not None:
        attributes["agy.step_index"] = tool.step_index
    if tool.exit_code is not None:
        attributes["exit_code"] = tool.exit_code

    tool_span = mlflow.start_span_no_context(
        name=f"tool_{tool.name}",
        parent_span=parent_span,
        span_type=SpanType.TOOL,
        inputs=tool.args,
        attributes=attributes,
        start_time_ns=tool.start_time_ns,
    )
    if tool.failed:
        description = (
            tool.error[:500]
            if tool.error
            else (
                f"Tool call failed (exit code {tool.exit_code})"
                if tool.exit_code is not None
                else "Tool call failed"
            )
        )
        tool_span.set_status(SpanStatus(SpanStatusCode.ERROR, description=description))
        outputs: dict[str, Any] = {"result": tool.output}
        if tool.error:
            outputs["error"] = tool.error
        tool_span.set_outputs(outputs)
    else:
        tool_span.set_outputs({"result": tool.output})

    end_ns = tool.end_time_ns
    if end_ns is not None and tool.start_time_ns is not None and end_ns < tool.start_time_ns:
        end_ns = tool.start_time_ns
    tool_span.end(end_time_ns=end_ns)


def _record_llm_span(parent_span: Any, llm_step: LlmStep) -> None:
    """Create and end an LLM child span (``llm_call``) and its subsequent TOOL spans."""
    messages = llm_step.context_messages[-MAX_CONTEXT_MESSAGES:]
    attributes: dict[str, Any] = {
        "model": llm_step.model,
        SpanAttributeKey.MODEL: llm_step.model,
        SpanAttributeKey.MODEL_PROVIDER: infer_model_provider(llm_step.model),
        SpanAttributeKey.MESSAGE_FORMAT: "openai",
        "agy.step_index": llm_step.step_index,
    }
    if llm_step.usage.has_data():
        attributes[SpanAttributeKey.CHAT_USAGE] = llm_step.usage.to_mlflow_dict()
    if llm_step.thinking:
        attributes["agy.thinking"] = llm_step.thinking[:4000]

    llm_span = mlflow.start_span_no_context(
        name="llm_call",
        parent_span=parent_span,
        span_type=SpanType.LLM,
        inputs={
            "model": llm_step.model,
            "messages": messages,
        },
        attributes=attributes,
        start_time_ns=llm_step.start_time_ns,
    )
    llm_span.set_outputs(_build_llm_output(llm_step))

    end_ns = llm_step.end_time_ns
    if end_ns is not None and llm_step.start_time_ns is not None and end_ns < llm_step.start_time_ns:
        end_ns = llm_step.start_time_ns
    llm_span.end(end_time_ns=end_ns)

    for tool in llm_step.tool_executions:
        _record_tool_span(parent_span, tool)


def log_turn_trace(
    turn: ConversationTurn,
    conversation_id: str,
    cwd: str | None = None,
    termination_reason: str | None = None,
    harness: str = "antigravity-cli",
    hook_model_name: str | None = None,
    extra_metadata: dict[str, str] | None = None,
) -> str:
    """Emit one MLflow Trace for a single ``ConversationTurn`` and return its trace_id.

    Follows ``@mlflow/codex`` conventions:
    - Root AGENT span ``agy_conversation`` with raw string prompt inputs and response outputs
      so MLflow Session View renders clean User/Assistant turns.
    - OpenTelemetry ``service.name = "agy"`` attribute on the root span.
    - Child ``llm_call`` (LLM) and ``tool_<name>`` (TOOL) spans with OpenAI chat format.
    - Trace tags for ``model``, ``effort``, and ``harness`` for easy filtering in MLflow UI.
    - ``mlflow.trace.session``, ``mlflow.trace.user``, and ``mlflow.source.git.*`` metadata.
    """
    primary_model = turn.primary_model or hook_model_name or "unknown"
    effort_level = (
        turn.effort_level
        or parse_effort_from_model_string(hook_model_name)
        or _read_effort_from_agy_settings(harness)
        or "unknown"
    )
    total_tools = sum(len(llm.tool_executions) for llm in turn.llm_steps)

    root_attributes: dict[str, Any] = {
        "model": primary_model,
        "service.name": "agy",
        "agy.harness": harness,
        "agy.effort": effort_level,
        "agy.conversation_id": conversation_id,
        "agy.turn_index": turn.turn_index,
        "agy.start_step_index": turn.start_step_index,
        "agy.end_step_index": turn.end_step_index,
        "agy.llm_calls": len(turn.llm_steps),
        "agy.tool_calls": total_tools,
        "agy.is_continuation": turn.is_continuation,
    }
    if turn.model_display_name:
        root_attributes["agy.model_display_name"] = turn.model_display_name
    if termination_reason:
        root_attributes["agy.termination_reason"] = termination_reason

    # Pass user prompt as a raw string (matching @mlflow/codex) so MLflow
    # renders the request preview and Session View cleanly.
    parent_span = mlflow.start_span_no_context(
        name="agy_conversation",
        span_type=SpanType.AGENT,
        inputs=turn.user_prompt,
        attributes=root_attributes,
        start_time_ns=turn.start_time_ns,
    )

    for llm_step in turn.llm_steps:
        _record_llm_span(parent_span, llm_step)

    for err in turn.errors:
        err_span = mlflow.start_span_no_context(
            name="agy_error",
            parent_span=parent_span,
            span_type=SpanType.UNKNOWN,
            inputs={"step_index": err.step_index},
            attributes={"agy.step_index": err.step_index},
            start_time_ns=err.created_at_ns,
        )
        err_span.set_status(SpanStatus(SpanStatusCode.ERROR, description=err.error[:500]))
        err_span.set_outputs({"error": err.error})
        err_span.end(end_time_ns=err.created_at_ns)

    trace_id = parent_span.trace_id
    git_meta = get_git_metadata(cwd)
    try:
        with InMemoryTraceManager.get_instance().get_trace(trace_id) as in_memory_trace:
            if turn.user_prompt:
                in_memory_trace.info.request_preview = turn.user_prompt[:MAX_PREVIEW_LENGTH]
            if turn.final_response:
                in_memory_trace.info.response_preview = turn.final_response[:MAX_PREVIEW_LENGTH]

            in_memory_trace.info.tags.update(
                {
                    "model": primary_model,
                    "effort": effort_level,
                    "harness": harness,
                }
            )

            metadata: dict[str, str] = {
                TraceMetadataKey.TRACE_SESSION: conversation_id,
                TraceMetadataKey.TRACE_USER: _get_current_user(),
                "agy.source": harness,
                "agy.harness": harness,
                "agy.turn_index": str(turn.turn_index),
                "agy.model": primary_model,
                "agy.effort": effort_level,
                **git_meta,
            }
            if turn.model_display_name:
                metadata["agy.model_display_name"] = turn.model_display_name
            if cwd:
                metadata["mlflow.trace.working_directory"] = cwd
            if termination_reason:
                metadata["agy.termination_reason"] = termination_reason
            if extra_metadata:
                metadata.update({k: str(v) for k, v in extra_metadata.items() if v is not None})

            in_memory_trace.info.trace_metadata = {
                **in_memory_trace.info.trace_metadata,
                **metadata,
            }
    except Exception as exc:
        logger.warning("Failed to populate trace metadata/previews for %s: %s", trace_id, exc)

    has_fatal_error = bool(turn.errors) and not turn.final_response
    if has_fatal_error:
        parent_span.set_status(
            SpanStatus(SpanStatusCode.ERROR, description=turn.errors[-1].error[:500])
        )

    # Pass assistant response as a raw string (matching @mlflow/codex) so MLflow
    # Session View displays the conversation cleanly.
    response_text = turn.final_response or (turn.errors[-1].error if has_fatal_error else "")
    parent_span.set_outputs(response_text)

    end_ns = turn.end_time_ns
    if end_ns is not None and turn.start_time_ns is not None and end_ns < turn.start_time_ns:
        end_ns = turn.start_time_ns
    parent_span.end(end_time_ns=end_ns)

    return trace_id


def export_transcript(
    transcript_path: Path,
    conversation_id: str,
    config: TracingConfig,
    state_store: ConversationStateStore | None = None,
    cwd: str | None = None,
    termination_reason: str | None = None,
    hook_model_name: str | None = None,
    stop_time_ns: int | None = None,
    force: bool = False,
    dry_run: bool = False,
) -> list[str]:
    """Parse any untraced turns in ``transcript_path`` and log them to MLflow.

    Returns the list of created MLflow trace IDs (or dry-run descriptions).
    """
    store = state_store or ConversationStateStore()
    harness = detect_harness(transcript_path)

    with store.lock(conversation_id):
        steps = load_transcript_steps(transcript_path)
        if not steps:
            logger.debug("No steps found in transcript %s", transcript_path)
            return []

        after_step = -1 if force else store.get_last_step_index(conversation_id)
        turns = parse_turns(
            steps,
            after_step_index=after_step,
            stop_time_ns=stop_time_ns,
        )
        if not turns:
            logger.debug(
                "No new turns to trace for %s (after_step=%s)", conversation_id, after_step
            )
            return []

        if dry_run:
            return [
                f"dry-run:turn-{t.turn_index}:steps-{t.start_step_index}-{t.end_step_index}"
                for t in turns
            ]

        configure_mlflow(config)
        created_trace_ids: list[str] = []
        last_traced_step = after_step

        for idx, turn in enumerate(turns):
            turn_term_reason = termination_reason if idx == len(turns) - 1 else None
            trace_id = log_turn_trace(
                turn=turn,
                conversation_id=conversation_id,
                cwd=cwd,
                termination_reason=turn_term_reason,
                harness=harness,
                hook_model_name=hook_model_name,
            )
            created_trace_ids.append(trace_id)
            last_traced_step = max(last_traced_step, turn.end_step_index)

        try:
            mlflow.flush_trace_async_logging()
        except Exception as exc:
            logger.debug("flush_trace_async_logging failed: %s", exc)

        store.update_checkpoint(
            conversation_id=conversation_id,
            last_step_index=last_traced_step,
            trace_ids=created_trace_ids,
        )
        logger.info(
            "Exported %d trace(s) for conversation %s up to step %d: %s",
            len(created_trace_ids),
            conversation_id,
            last_traced_step,
            created_trace_ids,
        )
        return created_trace_ids
