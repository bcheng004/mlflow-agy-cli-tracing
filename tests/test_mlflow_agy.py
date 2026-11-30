"""Unit and integration tests for mlflow-agy-cli-tracing."""

from __future__ import annotations

import io
import json
from pathlib import Path

import mlflow
from mlflow.entities import SpanStatusCode, SpanType
from mlflow.tracing.constant import SpanAttributeKey, TraceMetadataKey

from mlflow_agy.config import (
    HOOK_NAME,
    TracingConfig,
    disable_stop_hook,
    get_hook_status,
    install_stop_hook,
    parse_trace_location,
    resolve_config,
    save_tracing_config,
)
from mlflow_agy.hook import run_stop_hook
from mlflow_agy.parser import (
    decode_tool_args,
    extract_exit_code,
    extract_model_and_effort,
    extract_tool_timestamps,
    extract_user_prompt,
    load_transcript_steps,
    parse_effort_from_model_string,
    parse_iso_to_ns,
    parse_turns,
)
from mlflow_agy.state import ConversationStateStore
from mlflow_agy.tracer import detect_harness, export_transcript


def _write_jsonl(path: Path, records: list[dict]) -> Path:
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
    return path


def _sample_multi_turn_steps() -> list[dict]:
    return [
        {
            "step_index": 0,
            "source": "USER_EXPLICIT",
            "type": "USER_INPUT",
            "status": "DONE",
            "created_at": "2026-11-30T16:27:04Z",
            "content": (
                "<USER_REQUEST>\ncheck git status\n</USER_REQUEST>\n"
                "<ADDITIONAL_METADATA>\nnow\n</ADDITIONAL_METADATA>\n"
                "<USER_SETTINGS_CHANGE>\n"
                "The user changed setting `Model Selection` from None to Gemini 4 Neon (High).\n"
                "</USER_SETTINGS_CHANGE>"
            ),
        },
        {
            "step_index": 1,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "created_at": "2026-11-30T16:27:04Z",
            "model": "gemini-4-neon",
            "input_tokens": 1000,
            "cache_read_tokens": 500,
            "output_tokens": 120,
            "thinking": "Let me run git status.",
            "tool_calls": [
                {
                    "name": "run_command",
                    "args": {
                        "CommandLine": '"git status"',
                        "WaitMsBeforeAsync": "5000",
                    },
                }
            ],
        },
        {
            "step_index": 2,
            "source": "MODEL",
            "type": "GENERIC",
            "status": "DONE",
            "created_at": "2026-11-30T16:27:07Z",
            "content": (
                "Created At: 2026-11-30T16:27:07Z\n"
                "Completed At: 2026-11-30T16:27:09Z\n"
                "Command exited with code 0.\n\nOn branch main"
            ),
        },
        {
            "step_index": 3,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "created_at": "2026-11-30T16:27:09Z",
            "model": "gemini-4-neon",
            "input_tokens": 200,
            "cache_read_tokens": 1400,
            "output_tokens": 50,
            "content": "You are on branch main with a clean working tree.",
        },
        {
            "step_index": 4,
            "source": "USER_EXPLICIT",
            "type": "USER_INPUT",
            "status": "DONE",
            "created_at": "2026-11-30T16:28:00Z",
            "content": "<USER_REQUEST>\nrun failing test\n</USER_REQUEST>",
        },
        {
            "step_index": 5,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "created_at": "2026-11-30T16:28:00Z",
            "model": "gemini-4-neon",
            "input_tokens": 300,
            "cache_read_tokens": 1500,
            "output_tokens": 80,
            "tool_calls": [
                {
                    "name": "run_command",
                    "args": {"CommandLine": '"pytest"'},
                }
            ],
        },
        {
            "step_index": 6,
            "source": "MODEL",
            "type": "GENERIC",
            "status": "DONE",
            "created_at": "2026-11-30T16:28:02Z",
            "content": (
                "Created At: 2026-11-30T16:28:02Z\n"
                "Completed At: 2026-11-30T16:28:05Z\n"
                "Command exited with code 1.\n\n1 failed"
            ),
        },
        {
            "step_index": 7,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "created_at": "2026-11-30T16:28:05Z",
            "model": "gemini-4-neon",
            "input_tokens": 250,
            "cache_read_tokens": 1700,
            "output_tokens": 60,
            "content": "One test failed with exit code 1.",
        },
    ]


def test_extract_user_prompt() -> None:
    raw = "<USER_REQUEST>\nhello world\n</USER_REQUEST>\n<ADDITIONAL_METADATA>meta</ADDITIONAL_METADATA>"
    assert extract_user_prompt(raw) == "hello world"
    assert extract_user_prompt("plain prompt") == "plain prompt"


def test_decode_tool_args() -> None:
    decoded = decode_tool_args(
        {
            "CommandLine": '"ls -la"',
            "WaitMsBeforeAsync": "5000",
            "steps": '[{"title":"a","status":"done"}]',
            "raw": "not-json",
        }
    )
    assert decoded["CommandLine"] == "ls -la"
    assert decoded["WaitMsBeforeAsync"] == 5000
    assert decoded["steps"] == [{"title": "a", "status": "done"}]
    assert decoded["raw"] == "not-json"


def test_extract_tool_timestamps_and_exit_code() -> None:
    body = (
        "Created At: 2026-11-30T10:27:10-06:00\n"
        "Completed At: 2026-11-30T10:27:17-06:00\n"
        "Created At: 2026-11-30T10:27:10-06:00\n"
        "Completed At: 2026-11-30T10:27:17-06:00\n"
        "Command exited with code 127.\nnot found"
    )
    start_ns, end_ns, cleaned = extract_tool_timestamps(body)
    assert start_ns == parse_iso_to_ns("2026-11-30T10:27:10-06:00")
    assert end_ns == parse_iso_to_ns("2026-11-30T10:27:17-06:00")
    assert cleaned.startswith("Command exited with code 127.")
    assert extract_exit_code(cleaned) == 127


def test_parse_turns_and_incremental_checkpointing() -> None:
    steps = _sample_multi_turn_steps()
    turns = parse_turns(steps)
    assert len(turns) == 2

    t1, t2 = turns
    assert t1.turn_index == 1
    assert t1.user_prompt == "check git status"
    assert t1.final_response == "You are on branch main with a clean working tree."
    assert len(t1.llm_steps) == 2
    assert len(t1.llm_steps[0].tool_executions) == 1
    assert t1.llm_steps[0].tool_executions[0].name == "run_command"
    assert t1.llm_steps[0].tool_executions[0].args["CommandLine"] == "git status"
    assert t1.llm_steps[0].tool_executions[0].failed is False
    # Token usage includes non-cached + cached in input_tokens
    assert t1.llm_steps[0].usage.input_tokens == 1500
    assert t1.llm_steps[0].usage.cache_read_input_tokens == 500
    assert t1.llm_steps[0].usage.output_tokens == 120
    assert t1.total_usage.input_tokens == 3100
    assert t1.total_usage.output_tokens == 170
    assert t1.total_usage.total_tokens == 3270

    # Turn 2 has non-zero exit code -> marked failed
    assert t2.turn_index == 2
    assert t2.llm_steps[0].tool_executions[0].exit_code == 1
    assert t2.llm_steps[0].tool_executions[0].failed is True

    # Incremental parsing after step 3 returns only Turn 2
    inc_turns = parse_turns(steps, after_step_index=3)
    assert len(inc_turns) == 1
    assert inc_turns[0].turn_index == 2

    # Incremental parsing after step 7 returns empty
    assert parse_turns(steps, after_step_index=7) == []


def test_parse_trace_location() -> None:
    loc = parse_trace_location("main.observability.agy")
    assert loc is not None
    assert loc.catalog_name == "main"
    assert loc.schema_name == "observability"
    assert loc.table_prefix == "agy"
    assert parse_trace_location("invalid.onlytwo") is None
    assert parse_trace_location("") is None


def test_hooks_install_preserves_other_hooks_and_disables_cleanly(tmp_path: Path) -> None:
    config_dir = tmp_path / ".agents"
    config_dir.mkdir()
    hooks_path = config_dir / "hooks.json"
    hooks_path.write_text(json.dumps({"other-hook": {"enabled": True, "Stop": []}}))

    install_stop_hook(config_dir, command='"/venv/bin/mlflow-agy" stop-hook')
    save_tracing_config(
        config_dir,
        TracingConfig(
            enabled=True,
            tracking_uri="databricks://fevm-workshop-guy",
            experiment_name="/Users/test/agy",
        ),
    )

    hooks = json.loads(hooks_path.read_text())
    assert "other-hook" in hooks
    assert HOOK_NAME in hooks
    status = get_hook_status(config_dir)
    assert status["enabled"] is True
    assert status["tracking_uri"] == "databricks://fevm-workshop-guy"

    assert disable_stop_hook(config_dir) is True
    hooks_after = json.loads(hooks_path.read_text())
    assert "other-hook" in hooks_after
    assert HOOK_NAME not in hooks_after
    assert get_hook_status(config_dir)["enabled"] is False


def test_export_transcript_logs_mlflow_traces_and_respects_checkpoints(
    tmp_path: Path, monkeypatch
) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    transcript_path = _write_jsonl(tmp_path / "transcript.jsonl", _sample_multi_turn_steps())
    state_dir = tmp_path / "state"
    store = ConversationStateStore(state_dir=state_dir)
    config = TracingConfig(
        enabled=True,
        tracking_uri=tracking_uri,
        experiment_name="test-agy-tracing",
    )

    conv_id = "conv-test-1234"
    trace_ids = export_transcript(
        transcript_path=transcript_path,
        conversation_id=conv_id,
        config=config,
        state_store=store,
        cwd=str(tmp_path),
        termination_reason="NO_TOOL_CALL",
    )
    assert len(trace_ids) == 2

    # Second run with no new steps should be a no-op
    second_run = export_transcript(
        transcript_path=transcript_path,
        conversation_id=conv_id,
        config=config,
        state_store=store,
    )
    assert second_run == []

    # Verify traces & spans in MLflow
    mlflow.set_tracking_uri(tracking_uri)
    t1 = mlflow.get_trace(trace_ids[0])
    assert t1.info.trace_metadata[TraceMetadataKey.TRACE_SESSION] == conv_id
    assert t1.info.tags["model"] == "gemini-4-neon"
    assert t1.info.tags["effort"] == "high"
    assert t1.info.tags["harness"] == "antigravity-cli"
    spans1 = t1.data.spans
    root1 = next(s for s in spans1 if s.parent_id is None)
    assert root1.name == "agy_conversation"
    assert root1.span_type == SpanType.AGENT
    assert root1.inputs == "check git status"
    assert root1.outputs == "You are on branch main with a clean working tree."
    assert root1.attributes["service.name"] == "agy"
    assert root1.attributes["agy.effort"] == "high"
    assert root1.attributes["agy.harness"] == "antigravity-cli"

    llm_spans = [s for s in spans1 if s.span_type == SpanType.LLM]
    tool_spans = [s for s in spans1 if s.span_type == SpanType.TOOL]
    assert len(llm_spans) == 2
    assert len(tool_spans) == 1
    assert llm_spans[0].name == "llm_call"
    assert llm_spans[0].attributes[SpanAttributeKey.CHAT_USAGE]["input_tokens"] == 1500
    assert tool_spans[0].name == "tool_run_command"

    # Verify Turn 2 inherits effort="high" from Turn 1 and marks failed tool span as ERROR
    t2 = mlflow.get_trace(trace_ids[1])
    assert t2.info.tags["model"] == "gemini-4-neon"
    assert t2.info.tags["effort"] == "high"
    assert t2.info.tags["harness"] == "antigravity-cli"
    tool2 = next(s for s in t2.data.spans if s.span_type == SpanType.TOOL)
    assert tool2.status.status_code == SpanStatusCode.ERROR


def test_extract_model_effort_and_harness_detection() -> None:
    raw = (
        "<USER_REQUEST>hi</USER_REQUEST>\n"
        "<USER_SETTINGS_CHANGE>\n"
        "The user changed setting `Model Selection` from Gemini 4 Argon (Medium) "
        "to Gemini 4 Neon (High). No need to comment.\n"
        "</USER_SETTINGS_CHANGE>"
    )
    display, effort = extract_model_and_effort(raw)
    assert display == "Gemini 4 Neon (High)"
    assert effort == "high"
    assert parse_effort_from_model_string("Gemini 4 Argon (Medium)") == "medium"
    assert detect_harness(Path("/Users/x/.gemini/antigravity-cli/brain/123/transcript.jsonl")) == "antigravity-cli"
    assert detect_harness(Path("/Users/x/.gemini/antigravity-ide/brain/123/transcript.jsonl")) == "antigravity-ide"
    assert detect_harness(Path("/Users/x/.gemini/antigravity/brain/123/transcript.jsonl")) == "antigravity"


def test_stop_hook_sync_end_to_end(tmp_path: Path, monkeypatch) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'hook_mlflow.db'}"
    workspace = tmp_path / "repo"
    (workspace / ".agents").mkdir(parents=True)
    save_tracing_config(
        workspace / ".agents",
        TracingConfig(
            enabled=True,
            tracking_uri=tracking_uri,
            experiment_name="hook-test",
        ),
    )
    transcript_path = _write_jsonl(tmp_path / "transcript.jsonl", _sample_multi_turn_steps()[:4])
    payload = {
        "conversationId": "conv-hook-001",
        "transcriptPath": str(transcript_path),
        "cwd": str(workspace),
        "terminationReason": "NO_TOOL_CALL",
        "fullyIdle": True,
    }

    # Ensure env vars don't override workspace config
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_EXPERIMENT_ID", raising=False)
    monkeypatch.delenv("MLFLOW_EXPERIMENT_NAME", raising=False)

    stdout = io.StringIO()
    resp = run_stop_hook(
        sync=True,
        stdin=io.StringIO(json.dumps(payload)),
        stdout=stdout,
        state_dir=tmp_path / "state",
    )
    assert resp == {"decision": "allow"}
    assert json.loads(stdout.getvalue()) == {"decision": "allow"}

    mlflow.set_tracking_uri(tracking_uri)
    exp = mlflow.get_experiment_by_name("hook-test")
    assert exp is not None
    traces = mlflow.search_traces(experiment_ids=[exp.experiment_id])
    assert len(traces) == 1
