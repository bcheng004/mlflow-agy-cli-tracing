"""Parser for Antigravity (agy) CLI transcript.jsonl files."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

USER_REQUEST_RE = re.compile(
    r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>",
    re.DOTALL,
)
USER_SETTINGS_CHANGE_RE = re.compile(
    r"<USER_SETTINGS_CHANGE>(.*?)</USER_SETTINGS_CHANGE>",
    re.DOTALL,
)
MODEL_SELECTION_RE = re.compile(
    r"changed setting `Model Selection` from .+? to ([^.\r\n]+)",
    re.IGNORECASE,
)
EFFORT_SETTING_RE = re.compile(
    r"changed setting `(?:Reasoning )?Effort` from .+? to ([^.\r\n]+)",
    re.IGNORECASE,
)
PAREN_EFFORT_RE = re.compile(
    r"\(\s*(minimal|low|medium|high|xhigh|max|none)\s*\)",
    re.IGNORECASE,
)
TOOL_TS_RE = re.compile(
    r"^(?:Created At:\s*(?P<created>[^\r\n]+)\r?\n"
    r"(?:Completed At:\s*(?P<completed>[^\r\n]+)\r?\n)?)+",
)
EXIT_CODE_RE = re.compile(r"Command exited with code\s+(-?\d+)")

MAX_TEXT_LENGTH = 32_000


@dataclass
class TokenUsage:
    """Normalized token usage matching MLflow CHAT_USAGE conventions.

    In agy transcripts, ``input_tokens`` excludes ``cache_read_tokens`` (just like
    Anthropic's usage payload). We preserve both raw values and compute total
    input/total tokens for MLflow's ``mlflow.chat.tokenUsage`` schema.
    """

    non_cached_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    output_tokens: int = 0

    @property
    def input_tokens(self) -> int:
        return self.non_cached_input_tokens + self.cache_read_input_tokens

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def add(self, other: TokenUsage) -> None:
        self.non_cached_input_tokens += other.non_cached_input_tokens
        self.cache_read_input_tokens += other.cache_read_input_tokens
        self.output_tokens += other.output_tokens

    def has_data(self) -> bool:
        return (
            self.non_cached_input_tokens > 0
            or self.cache_read_input_tokens > 0
            or self.output_tokens > 0
        )

    def to_mlflow_dict(self) -> dict[str, int]:
        result: dict[str, int] = {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
        }
        if self.cache_read_input_tokens > 0:
            result["cache_read_input_tokens"] = self.cache_read_input_tokens
        return result


@dataclass
class ToolExecution:
    """A single tool invocation paired with its GENERIC step result."""

    name: str
    args: dict[str, Any]
    call_id: str = ""
    step_index: int | None = None
    output: str = ""
    error: str | None = None
    exit_code: int | None = None
    status: str = "DONE"
    start_time_ns: int | None = None
    end_time_ns: int | None = None

    @property
    def failed(self) -> bool:
        return bool(self.error) or self.status == "ERROR" or (self.exit_code is not None and self.exit_code != 0)


@dataclass
class LlmStep:
    """A single PLANNER_RESPONSE model invocation and its triggered tools."""

    step_index: int
    model: str
    start_time_ns: int | None = None
    end_time_ns: int | None = None
    usage: TokenUsage = field(default_factory=TokenUsage)
    thinking: str | None = None
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_executions: list[ToolExecution] = field(default_factory=list)
    context_messages: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ErrorEvent:
    """A SYSTEM ERROR_MESSAGE recorded in the transcript."""

    step_index: int
    error: str
    created_at_ns: int | None = None


@dataclass
class ConversationTurn:
    """One user turn (from USER_INPUT to the next USER_INPUT or end of transcript)."""

    turn_index: int
    user_prompt: str
    start_step_index: int
    end_step_index: int
    start_time_ns: int | None = None
    end_time_ns: int | None = None
    llm_steps: list[LlmStep] = field(default_factory=list)
    errors: list[ErrorEvent] = field(default_factory=list)
    final_response: str | None = None
    is_continuation: bool = False
    model_display_name: str | None = None
    effort_level: str | None = None

    @property
    def total_usage(self) -> TokenUsage:
        agg = TokenUsage()
        for step in self.llm_steps:
            agg.add(step.usage)
        return agg

    @property
    def primary_model(self) -> str | None:
        for step in reversed(self.llm_steps):
            if step.model:
                return step.model
        return None


def parse_iso_to_ns(ts: str | None) -> int | None:
    """Parse an ISO-8601 timestamp string into Unix nanoseconds."""
    if not ts or not isinstance(ts, str):
        return None
    cleaned = ts.strip()
    if not cleaned:
        return None
    try:
        if cleaned.endswith("Z"):
            cleaned = cleaned[:-1] + "+00:00"
        dt = datetime.fromisoformat(cleaned)
        return int(dt.timestamp() * 1_000_000_000)
    except ValueError:
        return None


def extract_user_prompt(raw_content: str) -> str:
    """Extract the clean user prompt from agy's <USER_REQUEST> wrapper."""
    if not raw_content:
        return ""
    match = USER_REQUEST_RE.search(raw_content)
    if match:
        return match.group(1).strip()
    return raw_content.strip()


def parse_effort_from_model_string(model_str: str | None) -> str | None:
    """Extract normalized effort level from a display string like 'Gemini 4 Neon (High)'."""
    if not model_str:
        return None
    match = PAREN_EFFORT_RE.search(model_str)
    if match:
        return match.group(1).strip().lower()
    return None


def extract_model_and_effort(raw_content: str) -> tuple[str | None, str | None]:
    """Extract model display name and effort level from <USER_SETTINGS_CHANGE> blocks."""
    if not raw_content:
        return None, None
    model_display: str | None = None
    effort: str | None = None
    for block in USER_SETTINGS_CHANGE_RE.findall(raw_content):
        if m := MODEL_SELECTION_RE.search(block):
            model_display = m.group(1).strip()
            if parsed_effort := parse_effort_from_model_string(model_display):
                effort = parsed_effort
        if e := EFFORT_SETTING_RE.search(block):
            effort = e.group(1).strip().lower()
    return model_display, effort


def extract_tool_timestamps(content: str) -> tuple[int | None, int | None, str]:
    """Extract Created At / Completed At headers from GENERIC tool output.

    Returns ``(start_ns, end_ns, cleaned_body)``.
    """
    if not content:
        return None, None, ""
    match = TOOL_TS_RE.match(content)
    if not match:
        return None, None, content
    start_ns = parse_iso_to_ns(match.group("created"))
    end_ns = parse_iso_to_ns(match.group("completed"))
    body = content[match.end() :].lstrip("\r\n")
    return start_ns, end_ns, body


def extract_exit_code(content: str) -> int | None:
    """Extract exit code from ``run_command`` output if present."""
    if not content:
        return None
    match = EXIT_CODE_RE.search(content[:500])
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def decode_tool_args(args: dict[str, Any] | None) -> dict[str, Any]:
    """Decode agy transcript tool args whose values are JSON-encoded strings."""
    if not isinstance(args, dict):
        return {}
    decoded: dict[str, Any] = {}
    for key, value in args.items():
        if isinstance(value, str):
            try:
                decoded[key] = json.loads(value)
            except (json.JSONDecodeError, TypeError):
                decoded[key] = value
        else:
            decoded[key] = value
    return decoded


def _truncate(text: str, limit: int = MAX_TEXT_LENGTH) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"


def load_transcript_steps(transcript_path: Path) -> list[dict[str, Any]]:
    """Read a transcript.jsonl file into a sorted list of step dictionaries."""
    if not transcript_path.exists():
        return []
    steps: list[dict[str, Any]] = []
    with open(transcript_path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                step = json.loads(line)
                if isinstance(step, dict):
                    steps.append(step)
            except json.JSONDecodeError:
                continue
    steps.sort(key=lambda s: s.get("step_index", 0))
    return steps


def _build_turn_from_steps(
    turn_index: int,
    user_prompt: str,
    turn_steps: list[dict[str, Any]],
    is_continuation: bool = False,
    stop_time_ns: int | None = None,
    model_display_name: str | None = None,
    effort_level: str | None = None,
) -> ConversationTurn:
    """Convert a slice of transcript steps belonging to a single turn into a ConversationTurn."""
    start_step_idx = turn_steps[0].get("step_index", 0)
    end_step_idx = turn_steps[-1].get("step_index", start_step_idx)

    turn = ConversationTurn(
        turn_index=turn_index,
        user_prompt=user_prompt,
        start_step_index=start_step_idx,
        end_step_index=end_step_idx,
        start_time_ns=parse_iso_to_ns(turn_steps[0].get("created_at")),
        is_continuation=is_continuation,
        model_display_name=model_display_name,
        effort_level=effort_level,
    )

    message_history: list[dict[str, Any]] = []
    if user_prompt:
        message_history.append({"role": "user", "content": _truncate(user_prompt)})

    current_llm: LlmStep | None = None
    pending_tool_calls: list[dict[str, Any]] = []

    for i, step in enumerate(turn_steps):
        step_type = step.get("type", "")
        step_idx = step.get("step_index", i)
        created_ns = parse_iso_to_ns(step.get("created_at"))

        if step_type == "USER_INPUT":
            continue

        if step_type == "PLANNER_RESPONSE":
            if current_llm is not None and pending_tool_calls:
                for leftover in pending_tool_calls:
                    current_llm.tool_executions.append(
                        ToolExecution(
                            name=leftover["name"],
                            args=leftover["args"],
                            call_id=leftover["id"],
                            status="UNKNOWN",
                        )
                    )
                pending_tool_calls.clear()

            next_ns = (
                parse_iso_to_ns(turn_steps[i + 1].get("created_at"))
                if i + 1 < len(turn_steps)
                else None
            )
            llm_end_ns = next_ns if (next_ns and created_ns and next_ns >= created_ns) else created_ns

            raw_tool_calls = step.get("tool_calls") or []
            parsed_tool_calls = [
                {
                    "id": f"call_{step_idx}_{idx}",
                    "name": tc.get("name", "unknown_tool"),
                    "args": decode_tool_args(tc.get("args")),
                }
                for idx, tc in enumerate(raw_tool_calls)
                if isinstance(tc, dict)
            ]

            usage = TokenUsage(
                non_cached_input_tokens=int(step.get("input_tokens") or 0),
                cache_read_input_tokens=int(step.get("cache_read_tokens") or 0),
                output_tokens=int(step.get("output_tokens") or 0),
            )

            content = step.get("content") or ""
            thinking = step.get("thinking") or None

            llm_step = LlmStep(
                step_index=step_idx,
                model=step.get("model") or "unknown",
                start_time_ns=created_ns,
                end_time_ns=llm_end_ns,
                usage=usage,
                thinking=_truncate(thinking) if thinking else None,
                content=_truncate(content) if content else "",
                tool_calls=parsed_tool_calls,
                context_messages=list(message_history),
            )
            turn.llm_steps.append(llm_step)
            current_llm = llm_step
            pending_tool_calls = list(parsed_tool_calls)

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": _truncate(content) if content else None,
            }
            if parsed_tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["args"]),
                        },
                    }
                    for tc in parsed_tool_calls
                ]
            message_history.append(assistant_msg)

            if content.strip():
                turn.final_response = content

        elif step_type == "GENERIC":
            raw_output = step.get("content") or ""
            tool_start_ns, tool_end_ns, cleaned_body = extract_tool_timestamps(raw_output)
            if tool_start_ns is None:
                tool_start_ns = created_ns
            if tool_end_ns is None:
                tool_end_ns = tool_start_ns

            # Refine previous LLM end_time_ns to the first tool's start time
            if (
                current_llm is not None
                and not current_llm.tool_executions
                and tool_start_ns is not None
                and current_llm.start_time_ns is not None
                and tool_start_ns >= current_llm.start_time_ns
            ):
                current_llm.end_time_ns = tool_start_ns

            if pending_tool_calls:
                tc = pending_tool_calls.pop(0)
                tool_name = tc["name"]
                tool_args = tc["args"]
                call_id = tc["id"]
            else:
                tool_name = "unknown_tool"
                tool_args = {}
                call_id = f"call_{step_idx}"

            exit_code = extract_exit_code(cleaned_body) if tool_name == "run_command" else None
            tool_exec = ToolExecution(
                name=tool_name,
                args=tool_args,
                call_id=call_id,
                step_index=step_idx,
                output=_truncate(cleaned_body),
                error=step.get("error"),
                exit_code=exit_code,
                status=step.get("status") or ("ERROR" if step.get("error") else "DONE"),
                start_time_ns=tool_start_ns,
                end_time_ns=tool_end_ns,
            )

            if current_llm is not None:
                current_llm.tool_executions.append(tool_exec)

            tool_msg_content = tool_exec.error if tool_exec.error else tool_exec.output
            message_history.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": _truncate(tool_msg_content or "", limit=4000),
                }
            )

        elif step_type == "ERROR_MESSAGE":
            err_text = step.get("error") or step.get("content") or "Unknown error"
            turn.errors.append(
                ErrorEvent(
                    step_index=step_idx,
                    error=_truncate(str(err_text), limit=4000),
                    created_at_ns=created_ns,
                )
            )

        elif step_type in ("SYSTEM_MESSAGE", "EPHEMERAL_MESSAGE"):
            sys_content = step.get("content") or ""
            if sys_content.strip():
                message_history.append(
                    {
                        "role": "system",
                        "content": _truncate(sys_content, limit=4000),
                    }
                )

    if current_llm is not None and pending_tool_calls:
        for leftover in pending_tool_calls:
            current_llm.tool_executions.append(
                ToolExecution(
                    name=leftover["name"],
                    args=leftover["args"],
                    call_id=leftover["id"],
                    status="UNKNOWN",
                )
            )
        pending_tool_calls.clear()

    # If stop_time_ns is provided (live Stop hook) and the final LLM step had no
    # following tool/step, bound the final LLM span end time to stop_time_ns.
    if (
        stop_time_ns is not None
        and turn.llm_steps
        and not turn.llm_steps[-1].tool_executions
        and turn.llm_steps[-1].start_time_ns is not None
        and stop_time_ns >= turn.llm_steps[-1].start_time_ns
    ):
        turn.llm_steps[-1].end_time_ns = stop_time_ns

    candidate_ends: list[int] = []
    if turn.start_time_ns is not None:
        candidate_ends.append(turn.start_time_ns)
    for llm in turn.llm_steps:
        if llm.end_time_ns is not None:
            candidate_ends.append(llm.end_time_ns)
        for tool in llm.tool_executions:
            if tool.end_time_ns is not None:
                candidate_ends.append(tool.end_time_ns)
    for err in turn.errors:
        if err.created_at_ns is not None:
            candidate_ends.append(err.created_at_ns)
    last_created = parse_iso_to_ns(turn_steps[-1].get("created_at"))
    if last_created is not None:
        candidate_ends.append(last_created)

    turn.end_time_ns = max(candidate_ends) if candidate_ends else turn.start_time_ns
    return turn


def parse_turns(
    steps: list[dict[str, Any]],
    after_step_index: int = -1,
    stop_time_ns: int | None = None,
) -> list[ConversationTurn]:
    """Group transcript steps into ConversationTurns after ``after_step_index``."""
    if not steps:
        return []

    raw_turns: list[tuple[int, str, list[dict[str, Any]], str | None, str | None]] = []
    current_prompt: str | None = None
    current_steps: list[dict[str, Any]] = []
    turn_counter = 0
    active_model_display: str | None = None
    active_effort: str | None = None
    turn_model_display: str | None = None
    turn_effort: str | None = None

    for step in steps:
        if step.get("type") == "USER_INPUT":
            if current_steps:
                turn_counter += 1
                raw_turns.append(
                    (
                        turn_counter,
                        current_prompt or "(subagent / system turn)",
                        current_steps,
                        turn_model_display,
                        turn_effort,
                    )
                )
            raw_content = step.get("content") or ""
            new_model_display, new_effort = extract_model_and_effort(raw_content)
            if new_model_display:
                active_model_display = new_model_display
            if new_effort:
                active_effort = new_effort
            turn_model_display = active_model_display
            turn_effort = active_effort
            current_prompt = extract_user_prompt(raw_content)
            current_steps = [step]
        else:
            current_steps.append(step)

    if current_steps:
        turn_counter += 1
        fallback_prompt = current_prompt
        if not fallback_prompt:
            first_text = next(
                (
                    (s.get("content") or "").strip()
                    for s in current_steps
                    if s.get("type") in ("SYSTEM_MESSAGE", "EPHEMERAL_MESSAGE")
                    and (s.get("content") or "").strip()
                ),
                "",
            )
            fallback_prompt = (
                _truncate(first_text, limit=500) if first_text else "(subagent session)"
            )
        raw_turns.append(
            (turn_counter, fallback_prompt, current_steps, turn_model_display, turn_effort)
        )

    parsed_turns: list[ConversationTurn] = []
    for idx, (turn_index, user_prompt, turn_steps, m_display, m_effort) in enumerate(raw_turns):
        last_idx = turn_steps[-1].get("step_index", 0)
        if last_idx <= after_step_index:
            continue

        first_idx = turn_steps[0].get("step_index", 0)
        is_continuation = first_idx <= after_step_index
        effective_steps = (
            [s for s in turn_steps if s.get("step_index", 0) > after_step_index]
            if is_continuation
            else turn_steps
        )
        if not effective_steps:
            continue

        has_activity = any(
            s.get("type") in ("PLANNER_RESPONSE", "ERROR_MESSAGE") for s in effective_steps
        )
        if not has_activity:
            continue

        is_last_turn = idx == len(raw_turns) - 1
        parsed_turns.append(
            _build_turn_from_steps(
                turn_index=turn_index,
                user_prompt=user_prompt,
                turn_steps=effective_steps,
                is_continuation=is_continuation,
                stop_time_ns=stop_time_ns if is_last_turn else None,
                model_display_name=m_display,
                effort_level=m_effort,
            )
        )

    return parsed_turns
