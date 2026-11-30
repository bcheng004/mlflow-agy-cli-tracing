# mlflow-agy-cli-tracing

Automatic **MLflow Tracing** integration for the **Antigravity (`agy`) CLI**, built on the same architecture and trace schema as MLflow's official [`@mlflow/codex`](https://mlflow.org/docs/latest/genai/tracing/integrations/listing/codex/) integration, with first-class **Databricks MLflow** support.

## What It Captures

After every `agy` CLI conversation turn, a `Stop` lifecycle hook parses the turn from `transcript.jsonl` and logs a structured MLflow trace:

- **Root `AGENT` span (`agy_conversation`)**:
  - Raw string user prompt (`inputs`) and final assistant response (`outputs`) for clean MLflow Session View rendering
  - OpenTelemetry `service.name = "agy"` and `model` attributes
  - Turn latency spanning the real transcript timestamps (not just hook runtime)
- **Child `LLM` spans (`llm_call`)**:
  - OpenAI chat-format `messages` input and `choices` output (with `reasoning_content` for model thinking)
  - Per-call token usage (`mlflow.chat.tokenUsage` including `input_tokens`, `cache_read_input_tokens`, `output_tokens`, `total_tokens`)
  - Model & provider metadata (`mlflow.llm.model`, `mlflow.llm.modelProvider`)
- **Child `TOOL` spans (`tool_<name>`)**:
  - Decoded tool arguments, cleaned tool outputs, exact `Created At` → `Completed At` durations
  - Automatic `ERROR` span status on tool errors or non-zero `run_command` exit codes
- **Session, User & Git Provenance Metadata**:
  - `mlflow.trace.session` (`conversationId`) groups multi-turn conversations into MLflow Sessions
  - `mlflow.trace.user` and `mlflow.trace.working_directory`
  - `mlflow.source.git.repoURL`, `mlflow.source.git.commit`, and `mlflow.source.git.branch`
- **Non-blocking & Idempotent**:
  - The `Stop` hook dispatches a detached background worker and returns `{"decision": "allow"}` immediately so `agy` is never slowed down.
  - Per-conversation `step_index` checkpointing with file locking ensures turns are never duplicated.

## Installation

```bash
uv sync --python 3.13
```

## Quick Start (Databricks MLflow)

1. Authenticate your Databricks CLI profile (e.g., `fevm-workshop-guy`):

```bash
databricks auth login --profile fevm-workshop-guy
```

2. Enable tracing in your workspace (writes `.agents/hooks.json` and `.agents/mlflow-tracing.json`):

```bash
.venv/bin/mlflow-agy setup --databricks-profile fevm-workshop-guy
```

   To enable tracing **globally** for all `agy` CLI sessions (`~/.gemini/config/hooks.json`):

```bash
.venv/bin/mlflow-agy setup --databricks-profile fevm-workshop-guy --global
```

   To also store traces in **Databricks Unity Catalog** tables:

```bash
.venv/bin/mlflow-agy setup \
  --databricks-profile fevm-workshop-guy \
  --trace-location catalog.schema.table_prefix
```

3. Use `agy` normally — each completed turn automatically creates a trace in your Databricks MLflow experiment!

## CLI Commands

| Command | Description |
| :--- | :--- |
| `mlflow-agy setup` | Configure MLflow tracking & install the `agy` `Stop` hook (workspace `.agents/` by default, or `--global`) |
| `mlflow-agy status` | Show workspace/global hook installation and effective resolved config |
| `mlflow-agy disable` | Remove the `mlflow-agy-tracing` hook and disable tracing (`--global` for global scope) |
| `mlflow-agy backfill` | Export existing `agy` transcripts (`--conversation-id <uuid>`, `--transcript <path>`, or `--all --limit 5`) |
| `mlflow-agy logs` | Tail `~/.cache/mlflow-agy-cli-tracing/mlflow-agy.log` |

### Environment Variable Overrides

Matching `@mlflow/codex`, shell environment variables take highest precedence over `.agents/mlflow-tracing.json` and `~/.gemini/config/mlflow-tracing.json`:

- `MLFLOW_TRACKING_URI` (e.g. `databricks://fevm-workshop-guy` or `http://localhost:5000`)
- `MLFLOW_EXPERIMENT_ID` / `MLFLOW_EXPERIMENT_NAME`
- `MLFLOW_TRACE_LOCATION` (`catalog.schema.table_prefix`)
- `MLFLOW_AGY_TRACING_ENABLED` (`false` to temporarily disable)

## Development & Tests

```bash
.venv/bin/pytest -v
```
