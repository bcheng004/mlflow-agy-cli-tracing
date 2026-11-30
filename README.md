# Tracing Antigravity (`agy`) CLI

![Antigravity CLI Tracing via the Stop hook](docs/images/agy-tracing.png)

**MLflow Tracing for Antigravity (`agy`) CLI** provides automatic, non-blocking tracing for [Antigravity CLI](https://antigravity.google) on **Databricks MLflow** (and open-source MLflow 3.x), modeled directly on MLflow's official [Codex CLI integration](https://mlflow.org/docs/latest/genai/tracing/integrations/listing/codex/).

After setup, MLflow automatically captures structured traces of your `agy` conversations, including:

- User prompts and assistant responses
- Tool usage (shell commands, file reads/edits, subagents, MCP calls, and exit-code error states)
- Token usage per LLM call (input, cache-read, output, and total tokens)
- Model reasoning/thinking traces (`reasoning_content`)
- First-class trace tags for `model`, `effort` (reasoning effort level), and `harness` (`antigravity-cli` / `antigravity-ide` / `antigravity`)
- Session and user metadata (`mlflow.trace.session`, `mlflow.trace.user`)
- Git repository provenance (`mlflow.source.git.*`)

Traces are created automatically after each conversation turn — no need to wait for the session to end.

## Setup

### Requirements

- A **Databricks workspace** with a configured [Databricks CLI profile](https://docs.databricks.com/aws/en/dev-tools/cli/authentication) (or an MLflow 3.x tracking server)
- **Antigravity (`agy`) CLI** installed
- **Python 3.10–3.13** and [`uv`](https://docs.astral.sh/uv/)

### Step 1: Install the Tracing CLI

Install `mlflow-agy` globally onto your `PATH` with `uv`:

```bash
uv tool install --python 3.13 git+https://github.com/bcheng004/mlflow-agy-cli-tracing.git
```

Or install from a local clone:

```bash
git clone https://github.com/bcheng004/mlflow-agy-cli-tracing.git
cd mlflow-agy-cli-tracing
uv tool install --editable --python 3.13 .
```

Verify installation:

```bash
mlflow-agy --version
```

### Step 2: Run the Setup Command

Run `mlflow-agy setup` to configure your Databricks MLflow experiment and register the `agy` `Stop` hook:

```bash
# Workspace-level install (writes ./.agents/hooks.json and ./.agents/mlflow-tracing.json)
mlflow-agy setup --databricks-profile <your-profile>

# Or install globally for all agy CLI sessions (~/.gemini/config/)
mlflow-agy setup --databricks-profile <your-profile> --global
```

Example output:

```text
$ mlflow-agy setup --databricks-profile fevm-workshop-guy

Connecting to MLflow (databricks://fevm-workshop-guy)...
MLflow agy CLI tracing enabled!
  Scope:         workspace (/path/to/project/.agents)
  Tracking URI:  databricks://fevm-workshop-guy
  Experiment:    /Users/you@company.com/agy-cli-tracing
  Experiment ID: 2392900206975822
  Config file:   /path/to/project/.agents/mlflow-tracing.json
  Hooks file:    /path/to/project/.agents/hooks.json
  Execution:     background worker (non-blocking)
  Logs:          ~/.cache/mlflow-agy-cli-tracing/mlflow-agy.log
```

> [!NOTE]
> Setup merges the `mlflow-agy-tracing` hook into `hooks.json` without overwriting any other hooks you already have configured.

To target a local MLflow tracking server instead of Databricks:

```bash
mlflow-agy setup --tracking-uri http://localhost:5000 --experiment-name agy-cli-tracing
```

### Step 3: Use Antigravity CLI Normally

Start a new `agy` session in your workspace (or anywhere if installed with `--global`):

```bash
agy "help me refactor this function"
```

Traces appear in your Databricks MLflow experiment after each turn completes, grouped by conversation under **Sessions**.

> [!NOTE]
> `MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_ID`, `MLFLOW_EXPERIMENT_NAME`, and `MLFLOW_TRACE_LOCATION` environment variables (if set in the shell that launches `agy`) override the values written to `mlflow-tracing.json`. This is convenient for one-off overrides or switching between Databricks profiles and local MLflow servers.

## How It Works

1. The `Stop` lifecycle hook in `hooks.json` fires automatically after each `agy` conversation turn.
2. `mlflow-agy stop-hook` receives the turn payload (`conversationId`, `transcriptPath`, `cwd`, `terminationReason`) on `stdin`, spawns a detached background worker, and immediately returns `{"decision": "allow"}` so `agy` is never blocked.
3. The background worker parses only untraced steps from `transcript.jsonl` using a file-locked per-conversation checkpoint (preventing duplicate traces across multi-turn sessions).
4. An MLflow trace is created with an `AGENT` root span (`agy_conversation`) and `LLM` (`llm_call`) / `TOOL` (`tool_<name>`) child spans.

## Configuration Examples

The `setup` command writes two configuration files (in `./.agents/` for workspace installs or `~/.gemini/config/` for global installs):

- `hooks.json` — registers the `Stop` hook so `agy` invokes `mlflow-agy stop-hook` after every turn.
- `mlflow-tracing.json` — persists your MLflow config so the hook runs without requiring shell exports.

If you prefer to edit these manually, the equivalent entries are:

**`hooks.json`**

```json
{
  "mlflow-agy-tracing": {
    "enabled": true,
    "Stop": [
      {
        "type": "command",
        "command": "\"~/.local/bin/mlflow-agy\" stop-hook",
        "timeout": 15
      }
    ]
  }
}
```

**`mlflow-tracing.json`**

```json
{
  "enabled": true,
  "trackingUri": "databricks://fevm-workshop-guy",
  "databricksProfile": "fevm-workshop-guy",
  "experimentId": "2392900206975822",
  "experimentName": "/Users/you@company.com/agy-cli-tracing"
}
```

When `agy` runs inside a Git repository, `mlflow-agy` automatically records the repository URL, commit, and branch using the standard `mlflow.source.git.*` trace metadata fields. The root span identifies the agent with the OpenTelemetry `service.name` attribute set to `agy`.

Per-run overrides via environment variables (take precedence over `mlflow-tracing.json`):

```bash
MLFLOW_TRACKING_URI=databricks://fevm-workshop-guy MLFLOW_EXPERIMENT_ID=2392900206975822 agy "..."
```

### Unity Catalog Trace Storage (Databricks)

To store traces directly in Databricks Unity Catalog Delta tables, pass `--trace-location` during setup (or set `MLFLOW_TRACE_LOCATION`):

```bash
mlflow-agy setup \
  --databricks-profile fevm-workshop-guy \
  --trace-location catalog.schema.table_prefix
```

## Backfilling Existing Conversations

You can also export past `agy` CLI transcripts from `~/.gemini/antigravity-cli/brain/` to MLflow:

```bash
# Export a specific conversation by UUID
mlflow-agy backfill --conversation-id <conversation-uuid>

# Export the 5 most recent conversations
mlflow-agy backfill --all --limit 5

# Preview turns without logging to MLflow
mlflow-agy backfill --all --limit 5 --dry-run
```

## Token Usage and Cost

MLflow automatically tracks per-call token usage (`mlflow.chat.tokenUsage`) for every `llm_call` span in `agy` conversations — including `input_tokens`, `cache_read_input_tokens`, `output_tokens`, and `total_tokens` — and aggregates them at the trace level. See the [MLflow Token Usage and Cost Tracking](https://mlflow.org/docs/latest/genai/tracing/token-usage-cost/) documentation for details.

## Troubleshooting

### Common Issues

**Tracing not working:**

- Confirm `mlflow-agy` is on your `PATH`: `which mlflow-agy` (typically `~/.local/bin/mlflow-agy`; run `uv tool update-shell` if `~/.local/bin` isn't on `PATH`).
- Run `mlflow-agy status` to confirm the workspace or global hook is enabled and points to the expected `trackingUri` and `experimentId`.
- Restart `agy` after running `mlflow-agy setup` — hooks are loaded when a session starts.
- Check the background worker log for auth or network errors:
  ```bash
  mlflow-agy logs
  ```
- Verify your Databricks CLI profile is authenticated:
  ```bash
  databricks current-user me --profile <your-profile>
  ```

**Missing traces:**

- Traces are created per conversation turn (on `Stop`), not only at session exit.
- Because export runs in a detached background worker, allow a few seconds after a turn finishes for the trace to appear in Databricks MLflow.
- To debug synchronously inside the hook, pass `--sync` to `mlflow-agy setup`.

## Disable Tracing

```bash
# Disable workspace hook (./.agents/)
mlflow-agy disable

# Or disable global hook (~/.gemini/config/)
mlflow-agy disable --global
```

Existing traces in MLflow are preserved.

## Development

```bash
uv sync --python 3.13
uv run pytest -v
```
