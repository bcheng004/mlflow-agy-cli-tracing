# How to Trace Antigravity (`agy`) CLI Agents with MLflow

*November 30, 2026 · ~7 min read*

***Authors:** Austin Choi, Delivery Solutions Architect; Bo Cheng, Sr. Solutions Architect*

Over the past couple of weeks, developer timelines on X have been buzzing about **Gemini 4 Neon (`gemini-4-neon`)**—with many engineers reporting that it has outperformed **Claude Opus 5.5 (`claude-opus-5-5`)** in their day-to-day coding workflows. Backed by a 1M-token context window, aggressive token pricing, and top marks on the Artificial Analysis Coding Agent Index, developers are rapidly adopting it inside Google's **Antigravity (`agy`) CLI** to tackle large, multi-file repositories. Yet as soon as you let an `agy` agent loose on a real repo—running dozens of turns of model calls, shell commands, file edits, and background tasks—a familiar observability gap shows up: when a run goes wrong or burns more tokens than expected, the final reply rarely tells you why. Which tool call returned a non-zero exit code? How many tokens came from prompt caching versus fresh input? Did switching from `medium` to `high` effort—or choosing `gemini-4-neon` over `claude-opus-5-5`—actually improve the outcome?

To answer those questions without touching a single line of agent code, we built **[mlflow-agy-cli-tracing](https://github.com/bcheng004/mlflow-agy-cli-tracing)**—an open-source CLI and lifecycle hook integration that automatically exports structured Antigravity CLI conversation traces to **Databricks MLflow** (or any MLflow 3.x tracking server), following the same architecture and trace schema as MLflow's official [Codex CLI integration (`@mlflow/codex`)](https://mlflow.org/docs/latest/genai/tracing/integrations/listing/codex/).

**What you see in Antigravity CLI:**

![Antigravity CLI 1.5.20 running Gemini 4 Neon (High) on a multi-step prompt](https://raw.githubusercontent.com/bcheng004/mlflow-agy-cli-tracing/main/docs/images/agy-cli-terminal.png)

**And what lands automatically in Databricks MLflow the moment that turn completes:**

![The exact matching Antigravity CLI turn captured in Databricks MLflow with per-call llm_call token counts, tool latencies, and structured inputs and outputs](https://raw.githubusercontent.com/bcheng004/mlflow-agy-cli-tracing/main/docs/images/agy-mlflow-trace-hero.png)

This tutorial walks through how `mlflow-agy` works, how to set it up in under two minutes, and why tagging every trace with **model**, **effort level**, and **harness** sets you up for the multi-harness future ahead.

---

## How it fits together

Antigravity CLI supports local lifecycle hooks configured in `hooks.json`. Whenever a conversation turn finishes, `agy` fires a `Stop` hook and passes turn metadata—including `conversationId`, `transcriptPath`, `cwd`, and `terminationReason`—on `stdin`.

Because `agy` runs hooks synchronously, `mlflow-agy stop-hook` does not upload traces inline. Instead, it immediately spawns a detached background worker and returns `{"decision": "allow"}` in a few milliseconds so your terminal never stalls:

![Non-blocking Antigravity CLI tracing architecture: agy Stop hook to detached mlflow-agy worker to Databricks MLflow](https://raw.githubusercontent.com/bcheng004/mlflow-agy-cli-tracing/main/docs/images/agy-architecture.png)

Behind the scenes, the background worker:

1. Acquires a per-conversation advisory file lock (`fcntl.flock`) and checks the last traced `step_index` in `~/.cache/mlflow-agy-cli-tracing/state.json` so multi-turn conversations never produce duplicate traces.
2. Parses only the newly completed turn from `transcript.jsonl`, extracting `<USER_REQUEST>`, model thinking (`reasoning_content`), decoded tool arguments, exact `Created At` → `Completed At` tool latencies, non-zero `run_command` exit codes, and per-call token usage (`input_tokens`, `cache_read_input_tokens`, `output_tokens`).
3. Builds an MLflow trace matching `@mlflow/codex` conventions:
   - Root **`AGENT`** span (`agy_conversation`) with raw string prompt/response inputs and outputs (for clean MLflow Session View rendering) and OpenTelemetry `service.name = "agy"`.
   - Child **`LLM`** spans (`llm_call`) in OpenAI chat message format with per-call `mlflow.chat.tokenUsage`, model, and provider metadata.
   - Child **`TOOL`** spans (`tool_<name>`) with structured inputs/outputs and automatic `ERROR` status on failures or non-zero exit codes.
4. Attaches session grouping (`mlflow.trace.session`), Git provenance (`mlflow.source.git.repoURL`, `commit`, `branch`), and first-class trace tags for **`model`**, **`effort`**, and **`harness`**.

---

## Prerequisites

- **Antigravity (`agy`) CLI** installed locally.
- A **Databricks workspace** with an authenticated [Databricks CLI profile](https://docs.databricks.com/aws/en/dev-tools/cli/authentication), or a local **MLflow 3.x** tracking server.
- **Python 3.10–3.13** and [`uv`](https://docs.astral.sh/uv/).

---

## Step 1: Install `mlflow-agy` with `uv`

Install `mlflow-agy` globally onto your `PATH` using `uv tool install`:

```bash
uv tool install --python 3.13 git+https://github.com/bcheng004/mlflow-agy-cli-tracing.git
```

Verify the binary is available:

```bash
mlflow-agy --version
```

---

## Step 2: Configure MLflow tracing and install the `Stop` hook

Run `mlflow-agy setup` pointing at your Databricks CLI profile. By default, setup installs at the **workspace** level (`./.agents/hooks.json` and `./.agents/mlflow-tracing.json`), automatically creates or resolves `/Users/<you>/agy-cli-tracing` in Databricks MLflow, and merges cleanly into any existing `hooks.json` without clobbering other hooks:

```bash
# Workspace-scoped setup (traces agy sessions inside this repo)
mlflow-agy setup --databricks-profile <your-profile>

# Or global setup (traces all agy sessions on your machine via ~/.gemini/config/)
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

### Optional: Databricks Unity Catalog or local MLflow

- **Unity Catalog trace storage (Databricks):** Store traces directly in governed UC Delta tables with unlimited retention and SQL queryability by passing `--trace-location`:

  ```bash
  mlflow-agy setup \
    --databricks-profile <your-profile> \
    --trace-location catalog.schema.table_prefix
  ```

- **Local open-source MLflow server:** Prefer a local server? Start `mlflow server --port 5000` and run:

  ```bash
  mlflow-agy setup --tracking-uri http://localhost:5000 --experiment-name agy-cli-tracing
  ```

- **Per-run environment variable overrides:** Matching `@mlflow/codex`, shell variables (`MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_ID`, `MLFLOW_EXPERIMENT_NAME`, `MLFLOW_TRACE_LOCATION`) always take precedence over `mlflow-tracing.json`—handy for one-off CI runs or switching workspaces on the fly.

---

## Step 3: Use `agy` normally and inspect traces in MLflow

Start a new `agy` session in your workspace (or anywhere if you used `--global`) and work as usual:

```bash
agy "help me refactor this function"
```

After each turn completes, open your experiment's **Traces** tab in Databricks MLflow:

![Antigravity CLI trace in Databricks MLflow showing agy_conversation, per-call llm_call token counts, tool spans, and model/effort/harness tags](https://raw.githubusercontent.com/bcheng004/mlflow-agy-cli-tracing/main/docs/images/agy-tracing.png)

Every turn appears as a single trace grouped under **Sessions** by `conversationId`. Clicking into a trace gives you:

- **Full span waterfall:** Each `llm_call` shows its exact generation latency and token count (including prompt cache hits via `cache_read_input_tokens`), followed sequentially by every `tool_run_command`, `tool_edit_file`, `tool_read_file`, or MCP tool span it invoked.
- **First-class `model`, `effort`, and `harness` tags:** Right next to the session badge, MLflow surfaces three filterable tags extracted automatically from the `agy` transcript and runtime context:
  - `model` (e.g., `gemini-4-neon`)
  - `effort` (e.g., `high`, `medium`, `low` — carried forward across turns even when you switch model presets mid-session)
  - `harness` (e.g., `antigravity-cli`, `antigravity-ide`, or `antigravity`)
- **Git provenance:** Repository URL, branch, and commit SHA captured under `mlflow.source.git.*`, so you know the exact codebase state behind every coding session.

### Capturing tool call errors automatically

One of the biggest blind spots in coding-agent debugging is **recoverable tool failures**: the agent hits a permission denial, a disabled MCP write tool, or a non-zero shell exit code, recovers gracefully, and still returns a clean final answer. Looking only at the top-level run status makes everything appear green.

`mlflow-agy` inspects every `GENERIC` tool result in the transcript for both explicit `error` fields (`status: "ERROR"`) and non-zero `run_command` exit codes, setting `SpanStatusCode.ERROR` directly on the failing `tool_<name>` span with the error description and output attached:

![Databricks MLflow trace highlighting a failed tool_call_mcp_tool span in red while the parent agy_conversation turn recovers cleanly](https://raw.githubusercontent.com/bcheng004/mlflow-agy-cli-tracing/main/docs/images/agy-tool-error.png)

Clicking directly into the failed `tool_call_mcp_tool` span reveals the exact decoded tool arguments (`ServerName`, `ToolName`, `Arguments`) alongside the structured `result` and `error` payload:

![Drill-down view of the failed tool_call_mcp_tool span showing decoded MCP arguments and the structured error output in Databricks MLflow](https://raw.githubusercontent.com/bcheng004/mlflow-agy-cli-tracing/main/docs/images/agy-tool-error-details.png)

In the trace above—captured live while drafting this very post—the agent attempted to call a disabled write tool (`google_file_create`) on a read-only Google Drive MCP server. Even though the overall `agy_conversation` turn succeeded and reported alternative next steps, `tool_call_mcp_tool` is flagged in red (`SpanStatusCode.ERROR`) in the span tree so failed tool calls, permission blocks, and flaky commands stand out immediately during trace review or automated evaluation.

### Backfilling past conversations

Already have `agy` sessions you want to analyze? Export existing transcripts from `~/.gemini/antigravity-cli/brain/` anytime:

```bash
# Backfill a specific conversation UUID
mlflow-agy backfill --conversation-id <conversation-uuid>

# Backfill your 5 most recent conversations
mlflow-agy backfill --all --limit 5
```

---

## Troubleshooting

- **No traces appear after setup.** Restart `agy` after running `mlflow-agy setup`—hooks are loaded when a session starts. Run `mlflow-agy status` to confirm the active config and hook path.
- **Inspect background worker logs.** Because trace upload runs in a detached process so `agy` stays fast, check errors or upload confirmations with:
  ```bash
  mlflow-agy logs
  ```
- **Need synchronous debugging?** Pass `--sync` to `mlflow-agy setup` to run trace export inline inside the `Stop` hook.
- **Disable anytime.** Run `mlflow-agy disable` (or `mlflow-agy disable --global`) to cleanly remove the hook while keeping all existing traces intact.

---

## Looking ahead: Why tagging `model`, `effort`, and `harness` matters

Right now, coding agents are still mostly siloed by vendor harness—Claude Code for Claude, Codex CLI for OpenAI, Antigravity CLI for Gemini. But that boundary is starting to blur. Google's Logan Kilpatrick recently hinted that **Gemini interoperability across third-party coding harnesses is coming soon**, replying *"December 2nd we take the first step"* when developers asked about bringing Gemini subscriptions into external harnesses ([post on X](https://x.com/OfficialLoganK/status/2123657759896007035)).

As soon as you can run the *same* Gemini model and effort level across multiple harnesses—comparing Antigravity CLI against Claude Code, Codex, or open-source harnesses like Pi—**the harness itself becomes an experimental variable**. A model's real-world cost, latency, cache hit rate, and task success rate depend just as much on the harness's system prompt, tool definitions, compaction strategy, and retry loop as on the underlying weights.

By logging all of your coding-agent sessions into one MLflow experiment with consistent **`model`**, **`effort`**, and **`harness`** tags (and standardized `AGENT` → `LLM` / `TOOL` spans), you can slice, evaluate, and benchmark any `(model, effort, harness)` combination side by side in Databricks MLflow—and run MLflow GenAI judges directly over real engineering trajectories.

---

## Wrapping up

Your Antigravity CLI sessions now give you full visibility into every prompt, reasoning step, tool call, token count, and Git commit—without slowing down your terminal.

Ready to try it?

- Check out the repository: [github.com/bcheng004/mlflow-agy-cli-tracing](https://github.com/bcheng004/mlflow-agy-cli-tracing)
- Explore [MLflow Tracing for Coding Agents](https://mlflow.org/docs/latest/genai/tracing/integrations/listing/codex/) and [Native Claude OTel Tracing](https://mlflow.org/blog/claude-otel-tracing/)
- Try querying your `agy` traces in Databricks Unity Catalog or running [MLflow Evaluation](https://mlflow.org/docs/latest/genai/eval-monitor/) across `model`, `effort`, and `harness` tags.

**Suggested Tags:** `mlflow`, `databricks`, `genai`, `tracing`, `antigravity`, `agy`, `gemini`, `coding-agents`, `observability`
