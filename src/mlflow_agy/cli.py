"""Command-line interface for mlflow-agy-cli-tracing."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import click

from mlflow_agy.config import (
    TracingConfig,
    disable_stop_hook,
    get_default_brain_dir,
    get_global_config_dir,
    get_hook_status,
    get_state_dir,
    get_workspace_config_dir,
    install_stop_hook,
    resolve_config,
    save_tracing_config,
)
from mlflow_agy.hook import run_stop_hook, run_worker
from mlflow_agy.state import ConversationStateStore
from mlflow_agy.tracer import configure_mlflow, export_transcript


def _resolve_hook_command(sync: bool = False) -> str:
    """Build a shell command that runs ``mlflow-agy stop-hook`` using this environment."""
    venv_bin = Path(sys.executable).parent / "mlflow-agy"
    if venv_bin.exists():
        base_cmd = f'"{venv_bin}" stop-hook'
    else:
        which_bin = shutil.which("mlflow-agy")
        if which_bin:
            base_cmd = f'"{which_bin}" stop-hook'
        else:
            base_cmd = f'"{sys.executable}" -m mlflow_agy.cli stop-hook'
    return f"{base_cmd} --sync" if sync else base_cmd


def _get_databricks_username(profile: str | None) -> str | None:
    try:
        from databricks.sdk import WorkspaceClient

        client = WorkspaceClient(profile=profile) if profile else WorkspaceClient()
        me = client.current_user.me()
        return me.user_name
    except Exception:
        return None


@click.group()
@click.version_option(package_name="mlflow-agy-cli-tracing")
def cli() -> None:
    """MLflow Tracing integration for Antigravity (agy) CLI."""


@cli.command("setup")
@click.option(
    "--databricks-profile",
    "-p",
    default=None,
    help="Databricks CLI profile name (sets tracking URI to databricks://<profile>).",
)
@click.option(
    "--tracking-uri",
    "-u",
    default=None,
    help="MLflow tracking URI (e.g. 'databricks://fevm-workshop-guy' or 'http://localhost:5000').",
)
@click.option(
    "--experiment-name",
    "-n",
    default=None,
    help="MLflow experiment name (for Databricks, e.g. '/Users/you@company.com/agy-cli-tracing').",
)
@click.option(
    "--experiment-id",
    "-e",
    default=None,
    help="Existing MLflow experiment ID (takes precedence over --experiment-name).",
)
@click.option(
    "--trace-location",
    default=None,
    help="Optional Databricks Unity Catalog trace location in 'catalog.schema.table_prefix' format.",
)
@click.option(
    "--global",
    "use_global",
    is_flag=True,
    default=False,
    help="Install hook globally in ~/.gemini/config/ instead of workspace .agents/.",
)
@click.option(
    "--directory",
    "-d",
    default=".",
    type=click.Path(file_okay=False, dir_okay=True, path_type=Path),
    help="Workspace directory for .agents/hooks.json (ignored with --global).",
)
@click.option(
    "--sync",
    is_flag=True,
    default=False,
    help="Run trace export synchronously inside the Stop hook (default: detached background worker).",
)
@click.option(
    "--create-experiment/--no-create-experiment",
    default=True,
    help="Verify MLflow connection and create/resolve the experiment ID during setup.",
)
def setup_cmd(
    databricks_profile: str | None,
    tracking_uri: str | None,
    experiment_name: str | None,
    experiment_id: str | None,
    trace_location: str | None,
    use_global: bool,
    directory: Path,
    sync: bool,
    create_experiment: bool,
) -> None:
    """Configure MLflow tracing and install the agy CLI Stop hook."""
    if experiment_id and experiment_name:
        raise click.BadParameter("Specify either --experiment-id or --experiment-name, not both.")

    resolved_uri = tracking_uri
    if not resolved_uri and databricks_profile:
        resolved_uri = f"databricks://{databricks_profile}"
    if not resolved_uri:
        resolved_uri = "databricks"

    resolved_exp_name = experiment_name
    if not experiment_id and not resolved_exp_name:
        if resolved_uri.startswith("databricks"):
            profile = databricks_profile
            if not profile and resolved_uri.startswith("databricks://"):
                profile = resolved_uri.removeprefix("databricks://") or None
            user = _get_databricks_username(profile)
            if user:
                resolved_exp_name = f"/Users/{user}/agy-cli-tracing"
            else:
                raise click.ClickException(
                    "Could not auto-detect Databricks username. "
                    "Pass --experiment-name '/Users/<you>/agy-cli-tracing' or --experiment-id."
                )
        else:
            resolved_exp_name = "agy-cli-tracing"

    config = TracingConfig(
        enabled=True,
        tracking_uri=resolved_uri,
        databricks_profile=databricks_profile,
        experiment_id=experiment_id,
        experiment_name=resolved_exp_name,
        trace_location=trace_location,
        sync=sync,
    )

    if create_experiment:
        click.echo(f"Connecting to MLflow ({resolved_uri})...")
        try:
            resolved_id = configure_mlflow(config)
            if resolved_id:
                config.experiment_id = resolved_id
        except Exception as exc:
            raise click.ClickException(f"Failed to configure MLflow experiment: {exc}") from exc

    config_dir = get_global_config_dir() if use_global else get_workspace_config_dir(directory)
    scope_label = "global (~/.gemini/config)" if use_global else f"workspace ({config_dir})"

    config_path = save_tracing_config(config_dir, config)
    hook_cmd = _resolve_hook_command(sync=sync)
    hooks_path = install_stop_hook(config_dir, command=hook_cmd)

    click.secho("MLflow agy CLI tracing enabled!", fg="green", bold=True)
    click.echo(f"  Scope:         {scope_label}")
    click.echo(f"  Tracking URI:  {config.tracking_uri}")
    if config.experiment_name:
        click.echo(f"  Experiment:    {config.experiment_name}")
    if config.experiment_id:
        click.echo(f"  Experiment ID: {config.experiment_id}")
    if config.trace_location:
        click.echo(f"  UC Location:   {config.trace_location}")
    click.echo(f"  Config file:   {config_path}")
    click.echo(f"  Hooks file:    {hooks_path}")
    click.echo(f"  Execution:     {'synchronous' if sync else 'background worker (non-blocking)'}")
    click.echo(f"  Logs:          {get_state_dir() / 'mlflow-agy.log'}")


@cli.command("status")
@click.option(
    "--directory",
    "-d",
    default=".",
    type=click.Path(file_okay=False, dir_okay=True, path_type=Path),
    help="Workspace directory to inspect.",
)
def status_cmd(directory: Path) -> None:
    """Show current agy CLI MLflow tracing configuration and hook status."""
    ws_status = get_hook_status(get_workspace_config_dir(directory))
    gl_status = get_hook_status(get_global_config_dir())
    effective = resolve_config(cwd=directory)

    click.secho("MLflow agy CLI Tracing Status", fg="cyan", bold=True)
    for label, st in (("Workspace", ws_status), ("Global", gl_status)):
        state_str = click.style("ENABLED", fg="green") if st["enabled"] else click.style("off", dim=True)
        click.echo(f"\n[{label}] {state_str} ({st['config_dir']})")
        if st["hook_installed"]:
            click.echo(f"  Hook command:  {st['hook_command']}")
        if st["tracking_uri"]:
            click.echo(f"  Tracking URI:  {st['tracking_uri']}")
        if st["experiment_name"]:
            click.echo(f"  Experiment:    {st['experiment_name']}")
        if st["experiment_id"]:
            click.echo(f"  Experiment ID: {st['experiment_id']}")

    click.echo("\n[Effective Resolved Config]")
    click.echo(f"  Enabled:       {effective.enabled}")
    click.echo(f"  Tracking URI:  {effective.effective_tracking_uri() or '(default)'}")
    click.echo(f"  Experiment:    {effective.experiment_name or '(none)'}")
    click.echo(f"  Experiment ID: {effective.experiment_id or '(none)'}")
    click.echo(f"  Config source: {effective.config_source or '(env / defaults)'}")
    click.echo(f"  State dir:     {get_state_dir()}")
    click.echo(f"  Log file:      {get_state_dir() / 'mlflow-agy.log'}")


@cli.command("disable")
@click.option(
    "--global",
    "use_global",
    is_flag=True,
    default=False,
    help="Disable global hook in ~/.gemini/config/ instead of workspace .agents/.",
)
@click.option(
    "--directory",
    "-d",
    default=".",
    type=click.Path(file_okay=False, dir_okay=True, path_type=Path),
    help="Workspace directory containing .agents/.",
)
def disable_cmd(use_global: bool, directory: Path) -> None:
    """Disable the agy CLI MLflow tracing hook."""
    config_dir = get_global_config_dir() if use_global else get_workspace_config_dir(directory)
    if disable_stop_hook(config_dir):
        click.secho(f"Disabled MLflow agy tracing in {config_dir}", fg="green")
    else:
        click.echo(f"No active mlflow-agy hook found in {config_dir}")


@cli.command("backfill")
@click.option(
    "--conversation-id",
    "-c",
    default=None,
    help="Specific agy conversation UUID to export.",
)
@click.option(
    "--transcript",
    "-t",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Explicit path to a transcript.jsonl file.",
)
@click.option(
    "--all",
    "export_all",
    is_flag=True,
    default=False,
    help="Export recent conversations from ~/.gemini/antigravity-cli/brain/.",
)
@click.option(
    "--limit",
    default=5,
    show_default=True,
    type=int,
    help="Maximum number of recent conversations to export with --all.",
)
@click.option(
    "--directory",
    "-d",
    default=".",
    type=click.Path(file_okay=False, dir_okay=True, path_type=Path),
    help="Workspace directory used to resolve config.",
)
@click.option(
    "--force",
    is_flag=True,
    default=False,
    help="Ignore checkpoint state and re-export all turns.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Parse transcripts and display turns that would be exported without logging to MLflow.",
)
def backfill_cmd(
    conversation_id: str | None,
    transcript: Path | None,
    export_all: bool,
    limit: int,
    directory: Path,
    force: bool,
    dry_run: bool,
) -> None:
    """Export existing agy CLI transcript(s) to MLflow Tracing."""
    if not any((conversation_id, transcript, export_all)):
        raise click.UsageError("Provide --conversation-id, --transcript, or --all.")

    config = resolve_config(cwd=directory)
    targets: list[tuple[str, Path]] = []

    if transcript is not None:
        conv_id = conversation_id or transcript.parent.parent.parent.name
        targets.append((conv_id, transcript))
    elif conversation_id is not None:
        path = get_default_brain_dir() / conversation_id / ".system_generated" / "logs" / "transcript.jsonl"
        if not path.exists():
            raise click.ClickException(f"Transcript not found: {path}")
        targets.append((conversation_id, path))
    elif export_all:
        brain_dir = get_default_brain_dir()
        candidates = sorted(
            brain_dir.glob("*/.system_generated/logs/transcript.jsonl"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for path in candidates[:limit]:
            targets.append((path.parent.parent.parent.name, path))

    store = ConversationStateStore()
    total_traces = 0
    for conv_id, path in targets:
        trace_ids = export_transcript(
            transcript_path=path,
            conversation_id=conv_id,
            config=config,
            state_store=store,
            cwd=str(directory.resolve()),
            force=force,
            dry_run=dry_run,
        )
        total_traces += len(trace_ids)
        if trace_ids:
            click.echo(f"{conv_id}: exported {len(trace_ids)} trace(s) -> {', '.join(trace_ids)}")
        else:
            click.echo(f"{conv_id}: up to date (0 new turns)")

    click.secho(f"Done. Total traces {'planned' if dry_run else 'exported'}: {total_traces}", fg="green")


@cli.command("logs")
@click.option("-n", "--lines", default=40, show_default=True, type=int, help="Number of lines to show.")
def logs_cmd(lines: int) -> None:
    """Display recent hook/worker log output."""
    log_path = get_state_dir() / "mlflow-agy.log"
    if not log_path.exists():
        click.echo(f"No log file yet at {log_path}")
        return
    content = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in content[-lines:]:
        click.echo(line)


@cli.command("stop-hook", hidden=True)
@click.option("--sync", is_flag=True, default=False, help="Run export synchronously instead of background worker.")
def stop_hook_cmd(sync: bool) -> None:
    """Antigravity CLI Stop lifecycle hook entrypoint."""
    run_stop_hook(sync=sync)


@cli.command("worker", hidden=True)
@click.option(
    "--payload-file",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
def worker_cmd(payload_file: Path) -> None:
    """Background worker invoked by stop-hook."""
    run_worker(payload_file=payload_file)


if __name__ == "__main__":
    cli()
