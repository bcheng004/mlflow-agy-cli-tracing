"""Configuration and hooks.json management for mlflow-agy (mirroring @mlflow/codex)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HOOK_NAME = "mlflow-agy-tracing"
CONFIG_FILENAME = "mlflow-tracing.json"
HOOKS_FILENAME = "hooks.json"

ENV_TRACKING_URI = "MLFLOW_TRACKING_URI"
ENV_EXPERIMENT_ID = "MLFLOW_EXPERIMENT_ID"
ENV_EXPERIMENT_NAME = "MLFLOW_EXPERIMENT_NAME"
ENV_TRACE_LOCATION = "MLFLOW_TRACE_LOCATION"
ENV_TRACING_ENABLED = "MLFLOW_AGY_TRACING_ENABLED"
ENV_DATABRICKS_PROFILE = "MLFLOW_AGY_DATABRICKS_PROFILE"
ENV_STATE_DIR = "MLFLOW_AGY_STATE_DIR"


def get_global_config_dir() -> Path:
    return Path.home() / ".gemini" / "config"


def get_workspace_config_dir(workspace_dir: Path | None = None) -> Path:
    base = (workspace_dir or Path.cwd()).resolve()
    return base / ".agents"


def get_state_dir() -> Path:
    override = os.environ.get(ENV_STATE_DIR)
    if override:
        return Path(override).expanduser().resolve()
    return Path.home() / ".cache" / "mlflow-agy-cli-tracing"


def get_default_brain_dir() -> Path:
    return Path.home() / ".gemini" / "antigravity-cli" / "brain"


@dataclass
class UnityCatalogTraceLocation:
    """Databricks Unity Catalog trace destination (catalog.schema.table_prefix)."""

    catalog_name: str
    schema_name: str
    table_prefix: str


def parse_trace_location(value: str | None) -> UnityCatalogTraceLocation | None:
    """Parse a ``catalog.schema.table_prefix`` string into a UC trace location.

    Mirrors ``parseTraceLocation`` in ``@mlflow/codex``.
    """
    if not value or not value.strip():
        return None
    parts = value.strip().split(".")
    if len(parts) != 3 or any(not p.strip() for p in parts):
        return None
    return UnityCatalogTraceLocation(
        catalog_name=parts[0].strip(),
        schema_name=parts[1].strip(),
        table_prefix=parts[2].strip(),
    )


@dataclass
class TracingConfig:
    """Resolved MLflow tracing configuration for agy CLI."""

    enabled: bool = True
    tracking_uri: str | None = None
    experiment_id: str | None = None
    experiment_name: str | None = None
    trace_location: str | None = None
    databricks_profile: str | None = None
    sync: bool = False
    config_source: str | None = None

    def effective_tracking_uri(self) -> str | None:
        if self.tracking_uri:
            return self.tracking_uri
        if self.databricks_profile:
            return f"databricks://{self.databricks_profile}"
        return None


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
            return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
        fh.write("\n")


def _get_field(data: dict[str, Any], camel: str, snake: str) -> Any:
    if camel in data and data[camel] is not None:
        return data[camel]
    return data.get(snake)


def find_workspace_config_file(cwd: Path | None = None) -> Path | None:
    """Walk upward from ``cwd`` to find ``.agents/mlflow-tracing.json``."""
    start = (cwd or Path.cwd()).resolve()
    for directory in (start, *start.parents):
        candidate = directory / ".agents" / CONFIG_FILENAME
        if candidate.exists():
            return candidate
        if (directory / ".git").exists():
            break
    return None


def resolve_config(cwd: Path | None = None) -> TracingConfig:
    """Resolve configuration with @mlflow/codex precedence: OS env > workspace > global."""
    global_file = get_global_config_dir() / CONFIG_FILENAME
    workspace_file = find_workspace_config_file(cwd)

    merged: dict[str, Any] = {}
    source: str | None = None

    if global_file.exists():
        merged.update(_load_json(global_file))
        source = str(global_file)
    if workspace_file is not None and workspace_file.exists():
        merged.update(_load_json(workspace_file))
        source = str(workspace_file)

    enabled_env = os.environ.get(ENV_TRACING_ENABLED)
    if enabled_env is not None:
        enabled = enabled_env.strip().lower() not in ("0", "false", "no", "off")
    else:
        enabled = bool(merged.get("enabled", True))

    databricks_profile = os.environ.get(ENV_DATABRICKS_PROFILE) or _get_field(
        merged, "databricksProfile", "databricks_profile"
    )
    tracking_uri = os.environ.get(ENV_TRACKING_URI) or _get_field(
        merged, "trackingUri", "tracking_uri"
    )
    if not tracking_uri and databricks_profile:
        tracking_uri = f"databricks://{databricks_profile}"

    experiment_id = os.environ.get(ENV_EXPERIMENT_ID) or _get_field(
        merged, "experimentId", "experiment_id"
    )
    experiment_name = os.environ.get(ENV_EXPERIMENT_NAME) or _get_field(
        merged, "experimentName", "experiment_name"
    )
    trace_location = os.environ.get(ENV_TRACE_LOCATION) or _get_field(
        merged, "traceLocation", "trace_location"
    )
    sync = bool(merged.get("sync", False))

    return TracingConfig(
        enabled=enabled,
        tracking_uri=tracking_uri,
        experiment_id=str(experiment_id) if experiment_id is not None else None,
        experiment_name=experiment_name,
        trace_location=trace_location,
        databricks_profile=databricks_profile,
        sync=sync,
        config_source=source,
    )


def save_tracing_config(config_dir: Path, config: TracingConfig) -> Path:
    """Write ``mlflow-tracing.json`` into ``config_dir`` using camelCase keys."""
    config_path = config_dir / CONFIG_FILENAME
    payload: dict[str, Any] = {
        "enabled": config.enabled,
    }
    if config.tracking_uri:
        payload["trackingUri"] = config.tracking_uri
    if config.databricks_profile:
        payload["databricksProfile"] = config.databricks_profile
    if config.experiment_id:
        payload["experimentId"] = str(config.experiment_id)
    if config.experiment_name:
        payload["experimentName"] = config.experiment_name
    if config.trace_location:
        payload["traceLocation"] = config.trace_location
    if config.sync:
        payload["sync"] = True

    _save_json(config_path, payload)
    return config_path


def install_stop_hook(
    config_dir: Path,
    command: str,
    timeout: int = 15,
) -> Path:
    """Install or update the ``mlflow-agy-tracing`` Stop hook in ``hooks.json``.

    Preserves any other named hooks already configured in ``hooks.json``.
    """
    hooks_path = config_dir / HOOKS_FILENAME
    hooks_data = _load_json(hooks_path)
    hooks_data[HOOK_NAME] = {
        "enabled": True,
        "Stop": [
            {
                "type": "command",
                "command": command,
                "timeout": timeout,
            }
        ],
    }
    _save_json(hooks_path, hooks_data)
    return hooks_path


def disable_stop_hook(config_dir: Path) -> bool:
    """Disable/remove the ``mlflow-agy-tracing`` hook and mark config disabled.

    Returns True if anything was found and disabled/removed.
    """
    changed = False
    hooks_path = config_dir / HOOKS_FILENAME
    if hooks_path.exists():
        hooks_data = _load_json(hooks_path)
        if HOOK_NAME in hooks_data:
            del hooks_data[HOOK_NAME]
            _save_json(hooks_path, hooks_data)
            changed = True

    config_path = config_dir / CONFIG_FILENAME
    if config_path.exists():
        cfg = _load_json(config_path)
        if cfg.get("enabled", True):
            cfg["enabled"] = False
            _save_json(config_path, cfg)
            changed = True

    return changed


def get_hook_status(config_dir: Path) -> dict[str, Any]:
    """Inspect hook and config installation status for a single scope directory."""
    hooks_path = config_dir / HOOKS_FILENAME
    config_path = config_dir / CONFIG_FILENAME

    hooks_data = _load_json(hooks_path)
    hook_entry = hooks_data.get(HOOK_NAME)
    hook_installed = isinstance(hook_entry, dict) and bool(hook_entry.get("enabled", True))
    hook_command = None
    if isinstance(hook_entry, dict):
        stop_handlers = hook_entry.get("Stop") or []
        if stop_handlers and isinstance(stop_handlers[0], dict):
            hook_command = stop_handlers[0].get("command")

    cfg_data = _load_json(config_path)
    cfg_enabled = bool(cfg_data.get("enabled", True)) if cfg_data else False

    return {
        "config_dir": str(config_dir),
        "hooks_path": str(hooks_path),
        "config_path": str(config_path),
        "hook_installed": hook_installed,
        "hook_command": hook_command,
        "config_exists": config_path.exists(),
        "enabled": hook_installed and (cfg_enabled if config_path.exists() else True),
        "tracking_uri": _get_field(cfg_data, "trackingUri", "tracking_uri"),
        "databricks_profile": _get_field(cfg_data, "databricksProfile", "databricks_profile"),
        "experiment_id": _get_field(cfg_data, "experimentId", "experiment_id"),
        "experiment_name": _get_field(cfg_data, "experimentName", "experiment_name"),
        "trace_location": _get_field(cfg_data, "traceLocation", "trace_location"),
    }
