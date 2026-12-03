"""Loading of YAML configuration with environment-variable overrides."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
PATH_KEYS = ("DATA_ROOT", "ZIP_LOCAL_PATH", "ZIP_DRIVE_PATH", "CACHE_ROOT", "RESULTS_ROOT")


def _load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_paths() -> dict[str, Path]:
    """Read configs/paths.yaml; CARE_<KEY> environment variables take precedence."""
    cfg_file = Path(os.environ.get("CARE_PATHS_YAML", REPO_ROOT / "configs" / "paths.yaml"))
    raw = _load_yaml(cfg_file)
    out = {}
    for key in PATH_KEYS:
        out[key] = Path(os.environ.get(f"CARE_{key}", raw[key]))
    return out


def load_dataset_cfg() -> dict:
    cfg_file = Path(os.environ.get("CARE_DATASET_YAML", REPO_ROOT / "configs" / "dataset.yaml"))
    return _load_yaml(cfg_file)


def load_protocol_cfg() -> dict:
    cfg_file = Path(os.environ.get("CARE_PROTOCOL_YAML", REPO_ROOT / "configs" / "protocol.yaml"))
    return _load_yaml(cfg_file)


def load_pilot_cfg() -> dict:
    cfg_file = Path(os.environ.get("CARE_PILOT_YAML", REPO_ROOT / "configs" / "pilot.yaml"))
    return _load_yaml(cfg_file)


def audit_dir(paths: dict[str, Path]) -> Path:
    d = paths["RESULTS_ROOT"] / "00_audit"
    d.mkdir(parents=True, exist_ok=True)
    return d
