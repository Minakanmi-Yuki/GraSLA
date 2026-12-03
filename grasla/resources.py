"""Resolve paths for model assets and training data."""
from __future__ import annotations
import os
from pathlib import Path
import re
import sys

def project_root():
    override = os.environ.get("GRASLA_PROJECT_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    source = Path(__file__).resolve().parents[1]
    if (source / "pyproject.toml").is_file():
        return source
    return Path(sys.prefix) / "share" / "grasla"

def defaults():
    root = project_root()
    assets = Path(os.environ.get("GRASLA_ASSET_ROOT", root / "assets")).expanduser()
    data = Path(os.environ.get("GRASLA_DATA_ROOT", root / "data")).expanduser()
    return {
        "GRASLA_PROJECT_ROOT": str(root),
        "GRASLA_ASSET_ROOT": str(assets),
        "GRASLA_DATA_ROOT": str(data),
        "GRASLA_GSNET_FEATURE_ROOT": str(data / "openvla1693_gsnet_features"),
        "GRASLA_RUN_ROOT": str(root / "outputs"),
        "GRASLA_UTONIA_ROOT": str(root / "third_party" / "Utonia"),
        "GRASLA_UTONIA_CHECKPOINT": str(assets / "utonia" / "utonia.pth"),
        "GRASLA_BERT_DIR": str(assets / "bert-base-uncased"),
        "GRASLA_FUSION_CHECKPOINT": str(assets / "GroundingDINO" / "groundingdino_swint_ogc.pth"),
        "GRASLA_GSNET_ROOT": str(root / "third_party" / "GSNet"),
        "GRASLA_GSNET_CHECKPOINT": str(assets / "GSNet" / "minkuresunet_realsense.tar"),
        "GRASLA_STATS_PATH": str(root / "configs" / "stats" / "libero_all4_stats.json"),
    }

def resource_path(value, variable=None, *, allow_model_name=False):
    """Expand environment variables and resolve project-relative paths while preserving model
    identifiers.
    """
    if variable and variable in os.environ:
        value = os.environ[variable]
    if not value:
        return value
    values = defaults()
    values.update(os.environ)
    def expand(match):
        name = match.group(1) or match.group(2)
        if name not in values:
            raise ValueError(f"Undefined resource variable: {name}")
        return values[name]
    value = re.sub(r"\$\{([A-Za-z_]\w*)\}|\$([A-Za-z_]\w*)", expand, str(value))
    path = Path(value).expanduser()
    if path.is_absolute():
        return str(path)
    if allow_model_name and ("/" not in value or (not value.startswith(".") and not path.exists()
            and len(path.parts) == 2 and not value.startswith(("assets/","data/","outputs/","third_party/")))):
        return value
    return str((project_root() / path).resolve())

def resolve_config_paths(payload):
    result = {section: dict(values) for section, values in payload.items()}
    fields = {
        "point": {"checkpoint": ("GRASLA_UTONIA_CHECKPOINT", True), "repo_path": ("GRASLA_UTONIA_ROOT", False)},
        "text": {"model_name_or_path": ("GRASLA_BERT_DIR", True)},
        "fusion": {"init_checkpoint": ("GRASLA_FUSION_CHECKPOINT", False)},
        "data": {"manifest": (None, False), "validation_manifest": (None, False),
                 "stats_path": ("GRASLA_STATS_PATH", False), "grasp_selection_cache_dir": (None, False)},
        "train": {"output_dir": (None, False)},
    }
    for section, entries in fields.items():
        for key, (env, identifier) in entries.items():
            if key in result.get(section, {}):
                # Override the path only when the initializer is enabled.
                if section == "fusion" and not result[section][key]:
                    continue
                result[section][key] = resource_path(result[section][key], env, allow_model_name=identifier)
    return result
