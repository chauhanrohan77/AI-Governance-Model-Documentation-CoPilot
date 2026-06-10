from __future__ import annotations
import json
from pathlib import Path
from src.schema import AISystemIntake

_VALID_AUTONOMY = {"fully_automated", "human_in_loop", "human_on_loop", "advisory"}
_VALID_SCALES = {"individual", "organisation", "national", "cross_border"}


def load_from_json(path: str | Path) -> AISystemIntake:
    data = json.loads(Path(path).read_text())
    return load_from_dict(data)


def load_batch_from_json(path: str | Path) -> list[AISystemIntake]:
    data = json.loads(Path(path).read_text())
    if not isinstance(data, list):
        raise ValueError("Batch intake JSON must be a top-level array.")
    return [load_from_dict(item) for item in data]


def load_from_dict(d: dict) -> AISystemIntake:
    fields = {k: v for k, v in d.items() if k != "ground_truth_labels"}
    return AISystemIntake(**fields)


def validate(intake: AISystemIntake) -> list[str]:
    errors: list[str] = []
    if not intake.system_id:
        errors.append("system_id is required")
    if not intake.system_name:
        errors.append("system_name is required")
    if not intake.purpose:
        errors.append("purpose is required")
    if not intake.use_case_tags and not intake.deployment_sectors:
        errors.append("At least one of use_case_tags or deployment_sectors must be provided")
    if intake.autonomy_level not in _VALID_AUTONOMY:
        errors.append(f"autonomy_level must be one of {_VALID_AUTONOMY}")
    if intake.estimated_scale not in _VALID_SCALES:
        errors.append(f"estimated_scale must be one of {_VALID_SCALES}")
    return errors
