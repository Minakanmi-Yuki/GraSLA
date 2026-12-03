"""Resolve LIBERO+ instructions and initial states."""
import json
from dataclasses import replace
from pathlib import Path

from .corrected_instructions import corrected_language_from_filename


def patch(benchmark):
    original = getattr(benchmark, "_released_grab_language_from_filename", benchmark.grab_language_from_filename)

    def resolve(suite, filename):
        return corrected_language_from_filename(suite, filename, original)

    benchmark.grab_language_from_filename = resolve
    for suite, tasks in benchmark.task_maps.items():
        for name, task in tasks.items():
            tasks[name] = task._replace(language=resolve(suite, task.bddl_file))


def classifications(root):
    data = json.loads((root / "libero/libero/benchmark/task_classification.json").read_text())
    return {suite: {item["name"]: item["category"] for item in items} for suite, items in data.items()}


def state_path(directory, name):
    """Resolve official state files while preserving the virtual BDDL name for rendering."""
    import re

    if "_add_" in name or "_level" in name:
        return Path("libero_newobj") / directory / (name + ".pruned_init")
    for suffix in ("_language_", "_view_", "_light_"):
        name = name.split(suffix)[0]
    name = re.sub(r"_(?:table|tb)_\d+", "", name)
    return Path(directory) / (name + ".pruned_init")


def apply(policy, task):
    model = policy.policy.model
    ids = model.text_encoder.tokenizer(task["instruction"], truncation=False)["input_ids"]
    if len(ids) > 64:
        raise ValueError(f"LIBERO+ instruction exceeds 64 tokens: {task['name']}")
    config = replace(model.config.text, max_length=64, padding_length=64, padding_length_by_instruction={})
    model.config.text = model.text_encoder.config = policy.sample_config.text = config
    return {"profile": "text64", "padding_length": 64, "token_count": len(ids)}
