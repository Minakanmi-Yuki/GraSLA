"""Resolve base task instructions for non-language LIBERO+ perturbations."""
from functools import lru_cache
import json
from pathlib import Path


@lru_cache(maxsize=1)
def training_tasks():
    return json.loads(Path(__file__).with_name('base_training_instructions.json').read_text())


def corrected_language_from_filename(suite_name, filename, released_resolver):
    tasks = training_tasks()
    if suite_name not in tasks:
        return released_resolver(suite_name, filename)
    if not isinstance(filename, str) or not filename.endswith('.bddl'):
        raise ValueError('A registered .bddl filename is required')
    name = filename[:-5]
    from libero.libero.benchmark.libero_suite_task_map import libero_task_map
    if name not in libero_task_map[suite_name] and name not in tasks[suite_name]:
        raise ValueError('Unregistered LIBERO+ variant: ' + name)
    if '_language_' in name:
        return released_resolver(suite_name, filename)
    candidates = [base for base in tasks[suite_name]
                  if name == base or name.startswith(base + '_')]
    if not candidates:
        raise ValueError('No canonical training task for LIBERO+ variant: ' + name)
    base = max(candidates, key=len)
    return tasks[suite_name][base]
