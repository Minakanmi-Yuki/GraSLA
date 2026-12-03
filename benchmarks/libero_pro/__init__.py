"""Official LIBERO-Pro object, position, semantic and task variants."""

from .text_profile import language_block

CATEGORIES = {"object": "object", "position": "swap", "semantic": "lan", "task": "task"}


def tasks(data, suites, categories):
    from libero.libero.benchmark.libero_suite_task_map import libero_task_map

    rows = []
    for category in categories:
        suffix = CATEGORIES[category]
        for suite in suites:
            directory = f"{suite}_{suffix}"
            for index, name in enumerate(libero_task_map[suite]):
                bddl = data / "bddl_files" / directory / (name + ".bddl")
                state = data / "init_files" / directory / (name + ".pruned_init")
                rows.append(dict(suite=suite, name=name, category=category, index=index,
                                 bddl=str(bddl), states=str(state), instruction=language_block(bddl)))
    return rows
