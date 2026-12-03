"""Read the standard suites in their published task order."""
from contextlib import redirect_stdout
from io import StringIO

from .. import libero_plus


def tasks(root, data, suites, plus=False):
    from libero.libero import benchmark

    if plus:
        categories = libero_plus.classifications(root)
    rows = []
    for suite in suites:
        with redirect_stdout(StringIO()):
            bench = benchmark.get_benchmark_dict()[suite](task_order_index=0)
        for index in range(bench.n_tasks):
            task = bench.get_task(index)
            bddl = data / "bddl_files" / task.problem_folder / task.bddl_file
            state = data / "init_files" / task.problem_folder / task.init_states_file
            category = suite
            if plus:
                category = categories[suite][task.name]
                state = data / "init_files" / libero_plus.state_path(task.problem_folder, task.name)
            rows.append(dict(suite=suite, name=task.name, category=category, index=index,
                             instruction=task.language, bddl=str(bddl), states=str(state)))
    return rows
