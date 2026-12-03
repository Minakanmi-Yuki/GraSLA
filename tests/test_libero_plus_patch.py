import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

from benchmarks.common import EPISODES, LIMITS, protocol, rollout, summary
from benchmarks.libero_plus import corrected_language_from_filename, state_path
from benchmarks.libero_plus.corrected_instructions import training_tasks


def test_corrected_filename_language(monkeypatch):
    suite = "libero_spatial"
    base, instruction = next(iter(training_tasks()[suite].items()))
    suffixes = ["_view_0_0_100_0_0_initstate_1", "_add_1", "_light_2", "_language_2"]
    registry = ModuleType("libero.libero.benchmark.libero_suite_task_map")
    registry.libero_task_map = {suite: [base + suffix for suffix in suffixes]}
    monkeypatch.setitem(sys.modules, registry.__name__, registry)
    calls = []

    def original(suite, filename):
        calls.append(filename)
        return "pick the dish up"

    for suffix in suffixes[:3]:
        assert corrected_language_from_filename(suite, base + suffix + ".bddl", original) == instruction
    assert not calls
    assert corrected_language_from_filename(suite, base + suffixes[-1] + ".bddl", original) == "pick the dish up"
    assert len(calls) == 1


def test_official_initial_state():
    assert state_path("suite", "dish_language_1_view_2") == Path("suite/dish.pruned_init")
    assert state_path("suite", "dish_tb_4") == Path("suite/dish.pruned_init")
    assert state_path("suite", "dish_add_4") == Path("libero_newobj/suite/dish_add_4.pruned_init")


def test_overall_is_episode_weighted():
    rows = [{"weights": "raw", "category": "one", "episodes": [{"success": True}]},
            {"category": "two", "episodes": [{"success": False}] * 3}]
    args = SimpleNamespace(kind="libero_plus", smoke=True, rollouts=2, **protocol("libero_plus"))
    result = summary(args, rows)
    assert result["overall"] == 0.25
    assert result["protocol_episodes"] == 10030
    assert result["ema_decay"] is None and result["ema_updates"] is None
    args.smoke = False
    assert summary(args, rows)["overall"] == 0.25
    assert list(result["max_steps"].values()) == [660, 840, 900, 1560]


def test_released_defaults():
    from benchmarks.libero_pro import CATEGORIES
    for kind, tasks in [("libero", 40), ("libero_plus", 10030), ("libero_pro", 160)]:
        cfg = protocol(kind)
        assert cfg["benchmark"] == kind
        assert cfg["gpus"] == [0, 1, 2, 3] and cfg["seed"] == 7
        assert cfg["weights"] == "ema" and cfg["ema_decay"] == 0.999
        assert cfg["action_horizon"] == cfg["execution_steps"] == 12
        assert cfg["batch_size"] == 1 and cfg["wait_steps"] == 10
        assert cfg["rollouts_per_task"] * tasks == EPISODES[kind]
        assert [n * cfg["max_steps_multiplier"] for n in LIMITS.values()] == [660, 840, 900, 1560]
    assert list(CATEGORIES) == protocol("libero_pro")["categories"] == ["object", "position", "semantic", "task"]


def test_training_instruction_padding(tmp_path):
    import yaml
    from grasla.config import GraSLAConfig
    from grasla.resources import project_root

    path = project_root() / "configs/train_libero_4gpu.yaml"
    lengths = {"libero_10": 21, "libero_goal": 11, "libero_object": 14, "libero_spatial": 21}
    expected = {instruction: lengths[suite] for suite, tasks in training_tasks().items()
                for instruction in tasks.values()}
    for config in (GraSLAConfig(), GraSLAConfig.from_dict({}), GraSLAConfig.load(path)):
        assert config.text.padding_length_by_instruction == expected

    custom = tmp_path / "config.yaml"
    for text, expected in [({"padding_length": 64}, None),
                           ({"padding_length_by_instruction": {}}, {}),
                           ({"padding_length_by_instruction": {"pick it up": 8}}, {"pick it up": 8})]:
        custom.write_text(yaml.safe_dump({"text": text}))
        assert GraSLAConfig.load(custom).text.padding_length_by_instruction == expected


def test_published_episode_end_conditions():
    import numpy as np

    class Simulator:
        def __init__(self):
            self.steps = 0

        def reset(self):
            self.steps = 0

        def set_init_state(self, state):
            return state

        def step(self, action):
            self.steps += 1
            return None, 0, self.steps == 13, {}

        def check_success(self):
            return self.steps == 12

    policy = SimpleNamespace(predict_chunk=lambda *_: np.zeros((12, 7)))
    for kind in EPISODES:
        args = SimpleNamespace(kind=kind, **protocol(kind))
        event = rollout(args, Simulator(), policy, None, "open drawer", 1560)
        assert event == {"action_chunks": 1, "steps": 2 if kind == "libero_pro" else 3, "success": True}
