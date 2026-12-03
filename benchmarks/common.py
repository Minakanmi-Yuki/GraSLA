"""Single-pass LIBERO evaluation with one policy and simulator per GPU."""
import argparse
from collections import Counter
import json
import multiprocessing
import os
from pathlib import Path
import sys

from grasla.online_policy import seed_rng

LIMITS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
EPISODES = {"libero": 2000, "libero_plus": 10030, "libero_pro": 8000}


def protocol(kind):
    import yaml
    from grasla.resources import project_root
    return yaml.safe_load((project_root() / "configs/eval" / f"{kind}.yaml").read_text())


def mount(kind, root, data, output):
    """Give the simulator its own namespace and asset configuration."""
    from . import libero_plus

    os.environ["GRASLA_BENCHMARK_ROOT"] = str(root)
    overlay = "libero_pro" if kind == "libero_pro" else "libero_plus"
    sys.path[:0] = [str(Path(__file__).parent / overlay / "overlay"), str(root)]
    os.environ["LIBERO_CONFIG_PATH"] = str(output / "simulator")
    base = root / "libero/libero"
    settings = {"benchmark_root": str(base), "assets": str(base / "assets"),
                "datasets": str(data / "datasets"), "bddl_files": str(data / "bddl_files"),
                "init_states": str(data / "init_files")}
    target = output / "simulator/config.yaml"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(settings))
    import libero.libero as simulator
    if Path(simulator.__file__).resolve() != (base / "__init__.py").resolve():
        raise ImportError("The simulator import resolved outside --benchmark-root")
    if kind == "libero_plus":
        from libero.libero import benchmark
        libero_plus.patch(benchmark)


def catalog(kind, root, data, smoke, categories=None):
    from . import libero, libero_pro

    if kind == "libero_pro":
        tasks = libero_pro.tasks(data, LIMITS, categories or libero_pro.CATEGORIES)
    else:
        tasks = libero.tasks(root, data, LIMITS, plus=kind == "libero_plus")
    if not tasks:
        raise ValueError(f"No evaluation tasks found for {kind}")
    if smoke:
        one_per_category = {}
        for task in tasks:
            one_per_category.setdefault(task["category"], task)
        tasks = list(one_per_category.values())
    return tasks


def make_env(kind, task, policy, horizon):
    options = dict(bddl_file_name=task["bddl"], camera_names=list(policy.camera_names),
                   camera_heights=policy.resolution, camera_widths=policy.resolution,
                   camera_depths=True, control_freq=20, horizon=horizon)
    if kind == "libero_pro":
        from libero.libero.envs.env_wrapper import ControlEnv
        return ControlEnv(**options, use_camera_obs=True, has_offscreen_renderer=True,
                          hard_reset=False, render_gpu_device_id=0)
    from libero.libero.envs import OffScreenRenderEnv
    return OffScreenRenderEnv(**options, controller="OSC_POSE")


def rollout(args, env, policy, state, instruction, limit):
    import numpy as np

    env.reset()
    obs = env.set_init_state(state)
    for _ in range(args.wait_steps):
        obs, _, _, _ = env.step([0., 0., 0., 0., 0., 0., -1.])
    steps = calls = 0
    while steps < limit:
        actions = np.asarray(policy.predict_chunk(env, obs, instruction), dtype=np.float32)
        if actions.shape != (args.action_horizon, 7) or not np.isfinite(actions).all():
            raise ValueError("The policy must return 12 finite seven-dimensional actions")
        calls += 1
        for action in actions[:min(args.execution_steps, limit - steps)]:
            obs, _, done, _ = env.step(action.tolist())
            steps += 1
            success = bool(env.check_success()) if args.kind == "libero_pro" else bool(done)
            if done or success:
                return {"steps": steps, "action_chunks": calls, "success": success}
    return {"steps": steps, "action_chunks": calls, "success": False}


def run_task(args, task, policy):
    import numpy as np
    import torch
    from . import libero_plus
    from .libero_pro import states, text_layout

    if args.kind == "libero_pro":
        initial = states.load_states(task["states"])
        layout = text_layout.apply(policy, task)
    else:
        initial = np.asarray(torch.load(task["states"], weights_only=False, map_location="cpu"))
        if args.kind == "libero_plus":
            if "_add_" in task["name"] or "_level" in task["name"]:
                initial = initial.reshape(1, -1)
            layout = libero_plus.apply(policy, task)
        else:
            text = policy.config.text
            layout = {"profile": "training", "bert_length":
                      (text.padding_length_by_instruction or {}).get(task["instruction"], text.padding_length)}
    seed_rng(args.seed)
    policy.set_proposal_seed(args.seed)
    max_steps = LIMITS[task["suite"]] * args.max_steps_multiplier
    env = make_env(args.kind, task, policy, max(1000, max_steps + args.wait_steps + 1))
    episodes = []
    try:
        env.seed(args.seed % 2**32)
        for index in range(args.rollouts):
            if args.kind == "libero_pro":
                seed_rng(args.seed + index)
                env.seed((args.seed + index) % 2**32)
            result = rollout(args, env, policy, initial[index], task["instruction"], max_steps)
            episodes.append({"initial_state": index, **result})
    finally:
        env.close()
    return {key: task[key] for key in ("category", "suite", "index", "name", "instruction")} | {
        "max_steps": max_steps, "text": layout, "episodes": episodes}


def worker(args, gpu, tasks):
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu, MUJOCO_EGL_DEVICE_ID=gpu,
                      MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")
    import torch
    from grasla.online_policy import OnlineGraSLAPolicy

    mount(args.kind, args.benchmark_root, args.data_root, args.output)
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    with OnlineGraSLAPolicy(args.checkpoint, device="cuda:0", weights=args.weights, seed=args.seed) as policy:
        info = policy.checkpoint_info
        if info["fallback"]:
            raise ValueError("Evaluation requires the requested checkpoint")
        if args.weights in ("raw", "ema") and info["weights"] != args.weights:
            raise ValueError(f"Expected {args.weights} weights, got {info['weights']}")
        for task, target in tasks:
            result = run_task(args, task, policy)
            result.update(gpu=gpu, weights=info["weights"], ema_decay=info.get("ema_decay"),
                          ema_updates=info.get("ema_updates"))
            tmp = target.with_suffix(".part")
            tmp.write_text(json.dumps(result) + "\n")
            tmp.replace(target)


def summary(args, records):
    totals, successes = Counter(), Counter()
    for row in records:
        group = row["category"]
        totals[group] += len(row["episodes"])
        successes[group] += sum(item["success"] for item in row["episodes"])
    n, correct = sum(totals.values()), sum(successes.values())
    expected = len(records) * args.rollouts
    if n != expected:
        raise ValueError(f"Expected {expected} completed episodes, found {n}")
    return dict(benchmark=args.kind, mode="smoke" if args.smoke else "full", episodes=n,
                successes=correct, overall=correct / n, protocol_episodes=EPISODES[args.kind],
                max_steps={s: v * args.max_steps_multiplier for s, v in LIMITS.items()},
                weights=records[0]["weights"], ema_decay=records[0].get("ema_decay"), ema_updates=records[0].get("ema_updates"),
                seed=args.seed, batch_size=args.batch_size,
                action_horizon=args.action_horizon, execution_steps=args.execution_steps, wait_steps=args.wait_steps,
                groups={g: {"successes": successes[g], "episodes": count} for g, count in totals.items()})


def main(kind, argv=None):
    parser = argparse.ArgumentParser(description=f"Run a single {kind.replace('_', ' ')} evaluation")
    defaults = protocol(kind)
    parser.set_defaults(**defaults)
    env_name = "GRASLA_" + kind.upper() + "_ROOT"
    parser.add_argument("--benchmark-root", type=Path, default=os.environ.get(env_name),
                        help=f"upstream checkout (default: ${env_name})")
    parser.add_argument("--data-root", type=Path, help="directory containing bddl_files and init_files")
    parser.add_argument("--checkpoint", type=Path, default=os.environ.get("GRASLA_CHECKPOINT"))
    parser.add_argument("--weights", choices=["auto", "raw", "ema"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", default=",".join(map(str, defaults["gpus"])))
    parser.add_argument("--rollouts-per-task", type=int)
    parser.add_argument("--max-steps-multiplier", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--smoke", action="store_true", help="one task per suite or perturbation")
    args = parser.parse_args(argv)
    if not args.benchmark_root or not args.checkpoint:
        parser.error("supply --benchmark-root and --checkpoint or their environment variables")
    if args.max_steps_multiplier < 1:
        parser.error("step multiplier must be positive")
    gpus = args.gpus.split(",")
    if not all(x.isdigit() for x in gpus) or len(set(gpus)) != len(gpus):
        parser.error("supply distinct, comma-separated GPU indices")
    args.kind = kind
    args.benchmark_root = args.benchmark_root.resolve()
    args.data_root = (args.data_root or args.benchmark_root / "libero/libero").resolve()
    args.output = args.output.resolve()
    args.checkpoint = args.checkpoint.resolve()
    args.rollouts = args.rollouts_per_task
    if args.smoke:
        args.rollouts = 2 if kind == "libero" else 1
    results = args.output / "tasks"
    results.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

    import fcntl
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        mount(kind, args.benchmark_root, args.data_root, args.output)
        tasks = catalog(kind, args.benchmark_root, args.data_root, args.smoke, getattr(args, "categories", None))
        pairs = [(t, results / f"{t['suite']}-{t['category']}-{t['index']}.json") for t in tasks]
        pending = [(t, p) for t, p in pairs if not p.is_file()]
        processes = []
        ctx = multiprocessing.get_context("spawn")
        try:
            for rank, gpu in enumerate(gpus):
                shard = pending[rank::len(gpus)]
                if shard:
                    process = ctx.Process(target=worker, args=(args, gpu, shard))
                    process.start()
                    processes.append(process)
            for process in processes:
                process.join()
                if process.exitcode != 0:
                    raise RuntimeError(f"Evaluation worker exited with code {process.exitcode}")
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                process.join()
        report = summary(args, [json.loads(p.read_text()) for _, p in pairs])
        (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))
