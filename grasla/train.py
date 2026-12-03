"""Train the LIBERO policy with torchrun, FP32 AdamW and EMA."""
import argparse
from contextlib import ExitStack, nullcontext
from datetime import timedelta
import json
import math
import os
import subprocess
import sys
from pathlib import Path
import time
import uuid

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from .config import GraSLAConfig
from .resources import project_root
from .data import EpisodeDataset, Normalizer, collate_samples
from .model import GraSLAPolicy, masked_action_loss
from .ema import create_ema
from .sampling import InfiniteEpisodeBatchSampler
from .training_acceleration import configure_training_execution
from .runtime import (capture_rng_state, checkpoint_config, configure_optimizer_execution,
                      optimizer_groups, precision_context, read_checkpoint,
                      restore_rng_state, retain_step_checkpoint, save_checkpoint, seed_everything,
                      to_device, validate_precision)
from .train_helpers import (StopRequest, _event, _finite_checkpoint_state,
                    _repair_jsonl_tail, _run_lock, learning_rate_factor)


def _checked(stage, function, world_size):
    """Propagate failures at non-collective startup/save stages to every rank."""
    result, error = None, None
    try:
        result = function()
    except Exception as caught:
        error = f'{type(caught).__name__}: {caught}'
    errors = [None] * world_size
    dist.all_gather_object(errors, error)
    if any(errors):
        detail = '; '.join(f'rank {rank}: {message}' for rank, message in enumerate(errors) if message)
        raise RuntimeError(f'DDP {stage} failed: {detail}')
    return result


def _launcher(config):
    config.train.validate()
    config.data.validate()
    values = {}
    for name in ('WORLD_SIZE', 'RANK', 'LOCAL_RANK'):
        try:
            values[name] = int(os.environ[name])
        except (KeyError, ValueError) as error:
            raise ValueError(f'DDP requires torchrun integer environment variable {name}') from error
    world_size, rank, local_rank = values['WORLD_SIZE'], values['RANK'], values['LOCAL_RANK']
    if world_size != config.train.world_size:
        raise ValueError(f'Launcher WORLD_SIZE={world_size} differs from train.world_size={config.train.world_size}')
    if not 0 <= rank < world_size or local_rank < 0:
        raise ValueError('Invalid DDP rank/local rank')
    device = torch.device(config.train.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available() or local_rank >= torch.cuda.device_count():
            raise ValueError('DDP local rank has no available CUDA device')
        # Select the rank's GPU before any CUDA RNG or NCCL object collective.
        torch.cuda.set_device(local_rank)
        device = torch.device('cuda', local_rank)
    elif device.type != 'cpu':
        raise ValueError('DDP supports CUDA/NCCL or CPU/Gloo only')
    validate_precision(config, device)
    return rank, world_size, device


def train(config, resume=None):
    """Train to the configured number of optimizer updates and save checkpoints at update
    boundaries.
    """
    rank, world_size, device = _launcher(config)
    owns_group = not dist.is_initialized()
    if owns_group:
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo',
                                timeout=timedelta(seconds=180))
    elif dist.get_rank() != rank or dist.get_world_size() != world_size:
        raise ValueError('Initialized process group does not match launcher ranks')
    try:
        output = Path(config.train.output_dir)
        with ExitStack() as stack:
            _checked('output lock', lambda: stack.enter_context(_run_lock(output)) if rank == 0 else None,
                     world_size)
            stop = stack.enter_context(StopRequest())
            return _train(config, output, resume, stop, rank, world_size, device)
    finally:
        if owns_group:
            dist.destroy_process_group()


def _train(config, output, resume, stop, rank, world_size, device):
    seed_everything(config.train.seed)
    latest = output / 'latest.pt'
    def prepare_data():
        if not resume and (latest.exists() or (output / 'previous.pt').exists()):
            raise FileExistsError('Output already contains checkpoints; explicitly resume or choose a new output directory')
        normalizer = Normalizer.from_config(config)
        dataset = EpisodeDataset(config)
        if len(dataset) < config.train.batch_size * world_size:
            raise ValueError('Dataset must contain at least batch_size * world_size distinct observations')
        return normalizer, dataset
    normalizer, dataset = _checked('dataset', prepare_data, world_size)
    batch_size, accumulation = config.train.batch_size, config.train.gradient_accumulation_steps
    global_microbatch = batch_size * world_size
    effective_batch = global_microbatch * accumulation
    shared = [None] * world_size
    dist.all_gather_object(shared, normalizer.to_dict())
    if any(value != shared[0] for value in shared):
        raise ValueError('Ranks disagree on normalization statistics')
    checkpoint, resume_state = None, None
    step, consumed_microbatches = 0, 0
    if resume:
        checkpoint = _checked('checkpoint selection', lambda: read_checkpoint(resume) if rank == 0 else None,
                              world_size)
        source = [checkpoint['load_info'] if rank == 0 else None]
        dist.broadcast_object_list(source, src=0)
        if rank != 0:
            # Share the resolved checkpoint path across ranks.
            checkpoint = _checked('checkpoint loading', lambda: read_checkpoint(source[0]['source'], fallback=False),
                                  world_size)
        else:
            _checked('checkpoint loading', lambda: None, world_size)
        def validate_resume():
            previous_config = checkpoint_config(checkpoint).to_dict()
            for component in ('point', 'text', 'grasp', 'fusion', 'action'):
                if previous_config[component] != config.to_dict()[component]:
                    raise ValueError(f'Resume configuration mismatch: {component}')
            if checkpoint['normalizer'] != normalizer.to_dict():
                raise ValueError('Resume normalization statistics differ from checkpoint')
            if 'optimizer' not in checkpoint or checkpoint['format_version'] != 2:
                raise ValueError('Resume requires a training checkpoint containing optimizer state')
            return checkpoint.get('training_state') or {}
        resume_state = _checked('checkpoint validation', validate_resume, world_size)
        step = checkpoint['step']
        consumed_microbatches = int(resume_state.get('consumed_microbatches', step * accumulation))
    stream_sampler = _checked('stream sampler initialization', lambda: InfiniteEpisodeBatchSampler(
        dataset, batch_size, config.train.seed, rank=rank, world_size=world_size,
        episode_shuffle_buffer=config.data.episode_shuffle_buffer,
        step_mix_buffer_size=config.data.step_mix_buffer_size,
        shuffle_steps_within_episode=config.data.shuffle_steps_within_episode,
        start_batch=consumed_microbatches, num_workers=config.data.num_workers,
        suite_order=config.data.sampling_suite_order or None), world_size)
    torch.set_float32_matmul_precision(config.train.float32_matmul_precision)
    def prepare_model():
        model = GraSLAPolicy(config)
        if checkpoint is None and config.fusion.init_checkpoint:
            model.initialize_pretrained_fusion()
        elif checkpoint is not None:
            model.fusion_initialization = checkpoint.get('fusion_initialization')
        model.to(device)
        optimizer = torch.optim.AdamW(optimizer_groups(model, config), weight_decay=config.train.weight_decay,
                                      betas=(config.train.adam_beta1, config.train.adam_beta2), eps=config.train.adam_eps)
        if checkpoint is not None:
            model.load_state_dict(checkpoint['model'], strict=True)
            optimizer.load_state_dict(checkpoint['optimizer'])
        return model, optimizer
    model, optimizer = _checked('model initialization', prepare_model, world_size)
    optimizer_execution = _checked('optimizer execution', lambda: configure_optimizer_execution(optimizer), world_size)
    training_execution = _checked('training execution',
        lambda: configure_training_execution(model, config, device), world_size)
    # Utonia's mask token and empty modality branches may be unused.
    parallel = DistributedDataParallel(model, device_ids=[device.index] if device.type == 'cuda' else None,
                                       find_unused_parameters=True, broadcast_buffers=True)
    # Initialize EMA from synchronized DDP weights.
    ema = _checked('EMA initialization', lambda: create_ema(model, config, checkpoint), world_size)
    parallel.train()
    run_id, log_path = uuid.uuid4().hex, output / 'metrics.jsonl'
    def start_log():
        _repair_jsonl_tail(log_path)
        (output / 'config.json').write_text(json.dumps(config.to_dict(), indent=2))
        fusion_init = getattr(model, 'fusion_initialization', None)
        _event(log_path, run_id, 'start', step=step, target_steps=config.train.steps, samples=len(dataset),
               world_size=world_size, backend=dist.get_backend(), batch_size=batch_size,
               gradient_accumulation_steps=accumulation, effective_batch_size=effective_batch,
               num_workers=config.data.num_workers, precision=config.train.precision,
               point_backbone_precision=config.point.backbone_precision,
               optimizer_execution=optimizer_execution, training_execution=training_execution,
               ema_decay=config.train.ema_decay, ema_updates=ema.num_updates if ema is not None else None,
               fusion_initialized_tensors=fusion_init.get('mapped_tensors') if isinstance(fusion_init, dict) else 0,
               trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
               total_parameters=sum(p.numel() for p in model.parameters()),
               resume=checkpoint['load_info']['source'] if checkpoint else None)
    _checked('start logging', start_log if rank == 0 else lambda: None, world_size)
    rank_states = resume_state.get('rank_states', []) if resume_state else []
    if len(rank_states) == world_size and 'rng' in rank_states[rank]:
        _checked('RNG restoration', lambda: restore_rng_state(rank_states[rank]['rng'], device),
                 world_size)
    else:
        seed_everything(config.train.seed + rank)
    del checkpoint, resume_state
    last_saved_step, iterator, loader = None, None, None

    def emit(event, **fields):
        if rank == 0:
            _event(log_path, run_id, event, **fields)

    def commit(reason):
        nonlocal last_saved_step
        if last_saved_step == step:
            return
        _checked('checkpoint finite validation', lambda: _finite_checkpoint_state(model, optimizer, ema, step), world_size)
        rank_state = {'rank': rank, 'rng': capture_rng_state(device), 'consumed_microbatches': consumed_microbatches}
        rank_states = [None] * world_size
        dist.all_gather_object(rank_states, rank_state)
        state = {'version': 3, 'run_id': run_id, 'reason': reason,
                 'rank_states': rank_states, 'consumed_microbatches': consumed_microbatches}
        _checked('checkpoint save', lambda: save_checkpoint(latest, model, optimizer, config, normalizer,
                 step, training_state=state, ema=ema) if rank == 0 else None, world_size)
        last_saved_step = step
        snapshot = None
        if config.train.keep_step_checkpoints and step > 0 and step % config.train.save_every == 0:
            snapshot = _checked('numbered checkpoint save', lambda: retain_step_checkpoint(
                latest, step, keep_existing=reason == 'resume_boundary') if rank == 0 else None, world_size)
        _checked('checkpoint logging', lambda: emit('checkpoint', step=step, reason=reason,
                 path=str(latest.resolve()),
                 step_checkpoint=snapshot,
                 consumed_microbatches=consumed_microbatches,
                 ema_updates=ema.num_updates if ema is not None else None), world_size)

    def fetch():
        nonlocal iterator, loader, consumed_microbatches
        if iterator is None:
            generator = torch.Generator().manual_seed(
                (config.train.seed + rank + 2147483647) % (2**63))
            workers = config.data.num_workers
            loader = DataLoader(dataset, batch_sampler=stream_sampler, num_workers=workers,
                                collate_fn=collate_samples, generator=generator,
                                pin_memory=device.type == 'cuda', persistent_workers=workers > 0,
                                **({'multiprocessing_context': 'spawn'} if workers else {}))
            iterator = iter(loader)
        batch = next(iterator)
        consumed_microbatches += 1
        return batch

    def stopped():
        requested = torch.tensor(stop.signal or 0, dtype=torch.int64, device=device)
        dist.all_reduce(requested, op=dist.ReduceOp.MAX)
        if int(requested):
            stop.signal = int(requested)
        return stop.signal is not None

    phase = 'initial_checkpoint'
    try:
        commit('resume_boundary' if resume else 'initial_boundary')
        while step < config.train.steps and not stopped():
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            started = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            local_weight, local_samples = 0, 0
            losses = []
            factor = learning_rate_factor(config.train, step)
            for group in optimizer.param_groups:
                scale = config.train.backbone_lr_scale if group['name'] == 'pretrained_backbones' else 1.
                group['lr'] = config.train.lr * scale * factor
            for microbatch in range(accumulation):
                phase = 'data'
                batch = fetch()
                weight = int(batch['action_mask'].sum())
                local_weight += weight
                local_samples += len(batch['state'])
                batch = to_device(batch, device)
                phase = 'forward_backward'
                with parallel.no_sync() if microbatch + 1 < accumulation else nullcontext():
                    with precision_context(config, device):
                        prediction = parallel(batch)
                        loss = (masked_action_loss(prediction, batch['actions'], batch['action_mask'])
                                if weight else prediction.sum() * 0.)
                        backward_loss = loss / accumulation
                    prediction_dtype, loss_dtype = str(prediction.dtype), str(loss.dtype)
                    losses.append(loss.detach())
                    backward_loss.backward()
                del batch, prediction, loss, backward_loss
            phase = 'deferred_loss_validation'
            weighted_loss = 0.
            for value in torch.stack(losses).tolist():
                if not math.isfinite(value):
                    raise FloatingPointError(f'Non-finite loss before optimizer update {step + 1} on rank {rank}')
                weighted_loss += value
            totals = torch.tensor([weighted_loss, local_weight, local_samples], dtype=torch.float64, device=device)
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
            global_loss, total_weight, samples = totals.tolist()
            total_weight, samples = int(total_weight), int(samples)
            phase = 'effective_batch_validation'
            target_batch = config.train.target_effective_batch_size
            if samples != effective_batch or (target_batch is not None and samples != target_batch):
                raise RuntimeError(f'Actual global effective batch {samples} != expected {effective_batch}')
            if total_weight < 1:
                raise ValueError('Global update contains no valid action timesteps')
            # DDP averages the accumulated gradients across ranks.
            reported_loss = global_loss / (world_size * accumulation)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip, error_if_nonfinite=True)
            phase = 'optimizer_step'
            optimizer.step()
            if ema is not None:
                phase = 'ema_update'
                ema.update()
            step += 1
            phase = 'completed_update'
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            emit('step', step=step, microbatches=accumulation,
                 world_size=world_size, batch_size=batch_size, global_microbatch_size=global_microbatch,
                 loss=reported_loss, grad_norm=float(norm),
                 consumed_microbatches=consumed_microbatches,
                 samples=samples, valid_action_timesteps=total_weight,
                 effective_batch_size=samples,
                 prediction_dtype=prediction_dtype, loss_dtype=loss_dtype,
                 elapsed_seconds=time.monotonic() - started, lr=[group['lr'] for group in optimizer.param_groups])
            stop_now = stopped()
            if step % config.train.save_every == 0 or step == config.train.steps or stop_now:
                phase = 'checkpoint'
                commit('signal' if stop_now else 'scheduled')
        phase = 'final_checkpoint'
        commit('signal' if stop.signal is not None else 'complete')
        emit('stopped' if stop.signal is not None else 'complete', step=step, signal=stop.signal,
             consumed_microbatches=consumed_microbatches,
             checkpoint=str(latest.resolve()))
    except (Exception, KeyboardInterrupt) as error:
        try:
            emit('error', step=step, phase=phase, rank=rank, error_type=type(error).__name__, message=str(error),
                 last_committed_step=last_saved_step, checkpoint=str(latest.resolve()), in_flight_state_saved=False)
        except OSError:
            pass
        raise
    finally:
        iterator, loader = None, None
    return latest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=project_root() / 'configs/train_libero_4gpu.yaml')
    parser.add_argument('--manifest')
    parser.add_argument('--world-size', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--grad-accum', dest='gradient_accumulation_steps', type=int)
    parser.add_argument('--device')
    parser.add_argument('--steps', type=int, help='Total optimizer updates, including resumed updates')
    parser.add_argument('--output-dir')
    parser.add_argument('--resume', help='Distributed checkpoint or directory; corrupt latest falls back to previous')
    args = parser.parse_args()
    config = GraSLAConfig.load(args.config)
    if args.world_size is not None:
        config.train.world_size = args.world_size
    elif 'WORLD_SIZE' in os.environ:
        config.train.world_size = int(os.environ['WORLD_SIZE'])
    if 'RANK' not in os.environ:
        subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                        '--nproc_per_node', str(config.train.world_size), '-m', 'grasla.train',
                        *sys.argv[1:]], check=True)
        return
    for name in ('batch_size', 'gradient_accumulation_steps', 'device', 'steps', 'output_dir'):
        if getattr(args, name) is not None:
            setattr(config.train, name, getattr(args, name))
    if args.manifest:
        config.data.manifest = args.manifest
    checkpoint = train(config, args.resume)
    if int(os.environ['RANK']) == 0:
        print(f'checkpoint={checkpoint}', flush=True)


if __name__ == '__main__':
    main()
