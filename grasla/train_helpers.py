"""Training schedules, checkpoint checks and run bookkeeping."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import math
import os
import signal
import threading

import torch


class StopRequest:
    """Record a stop signal for the next optimizer-update boundary."""
    def __init__(self):
        self.signal, self.previous = None, {}

    def __enter__(self):
        if threading.current_thread() is threading.main_thread():
            for number in (signal.SIGTERM, signal.SIGINT):
                self.previous[number] = signal.signal(number, self._request)
        return self

    def _request(self, number, frame):
        self.signal = number

    def __exit__(self, *args):
        for number, handler in self.previous.items():
            signal.signal(number, handler)


@contextmanager
def _run_lock(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'run.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Another training process holds {output / "run.lock"}') from error
        lock.seek(0)
        lock.truncate()
        lock.write(str(os.getpid()) + '\n')
        lock.flush()
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _repair_jsonl_tail(path):
    if not path.exists():
        return 0
    with path.open('rb+') as stream:
        stream.seek(0, os.SEEK_END)
        end = stream.tell()
        if not end:
            return 0
        stream.seek(end - 1)
        if stream.read(1) == b'\n':
            return 0
        cursor, boundary = end, 0
        while cursor:
            start = max(0, cursor - 65536)
            stream.seek(start)
            newline = stream.read(cursor - start).rfind(b'\n')
            if newline >= 0:
                boundary = start + newline + 1
                break
            cursor = start
        stream.truncate(boundary)
        stream.flush()
        os.fsync(stream.fileno())
    return end - boundary


def _event(log_path, run_id, event, **fields):
    record = {'time': datetime.now(timezone.utc).isoformat(), 'run_id': run_id, 'event': event, **fields}
    encoded = json.dumps(record, allow_nan=False)
    with log_path.open('a') as stream:
        stream.write(encoded + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    print(encoded, flush=True)


def learning_rate_factor(train_config, completed_updates):
    warmup = train_config.warmup_steps
    if warmup and completed_updates < warmup:
        if train_config.warmup_step_offset == 0:
            return train_config.warmup_start_factor + (1 - train_config.warmup_start_factor) * completed_updates / warmup
        progress = (completed_updates + train_config.warmup_step_offset) / warmup
        return train_config.warmup_start_factor + (1 - train_config.warmup_start_factor) * progress
    if train_config.min_lr_ratio == 1:
        return 1.
    progress = min(1., max(0., (completed_updates - warmup) / max(1, train_config.steps - warmup)))
    return train_config.min_lr_ratio + (1 - train_config.min_lr_ratio) * .5 * (1 + math.cos(math.pi * progress))


def _finite_checkpoint_state(model, optimizer, ema=None, step=None):
    for name, value in model.state_dict().items():
        if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all():
            raise FloatingPointError(f'Nonfinite model parameter: {name}')
    for state in optimizer.state.values():
        for value in state.values():
            if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
                raise FloatingPointError('Nonfinite optimizer state')
    if ema is not None:
        ema.validate(step)


