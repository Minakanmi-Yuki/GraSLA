"""Sample episode timesteps across suites using disjoint rank shards and buffered shuffling."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from itertools import islice
from numbers import Integral
import random

import numpy as np
from torch.utils.data import Sampler


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


class InfiniteEpisodeBatchSampler(Sampler):
    """Yield full batches from per-worker episode streams. The consumed batch count restores the
    position in the stream when resuming.
    """

    def __init__(self, dataset, batch_size, seed, rank=0, world_size=1,
                 episode_shuffle_buffer=512, step_mix_buffer_size=64,
                 shuffle_steps_within_episode=True, start_batch=0,
                 num_workers=0, suite_order=None):
        self.batch_size = _integer(batch_size, 'batch_size', 1)
        self.seed = _integer(seed, 'seed')
        self.world_size = _integer(world_size, 'world_size', 1)
        self.rank = _integer(rank, 'rank')
        if self.rank >= self.world_size:
            raise ValueError('rank must be less than world_size')
        self.episode_shuffle_buffer = _integer(episode_shuffle_buffer, 'episode_shuffle_buffer', 1)
        self.step_mix_buffer_size = _integer(step_mix_buffer_size, 'step_mix_buffer_size')
        if not isinstance(shuffle_steps_within_episode, bool):
            raise ValueError('shuffle_steps_within_episode must be boolean')
        self.shuffle_steps_within_episode = shuffle_steps_within_episode
        self.start_batch = _integer(start_batch, 'start_batch')
        self.num_workers = _integer(num_workers, 'num_workers')
        worker_count = max(1, self.num_workers)

        if len(dataset.episodes) != len(dataset.lengths) or not len(dataset.lengths):
            raise ValueError('Dataset must expose matching nonempty episodes and lengths')
        self._lengths = tuple(_integer(length, 'episode length', 1) for length in dataset.lengths)
        starts, grouped, offset = [], OrderedDict(), 0
        for episode_index, (entry, length) in enumerate(zip(dataset.episodes, self._lengths)):
            if not isinstance(entry, Mapping):
                raise ValueError('Each dataset episode must expose a metadata mapping')
            suite = entry.get('suite')
            if suite is not None and (not isinstance(suite, str) or not suite.strip()):
                raise ValueError('Explicit suite metadata must be a nonempty string or None')
            starts.append(offset)
            grouped.setdefault(suite, []).append(episode_index)
            offset += length
        if offset != len(dataset):
            raise ValueError('Dataset lengths must sum to its observation count')
        self._starts = tuple(starts)

        if suite_order is not None:
            if (not isinstance(suite_order, (list, tuple))
                    or any(not isinstance(suite, str) or not suite.strip() for suite in suite_order)):
                raise ValueError('suite_order must be a list or tuple of nonempty suite names')
            if len(set(suite_order)) != len(suite_order) or set(suite_order) != set(grouped):
                raise ValueError('suite_order must name every dataset suite exactly once')
            grouped = OrderedDict((suite, grouped[suite]) for suite in suite_order)
        self.suite_order = tuple(grouped)

        assigned = []
        worker_episodes = [[] for _ in range(worker_count)]
        for suite, episodes in grouped.items():
            if len(episodes) < self.world_size:
                label = '<unspecified>' if suite is None else suite
                raise ValueError(f'Suite {label!r} has fewer episodes than world_size={self.world_size}')
            rank_episodes = episodes[self.rank::self.world_size]
            assigned.extend(rank_episodes)
            for worker_id, worker_shard in enumerate(worker_episodes):
                worker_shard.extend(rank_episodes[worker_id::worker_count])
        for worker_id, worker_shard in enumerate(worker_episodes):
            if not worker_shard:
                raise ValueError(f'Virtual worker {worker_id} has no assigned episodes')
        self._assigned_episodes = tuple(assigned)
        self._sample_count = sum(self._lengths[episode] for episode in assigned)
        self._worker_episodes = tuple(tuple(shard) for shard in worker_episodes)

    @property
    def assigned_episodes(self):
        """Original episode indices assigned to this rank in every epoch."""
        return self._assigned_episodes

    @property
    def sample_count(self):
        """Number of distinct observations assigned to this rank."""
        return self._sample_count

    def __len__(self):
        return (self.sample_count + self.batch_size - 1) // self.batch_size

    def _episode_order(self, rng, episodes):
        source = iter(episodes)
        buffer = list(islice(source, self.episode_shuffle_buffer))
        for episode in source:
            index = rng.randrange(len(buffer))
            yield buffer[index]
            buffer[index] = episode
        while buffer:
            yield buffer.pop(rng.randrange(len(buffer)))

    def _epoch_indices(self, episodes, epoch_seed):
        episode_rng = random.Random(epoch_seed)
        step_rng = np.random.default_rng(epoch_seed)
        buffer = []
        for episode in self._episode_order(episode_rng, episodes):
            steps = list(range(self._lengths[episode]))
            if self.shuffle_steps_within_episode:
                step_rng.shuffle(steps)
            start = self._starts[episode]
            for timestep in steps:
                index = start + timestep
                if self.step_mix_buffer_size:
                    buffer.append(index)
                    if len(buffer) >= self.step_mix_buffer_size:
                        yield buffer.pop(int(step_rng.integers(0, len(buffer))))
                else:
                    yield index
        while buffer:
            yield buffer.pop(int(step_rng.integers(0, len(buffer))))

    def _worker_indices(self, worker_id):
        base_seed = self.seed + 1009 * self.rank + 9176 * worker_id
        epoch = 0
        while True:
            yield from self._epoch_indices(self._worker_episodes[worker_id], base_seed + epoch)
            epoch += 1

    def _batches(self):
        streams = [self._worker_indices(worker_id) for worker_id in range(len(self._worker_episodes))]
        while True:
            for stream in streams:
                yield list(islice(stream, self.batch_size))

    def __iter__(self):
        yield from islice(self._batches(), self.start_batch, None)
