"""Cache grasp selection indices by the input rows and selector configuration."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import warnings
import zipfile

import numpy as np

from . import grasp_selection


CACHE_VERSION = 1
SELECTOR_SOURCE_SHA256 = hashlib.sha256(Path(grasp_selection.__file__).read_bytes()).hexdigest()
_SELECTION_FIELDS = ('selection', 'max_candidates', 'balance_geometry_status',
                     'object_within_group_sampling')
_CORRUPT_ERRORS = (ValueError, TypeError, EOFError, zipfile.BadZipFile)


def _inputs(grasps, config, object_ids, geometry_valid, geometry_known):
    """Validate grasp rows and normalize the metadata used in the cache key."""
    config.validate_selection()
    g = np.asarray(grasps)
    if g.ndim != 2 or g.shape[1] != 17 or not np.isfinite(g).all():
        raise ValueError('Selector requires finite grasps [G,17]')
    n = len(g)
    known = grasp_selection._boolean_rows(geometry_known, n, 'grasp_geometry_known')
    valid = grasp_selection._boolean_rows(geometry_valid, n, 'grasp_geometry_valid')
    if geometry_valid is None and known.any():
        raise ValueError('Known geometry requires grasp_geometry_valid')
    ids = None if object_ids is None else np.asarray(object_ids)
    if ids is not None and (ids.shape != (n,) or ids.dtype.kind not in 'iu' or (ids < -1).any()):
        raise ValueError('grasp_object_ids must be integer [G], with -1 for unknown')
    if n and config.selection == 'object_balanced':
        if ids is None:
            raise ValueError('object_balanced requires explicit predicted grasp_object_ids')
    return g, ids, valid, known


def _array_digest(digest, name, value):
    if value is None:
        digest.update(json.dumps([name, None]).encode())
        return
    value = np.ascontiguousarray(value)
    digest.update(json.dumps([name, value.dtype.str, value.shape]).encode())
    digest.update(value.tobytes())


def _cache_key(g, ids, valid, known, config, source=SELECTOR_SOURCE_SHA256):
    metadata = {'version': CACHE_VERSION, 'selector_source': source,
                'numpy_version': np.__version__,
                'selection': {name: getattr(config, name) for name in _SELECTION_FIELDS}}
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True, separators=(',', ':')).encode())
    for name, value in (('grasps', g), ('object_ids', ids), ('valid', valid), ('known', known)):
        _array_digest(digest, name, value)
    return digest.hexdigest()


def _checksum(key, indices):
    digest = hashlib.sha256(f'grasp-selection-cache:{CACHE_VERSION}:{key}:'.encode())
    digest.update(np.ascontiguousarray(indices, dtype='<i8').tobytes())
    return digest.hexdigest()


def _validate_indices(indices, n, maximum):
    if indices.dtype != np.dtype('int64') or indices.shape != (min(n, maximum),):
        raise ValueError('Cached selection must be int64 with the exact selected row count')
    if (indices < 0).any() or (indices >= n).any() or len(np.unique(indices)) != len(indices):
        raise ValueError('Cached selection contains repeated or out-of-range row indices')


def _read(path, key, n, maximum):
    arrays = np.load(path, allow_pickle=False)
    if not isinstance(arrays, np.lib.npyio.NpzFile):
        raise ValueError('Selection cache must be an NPZ archive')
    with arrays:
        if set(arrays.files) != {'version', 'key', 'indices', 'checksum'}:
            raise ValueError('Unexpected selection-cache fields')
        version, saved_key = arrays['version'], arrays['key']
        indices, checksum = arrays['indices'], arrays['checksum']
        if version.shape != () or version.dtype.kind not in 'iu' or int(version) != CACHE_VERSION:
            raise ValueError('Selection-cache version mismatch')
        if saved_key.shape != () or saved_key.dtype.kind != 'U' or str(saved_key) != key:
            raise ValueError('Selection-cache input key mismatch')
        _validate_indices(indices, n, maximum)
        if checksum.shape != () or checksum.dtype.kind != 'U' or str(checksum) != _checksum(key, indices):
            raise ValueError('Selection-cache result checksum mismatch')
    return indices


@contextmanager
def _write_lock(root, prefix):
    # One lock per shard coordinates concurrent writers.
    directory = root / '.locks'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f'{prefix}.lock').open('a+b') as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _publish(path, key, indices):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', dir=path.parent,
                prefix=f'.{path.stem}.', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            np.savez(stream, version=np.int64(CACHE_VERSION), key=np.asarray(key),
                     indices=indices, checksum=np.asarray(_checksum(key, indices)))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def select_grasp_indices_cached(grasps, config, cache_dir, *, object_ids=None,
                                geometry_valid=None, geometry_known=None):
    """Load cached indices or compute and store them for this grasp pool."""
    if not cache_dir:
        return grasp_selection.select_grasp_indices(grasps, config, object_ids=object_ids,
            geometry_valid=geometry_valid, geometry_known=geometry_known)
    g, ids, valid, known = _inputs(grasps, config, object_ids, geometry_valid, geometry_known)
    key = _cache_key(g, ids, valid, known, config)
    root = Path(cache_dir).expanduser()
    path = root / key[:2] / f'{key[2:]}.npz'
    try:
        try:
            return _read(path, key, len(g), config.max_candidates)
        except (FileNotFoundError, *_CORRUPT_ERRORS):
            pass
        with _write_lock(root, key[:2]):
            # Recheck after acquiring the lock.
            try:
                return _read(path, key, len(g), config.max_candidates)
            except FileNotFoundError:
                pass
            except _CORRUPT_ERRORS as error:
                warnings.warn(f'Rebuilding corrupt grasp selection cache {path}: {error}',
                              RuntimeWarning, stacklevel=2)
            indices = grasp_selection.select_grasp_indices(g, config, object_ids=ids,
                geometry_valid=valid, geometry_known=known)
            indices = np.asarray(indices, dtype=np.int64)
            _validate_indices(indices, len(g), config.max_candidates)
            _publish(path, key, indices)
            return indices
    except OSError as error:
        raise OSError(f'Grasp selection cache I/O failed at {path}: {error}') from error
