"""Download the GraSLA policy, encoders and training data."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi, hf_hub_download

from grasla.resources import project_root


def verify(path, size, checksum):
    digest = (hashlib.sha1(f'blob {size}\0'.encode()) if len(checksum) == 40 else hashlib.sha256())
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            digest.update(block)
    if path.stat().st_size != size or digest.hexdigest() != checksum:
        raise ValueError(f'Checksum mismatch for {path}')


def download_model_files(repository, names, output, missing_only):
    needed = [name for name in names if not missing_only or not (output / name).is_file()]
    if not needed:
        return
    info = HfApi().model_info(repository, files_metadata=True)
    files = {item.rfilename: item for item in info.siblings}
    for name in needed:
        item = files[name]
        path = Path(hf_hub_download(repository, name, revision=info.sha, local_dir=output))
        verify(path, item.size, item.lfs.sha256 if item.lfs else item.blob_id)


def task_complete(train, episodes):
    for episode in episodes:
        frames = train / episode['spatial_dir']
        if not (train / episode['path']).is_file() or not frames.is_dir():
            return False
        if not all((frames / f'{i:06d}.npz').is_file() for i in range(episode['num_steps'])):
            return False
    return True


def download_dataset(output):
    spec = json.loads((project_root() / 'configs/assets/dataset.json').read_text())
    train = (output / 'train').resolve()
    train.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def fetch(name, record):
        with TemporaryDirectory(dir=output) as cache:
            path = Path(hf_hub_download(spec['repository'], name, repo_type='dataset', cache_dir=cache)).resolve()
            verify(path, record['size'], record['sha256'])
            yield path

    with fetch('manifest.json', spec['manifest']) as manifest:
        tasks = {}
        for episode in json.loads(manifest.read_bytes())['episodes']:
            name = f"shards/{episode['suite']}/{episode['task_name']}.tar"
            tasks.setdefault(name, []).append(episode)

        staged = manifest.parent / 'frame.npz'
        for shard in spec['shards']:
            name = shard['path']
            if task_complete(train, tasks[name]):
                continue
            with fetch(name, shard) as path, tarfile.open(path, 'r|') as archive:
                for member in archive:
                    if member.isfile():
                        target = (train / member.name).resolve()
                        target.relative_to(train)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with staged.open('wb') as stream:
                            shutil.copyfileobj(archive.extractfile(member), stream)
                        staged.replace(target)
        manifest.replace(train / 'manifest.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=os.getenv('GRASLA_ASSET_ROOT', 'assets'))
    parser.add_argument('--dataset', action='store_true')
    parser.add_argument('--dataset-output', type=Path, default=os.getenv(
        'GRASLA_GSNET_FEATURE_ROOT', 'data/openvla1693_gsnet_features'))
    parser.add_argument('--skip-policy-checkpoint', action='store_true')
    args = parser.parse_args()

    if not args.dataset and not args.skip_policy_checkpoint:
        spec = json.loads((project_root() / 'configs/assets/checkpoints.json').read_text())
        path = Path(hf_hub_download(spec['repository'], spec['filename'], local_dir=args.output))
        verify(path, spec['size'], spec['sha256'])
    download_model_files('Pointcept/Utonia', ['utonia.pth'], args.output / 'utonia', args.dataset)
    bert = ['config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json', 'vocab.txt']
    download_model_files('google-bert/bert-base-uncased', bert, args.output / 'bert-base-uncased', args.dataset)
    if args.dataset:
        download_model_files('ShilongLiu/GroundingDINO', ['groundingdino_swint_ogc.pth'],
                             args.output / 'GroundingDINO', missing_only=True)
        download_dataset(args.dataset_output)


if __name__ == '__main__':
    main()
