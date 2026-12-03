"""Predict an action chunk from a saved observation."""
import argparse
import json
from pathlib import Path
import numpy as np
from .data import EpisodeDataset, collate_samples
from .runtime import ChunkPolicy, load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--weights', choices=['auto', 'raw', 'ema'], default='ema')
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output', required=True)
    parser.add_argument('--gripper-mode', choices=['continuous', 'libero'], default='continuous')
    args = parser.parse_args()
    model, normalizer, checkpoint = load_checkpoint(args.checkpoint, args.device, weights=args.weights)
    weight_info = {key: checkpoint['load_info'][key]
                   for key in ('weights', 'ema_decay', 'ema_updates') if key in checkpoint['load_info']}
    config = model.config
    config.data.manifest = args.manifest
    dataset = EpisodeDataset(config, normalizer=normalizer)
    sample = dataset[args.index]
    batch = collate_samples([sample])
    policy = ChunkPolicy(model, normalizer, args.device)
    action = policy.predict_chunk(batch, state_normalized=True, gripper_mode=args.gripper_mode)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, action[0].cpu().numpy())
    print(json.dumps({'shape': list(action.shape), 'output': str(path), **weight_info,
                      'action_representation': config.action.representation,
                      'action_frame': config.action.frame, 'gripper_mode': args.gripper_mode}))


if __name__ == '__main__':
    main()
