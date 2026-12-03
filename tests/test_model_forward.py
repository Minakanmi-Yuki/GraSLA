import torch

from grasla.config import GraSLAConfig
from grasla.fusion import GraSLAFusion
from grasla.model import DirectActionHead
from grasla.utonia_pooling import unique_grid


def test_slg_and_act_chunk():
    config = GraSLAConfig()
    config.fusion.hidden_dim = 16
    config.fusion.enhancer_inner_dim = 32
    config.action.decoder_dim_feedforward = 64
    fusion = GraSLAFusion(config.fusion).eval()
    head = DirectActionHead(config.action, config.fusion).eval()
    points, text, grasps = [torch.randn(1, n, 16) for n in (7, 5, 4)]
    pm, tm, gm = [torch.ones(t.shape[:2], dtype=torch.bool) for t in (points, text, grasps)]
    gm[:, -1] = False
    points.requires_grad_()
    memory, valid = fusion(points, pm, text, tm, grasps, gm, torch.ones(1, 5, 5, dtype=torch.bool))
    actions = head(memory, valid, torch.zeros(1, 8))
    grad, = torch.autograd.grad(actions.square().mean(), points)
    grid = torch.tensor([[1, 0, 0], [0, 0, 0], [1, 0, 0]])
    _, cluster, counts = unique_grid(grid, torch.zeros(3, dtype=torch.long), 1, 1)
    assert grad.isfinite().all() and grad.any() and cluster.tolist() == [1, 0, 1] and counts.tolist() == [1, 2]
    assert actions.shape == (1, 12, 7)
    assert torch.isfinite(actions).all()
    assert not valid[0, -1]


def test_checkpoint_loader_selects_weights_and_checks_keys(monkeypatch):
    import pytest
    from torch import nn
    from grasla import runtime

    config = GraSLAConfig()
    config.point.backbone_precision = 'inherit'
    config.data.protocol = ''
    base = nn.Linear(3, 2)
    raw = {name: torch.zeros_like(tensor) for name, tensor in base.state_dict().items()}
    ema = {name: torch.ones_like(tensor) for name, tensor in base.state_dict().items()}
    checkpoint = {'config': config.to_dict(), 'step': 17, 'ema_decay': 0.999,
                  'ema_num_updates': 17, 'model': raw, 'ema_model_state_dict': ema,
                  'normalizer': {}, 'load_info': {}}
    monkeypatch.setattr(runtime, 'read_checkpoint', lambda path: checkpoint)
    monkeypatch.setattr(runtime, 'GraSLAPolicy', lambda cfg: nn.Linear(3, 2))
    class IdentityNormalizer:
        def __init__(self, stats):
            pass

    monkeypatch.setattr(runtime, 'Normalizer', IdentityNormalizer)
    for weights, expected in [('raw', raw), ('ema', ema), ('auto', ema)]:
        model, _, _ = runtime.load_checkpoint('checkpoint.pt', weights=weights)
        for name, tensor in model.state_dict().items():
            torch.testing.assert_close(tensor, expected[name])
    del raw['bias']
    with pytest.raises((ValueError, RuntimeError)):
        runtime.load_checkpoint('checkpoint.pt', weights='raw')
