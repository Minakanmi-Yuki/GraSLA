"""Configure GraSLA's training operators."""
from types import MethodType

import torch


def _install_batched_view_projection(model):
    from .encoders import PointEncoder
    from .vision_projection import VisionProjection
    encoder = model.point_encoder
    if not isinstance(encoder, PointEncoder) or not isinstance(encoder.projection, VisionProjection):
        raise ValueError('train.batch_view_projection requires PointEncoder with VisionProjection')
    if getattr(encoder, '_training_batch_projection_active', False):
        raise ValueError('Batched view projection is already installed')

    def project_token_views(self, features, views):
        if len(features) != len(views):
            raise ValueError('features and views must contain the same number of entries')
        if self.config.backbone_precision == 'bf16':
            features = [row.float() for row in features]
        projected = self.projection.project_views(features)
        if self.view_embedding is not None:
            projected = [tokens + self.view_embedding.weight[view].to(tokens)
                         for tokens, view in zip(projected, views)]
        return projected

    encoder._project_token_views = MethodType(project_token_views, encoder)
    encoder.__dict__['_training_batch_projection_active'] = True


def configure_training_execution(model, config, device):
    """Configure training execution before wrapping the model in DDP and creating its EMA."""
    from utonia.model import Block, GridPooling, SerializedAttention

    if config.train.batch_view_projection:
        _install_batched_view_projection(model)
    fused_rope = torch.device(device).type == 'cuda' and config.point.enable_flash
    if fused_rope:
        from .rope_cuda import load_rope_cuda
        try:
            load_rope_cuda()
        except (OSError, RuntimeError, ImportError):
            fused_rope = False
    for module in model.point_encoder.backbone.modules():
        if isinstance(module, GridPooling):
            module.efficiency_packed_pooling = True
        elif isinstance(module, Block):
            module.training_fast_block = True
        elif isinstance(module, SerializedAttention):
            module.training_fused_rope = module.training_indexed_rope = fused_rope
    return {'batch_view_projection': bool(config.train.batch_view_projection), 'fused_rope': fused_rope}
