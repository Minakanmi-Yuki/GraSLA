"""Model, data, and training configuration."""
from dataclasses import asdict, dataclass, field
import yaml
import math
from pathlib import Path
from benchmarks.libero_plus.corrected_instructions import training_tasks
from benchmarks.libero_pro.text_layout import BASE_LENGTHS
from .resources import resolve_config_paths


@dataclass
class PointConfig:
    backend: str = 'utonia'
    checkpoint: str = '${GRASLA_UTONIA_CHECKPOINT}'
    repo_path: str = '${GRASLA_UTONIA_ROOT}'
    feature_dim: int = 1386
    input_dim: int = 9
    max_tokens: int = 512
    grid_size: float = 0.01
    upcast_levels: int = 4
    coordinate_scale: float = 4.0
    token_sampling: str = 'fps'
    num_views: int = 2
    frozen: bool = False
    trainable_patterns: list[str] = field(default_factory=list)
    projection_frozen: bool = False
    enable_flash: bool = True
    attention_backend: str = 'native'
    feature_gather: str = 'dense'
    backbone_precision: str = 'bf16'

    def __post_init__(self):
        self.validate_resolution()

    def validate_resolution(self):
        if self.backbone_precision not in {'inherit', 'bf16'}:
            raise ValueError('point.backbone_precision must be inherit or bf16')
        if self.attention_backend != 'native' or self.feature_gather != 'dense' or self.token_sampling != 'fps':
            raise ValueError('GraSLA requires native Utonia attention, dense features and FPS sampling.')
        if not math.isfinite(self.coordinate_scale) or self.coordinate_scale <= 0:
            raise ValueError('point.coordinate_scale must be finite and positive')
        if not math.isfinite(self.grid_size) or self.grid_size <= 0:
            raise ValueError('point.grid_size must be finite and positive')
        if (isinstance(self.num_views, bool) or not isinstance(self.num_views, int)
                or self.num_views < 1):
            raise ValueError('point.num_views must be a positive integer')
        if (isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int)
                or self.max_tokens < 1 or self.max_tokens % self.num_views):
            raise ValueError('point.max_tokens must be positive and divisible by point.num_views')


@dataclass
class TextConfig:
    backend: str = 'bert'
    model_name_or_path: str = '${GRASLA_BERT_DIR}'
    max_length: int = 256
    frozen: bool = True
    trainable_patterns: list[str] = field(default_factory=list)
    projection_frozen: bool = False
    local_files_only: bool = True
    padding_length: int | None = 21
    padding_length_by_instruction: dict[str, int] | None = None
    sub_sentence_present: bool = True
    zero_padded_tokens: bool = False

    def validate(self):
        if self.padding_length is not None:
            if (isinstance(self.padding_length, bool) or not isinstance(self.padding_length, int)
                    or not 1 <= self.padding_length <= self.max_length):
                raise ValueError('text.padding_length must be positive, at most max_length, or null')
        if self.padding_length_by_instruction is not None and not isinstance(self.padding_length_by_instruction, dict):
            raise ValueError('text.padding_length_by_instruction must be a mapping')
        for instruction, length in (self.padding_length_by_instruction or {}).items():
            if (not isinstance(instruction, str) or not instruction or isinstance(length, bool)
                    or not isinstance(length, int) or not 1 <= length <= self.max_length):
                raise ValueError('Invalid instruction-specific text padding length')
            if self.padding_length is None or length > self.padding_length:
                raise ValueError('Instruction padding lengths require a sufficient text.padding_length')
        for name in ('sub_sentence_present', 'zero_padded_tokens'):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f'text.{name} must be boolean')


@dataclass
class GraspConfig:
    local_feature_dim: int = 256
    max_candidates: int = 256
    local_neighbors: int = 8
    frozen: bool = False
    selection: str = 'object_balanced'
    geometry_embedding: bool = True
    balance_geometry_status: bool = True
    object_within_group_sampling: str = 'fps'
    encoder: str = 'gsnet_crop'
    proposal_camera: str = 'robot0_eye_in_hand'
    proposal_backend: str = 'gsnet'

    def validate_selection(self):
        if self.proposal_backend != 'gsnet' or self.encoder != 'gsnet_crop' or self.local_feature_dim != 256:
            raise ValueError("GraSLA uses GSNet crop features with 256 channels.")



@dataclass
class FusionConfig:
    architecture: str = 'grasla'
    hidden_dim: int = 256
    nheads: int = 8
    num_layers: int = 6
    dim_feedforward: int = 1024
    dropout: float = 0.1
    frozen: bool = False
    enhancer_inner_dim: int = 1024
    text_dropout: float = 0.0
    fusion_dropout: float = 0.0
    fusion_droppath: float = 0.1
    init_checkpoint: str = '${GRASLA_FUSION_CHECKPOINT}'

    def validate(self):
        if self.architecture != 'grasla' or self.num_layers < 1:
            raise ValueError("GraSLA requires at least one interaction layer.")



@dataclass
class ActionConfig:
    horizon: int = 12
    action_dim: int = 7
    state_dim: int = 8
    num_state_tokens: int = 2
    num_layers: int = 3
    mlp_hidden_dim: int = 512
    decoder_dim_feedforward: int | None = 2048
    state_hidden_dim: int | None = 256
    mlp_activation: str = 'relu'
    dropout: float = 0.1
    frozen: bool = False
    representation: str = 'delta_xyz_axis_angle_gripper'
    frame: str = 'libero_controller'


    def __post_init__(self):
        self.validate()

    def validate(self):
        for name in ('decoder_dim_feedforward', 'state_hidden_dim'):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError(f'action.{name} must be a positive integer or null')
        if not isinstance(self.mlp_activation, str) or self.mlp_activation not in {'gelu', 'relu'}:
            raise ValueError('action.mlp_activation must be gelu or relu')



@dataclass
class DataConfig:
    manifest: str = '${GRASLA_GSNET_FEATURE_ROOT}/train/manifest.json'
    validation_manifest: str = ''
    stats_path: str = '${GRASLA_STATS_PATH}'
    stats_key: str = 'libero_all4_no_noops'
    coordinate_frame: str = 'world'
    max_points: int = 16384
    num_workers: int = 8
    grasp_selection_cache_dir: str = ''
    core_cache_size: int = 128
    protocol: str = 'libero_openvla1693'
    sampling_strategy: str = 'episode_step_mixed'
    episode_shuffle_buffer: int = 512
    step_mix_buffer_size: int = 64
    shuffle_steps_within_episode: bool = True
    sampling_suite_order: list[str] = field(default_factory=lambda: ['libero_10', 'libero_goal', 'libero_object', 'libero_spatial'])

    def __post_init__(self):
        self.validate()

    def validate(self):
        if (not isinstance(self.sampling_strategy, str)
                or self.sampling_strategy not in {'global_randperm', 'episode_step_mixed'}):
            raise ValueError('data.sampling_strategy must be global_randperm or episode_step_mixed')
        for name, minimum in (('num_workers', 0), ('episode_shuffle_buffer', 1),
                              ('step_mix_buffer_size', 0)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f'data.{name} must be an integer >= {minimum}')
        if not isinstance(self.shuffle_steps_within_episode, bool):
            raise ValueError('data.shuffle_steps_within_episode must be boolean')
        if (not isinstance(self.sampling_suite_order, list)
                or any(not isinstance(suite, str) or not suite.strip()
                       for suite in self.sampling_suite_order)):
            raise ValueError('data.sampling_suite_order must be a list of nonempty suite names')
        if len(set(self.sampling_suite_order)) != len(self.sampling_suite_order):
            raise ValueError('data.sampling_suite_order must not contain duplicate suites')
        if not isinstance(self.protocol, str):
            raise ValueError('data.protocol must be a string')
        if not isinstance(self.grasp_selection_cache_dir, str):
            raise ValueError('data.grasp_selection_cache_dir must be a string')
        if (isinstance(self.core_cache_size, bool) or not isinstance(self.core_cache_size, int)
                or self.core_cache_size < 0):
            raise ValueError('data.core_cache_size must be a nonnegative integer')


@dataclass
class TrainConfig:
    batch_size: int = 8
    world_size: int = 4
    precision: str = 'fp32'
    disable_cudnn_sdp: bool = True
    float32_matmul_precision: str = 'high'
    gradient_accumulation_steps: int = 4
    batch_view_projection: bool = True
    drop_last: bool = False
    loss_reduction: str = 'microbatch_mean'
    target_effective_batch_size: int | None = None
    warmup_steps: int = 10000
    warmup_start_factor: float = 0.1
    warmup_step_offset: int = 1
    min_lr_ratio: float = 1.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-08
    ema_decay: float | None = 0.999
    steps: int = 80000
    lr: float = 5e-05
    weight_decay: float = 1e-10
    weight_decay_exclude_norm_bias_1d: bool = True
    backbone_lr_scale: float = 1.0
    grad_clip: float = 1.0
    seed: int = 42
    save_every: int = 5000
    keep_step_checkpoints: bool = True
    validation_every: int = 0
    device: str = 'cuda'
    output_dir: str = '${GRASLA_RUN_ROOT}/libero'

    def __post_init__(self):
        self.validate()

    def validate(self):
        import math
        if self.loss_reduction != 'microbatch_mean':
            raise ValueError('LIBERO training averages masked action loss over microbatches.')
        if not isinstance(self.precision, str) or self.precision not in ('fp32', 'bf16'):
            raise ValueError('train.precision must be fp32 or bf16')
        if (not isinstance(self.float32_matmul_precision, str)
                or self.float32_matmul_precision not in ('highest', 'high')):
            raise ValueError('train.float32_matmul_precision must be highest or high')
        for name in ('batch_size', 'world_size', 'gradient_accumulation_steps', 'steps', 'save_every'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'train.{name} must be a positive integer')
        if (isinstance(self.validation_every, bool) or not isinstance(self.validation_every, int)
                or self.validation_every < 0):
            raise ValueError('train.validation_every must be a nonnegative integer')
        target = self.target_effective_batch_size
        if target is not None:
            if isinstance(target, bool) or not isinstance(target, int) or target < 1:
                raise ValueError('train.target_effective_batch_size must be a positive integer or null')
            if self.batch_size * self.gradient_accumulation_steps * self.world_size != target:
                raise ValueError('Effective batch requires batch_size * gradient_accumulation_steps * '
                                 'world_size == target_effective_batch_size')
        if isinstance(self.warmup_steps, bool) or not isinstance(self.warmup_steps, int) or self.warmup_steps < 0:
            raise ValueError('train.warmup_steps must be a nonnegative integer')
        if (isinstance(self.warmup_step_offset, bool) or not isinstance(self.warmup_step_offset, int)
                or self.warmup_step_offset not in (0, 1)):
            raise ValueError('train.warmup_step_offset must be 0 or 1')
        for name in ('lr', 'backbone_lr_scale', 'grad_clip', 'adam_eps'):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'train.{name} must be finite and positive')
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError('train.weight_decay must be finite and nonnegative')
        if not 0 < self.warmup_start_factor <= 1 or not 0 <= self.min_lr_ratio <= 1:
            raise ValueError('train warmup factor must be in (0,1] and min_lr_ratio in [0,1]')
        if not 0 <= self.adam_beta1 < 1 or not 0 <= self.adam_beta2 < 1:
            raise ValueError('train Adam betas must be in [0,1)')
        if self.ema_decay is not None and (isinstance(self.ema_decay, bool)
                or not isinstance(self.ema_decay, (float, int))
                or not math.isfinite(self.ema_decay) or not 0 < self.ema_decay < 1):
            raise ValueError('train.ema_decay must be null or a finite number in (0,1)')

@dataclass
class GraSLAConfig:
    point: PointConfig = field(default_factory=PointConfig)
    text: TextConfig = field(default_factory=TextConfig)
    grasp: GraspConfig = field(default_factory=GraspConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def __post_init__(self):
        for section, values in resolve_config_paths(asdict(self)).items():
            current = getattr(self, section)
            for key, value in values.items():
                if getattr(current, key) != value:
                    setattr(current, key, value)
        if (self.data.protocol == 'libero_openvla1693' and self.text.padding_length == 21
                and self.text.padding_length_by_instruction is None):
            self.text.padding_length_by_instruction = {
                instruction: BASE_LENGTHS[suite] for suite, tasks in training_tasks().items()
                for instruction in tasks.values()
            }
        self.point.validate_resolution()
        self.text.validate()
        self.grasp.validate_selection()
        self.fusion.validate()
        self.action.validate()
        self.data.validate()
        self.train.validate()
        if self.data.sampling_strategy == 'episode_step_mixed' and self.train.drop_last:
            raise ValueError('episode_step_mixed yields endless full batches; train.drop_last must be false')
        if self.point.backbone_precision == 'bf16' and self.train.precision != 'fp32':
            raise ValueError('Utonia-only BF16 requires train.precision=fp32 for the surrounding policy')
        if self.data.max_points < self.point.num_views or self.data.max_points % self.point.num_views:
            raise ValueError('data.max_points must be positive and divisible by point.num_views')
        if self.point.backend != 'utonia' or self.text.backend != 'bert':
            raise ValueError("GraSLA requires Utonia and BERT.")
        if self.text.padding_length is None:
            raise ValueError("Configure the BERT padding length.")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, payload):
        types = {'point': PointConfig, 'text': TextConfig, 'grasp': GraspConfig,
                 'fusion': FusionConfig, 'action': ActionConfig, 'data': DataConfig, 'train': TrainConfig}
        unknown = set(payload) - set(types)
        if unknown:
            raise ValueError(f'Unknown configuration sections: {sorted(unknown)}')
        data = {key: value for key, value in payload.get('data', {}).items()
                if key not in ('selection_path', 'selection_sha256')}
        payload = {**payload, 'data': data}
        return cls(**{key: types[key](**value) for key, value in payload.items()})

    @classmethod
    def load(cls, path):
        return cls.from_dict(yaml.safe_load(Path(path).read_text()))
