# GraSLA: A Lightweight Spatial-Language-Action Model with Grasp Hypotheses as Geometric Priors

[![Paper](https://img.shields.io/badge/arXiv-2611.15659-b31b1b)](https://arxiv.org/abs/2611.15659)
[![Project Page](https://img.shields.io/badge/Project-Page-0f766e)](https://minakanmi-yuki.github.io/GraSLA/)
[![Demo](https://img.shields.io/badge/Demo-1%3A26-0f766e)](https://minakanmi-yuki.github.io/GraSLA/#demo)
[![Paper Video](https://img.shields.io/badge/Paper%20Video-7%3A07-FF0000)](https://www.youtube.com/watch?v=FY_sRgdKLm0)
<br>
[![Model](https://img.shields.io/badge/Hugging%20Face-Model-ffd21e)](https://huggingface.co/jibaoyuan/GraSLA-Models)
[![Dataset](https://img.shields.io/badge/Hugging%20Face-Dataset-ffd21e)](https://huggingface.co/datasets/jibaoyuan/GraSLA-Datasets)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue)](LICENSE)
[![Cite](https://img.shields.io/badge/Cite-BibTeX-green)](#citation)

This paper focuses on improving the precision and adaptability of language-conditioned manipulation policies learned through imitation learning. Recently, action-based methods have become mainstream for closed-loop control, yet implicit behavior learning from demonstrations limits their generalization beyond training conditions. To address this, explicit geometric priors offer direct guidance for action prediction. In particular, 6-DoF grasp detection generates diverse grasp hypotheses with explicit approach directions for the gripper. Yet raw hypotheses span multiple regions and lack task semantics, requiring joint reasoning with the scene and instruction. To this end, we propose GraSLA, a lightweight spatial-language-action model with grasp hypotheses as explicit geometric priors. Specifically, it encodes multi-view point clouds, the instruction, and grasp hypotheses, binds task-relevant ones to scene context and task semantics via bidirectional cross-attention, and decodes continuous action chunks. Experiments show that, with 0.29B parameters, 39.5 ms latency, and no robot-data pretraining, GraSLA outperforms existing baselines, achieving 99.3% on LIBERO, 73.7% on LIBERO+, 53.33% on LIBERO-Pro, and 74.5% on real-world tasks.

![GraSLA teaser](docs/assets/teaser.png)

## Architecture

![GraSLA architecture](docs/assets/architecture.png)

## Results

| Benchmark | Success Rate |
| --- | ---: |
| LIBERO | 99.3% |
| LIBERO+ | 73.7% |
| LIBERO-Pro | 53.33% |
| Real-World | 74.5% |

## Installation

```bash
git clone https://github.com/Minakanmi-Yuki/GraSLA.git
cd GraSLA
python -m pip install -e '.[utonia,libero]'
source resources.env.example
python -m scripts.download_assets --output "$GRASLA_ASSET_ROOT"
bash setup/install_third_party.sh
# Optional for a separate GSNet environment
# export GRASLA_PROPOSAL_PYTHON=/path/to/gsnet/bin/python
```

- Install `spconv` and `torch-scatter` matching your PyTorch and CUDA versions ([Utonia](https://github.com/Pointcept/Utonia)).
- Place the [GSNet RealSense weights](https://drive.google.com/file/d/1RfdpEM2y0x98rV28d7B2Dg8LLFKnBkfL/view) at `$GRASLA_ASSET_ROOT/GSNet/minkuresunet_realsense.tar`.
- Set benchmark repository and data paths in `resources.env.example` ([LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) · [LIBERO+](https://github.com/sylvestf/LIBERO-plus) · [LIBERO-Pro](https://github.com/Zxy-MLlab/LIBERO-PRO)).

## Training

```bash
python -m scripts.download_assets --dataset
bash scripts/train_ddp.sh
```

Default hyperparameters are in [configs/train_libero_4gpu.yaml](configs/train_libero_4gpu.yaml).

## Evaluation

```bash
grasla-eval-libero --output outputs/libero
grasla-eval-libero-plus --output outputs/libero_plus
grasla-eval-libero-pro --data-root "$GRASLA_LIBERO_PRO_DATA" --output outputs/libero_pro
```

## License

GraSLA is licensed under [Apache-2.0](LICENSE). Bundled GSNet code remains subject to its upstream noncommercial research restrictions; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@article{yuan2026grasla,
  title   = {{GraSLA}: A Lightweight Spatial-Language-Action Model with Grasp Hypotheses as Geometric Priors},
  author  = {Yuan, Jibao and Zhao, Zixiang and Xu, Wensong and Lu, Siqi
             and Lv, Yinzhen and Su, Xiaolong and Chen, Longwen and Chen, Shaofei},
  journal = {arXiv preprint arXiv:2611.15659},
  year    = {2026}
}
```
