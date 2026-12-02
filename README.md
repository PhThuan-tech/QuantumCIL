# CVPR26-QKD

PyTorch code for **Quantum-Gated Task-interaction Knowledge Distillation for Pre-trained Model-based Class-Incremental Learning** (CVPR 2026).
Based on the authors' repository: <https://github.com/Franklilinjie/CVPR26-QKD>.

Two models are included (selected by `model_name` in the config):

| Model | Config | Description |
|---|---|---|
| `quan_adapter` | `exps/*/quan_adapter.json` | Authors' original code. |
| `qkd` | `exps/*/qkd.json` | Original pipeline plus the paper's `alpha = softmax(p/tau)`, `L_QKD` and `L_s` (Eq. 12-15). |

## Setup

```bash
pip install -r requirements.txt
```

- **Weights:** ViT-B/16 ImageNet-21K, e.g. `model.safetensors` from `timm/vit_base_patch16_224.augreg_in21k` or Google's `B_16-i21k-...npz`.
  `export QKD_WEIGHTS=/path/to/model.safetensors` (used by `qkd`; `quan_adapter` has hard-coded `/pretrains/...` paths in `utils/inc_net.py` and `backbone/vit_quan_adapter.py`).
- **Data:** CIFAR-100, CUB, ImageNet-R, ImageNet-A, VTAB as `ImageFolder` (`train/`, `test/`). Set the root paths in `utils/data.py` (default `/datasets/...`).

## Run

```bash
python main.py --config exps/cifar/qkd.json      # cifar | cub | ina | inr | vtab
```

Logs go to `./logs/`. Set `"device": ["0"]` (GPU id, `-1` for CPU) in the config.

## Kaggle (offline)

Build the source archive, upload it with the weights and datasets, then run `tools/notebooks/qkd_kaggle.ipynb`:

```bash
python tools/make_src_zip.py    # -> tools/src_code.zip
```

## Results

Single seed (1993); logs and a comparison with the paper are in `tools/outs/` (`python tools/compare_runs.py`).
