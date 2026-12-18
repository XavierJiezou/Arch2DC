<div align="center">

# Arch2DC

**Arch-Aware Two-Stage Dental Crown Restoration with Local-Global Dual Constraints**

[![Models](https://img.shields.io/badge/🤗%20HuggingFace-Models-yellow)](https://huggingface.co/XavierJiezou/arch2dc-models)

</div>

---

## Overview

**Arch2DC** is a two-stage arch-aware framework for automatic missing dental crown restoration. Given a defective intraoral arch scan, it:

1. **Stage I** — predicts the missing crown point cloud and its RGB color with an AdaPoinTr-based completion network under local–global dual-constraint supervision (α = 0.8).
2. **Stage II** — reconstructs a continuous triangular mesh from the predicted point cloud with an SAP-based network under local–global dual-constraint supervision (β = 0.9, δ = 0.05).

![Graphical Abstract](images/graphical_abstract.png)

### Notation and data flow

| Symbol | File | Meaning | Used at inference? |
|---|---|---|---|
| X0 | `{id}_0.ply` | complete arch (ground truth) | **no** — training supervision and evaluation target only |
| X1 | `{id}_1.ply` | defective arch (crown 11 removed) | **yes** — the only input |
| X2 | `{id}_3.ply` | ground-truth crown | **no** — training supervision and evaluation target only |

```
X1 ──norm(X1)──► Stage I ──► predicted crown points + RGB ──norm(X1 ∪ pred)──► Stage II ──► crown mesh ──► merged with X1
```

### Coordinate normalization

Both stages normalize coordinates only with information available at inference:

- **Stage I**: centroid and maximum radius of the defective arch X1.
- **Stage II**: axis-aligned bounding box of X1 ∪ the Stage I predicted crown, mapped to the SAP unit cube `[0, 1]^3`.

During training, the ground-truth crown X2 and the complete arch X0 are mapped with the same parameters and serve as supervision only. X0 additionally defines the evaluation frame (see [Evaluation](#evaluation)).

## Installation

Tested with Python 3.10, PyTorch 2.7.1 + CUDA 11.8 on a single RTX 3090.

```bash
conda create -n arch2dc python=3.10 -y
conda activate arch2dc

# PyTorch / torch-scatter / pytorch3d
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
pip install torch-scatter -f https://data.pyg.org/whl/torch-2.7.0+cu118.html
pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@stable"

# Python packages
pip install -r requirements.txt

# CUDA extensions
pip install --no-build-isolation "git+https://github.com/erikwijmans/Pointnet2_PyTorch.git#egg=pointnet2_ops&subdirectory=pointnet2_ops_lib"
(cd extensions/chamfer_distance && python setup.py install)
(cd extensions/earth_movers_distance && python setup.py install)
```

The exact environment export used in our experiments is available as [`environment.yml`](https://huggingface.co/XavierJiezou/arch2dc-models/blob/main/environment.yml) for reference. It contains locally built packages (`chamfer-3d`, `emd-cuda`, `pointnet2-ops`), so use the steps above rather than `conda env create` with it.

## Data

The study included **329 intraoral scans** in the final analysis (**230 training, 66 validation, 33 testing**). Each scan retained the maxillary anterior segment (teeth 13–23). We digitally removed the crown of tooth 11 and used the original crown as the reference.

One additional test scan failed rigid registration validation for the technician's digital wax-up. We excluded that scan from all five groups without imputation or fitting to X2. The training and validation sets stayed unchanged.

The clinical data cannot be publicly shared. To train on your own data, place one sample per id under `data/tooth2/`:

```
data/tooth2/
├── 1_0.ply    # X0: intact anterior arch with RGB
├── 1_1.ply    # X1: anterior arch with crown 11 removed
├── 1_3.ply    # X2: ground-truth crown
└── ...        # *_2.ply / *_4.ply (half-crown variants) are not used
```

Keep all three files in the same coordinate frame and preserve the mesh faces for surface evaluation. The default loader sorts numeric IDs and splits the data 70% / 20% / 10%. For a paired analysis, preserve the original split and filter the test list to the same eligible cases for every method. Recomputing the split after exclusion can change group membership.

## Pretrained Models

```bash
huggingface-cli download XavierJiezou/arch2dc-models --local-dir ./checkpoints
```

| File | Description |
|------|-------------|
| `arch2dc/stage1_best_l1_cd.pth` | Arch2DC Stage I (AdaPoinTr + dual constraint, α = 0.8) |
| `arch2dc/stage2_model_best.pt` | Arch2DC Stage II (SAP dual constraint, β = 0.9, δ = 0.05) |
| `stage1_pcn/best_l1_cd.pth` | PCN baseline Stage I |
| `stage1_adapointr_bpa/best_l1_cd.pth` | AdaPoinTr+BPA baseline Stage I |
| `dmc/best_val.pth` | DMC baseline |

## Training

Use one GPU (e.g. `export CUDA_VISIBLE_DEVICES=0`). With several visible GPUs, Stage II switches to `DataParallel`.

**Stage I — point cloud + color completion** (~25 min on one RTX 3090):

```bash
python train.py --exp_name arch2dc_stage1 --data_root data/tooth2 \
    --use_color --local_weight 0.8 --full_weight 0.2 --color_weight 0.2 \
    --epochs 200 --batch_size 8 --lr 1e-4
# -> logs/adapointr/arch2dc_stage1/checkpoints/best_l1_cd.pth (lowest validation loss)
```

**Export Stage I predictions** for all splits (inputs of Stage II):

```bash
python export_stage1.py --ckpt logs/adapointr/arch2dc_stage1/checkpoints/best_l1_cd.pth \
    --data_dir data/tooth2 --out_dir results/stage1_pred
# -> results/stage1_pred/{train,val,test}/predtooth/*.ply
# -> results/stage1_pred/lists/{train,val,test}.lst   (columns: predtooth  X0  X2, absolute paths)
```

**Stage II — surface reconstruction** (~1 h on one RTX 3090). SAP scripts are run from `shape_as_points/`:

```bash
cd shape_as_points
python train_tooth_dual.py configs/learning_based/tooth_dual/arch2dc.yaml \
    --train_list ../results/stage1_pred/lists/train.lst \
    --val_list   ../results/stage1_pred/lists/val.lst
# -> shape_as_points/out/arch2dc_stage2/model_best.pt (validated every 5 epochs)
```

## Evaluation

We evaluated all five methods on the same **33 paired test scans**. We rigidly registered each technician CAD crown using shared triangles on the digital wax-up, without using X2. The 95th percentile of the registration residuals on held-out triangles was below 0.001 mm for each included scan.

- **Crown:** Compare the reconstructed crown with X2.
- **Arch:** Combine each reconstructed crown with **all triangle faces of X1** and compare the assembled mesh with X0. Apply the same procedure to all five methods.
- **Sampling and scale:** Uniformly sample **100,000 points per mesh** over the triangle surfaces. For mesh scoring, scale the longest side of the X0 bounding box to span [-1, 1]. Stage I point-cloud scoring uses the centroid and maximum radius of X0. These reference frames are used only for evaluation.

The commands below evaluate Arch2DC. The Stage II command scores the cases in the supplied test list.

```bash
# Stage I: crown / arch L1-CD, L2-CD, F-score@0.01, Hausdorff, color L1
python eval.py --exp_name arch2dc_stage1 --data_root data/tooth2 --use_color

# Stage II + merge with X1: crown-level and arch-level CD / F-score / NC / HD
cd shape_as_points
python eval_tooth_dual.py configs/learning_based/tooth_dual/arch2dc.yaml \
    --checkpoint out/arch2dc_stage2/model_best.pt \
    --test_list ../results/stage1_pred/lists/test.lst \
    --n_eval_pts 100000 \
    --output_dir out/arch2dc_stage2/eval_test
# -> eval_test/result.csv (per-sample rows + MEAN), tooth_mesh/, combined/
```

In `result.csv`, use `f-score` and `normals` for the crown and `combined_f-score` and `combined_normals` for the arch. The evaluator also exports diagnostic distances.

## Inference

End-to-end restoration of one defective arch scan. Only X1 is needed:

```bash
# 1) Stage I: missing crown point cloud (+RGB), in the input's world coordinates
python inference_stage1.py --ckpt checkpoints/arch2dc/stage1_best_l1_cd.pth \
    --input path/to/defective_arch.ply --output outputs/crown_pred.ply

# 2) Stage II: crown mesh, optionally merged with the defective arch
python inference_stage2.py --ckpt checkpoints/arch2dc/stage2_model_best.pt \
    --pred outputs/crown_pred.ply --arch path/to/defective_arch.ply \
    --output outputs/crown_mesh.ply --combined outputs/arch_restored.ply
```

Stage I samples N = 4096 input points and predicts M = 2048 crown points; Stage II normalizes the predicted crown with the bounding box of X1 ∪ the predicted crown and reconstructs the mesh with differentiable Poisson surface reconstruction on a 128³ grid.

## Main Results

**Table 1. Paired comparison (n = 33).** F-score and normal consistency (NC) are reported as mean ± sample SD across scans. Parameter counts and latencies are taken from the manuscript. **Bold** and <ins>underline</ins> mark the best and second-best values among automated methods only. Lower parameter counts and latencies are preferred.

| Method | Crown F-score↑ | Crown NC↑ | Arch F-score↑ | Arch NC↑ | Params (M) | Latency (s) |
|---|---:|---:|---:|---:|---:|---:|
| AdaPoinTr + BPA | **0.374 ± 0.121** | 0.697 ± 0.024 | **0.903 ± 0.016** | 0.946 ± 0.005 | <ins>32.5</ins> | 1.79† |
| PCN + BPA | <ins>0.304 ± 0.116</ins> | 0.687 ± 0.019 | <ins>0.891 ± 0.015</ins> | 0.943 ± 0.004 | **4.1** | 1.78† |
| DMC | 0.105 ± 0.051 | <ins>0.721 ± 0.032</ins> | 0.881 ± 0.009 | <ins>0.950 ± 0.006</ins> | 43.2 | <ins>0.079</ins> |
| **Arch2DC (Ours)** | 0.286 ± 0.096 | **0.826 ± 0.018** | 0.879 ± 0.015 | **0.954 ± 0.004** | 33.5 | **0.032** |
| Human technician | 0.322 ± 0.065 | 0.840 ± 0.032 | 0.877 ± 0.014 | 0.959 ± 0.007 | -- | ~420 |

- F-score uses the normalized distance threshold **τ = 0.01**. NC averages the absolute cosine similarity of nearest-neighbor surface normals in both directions.
- All four accuracy metrics differed across the five methods (Friedman tests, all *p* < 0.001). For each metric and level, we applied Holm correction to the four two-sided paired Wilcoxon signed-rank tests comparing Arch2DC with each alternative.
- † The Ball-Pivoting Algorithm (BPA) ran on the CPU. The reported GPU inference times used one NVIDIA RTX 3090. The technician time is an approximate manual design time.
- DMC refers to Dental Mesh Completion as described by [Hosseinimanesh et al., MICCAI 2023](https://doi.org/10.1007/978-3-031-43996-4_53). For this task, DMC received the anterior segment with tooth 11 removed.

Arch2DC directly generated smooth, watertight triangular meshes with a reported inference time of **32 ms per scan**. Among the automated methods, it achieved the highest **crown NC (0.826)** and **arch NC (0.954)** (all adjusted *p* < 0.001). AdaPoinTr + BPA had the highest mean F-score at both levels.

The mean one-way distance from the visible reference crown surface to the prediction was **0.395 ± 0.110 mm** for Arch2DC and **0.378 ± 0.104 mm** for technician designs (adjusted *p* = 0.367). These similar means do not establish statistical equivalence.

### Stage II reconstruction backbone ablation

The manuscript's Table 3A compares reconstruction backbones using AdaPoinTr completion and the same merged-arch evaluation. The BPA and SAP rows correspond to AdaPoinTr + BPA and Arch2DC in Table 1, respectively.

| Backbone | Crown F-score↑ | Crown NC↑ | Arch F-score↑ | Arch NC↑ |
|---|---:|---:|---:|---:|
| BPA | **0.374** | 0.697 | **0.903** | 0.946 |
| NoKSR | 0.028 | 0.678 | 0.809 | 0.918 |
| SAP | 0.286 | **0.826** | 0.879 | **0.954** |

## Repository Structure

```
train.py / eval.py              Stage I training / evaluation (dataset/tooth_nomask.py, models/adapointr_nomask.py)
export_stage1.py                Stage I predictions for train/val/test -> Stage II lists
inference_stage1.py / inference_stage2.py   single-sample inference
shape_as_points/
  train_tooth_dual.py           Stage II training (src/training_tooth_dual.py: dual-constraint loss)
  eval_tooth_dual.py            Stage II reconstruction, merging with X1, evaluation
  src/data/tooth_dual.py        Stage II dataset, X1 ∪ prediction bounding-box normalization, global neighborhood selection (δ)
  src/mesh_evaluator.py         CD / F-score / NC metrics
  configs/learning_based/tooth_dual/arch2dc.yaml   paper configuration
```

## Acknowledgements

- [AdaPoinTr](https://github.com/yuxumin/PoinTr)
- [Shape As Points (SAP)](https://github.com/autonomousvision/shape_as_points)
- [NoKSR](https://github.com/theialab/noksr) (mesh evaluation metrics, Apache-2.0)
