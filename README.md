# Land-cover classification from Sentinel-2 imagery (EuroSAT) with PyTorch

Classifies 64×64 Sentinel-2 satellite tiles into 10 land-use / land-cover classes (forest, highway, river, residential, …)
using the [EuroSAT](https://github.com/phelber/EuroSAT) benchmark (27,000 labelled images, 34 European countries).

The goal is not just a high accuracy number. I wanted to find out **where the model fails and why**, and **which design
choices actually matter**. So the repo includes controlled ablations, a held-out error analysis and Grad-CAM
visualisations of the model's most confident mistakes.

## Results

All runs: seed 42, the same stratified split (18,900 train / 2,700 val / 5,400 test), 10 epochs (20 for the small
CNN), T4 GPU on Colab. Per-run metrics and training curves are in [`results/runs/`](results/runs).

| Run | What it tests | Test accuracy | Macro-F1 | Train time |
|---|---|---|---|---|
| `resnet18-s42` | ImageNet-pretrained ResNet-18 + augmentation (**main model**) | **98.20%** | **0.981** | 4.1 min |
| `resnet18-noaug-s42` | Same, without flips/rotations | 98.17% | 0.981 | 3.8 min |
| `smallcnn-s42` | 3-block CNN from scratch, 20 epochs | 96.72% | 0.966 | 6.6 min |
| `resnet18-scratch-s42` | ResNet-18, random init | 95.69% | 0.956 | 4.1 min |
| `resnet18-frac0.05-s42` | Pretrained, only 5% of training data (945 images) | 93.33% | 0.932 | 0.5 min |

For reference, the EuroSAT paper reports 98.57% using all 13 Sentinel-2 bands. This model uses only RGB.

### Confusion matrix (main model)
![confusion matrix](results/confusion_matrix.png)

### Most confident mistakes, and where the model was looking
![errors](results/hardest_errors.png)
![grad-cam](results/gradcam_errors.png)

## What I found

**1. Almost all remaining errors are between vegetation classes.** The three weakest classes are PermanentCrop
(F1 0.964), Pasture (0.967) and HerbaceousVegetation (0.969). The single biggest confusion is Pasture → HerbaceousVegetation
(11 of 400 pasture tiles, 2.8%). At 10 m/pixel in RGB, these are all "green or brown texture". Separating them is
a spectral problem more than a spatial one, and that points to the near-infrared and red-edge bands that the RGB
version drops (see next steps).

**2. Many confident "errors" are mixed tiles, not model failures.** Looking at the 12 most confident mistakes:
two River tiles predicted as Highway both contain a road running alongside the water, and Grad-CAM shows the model
focusing on the road. A Highway tile predicted as River is dominated by a river with a bridge over it. A Residential
tile predicted as Industrial shows large rectangular buildings. Each 640 m × 640 m tile has one label but often contains
several land-cover types, so the label, not the model, is the limit here. A multi-label or segmentation setup would
evaluate this more fairly.

**3. Some errors are about image conditions.** A Forest tile predicted as HerbaceousVegetation is hazy and blue-tinted.
Atmospheric effects in RGB are a failure mode that a cloud/haze mask or more spectral bands would address.

**4. ImageNet pretraining helps a lot, even though satellite images look nothing like photos.** It gives +2.5 points of
accuracy (98.20% vs 95.69%) and much faster learning: 94% validation accuracy after one epoch, against 65% from scratch.
With only 5% of the data (945 images), the pretrained model still reaches 93.3%. Its errors shift to River ↔ Highway and
SeaLake ↔ Forest (dark, low-texture tiles), which suggests the model needs more data before it learns shape cues.

**5. A small CNN beat ResNet-18 trained from scratch, but the comparison isn't fair yet.** The small CNN got 96.72% vs
95.69%, but it trained for 20 epochs and ResNet-18 for 10, and the scratch ResNet was still improving at the end
(validation 95.2% → 95.7% in the last two epochs). I can't conclude that the small model is better until both get
the same training budget.

**6. Augmentation made no measurable difference on the test set** (98.20% vs 98.17%, which is 2 images out of 5,400).
Without augmentation the model fits the training set almost perfectly (99.98% train accuracy vs 99.16% with it), so it
does reduce overfitting, but with a single seed this gap is within noise. Several seeds per configuration are needed
before calling this either way.

### Next steps
- **Multispectral input (all 13 bands):** the clearest fix for the vegetation confusions. Needs adapting the first conv layer of a pretrained model to 13 channels.
- **Multiple seeds** with mean ± std for every configuration, so small differences like finding 6 can be tested properly.
- **Equal training budgets** for the from-scratch comparison in finding 5.
- **Remote-sensing pretraining:** compare ImageNet weights with a foundation model pretrained on satellite imagery (e.g. SSL4EO-S12 or Prithvi).

## Design decisions

- **Stratified, seeded train/val/test split (70/10/20).** The model is chosen on validation accuracy only, and the test
  set is evaluated once, in `evaluate.py`.
- **Normalisation statistics computed from training images only**, so nothing leaks from val or test.
- **Rotation and flip augmentation.** Overhead imagery has no canonical "up", so these transforms keep the label.
- **ResNet-18 without the stem max-pool.** The ImageNet stem shrinks a 64×64 tile to 16×16 before the first residual
  block. Removing the max-pool keeps 2× more spatial detail for small structures like roads and rivers.
- **AdamW with a one-cycle LR schedule and label smoothing 0.1.** These are standard, robust defaults, and none of
  them is tuned on the test set.

## Run it

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AxibAli/eurosat-landcover/blob/main/run_on_colab.ipynb) runs everything on a free GPU in about 20 minutes.

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q                                              # unit tests (no download needed)

python -m eurosat.train --model resnet18 --epochs 10   # downloads EuroSAT RGB (~90 MB) on first run
python -m eurosat.evaluate runs/resnet18-s42/best.pt   # metrics, confusion matrix, error analysis, Grad-CAM

./run_experiments.sh                                   # all ablations + runs/summary.md
```

Runs on CUDA, Apple Silicon (MPS) or CPU, picked automatically. A Colab GPU runs the full ablation set in about
20 minutes.

## Project structure

```
src/eurosat/
  data.py       download, stratified split, train-only normalisation stats, augmentation
  model.py      ResNet-18 (adapted for 64×64 tiles) and a small from-scratch CNN
  train.py      training loop, seeding, checkpointing on val accuracy
  evaluate.py   test metrics, confusion matrix, hardest errors, Grad-CAM
  compare.py    collects all runs into one table
tests/          split correctness, model shapes, data-loader smoke test
```

## Data and citation

EuroSAT by Helber et al., MIT licence. Contains modified Copernicus Sentinel data.

```
@article{helber2019eurosat,
  title   = {EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification},
  author  = {Helber, Patrick and Bischke, Benjamin and Dengel, Andreas and Borth, Damian},
  journal = {IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  year    = {2019}
}
```
