# Land-cover classification from Sentinel-2 imagery (EuroSAT) with PyTorch

Classifies 64×64 Sentinel-2 satellite tiles into 10 land-use / land-cover classes (forest, highway, river, residential, …)
using the [EuroSAT](https://github.com/phelber/EuroSAT) benchmark (27,000 labelled images, 34 European countries).

The goal is not just a high accuracy number. I wanted to find out **where the model fails and why**, and **which design
choices actually matter**. So the repo includes controlled ablations, a held-out error analysis and Grad-CAM
visualisations of the model's most confident mistakes.

> **Status:** the pipeline is complete and tested. The results tables below are filled in from `runs/summary.md` after
> running `./run_experiments.sh`.

## Results

<!-- Paste runs/summary.md here after running ./run_experiments.sh -->

| Run | What it tests | Test accuracy | Macro-F1 |
|---|---|---|---|
| `resnet18-s42` | ImageNet-pretrained ResNet-18, augmentation (main model) | _TBD_ | _TBD_ |
| `resnet18-scratch-s42` | Same architecture, random init: how much does ImageNet help? | _TBD_ | _TBD_ |
| `smallcnn-s42` | 3-block CNN from scratch: is a big model needed at all? | _TBD_ | _TBD_ |
| `resnet18-noaug-s42` | No flips/rotations: does rotation invariance matter? | _TBD_ | _TBD_ |
| `resnet18-frac0.05-s42` | Only 5% of training data: how data-efficient is transfer learning? | _TBD_ | _TBD_ |

For reference, the EuroSAT paper reports 98.57% overall accuracy using all 13 spectral bands.

### Confusion matrix (main model)
![confusion matrix](results/confusion_matrix.png)

### Most confident mistakes, and where the model was looking
![errors](results/hardest_errors.png)
![grad-cam](results/gradcam_errors.png)

## What I investigated

<!-- Write these up in your own words after looking at the outputs. These are the questions the code is set up to answer. -->

1. **Which classes get confused, and is it the model or the data?**
   Check `top_confusions.md`. Classes like *AnnualCrop ↔ PermanentCrop*, *Pasture ↔ HerbaceousVegetation* and
   *Highway ↔ River* look similar in RGB at 10 m/pixel. Are the errors spread out or concentrated in a few pairs?
2. **Are some "errors" actually label noise or mixed tiles?** Look at `hardest_errors.png`. A 640 m × 640 m tile often
   contains more than one land-cover type, but EuroSAT gives each tile a single label.
3. **Is the model using the right evidence?** Grad-CAM shows whether a *Highway* prediction focuses on the road
   itself or on the surrounding fields.
4. **What does ImageNet pretraining buy for satellite data?** Natural photos and nadir satellite views look very different.
   Compare the pretrained and scratch runs, especially at 5% data.
5. **Next step:** the RGB version throws away 10 of Sentinel-2's 13 bands. Near-infrared and SWIR separate vegetation
   types much better, so the multispectral version should fix the crop/pasture confusions.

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
