#!/usr/bin/env bash
# Reproduces every number in the README. ~15-30 min on a laptop GPU / Apple Silicon, a few hours on CPU.
set -euo pipefail
E=${EPOCHS:-10}
python -m eurosat.train --model resnet18 --epochs "$E"                       # main model
python -m eurosat.train --model resnet18 --epochs "$E" --no-pretrained       # does ImageNet help?
python -m eurosat.train --model smallcnn --epochs "$((E*2))"                  # small from-scratch baseline
python -m eurosat.train --model resnet18 --epochs "$E" --no-augment          # does augmentation help?
python -m eurosat.train --model resnet18 --epochs "$E" --train-frac 0.05     # data efficiency
for ck in runs/*/best.pt; do python -m eurosat.evaluate "$ck"; done
python -m eurosat.compare runs
