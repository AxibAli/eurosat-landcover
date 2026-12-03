"""Evaluate a checkpoint on the held-out test split and write an error analysis.

    python -m eurosat.evaluate runs/resnet18-s42/best.pt

Writes to the run folder:
  metrics.json            accuracy, macro-F1, per-class precision/recall/F1
  confusion_matrix.png    row-normalised confusion matrix
  top_confusions.md       the class pairs the model mixes up most
  hardest_errors.png      the most confidently wrong test images
  gradcam_errors.png      Grad-CAM on those errors: where the model was looking
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

from .data import make_loaders
from .model import build_model, gradcam_target_layer
from .train import pick_device


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        probs.append(torch.softmax(model(x.to(device)), 1).cpu())
        ys.append(y)
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


def gradcam(model, layer, x, cls):
    """Minimal Grad-CAM (Selvaraju et al., 2017) for one image tensor [1,3,H,W]."""
    acts, grads = {}, {}
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    model.eval()
    model.zero_grad()
    model(x)[0, cls].backward()
    h1.remove(), h2.remove()
    w = grads["g"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * acts["a"]).sum(1))[0]
    cam = cam / (cam.max() + 1e-8)
    return torch.nn.functional.interpolate(cam[None, None], size=x.shape[-2:], mode="bilinear")[0, 0].detach().cpu().numpy()


def plot_confusion(cm, classes, path):
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted"), ax.set_ylabel("True")
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if cmn[i, j] > 0.5 else "black")
    fig.colorbar(im, fraction=0.046)
    ax.set_title("EuroSAT test confusion matrix (counts; colour = row-normalised)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--data", default="data")
    p.add_argument("--device", default="auto")
    p.add_argument("--n-errors", type=int, default=12)
    a = p.parse_args(argv)

    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    out = Path(a.checkpoint).parent
    device = pick_device(a.device)
    from .data import find_image_root
    root = find_image_root(Path(a.data))
    L = make_loaders(root, seed=ck["seed"], num_workers=2)
    model = build_model(ck["model"], len(ck["classes"]), pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.to(device)

    probs, y = predict(model, L.test, device)
    pred = probs.argmax(1)
    classes = ck["classes"]
    rep = classification_report(y, pred, labels=list(range(len(classes))), target_names=classes,
                                output_dict=True, zero_division=0)
    cm = confusion_matrix(y, pred, labels=list(range(len(classes))))
    metrics = dict(test_accuracy=float((pred == y).mean()), macro_f1=rep["macro avg"]["f1-score"],
                   n_test=int(len(y)), per_class={c: rep[c] for c in classes}, checkpoint_epoch=ck["epoch"])
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plot_confusion(cm, classes, out / "confusion_matrix.png")

    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = sorted(((off[i, j], classes[i], classes[j]) for i in range(len(classes)) for j in range(len(classes))
                    if off[i, j]), reverse=True)[:8]
    lines = ["| True | Predicted as | Count | % of true class |", "|---|---|---|---|"]
    for n, t, pr in pairs:
        lines.append(f"| {t} | {pr} | {n} | {100 * n / cm[classes.index(t)].sum():.1f}% |")
    (out / "top_confusions.md").write_text("\n".join(lines) + "\n")

    # Most confidently wrong predictions
    wrong = np.flatnonzero(pred != y)
    order = wrong[np.argsort(-probs[wrong, pred[wrong]])][: a.n_errors]
    if len(order):
        layer = gradcam_target_layer(model)
        ncol = 6
        nrow = int(np.ceil(len(order) / ncol))
        fig1, ax1 = plt.subplots(nrow, ncol, figsize=(2.2 * ncol, 2.9 * nrow), squeeze=False)
        fig2, ax2 = plt.subplots(nrow, ncol, figsize=(2.2 * ncol, 2.9 * nrow), squeeze=False)
        test_ds = L.test.dataset
        for k, i in enumerate(order):
            img = np.asarray(Image.open(L.test_paths[i]).convert("RGB"))
            x = test_ds[i][0][None].to(device).requires_grad_(True)
            cam = gradcam(model, layer, x, int(pred[i]))
            title = f"{classes[y[i]]}\n→ {classes[pred[i]]} ({probs[i, pred[i]]:.2f})"
            for ax, show in ((ax1, None), (ax2, cam)):
                axx = ax[k // ncol, k % ncol]
                axx.imshow(img)
                if show is not None:
                    axx.imshow(show, cmap="jet", alpha=0.45)
                axx.set_title(title, fontsize=7)
        for ax, fig, name in ((ax1, fig1, "hardest_errors.png"), (ax2, fig2, "gradcam_errors.png")):
            for axx in ax.flat:
                axx.axis("off")
            fig.suptitle("Most confident mistakes: true → predicted (confidence)" +
                         ("  |  Grad-CAM for predicted class" if "gradcam" in name else ""), fontsize=9)
            fig.tight_layout()
            fig.savefig(out / name, dpi=150)
            plt.close(fig)

    print(json.dumps({k: metrics[k] for k in ("test_accuracy", "macro_f1", "n_test")}, indent=2))
    print("Top confusions:\n" + (out / "top_confusions.md").read_text())
    return metrics


if __name__ == "__main__":
    main()
