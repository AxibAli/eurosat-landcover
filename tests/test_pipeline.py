import numpy as np
import pytest
import torch
from PIL import Image

from eurosat.data import CLASSES, make_loaders, stratified_split
from eurosat.model import build_model


def test_split_is_disjoint_stratified_and_deterministic():
    targets = [c for c in range(10) for _ in range(100)]
    a = stratified_split(targets, 0.1, 0.2, seed=1)
    b = stratified_split(targets, 0.1, 0.2, seed=1)
    assert a == b
    tr, va, te = map(set, a)
    assert not (tr & va or tr & te or va & te)
    assert len(tr | va | te) == 1000
    t = np.asarray(targets)
    for c in range(10):  # each class keeps its share in the test split
        assert (t[list(te)] == c).sum() == 20


@pytest.mark.parametrize("name", ["resnet18", "smallcnn"])
def test_model_output_shape(name):
    m = build_model(name, 10, pretrained=False).eval()
    assert m(torch.randn(2, 3, 64, 64)).shape == (2, 10)


def test_loaders_on_fake_dataset(tmp_path):
    rng = np.random.default_rng(0)
    for c in CLASSES:
        (tmp_path / c).mkdir()
        for i in range(10):
            Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(tmp_path / c / f"{i}.jpg")
    L = make_loaders(tmp_path, batch_size=8, num_workers=0)
    x, y = next(iter(L.train))
    assert x.shape == (8, 3, 64, 64) and y.dtype == torch.int64
    assert len(L.train.dataset) + len(L.val.dataset) + len(L.test.dataset) == 100
    assert L.classes == sorted(CLASSES)
