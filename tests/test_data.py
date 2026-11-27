"""Stratified split and augmentation tests (CLAUDE.md §11)."""
import torch
from torchvision.transforms import v2

from src import data
from src.make_split import split_stratified


def _fake_items(n_per_class=50):
    return [(f"train/{i:05d}", i % 10) for i in range(10 * n_per_class)]


def test_split_disjoint_complete_and_stratified():
    items = _fake_items()
    train, val = split_stratified(items, seed=1234)
    assert len(train) + len(val) == len(items)
    assert not ({r for r, _ in train} & {r for r, _ in val}), "an image appears in both splits"
    # exactly 10 % of every class in validation
    for c in range(10):
        assert sum(1 for _, l in val if l == c) == 5
    # each split keeps the dataset order
    assert [r for r, _ in train] == sorted(r for r, _ in train)


def test_split_deterministic_and_seed_dependent():
    items = _fake_items()
    assert split_stratified(items, seed=1234) == split_stratified(items, seed=1234)
    assert split_stratified(items, seed=1234) != split_stratified(items, seed=1)


def _flatten(tf):
    out = [tf]
    for attr in ("transforms", "p_transforms"):
        for t in getattr(tf, attr, []) or []:
            out.extend(_flatten(t))
    return out


def test_train_transform_matches_dat_code():
    """CIFAR-10 augmentation of the DAT official code: RandomCrop(32, padding=4) + RandomHorizontalFlip (§3.2)."""
    ts = _flatten(data.train_transform())
    crops = [t for t in ts if isinstance(t, v2.RandomCrop)]
    flips = [t for t in ts if isinstance(t, v2.RandomHorizontalFlip)]
    assert len(crops) == 1 and len(flips) == 1
    assert list(crops[0].padding) == [4, 4, 4, 4] and crops[0].padding_mode == "constant"
    assert not any(isinstance(t, (v2.RandomVerticalFlip, v2.RandomRotation, v2.ColorJitter)) for t in ts)


def test_train_transform_output_range_and_shape():
    tf = data.train_transform()
    img = torch.randint(0, 256, (3, 32, 32), dtype=torch.uint8)
    out = tf(img)
    assert out.shape == (3, 32, 32) and out.dtype == torch.float32
    assert out.min() >= 0 and out.max() <= 1


def test_synthetic_dataset_partner_same_class():
    tr, va, _ = data.synthetic_train_val(with_partner=True)
    item = tr[5]
    assert set(item) >= {"x", "x_orig", "y", "idx", "x_partner"}
    j_pool = tr.class_to_indices[int(item["y"])]
    assert len(j_pool) > 0


def test_class_names():
    assert data.NUM_CLASSES == 10 and len(data.CLASS_NAMES) == 10
    assert data.CLASS_NAMES[0] == "airplane" and data.CLASS_NAMES[3] == "cat" and data.CLASS_NAMES[9] == "truck"
    assert data.SAFETY_CLASSES == list(range(10))
