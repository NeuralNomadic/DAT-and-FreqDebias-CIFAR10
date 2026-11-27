"""CIFAR-10 data: 32x32 uint8 caches, stratified train/validation split files, training augmentation
(CLAUDE.md §3)."""
import os
from typing import List, Tuple

import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2

IMG_SIZE = 32  # CIFAR-10 is natively 32x32: no resizing anywhere

# Official CIFAR-10 class names (torchvision order, class IDs 0-9).
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
NUM_CLASSES = 10
# CIFAR-10 has no safety-critical classes: the per-class table (§7) reports all 10 classes. The metrics.json key
# keeps the name `safety_classes` so the result schema is the same as in the traffic-sign study.
SAFETY_CLASSES = list(range(NUM_CLASSES))
EXPECTED_COUNT = {"train": 50000, "test": 10000}


# ----------------------------------------------------------------------------------------------
# Raw dataset access (torchvision's CIFAR-10 python archive, MD5-checked by torchvision)
# ----------------------------------------------------------------------------------------------
def cifar_present(root: str) -> bool:
    return os.path.isdir(os.path.join(root, "cifar-10-batches-py"))


def have_real_data(root: str, out: str) -> bool:
    """True when real CIFAR-10 can be used without a download: the split files exist and either the 32x32 caches
    (restored from storage) or the raw archive are present. --smoke runs fall back to synthetic data otherwise."""
    split_ok = all(os.path.exists(os.path.join(out, "split", n)) for n in ("train.txt", "val.txt", "stats.json"))
    caches = all(os.path.exists(os.path.join(out, "data_cache", f"{s}32.pt")) for s in ("train", "test"))
    return split_ok and (caches or cifar_present(root))


def load_cifar10(root: str, split: str, download: bool = True):
    """(uint8 N x 3 x 32 x 32, labels) of the official split, in torchvision's fixed order.
    The relpath of image i is '<split>/<i:05d>' (used by the split files)."""
    from torchvision.datasets import CIFAR10
    try:
        ds = CIFAR10(root, train=(split == "train"), download=download)
    except RuntimeError as e:
        raise FileNotFoundError(f"CIFAR-10 not found under {root} ({e}). Run with download enabled, or check --data "
                                f"(it must be the folder that contains 'cifar-10-batches-py/').") from e
    imgs = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()      # N x 32 x 32 x 3 -> N x 3 x 32 x 32
    labels = torch.tensor(ds.targets, dtype=torch.long)
    if len(labels) != EXPECTED_COUNT[split]:
        raise RuntimeError(f"CIFAR-10 {split}: found {len(labels)} images, expected {EXPECTED_COUNT[split]}. "
                           f"Delete {os.path.join(root, 'cifar-10-batches-py')} and re-run to download it again.")
    return imgs, labels


CACHE_VERSION = 1


def _cache_ok(cache, split):
    return (isinstance(cache, dict) and cache.get("version") == CACHE_VERSION and cache.get("dataset") == "cifar10"
            and len(cache.get("labels", [])) == EXPECTED_COUNT[split])


def build_cache(root: str, split: str, cache_path: str, workers: int = 2) -> dict:
    """Store the split as one uint8 tensor + labels + relpaths. An existing cache is reused only if it has the
    expected version and image count; otherwise it is rebuilt. `workers` is unused (kept for the CLI)."""
    if os.path.exists(cache_path):
        cache = torch.load(cache_path, weights_only=False)
        if _cache_ok(cache, split):
            return cache
        print(f"cache {cache_path} is stale (version/count mismatch); rebuilding")
    imgs, labels = load_cifar10(root, split, download=True)
    cache = {"imgs": imgs, "labels": labels, "relpaths": [f"{split}/{i:05d}" for i in range(len(labels))],
             "version": CACHE_VERSION, "dataset": "cifar10", "split": split}
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tmp = cache_path + ".tmp"
    torch.save(cache, tmp)
    os.replace(tmp, cache_path)
    return cache


def cache_path_for(out: str, split: str) -> str:
    return os.path.join(out, "data_cache", f"{split}32.pt")


# ----------------------------------------------------------------------------------------------
# Split files
# ----------------------------------------------------------------------------------------------
def read_split_file(path: str) -> List[Tuple[str, int]]:
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rel, lab = line.rsplit(" ", 1)
            items.append((rel, int(lab)))
    return items


def write_split_file(items, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for rel, lab in items:
            f.write(f"{rel} {lab}\n")


# ----------------------------------------------------------------------------------------------
# Transforms
# ----------------------------------------------------------------------------------------------
def train_transform():
    """§3.2: the standard CIFAR-10 augmentation, exactly as in the DAT official code (transform.py::get_transform):
    RandomCrop(32, padding=4) (zero padding) + RandomHorizontalFlip. Operates on uint8 3x32x32 tensors, returns
    float32 in [0,1]. A horizontal flip does not change the class of a CIFAR-10 object (unlike a traffic sign)."""
    return v2.Compose([
        v2.RandomCrop(IMG_SIZE, padding=4),
        v2.RandomHorizontalFlip(),
        v2.ToDtype(torch.float32, scale=True),
    ])


def eval_transform():
    return v2.Compose([v2.ToDtype(torch.float32, scale=True)])


# ----------------------------------------------------------------------------------------------
# Datasets
# ----------------------------------------------------------------------------------------------
class Images32(Dataset):
    """In-memory 32x32 CIFAR-10 subset.

    Each item is a dict:
      x         augmented (train) or plain (eval) float image in [0,1]
      x_orig    the un-augmented image (the DAT generator branch uses it, see NOTES.md)
      y         label
      idx       index into this dataset (used to look up precomputed Fo-Mixup masks)
      x_partner (only if with_partner) a random training image of the SAME class, same transform (§5.6 step 1)
    """

    def __init__(self, imgs: torch.Tensor, labels: torch.Tensor, train: bool, with_partner: bool = False):
        assert imgs.dtype == torch.uint8 and imgs.ndim == 4 and imgs.shape[1:] == (3, IMG_SIZE, IMG_SIZE)
        self.imgs = imgs
        self.labels = labels.long()
        self.train = train
        self.with_partner = with_partner
        self.tf = train_transform() if train else eval_transform()
        self.to_float = eval_transform()
        self.class_to_indices = [torch.nonzero(self.labels == c).flatten() for c in range(NUM_CLASSES)]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        img = self.imgs[i]
        item = {"x": self.tf(img), "x_orig": self.to_float(img), "y": self.labels[i], "idx": i}
        if self.with_partner:
            pool = self.class_to_indices[int(self.labels[i])]
            j = int(pool[torch.randint(len(pool), (1,))])
            item["x_partner"] = self.tf(self.imgs[j])
            item["x_partner_orig"] = self.to_float(self.imgs[j])
        return item


def subset_from_split(cache: dict, items: List[Tuple[str, int]]):
    pos = {r: i for i, r in enumerate(cache["relpaths"])}
    missing = [r for r, _ in items if r not in pos]
    if missing:
        raise RuntimeError(f"{len(missing)} split-file entries (e.g. {missing[0]}) are not in the image cache: the "
                           f"split was made from a different dataset. Delete OUT/split/ and re-run make_split.")
    idx = torch.tensor([pos[r] for r, _ in items], dtype=torch.long)
    labels = torch.tensor([l for _, l in items], dtype=torch.long)
    if not torch.equal(labels, cache["labels"][idx]):
        raise RuntimeError("split file labels disagree with the image cache; delete OUT/split/ and re-run make_split")
    return cache["imgs"][idx].contiguous(), labels


def load_train_val(data_root: str, out: str, with_partner: bool = False):
    """Datasets for the saved split (OUT/split/train.txt, val.txt). Never recomputes the split (§3.1)."""
    for name in ("train.txt", "val.txt", "stats.json"):
        if not os.path.exists(os.path.join(out, "split", name)):
            raise FileNotFoundError(f"{os.path.join(out, 'split', name)} is missing: run "
                                    f"`python -m src.make_split --data DATA --out OUT` first (notebook data cell)")
    cache = build_cache(data_root, "train", cache_path_for(out, "train"))
    tr_items = read_split_file(os.path.join(out, "split", "train.txt"))
    va_items = read_split_file(os.path.join(out, "split", "val.txt"))
    tr_imgs, tr_lab = subset_from_split(cache, tr_items)
    va_imgs, va_lab = subset_from_split(cache, va_items)
    return (Images32(tr_imgs, tr_lab, train=True, with_partner=with_partner),
            Images32(va_imgs, va_lab, train=False))


def load_test(data_root: str, out: str):
    cache = build_cache(data_root, "test", cache_path_for(out, "test"))
    return Images32(cache["imgs"], cache["labels"], train=False)


def load_stats(out: str):
    import json
    with open(os.path.join(out, "split", "stats.json")) as f:
        s = json.load(f)
    return s["mean"], s["std"]


# ----------------------------------------------------------------------------------------------
# Synthetic stand-in for --smoke runs on machines without the dataset
# ----------------------------------------------------------------------------------------------
def synthetic_cache(n: int = 256, seed: int = 0) -> dict:
    """Random images with the CIFAR-10 relpath structure so every script runs offline in --smoke mode."""
    g = torch.Generator().manual_seed(seed)
    labels = torch.arange(n) % NUM_CLASSES
    imgs = torch.randint(0, 256, (n, 3, IMG_SIZE, IMG_SIZE), generator=g, dtype=torch.uint8)
    # paint a class-dependent blob so the model can learn something in a few steps
    for i in range(n):
        c = int(labels[i])
        imgs[i, c % 3, 8:24, 8:24] = 255
    relpaths = [f"train/{i:05d}" for i in range(n)]
    return {"imgs": imgs, "labels": labels, "relpaths": relpaths}


def synthetic_train_val(with_partner: bool = False, n: int = 256):
    cache = synthetic_cache(n)
    k = int(0.8 * n)
    tr = Images32(cache["imgs"][:k], cache["labels"][:k], train=True, with_partner=with_partner)
    va = Images32(cache["imgs"][k:], cache["labels"][k:], train=False)
    return tr, va, {"mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]}


def synthetic_test(n: int = 64):
    cache = synthetic_cache(n, seed=1)
    return Images32(cache["imgs"], cache["labels"], train=False)
