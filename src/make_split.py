"""Create the stratified train/validation split and shared split artefacts (CLAUDE.md §3.1, §4.1, §7).

Writes OUT/split/{train.txt, val.txt, stats.json, aa_subset.txt, class_names.json} and builds the 32x32 caches.
Run once; every experiment reads these files and none recomputes the split.
"""
import argparse
import json
import os
import random
from collections import defaultdict

import torch

from .data import (CLASS_NAMES, NUM_CLASSES, build_cache, cache_path_for, write_split_file, subset_from_split,
                   read_split_file)

SPLIT_SEED = 1234          # [adaptation]
VAL_FRACTION = 0.10       # [adaptation] 5,000 of the 50,000 training images
AA_SUBSET_N = 2000         # [adaptation] §7


def split_stratified(items, seed=SPLIT_SEED, frac=VAL_FRACTION):
    """Per class, hold out `frac` of the images (chosen with `seed`) for validation. CIFAR-10 images are
    independent photos (no groups of near-duplicate photos of one object, unlike GTSRB's tracks), so a per-class
    random split does not leak. Returns (train, val) lists of (relpath, label), each in dataset order."""
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for rel, lab in items:
        by_class[lab].append(rel)
    val_set = set()
    for lab in sorted(by_class):
        rels = sorted(by_class[lab])
        val_set.update(rng.sample(rels, max(1, int(round(frac * len(rels))))))
    train = [(r, l) for r, l in items if r not in val_set]
    val = [(r, l) for r, l in items if r in val_set]
    return train, val


def compute_stats(imgs_uint8: torch.Tensor):
    x = imgs_uint8.float() / 255.0
    mean = x.mean(dim=(0, 2, 3))
    std = x.std(dim=(0, 2, 3))
    return mean.tolist(), std.tolist()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args(argv)

    from .storage import get_syncer
    syncer = get_syncer(args.out)
    split_dir = os.path.join(args.out, "split")
    os.makedirs(split_dir, exist_ok=True)

    # the official 50,000-image CIFAR-10 training set (count is checked inside build_cache / load_cifar10)
    cache = build_cache(args.data, "train", cache_path_for(args.out, "train"), args.workers)
    items = list(zip(cache["relpaths"], cache["labels"].tolist()))
    print(f"training images: {len(items)} (official CIFAR-10 training set)")

    tr_path, va_path = os.path.join(split_dir, "train.txt"), os.path.join(split_dir, "val.txt")
    if os.path.exists(tr_path) and os.path.exists(va_path):
        print("split files already exist; not recomputing (CLAUDE.md §3.1)")
        train, val = read_split_file(tr_path), read_split_file(va_path)
    else:
        train, val = split_stratified(items)
        write_split_file(train, tr_path)
        write_split_file(val, va_path)
    if len(train) + len(val) != len(items):
        raise RuntimeError(f"split files cover {len(train) + len(val)} images but the dataset has {len(items)}: "
                           f"they were made from a different dataset. Delete {split_dir} and re-run.")
    if {r for r, _ in train} & {r for r, _ in val}:
        raise RuntimeError("an image appears in both splits")
    per_class_val = [sum(1 for _, l in val if l == c) for c in range(NUM_CLASSES)]
    print(f"train {len(train)} images; val {len(val)} images ({min(per_class_val)}-{max(per_class_val)} per class)")

    tr_imgs, _ = subset_from_split(cache, train)
    mean, std = compute_stats(tr_imgs)
    with open(os.path.join(split_dir, "stats.json"), "w") as f:
        json.dump({"mean": mean, "std": std, "computed_on": "CIFAR-10 train split, 32x32, [0,1]"}, f, indent=2)
    print("mean", mean, "std", std)

    with open(os.path.join(split_dir, "aa_subset.txt"), "w") as f:
        f.write("\n".join(str(i) for i in range(AA_SUBSET_N)) + "\n")
    with open(os.path.join(split_dir, "class_names.json"), "w") as f:
        json.dump({str(i): CLASS_NAMES[i] for i in range(NUM_CLASSES)}, f, indent=2)

    test_cache = build_cache(args.data, "test", cache_path_for(args.out, "test"), args.workers)
    print(f"test images: {len(test_cache['labels'])}")
    syncer.push_now()
    print("done:", split_dir)


if __name__ == "__main__":
    main()
