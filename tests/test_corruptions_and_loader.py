"""CIFAR-10-C download/caching (src/corruptions.py), smoke corruptions, and the CIFAR-10 cache (src/data.py)."""
import hashlib
import io
import os
import pathlib
import tarfile

import numpy as np
import pytest
import torch

from src import corruptions as corr
from src import data


@pytest.mark.parametrize("name", [n for _, n in corr.CORRUPTIONS])
def test_smoke_corruptions_shape_dtype_determinism(name):
    rs = np.random.RandomState(0)
    img = rs.randint(0, 256, (32, 32, 3)).astype(np.uint8)
    for sev in corr.SEVERITIES:
        a = corr.corrupt_image(img, name, sev, np.random.RandomState(7))
        b = corr.corrupt_image(img, name, sev, np.random.RandomState(7))
        assert a.dtype == np.uint8 and a.shape == img.shape
        assert np.array_equal(a, b), "same seed must give the same corruption"
        assert corr.to_chw(a).shape == (3, 32, 32)


def test_smoke_build_cache_files_and_rebuild_wrong_size(tmp_path):
    out = str(tmp_path / "out")
    rs = np.random.RandomState(0)
    originals = ([rs.randint(0, 256, (32, 32, 3)).astype(np.uint8) for _ in range(6)], np.arange(6))
    labels = corr.build(None, out, originals=originals, verbose=False, n_expected=6)
    assert list(labels) == list(range(6))
    for p in corr.all_cache_files(out):
        assert os.path.exists(p)
    assert np.load(corr.cache_file(out, "fog", 3)).shape == (6, 3, 32, 32)
    small = ([o for o in originals[0][:2]], np.arange(2))
    corr.build(None, out, originals=small, verbose=False, n_expected=2)
    assert np.load(corr.cache_file(out, "jpeg", 1)).shape[0] == 2


def _fake_cifar10c_tar(path, n, test_labels):
    """A miniature CIFAR-10-C.tar: every member holds 5 severities x n images (value = 10*severity + image index
    pattern), plus extra members that must be skipped."""
    with tarfile.open(path, "w") as tar:
        def add(name, arr):
            buf = io.BytesIO()
            np.save(buf, arr)
            info = tarfile.TarInfo(f"CIFAR-10-C/{name}")
            info.size = buf.tell()
            buf.seek(0)
            tar.addfile(info, buf)
        for _, name in corr.CORRUPTIONS + [("x", "snow"), ("y", "motion_blur")]:
            arr = np.zeros((5 * n, 32, 32, 3), np.uint8)
            for sev in range(1, 6):
                arr[(sev - 1) * n:sev * n] = 10 * sev
            arr[:, 0, 0, 0] = np.tile(np.arange(n), 5)               # image index marker
            add(f"{name}.npy", arr)
        add("labels.npy", np.tile(test_labels, 5).astype(np.uint8))
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def _patch_test_set(monkeypatch, n, test_labels):
    monkeypatch.setitem(data.EXPECTED_COUNT, "test", n)
    monkeypatch.setattr(corr, "build_cache", lambda root, split, path: {"labels": torch.from_numpy(test_labels)})


def test_cifar10c_stream_extract_slice_and_label_check(tmp_path, monkeypatch):
    n = 7
    test_labels = np.arange(n) % 10
    tar_path = tmp_path / "CIFAR-10-C.tar"
    md5 = _fake_cifar10c_tar(tar_path, n, test_labels)
    monkeypatch.setattr(corr, "CIFAR10C_URL", pathlib.Path(tar_path).as_uri())
    monkeypatch.setattr(corr, "CIFAR10C_MD5", md5)
    _patch_test_set(monkeypatch, n, test_labels)
    root, out = str(tmp_path / "data"), str(tmp_path / "out")
    labels = corr.build(root, out, verbose=False)
    assert np.array_equal(labels, test_labels)
    assert sorted(os.listdir(corr.raw_dir(root))) == sorted(corr.needed_members())   # extras skipped
    for sev in corr.SEVERITIES:
        arr = np.load(corr.cache_file(out, "jpeg", sev))
        assert arr.shape == (n, 3, 32, 32) and arr.dtype == np.uint8          # N x C x H x W
        assert arr[0, 1, 5, 5] == 10 * sev                                    # right severity slice
        assert list(arr[:, 0, 0, 0]) == list(range(n))                        # test-set order kept
    # second call: nothing is downloaded or rebuilt
    monkeypatch.setattr(corr, "CIFAR10C_URL", "file:///does/not/exist.tar")
    assert np.array_equal(corr.build(root, out, verbose=False), test_labels)


def test_cifar10c_md5_mismatch_and_label_mismatch(tmp_path, monkeypatch):
    n = 4
    test_labels = np.arange(n)
    tar_path = tmp_path / "CIFAR-10-C.tar"
    _fake_cifar10c_tar(tar_path, n, test_labels)
    monkeypatch.setattr(corr, "CIFAR10C_URL", pathlib.Path(tar_path).as_uri())
    monkeypatch.setattr(corr, "CIFAR10C_MD5", "0" * 32)
    _patch_test_set(monkeypatch, n, test_labels)
    root = str(tmp_path / "data")
    with pytest.raises(RuntimeError, match="corrupt"):
        corr.build(root, str(tmp_path / "out"), verbose=False)
    assert not any(f.endswith(".npy") for f in os.listdir(corr.raw_dir(root)))   # nothing half-trusted is kept
    monkeypatch.setattr(corr, "CIFAR10C_MD5", "")                                 # skip the MD5 check
    _patch_test_set(monkeypatch, n, test_labels[::-1].copy())
    with pytest.raises(RuntimeError, match="labels do not match"):
        corr.build(root, str(tmp_path / "out2"), verbose=False)


def test_build_cache_rejects_stale_cache(tmp_path, monkeypatch):
    imgs = torch.randint(0, 256, (8, 3, 32, 32), dtype=torch.uint8)
    labels = torch.arange(8) % 10
    calls = []
    monkeypatch.setattr(data, "load_cifar10", lambda root, split, download=True: (calls.append(1), (imgs, labels))[1])
    monkeypatch.setitem(data.EXPECTED_COUNT, "train", 8)
    path = str(tmp_path / "out" / "data_cache" / "train32.pt")
    os.makedirs(os.path.dirname(path))
    torch.save({"imgs": torch.zeros(3, 3, 32, 32, dtype=torch.uint8), "labels": torch.zeros(3),
                "relpaths": ["a", "b", "c"]}, path)                   # foreign / old cache
    cache = data.build_cache("unused", "train", path)
    assert cache["version"] == data.CACHE_VERSION and cache["dataset"] == "cifar10"
    assert cache["relpaths"][:2] == ["train/00000", "train/00001"] and torch.equal(cache["imgs"], imgs)
    again = data.build_cache("unused", "train", path)                 # valid cache is reused, no reload
    assert again["relpaths"] == cache["relpaths"] and len(calls) == 1


def test_missing_split_files_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="make_split"):
        data.load_train_val(str(tmp_path / "data"), str(tmp_path / "out"))
