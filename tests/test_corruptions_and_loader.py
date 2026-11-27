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
    d = corr.raw_dir(root)
    assert not os.path.exists(d) or not os.listdir(d)                            # nothing unverified is kept
    assert not os.path.exists(d + ".partial")
    monkeypatch.setattr(corr, "CIFAR10C_MD5", "")                                 # skip the MD5 check
    _patch_test_set(monkeypatch, n, test_labels[::-1].copy())
    with pytest.raises(RuntimeError, match="labels do not match"):
        corr.build(root, str(tmp_path / "out2"), verbose=False)


class _FlakyFile:
    """Serves bytes[offset:], raising a connection error after `fail_after` bytes (once per opener)."""

    def __init__(self, data, offset, fail_after):
        self.data, self.pos, self.fail_at = data, offset, (offset + fail_after if fail_after else None)

    def read(self, size=-1):
        if self.fail_at is not None and self.pos >= self.fail_at:
            raise ConnectionAbortedError("simulated drop")
        end = len(self.data) if size < 0 else self.pos + size
        if self.fail_at is not None:
            end = min(end, self.fail_at)
        b = self.data[self.pos:end]
        self.pos += len(b)
        return b

    def close(self):
        pass


def test_cifar10c_resumes_after_dropped_connection(tmp_path, monkeypatch):
    n = 6
    test_labels = np.arange(n) % 10
    tar_path = tmp_path / "CIFAR-10-C.tar"
    md5 = _fake_cifar10c_tar(tar_path, n, test_labels)
    data_bytes = open(tar_path, "rb").read()
    offsets = []

    def opener(url, offset):                  # drops twice mid-stream, then serves the rest
        offsets.append(offset)
        return _FlakyFile(data_bytes, offset, fail_after=len(data_bytes) // 3 if len(offsets) <= 2 else None)

    monkeypatch.setattr(corr.time, "sleep", lambda s: None)
    root = str(tmp_path / "data")
    d = corr.download_cifar10c(root, url="unused", md5=md5, opener=opener)
    assert offsets[0] == 0 and len(offsets) == 3 and 0 < offsets[1] < offsets[2] < len(data_bytes)
    assert sorted(os.listdir(d)) == sorted(corr.needed_members())
    assert not os.path.exists(d + ".partial")
    ref = np.load(io.BytesIO(tarfile.open(tar_path).extractfile("CIFAR-10-C/fog.npy").read()))
    assert np.array_equal(np.load(os.path.join(d, "fog.npy")), ref)


def test_cifar10c_gives_up_after_retries_and_keeps_nothing(tmp_path, monkeypatch):
    n = 4
    tar_path = tmp_path / "CIFAR-10-C.tar"
    md5 = _fake_cifar10c_tar(tar_path, n, np.arange(n))
    data_bytes = open(tar_path, "rb").read()
    monkeypatch.setattr(corr.time, "sleep", lambda s: None)
    opener = lambda url, offset: _FlakyFile(data_bytes, offset, fail_after=len(data_bytes) // 50)
    root = str(tmp_path / "data")
    with pytest.raises(ConnectionAbortedError):
        corr.download_cifar10c(root, url="unused", md5=md5, opener=opener)
    d = corr.raw_dir(root)
    assert not os.path.exists(d) and not os.path.exists(d + ".partial")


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
