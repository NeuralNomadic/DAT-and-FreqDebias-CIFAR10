"""Corrupted CIFAR-10 test set (CLAUDE.md §3.3): 6 corruptions x severities 1-5, taken from the official
CIFAR-10-C release (Hendrycks & Dietterich, ICLR 2019; Zenodo record 2535967, CC-BY-4.0), the standard benchmark
for CIFAR-10. Only the six corruptions of the study are kept. Cached as uint8 N x 3 x 32 x 32 .npy under
OUT/data_cache/cifar10_c/ (rebuilt from the release if absent).

The CIFAR-10-C archive (2.9 GB) is streamed once: its MD5 is checked while reading and only the 7 needed .npy
members (~150 MB each) are written to disk. Each member holds the 10,000 test images for severity 1, then 2, ... 5,
in the order of the CIFAR-10 test set; labels.npy holds the matching labels.

The ImageNet-C formulas below are kept only for --smoke runs on synthetic images (no download). They use the
ImageNet-C severity constants, not the CIFAR-10-C ones, so they are NOT used for any reported result.
"""
import argparse
import hashlib
import http.client
import io
import os
import shutil
import tarfile
import time
import urllib.request

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter

from .data import EXPECTED_COUNT, build_cache, cache_path_for, synthetic_cache

CIFAR10C_URL = "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1"
CIFAR10C_MD5 = "56bf5dcef84df0e2308c6dcbcbbd8499"      # from the Zenodo record's file metadata
CIFAR10C_SIZE = 2918471680

# (metrics.json key, CIFAR-10-C / ImageNet-C name)
CORRUPTIONS = [("gaussian_noise", "gaussian_noise"), ("gaussian_blur", "gaussian_blur"),
               ("brightness", "brightness"), ("contrast", "contrast"), ("fog", "fog"), ("jpeg", "jpeg_compression")]
SEVERITIES = [1, 2, 3, 4, 5]


# ----------------------------------------------------------------------------------------------
# ImageNet-C corruptions (constants identical to imagecorruptions 1.1.2) -- smoke runs only
# ----------------------------------------------------------------------------------------------
def _next_power_of_2(x):
    return 1 if x == 0 else 2 ** (int(x) - 1).bit_length()


def plasma_fractal(mapsize, wibbledecay, rng):
    """Diamond-square plasma fractal in [0,1] (fog texture), as in the ImageNet-C code. mapsize: power of 2."""
    assert mapsize & (mapsize - 1) == 0
    maparray = np.empty((mapsize, mapsize), dtype=np.float64)
    maparray[0, 0] = 0
    stepsize = mapsize
    wibble = 100.0

    def wibbledmean(array):
        return array / 4 + wibble * rng.uniform(-wibble, wibble, array.shape)

    def fillsquares():
        cornerref = maparray[0:mapsize:stepsize, 0:mapsize:stepsize]
        squareaccum = cornerref + np.roll(cornerref, shift=-1, axis=0)
        squareaccum += np.roll(squareaccum, shift=-1, axis=1)
        maparray[stepsize // 2:mapsize:stepsize, stepsize // 2:mapsize:stepsize] = wibbledmean(squareaccum)

    def filldiamonds():
        mapsize_ = maparray.shape[0]
        drgrid = maparray[stepsize // 2:mapsize_:stepsize, stepsize // 2:mapsize_:stepsize]
        ulgrid = maparray[0:mapsize_:stepsize, 0:mapsize_:stepsize]
        ldrsum = drgrid + np.roll(drgrid, 1, axis=0)
        lulsum = ulgrid + np.roll(ulgrid, -1, axis=1)
        ltsum = ldrsum + lulsum
        maparray[0:mapsize_:stepsize, stepsize // 2:mapsize_:stepsize] = wibbledmean(ltsum)
        tdrsum = drgrid + np.roll(drgrid, 1, axis=1)
        tulsum = ulgrid + np.roll(ulgrid, -1, axis=0)
        ttsum = tdrsum + tulsum
        maparray[stepsize // 2:mapsize_:stepsize, 0:mapsize_:stepsize] = wibbledmean(ttsum)

    while stepsize >= 2:
        fillsquares()
        filldiamonds()
        stepsize //= 2
        wibble /= wibbledecay
    maparray -= maparray.min()
    return maparray / maparray.max()


def gaussian_noise(x, s, rng):
    c = [.08, .12, 0.18, 0.26, 0.38][s - 1]
    x = np.asarray(x, dtype=np.float64) / 255.
    return np.clip(x + rng.normal(size=x.shape, scale=c), 0, 1) * 255


def gaussian_blur(x, s, rng):
    """skimage.filters.gaussian(x, sigma=c, multichannel=True) == per-channel ndimage filter, mode='nearest'."""
    c = [1, 2, 3, 4, 6][s - 1]
    x = np.asarray(x, dtype=np.float64) / 255.
    x = gaussian_filter(x, sigma=(c, c, 0), mode="nearest", truncate=4.0)
    return np.clip(x, 0, 1) * 255


def brightness(x, s, rng):
    from matplotlib.colors import hsv_to_rgb, rgb_to_hsv   # same formulas as skimage.color.rgb2hsv / hsv2rgb
    c = [.1, .2, .3, .4, .5][s - 1]
    x = np.asarray(x, dtype=np.float64) / 255.
    hsv = rgb_to_hsv(x)
    hsv[..., 2] = np.clip(hsv[..., 2] + c, 0, 1)
    return np.clip(hsv_to_rgb(hsv), 0, 1) * 255


def contrast(x, s, rng):
    c = [0.4, .3, .2, .1, .05][s - 1]
    x = np.asarray(x, dtype=np.float64) / 255.
    means = np.mean(x, axis=(0, 1), keepdims=True)
    return np.clip((x - means) * c + means, 0, 1) * 255


def fog(x, s, rng):
    c = [(1.5, 2), (2., 2), (2.5, 1.7), (2.5, 1.5), (3., 1.4)][s - 1]
    shape = np.asarray(x).shape
    map_size = _next_power_of_2(int(max(shape[:2])))
    x = np.asarray(x, dtype=np.float64) / 255.
    max_val = x.max()
    x = x + c[0] * plasma_fractal(map_size, c[1], rng)[:shape[0], :shape[1]][..., np.newaxis]
    return np.clip(x * max_val / (max_val + c[0]), 0, 1) * 255


def jpeg_compression(x, s, rng):
    c = [25, 18, 15, 10, 7][s - 1]
    buf = io.BytesIO()
    Image.fromarray(np.asarray(x, dtype=np.uint8)).save(buf, "JPEG", quality=c)
    buf.seek(0)
    with Image.open(buf) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float64)


_FUNCS = {"gaussian_noise": gaussian_noise, "gaussian_blur": gaussian_blur, "brightness": brightness,
          "contrast": contrast, "fog": fog, "jpeg_compression": jpeg_compression}


def corrupt_image(img_hwc_uint8, name, severity, rng):
    """Corrupt one HxWx3 uint8 image; returns uint8 (truncation, as imagecorruptions). Smoke runs only."""
    return np.uint8(_FUNCS[name](img_hwc_uint8, severity, rng))


def to_chw(img_hwc_uint8):
    return torch.from_numpy(np.ascontiguousarray(img_hwc_uint8)).permute(2, 0, 1)


# ----------------------------------------------------------------------------------------------
# Build / load
# ----------------------------------------------------------------------------------------------
def cache_dir(out):
    return os.path.join(out, "data_cache", "cifar10_c")


def cache_file(out, key, sev):
    return os.path.join(cache_dir(out), f"{key}_s{sev}.npy")


def all_cache_files(out):
    return [cache_file(out, k, s) for k, _ in CORRUPTIONS for s in SEVERITIES] + \
        [os.path.join(cache_dir(out), "labels.npy")]


def _open(url, offset=0):
    """Open `url` for reading from byte `offset` (HTTP Range request when offset > 0)."""
    req = urllib.request.Request(url)
    if offset:
        req.add_header("Range", f"bytes={offset}-")
    resp = urllib.request.urlopen(req, timeout=60)
    if offset and getattr(resp, "status", 206) != 206:
        resp.close()
        raise RuntimeError("the server does not support resuming (no HTTP 206); run the step again")
    return resp


class _ResumingMD5Reader:
    """File-like reader over a URL that (1) hashes every byte it returns, so the archive's MD5 is checked while
    streaming, and (2) resumes after a dropped connection with an HTTP Range request from the current byte. At most
    `max_reconnects` reconnections per download, so a 2.9 GB download survives network hiccups without starting
    over, but a connection that keeps failing stops with an error."""

    def __init__(self, url, total=CIFAR10C_SIZE, max_reconnects=10, opener=None):
        self.url, self.total, self.max_reconnects = url, total, max_reconnects
        self.opener = opener or _open
        self.md5, self.n, self.t0, self.reconnects = hashlib.md5(), 0, time.time(), 0
        self.f = self.opener(url, 0)

    def read(self, size=-1):
        while True:
            try:
                b = self.f.read(size)
                break
            except (OSError, http.client.HTTPException) as e:      # connection reset / aborted / timed out
                self.reconnects += 1
                if self.reconnects > self.max_reconnects:
                    raise
                print(f"  CIFAR-10-C: connection lost at {self.n / 1e9:.2f} GB ({type(e).__name__}); "
                      f"resuming from there (reconnect {self.reconnects}/{self.max_reconnects})", flush=True)
                try:
                    self.f.close()
                except Exception:
                    pass
                time.sleep(min(30, 2 ** self.reconnects))
                self.f = self.opener(self.url, self.n)
        self.md5.update(b)
        self.n += len(b)
        if self.n // (256 << 20) != (self.n - len(b)) // (256 << 20):
            print(f"  CIFAR-10-C: {self.n / 1e9:.2f} / {self.total / 1e9:.2f} GB "
                  f"({self.n / 1e6 / max(time.time() - self.t0, 1e-6):.0f} MB/s)", flush=True)
        return b

    def close(self):
        try:
            self.f.close()
        except Exception:
            pass


def raw_dir(data_root):
    return os.path.join(data_root, "CIFAR-10-C")


def needed_members():
    return [f"{name}.npy" for _, name in CORRUPTIONS] + ["labels.npy"]


def download_cifar10c(data_root, url=None, md5=None, opener=None):
    """Stream the official CIFAR-10-C tar, verify its MD5, keep only the needed .npy members.

    Members are extracted into a staging folder and moved into place only after the MD5 of the whole archive has
    been verified, so an interrupted or corrupt download never leaves files that look complete."""
    url = url or CIFAR10C_URL
    md5 = CIFAR10C_MD5 if md5 is None else md5
    d = raw_dir(data_root)
    if all(os.path.exists(os.path.join(d, m)) for m in needed_members()):
        return d
    staging = d + ".partial"
    shutil.rmtree(staging, ignore_errors=True)
    os.makedirs(staging)
    print(f"downloading CIFAR-10-C ({CIFAR10C_SIZE / 1e9:.1f} GB, streamed; only 7 files are kept) ...", flush=True)
    written = []
    reader = _ResumingMD5Reader(url, opener=opener)
    try:
        with tarfile.open(fileobj=reader, mode="r|") as tar:
            for member in tar:
                base = os.path.basename(member.name)
                if member.isfile() and base in needed_members():
                    src = tar.extractfile(member)
                    with open(os.path.join(staging, base), "wb") as f:
                        while True:
                            chunk = src.read(1 << 20)
                            if not chunk:
                                break
                            f.write(chunk)
                    written.append(base)
        while reader.read(1 << 20):          # hash the trailing padding of the archive too
            pass
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    finally:
        reader.close()
    got = reader.md5.hexdigest()
    missing = [m for m in needed_members() if m not in written]
    if (md5 and got != md5) or missing:
        shutil.rmtree(staging, ignore_errors=True)
        if missing:
            raise RuntimeError(f"CIFAR-10-C archive did not contain {missing}")
        raise RuntimeError(f"CIFAR-10-C download is corrupt (MD5 {got}, expected {md5}); run the step again")
    os.makedirs(d, exist_ok=True)
    for b in written:                        # verified: move into place
        os.replace(os.path.join(staging, b), os.path.join(d, b))
    shutil.rmtree(staging, ignore_errors=True)
    return d


def _valid(path, n_expected):
    if not os.path.exists(path):
        return False
    return n_expected is None or np.load(path, mmap_mode="r").shape[0] == n_expected


def _save(path, arr):
    tmp = path + ".tmp.npy"
    np.save(tmp, np.ascontiguousarray(arr, dtype=np.uint8))
    os.replace(tmp, path)


def build(data_root, out, originals=None, verbose=True, n_expected=None):
    """Create every missing (or wrongly sized) cache file. Returns the labels (np array).

    Real runs: slices of the official CIFAR-10-C arrays; their labels are checked against the CIFAR-10 test set.
    Smoke runs (`originals` given): the ImageNet-C formulas applied to synthetic 32x32 images, seed 1000*ci + sev."""
    os.makedirs(cache_dir(out), exist_ok=True)
    labels_path = os.path.join(cache_dir(out), "labels.npy")
    todo = [(ci, key, name, sev) for ci, (key, name) in enumerate(CORRUPTIONS) for sev in SEVERITIES
            if not _valid(cache_file(out, key, sev), n_expected)]
    if not todo and _valid(labels_path, n_expected):
        return np.load(labels_path)
    if originals is not None:                                           # smoke
        imgs, labels = originals
        for ci, key, name, sev in todo:
            rng = np.random.RandomState(1000 * ci + sev)
            _save(cache_file(out, key, sev),
                  np.stack([to_chw(corrupt_image(im, name, sev, rng)).numpy() for im in imgs]))
        np.save(labels_path, np.asarray(labels))
        return np.asarray(labels)

    n = EXPECTED_COUNT["test"]
    test_labels = build_cache(data_root, "test", cache_path_for(out, "test"))["labels"].numpy()
    d = download_cifar10c(data_root)
    c_labels = np.load(os.path.join(d, "labels.npy"))
    if c_labels.shape[0] != 5 * n or not all(np.array_equal(c_labels[k * n:(k + 1) * n], test_labels)
                                             for k in range(5)):
        raise RuntimeError("CIFAR-10-C labels do not match the CIFAR-10 test set order")
    for ci, key, name, sev in todo:
        t0 = time.time()
        arr = np.load(os.path.join(d, f"{name}.npy"), mmap_mode="r")      # 50000 x 32 x 32 x 3 uint8
        if arr.shape != (5 * n, 32, 32, 3):
            raise RuntimeError(f"unexpected CIFAR-10-C array shape for {name}: {arr.shape}")
        _save(cache_file(out, key, sev), np.transpose(arr[(sev - 1) * n:sev * n], (0, 3, 1, 2)))
        if verbose:
            print(f"cached {key} severity {sev}: ({n}, 3, 32, 32) ({time.time() - t0:.0f}s)", flush=True)
    np.save(labels_path, test_labels)
    return test_labels


def load_corrupted(out, key, sev):
    return torch.from_numpy(np.load(cache_file(out, key, sev)))


def make_figures(out, n_imgs=5):
    """5 images x 5 severities per corruption -> OUT/figures/corruptions/<key>.png (§3.3)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = os.path.join(out, "figures", "corruptions")
    os.makedirs(fig_dir, exist_ok=True)
    for key, _ in CORRUPTIONS:
        fig, axes = plt.subplots(n_imgs, 5, figsize=(7, 7))
        for si, sev in enumerate(SEVERITIES):
            arr = np.load(cache_file(out, key, sev), mmap_mode="r")
            for r in range(n_imgs):
                ax = axes[r, si]
                ax.imshow(np.transpose(arr[r], (1, 2, 0)))
                ax.set_xticks([]); ax.set_yticks([])
                if r == 0:
                    ax.set_title(f"sev {sev}")
        fig.suptitle(key)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"{key}.png"), dpi=120)
        plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    if args.smoke:
        c = synthetic_cache(16, seed=1)
        originals = ([img.permute(1, 2, 0).numpy() for img in c["imgs"]], c["labels"].numpy())
        build(args.data, args.out, originals=originals)   # smoke: synthetic images, no download
    else:
        build(args.data, args.out)
    make_figures(args.out)
    print("corruption cache ready:", cache_dir(args.out))


if __name__ == "__main__":
    main()
