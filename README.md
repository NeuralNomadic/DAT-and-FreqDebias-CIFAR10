# Frequency-domain adversarial robustness on CIFAR-10

FreqDebias-style dominant-band amplitude mixing (Arm A) vs DAT generative amplitude mixing (Arm B), both on
the same EAEG adversarial-training base, ResNet-18 (CIFAR variant), CIFAR-10. The study design is in
`CLAUDE.md`; every deviation from it is in `NOTES.md`.

This is the **CIFAR-10 version** of the GTSRB study (https://github.com/NeuralNomadic/-DAT-and-FreqDebias):
same methods, code base and evaluation. What differs (dataset, split, augmentation with flips, official
CIFAR-10-C corruptions, per-class table) is listed in `NOTES.md`, section C.

## Layout
```
configs/      _defaults.yaml (shared, never per-method) + E0…E6, A1…A6
src/          data, make_split, corruptions, models, attacks, fourier, fomixup, precompute_fomixup, aag,
              methods/ (standard, pgd_at, trades, base_at, fd, dat), train, evaluate, aggregate, make_grids
tests/        required tests (CLAUDE.md §11)
notebooks/    colab_runner_v2.ipynb   (every step explained in the notebook itself)
```

## Colab (recommended)
1. Colab → File → Open notebook → GitHub → `NeuralNomadic/DAT-and-FreqDebias-CIFAR10` →
   `notebooks/colab_runner_v2.ipynb`.
2. Runtime → Change runtime type → T4 GPU.
3. Recommended: a free Hugging Face account and a **Write** access token stored as the Colab secret `HF_TOKEN`
   (the same secret as for the GTSRB study works). Results go to a separate private Hugging Face dataset,
   `<user>/cifar10-freq-robust-runs`; without a token the notebook falls back to Google Drive automatically.
4. Run cells 1–6 (settings, GPU, code, storage, data, helpers), then one run cell at a time.

Training writes to the local VM disk (`/content/out`); `src/storage.py` syncs results to storage every
10 minutes and after every step. After a disconnect, run cells 1–6 again and re-run the step you were on: it
resumes from the last checkpoint (`--resume`).

Dependency order: `E0_standard` → `src.precompute_fomixup` → E4 / E5 / A1–A4.

## Local
```bash
pip install -r requirements.txt          # torch/torchvision: use what is installed (Colab: preinstalled)
python -m pytest tests -q                # all tests must pass before any GPU run (CPU)
python -m src.make_split --data DATA --out OUT
python -m src.train    --config configs/E0_standard.yaml --seed 0 --data DATA --out OUT --resume
python -m src.evaluate --exp E0_standard --seed 0 --data DATA --out OUT
python -m src.precompute_fomixup --data DATA --out OUT
python -m src.aggregate --out OUT
```
Every script accepts `--smoke` (CPU, 1 epoch, 2 batches, synthetic data if CIFAR-10 is absent).
Optional sync outside Colab: set `OUT_SYNC=hf:<user>/<repo>` (with `HF_TOKEN`) or `OUT_SYNC=dir:<folder>`.

## Results
`OUT/runs/<EXP>/seed<k>/` holds `config.yaml`, `train_log.csv`, `checkpoints/{last,best}.pt`, `metrics.json`,
`per_class.csv`, `eps_sweep` (in metrics), `corruptions.csv`, `patch.csv`. `OUT/results/` holds the thesis
tables (`table_main`, `table_corruption`, `table_per_class`, `table_cost`, `table_ablation`, .md and .csv)
and figures (`fig_eps_curve.png`, `fig_corruption_severity.png`, `fig_train_curves.png`).

## Credits
* **DAT** — Li, Li, Wu, Tian, Zhou. *DAT: Improving Adversarial Robustness via Generative Amplitude Mix-up in
  Frequency Domain*, NeurIPS 2024. The generator (`src/aag.py`), EAEG attack, loss, training loop details and the
  CIFAR-10 augmentation are ported from the official code https://github.com/Feng-peng-Li/DAT
  (MIT License, © 2024 Fengpeng Li).
* **FreqDebias** — Kashiani et al. *Freqdebias: Towards generalizable deepfake detection via consistency-driven
  frequency debiasing*, CVPR 2025. Fo-Mixup (`src/fomixup.py`) is implemented from the paper as specified in
  `CLAUDE.md` §6 (no official code).
* PGD-AT: Madry et al., ICLR 2018. TRADES: Zhang et al., ICML 2019. AutoAttack: Croce & Hein, ICML 2020
  (`autoattack` package).
* Dataset: CIFAR-10, Krizhevsky, 2009 (via `torchvision.datasets.CIFAR10`).
* Corruptions: CIFAR-10-C, Hendrycks & Dietterich, ICLR 2019 (official release, Zenodo record 2535967,
  CC-BY-4.0; NOTES.md C3).
