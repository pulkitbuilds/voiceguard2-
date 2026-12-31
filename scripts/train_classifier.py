"""SE-ResNet-18 on 55 Handcrafted Acoustic Features (ASVspoof 2021 — DF + LA + PA).

Converted directly from `research_feat55_2021_(1).ipynb`:
- Manifest parsed from ASVspoof 2021 `trial_metadata.txt` files (DF, LA, PA tracks)
- Speaker-disjoint train/dev split via `GroupShuffleSplit`
- GPU-first batched 55-feature extraction (TensorFlow tf.data + DLPack pipeline when
  available, or PyTorch DataLoader fallback) with disk caching (`features_55_2021.npz`)
- CPU reference path (`--feature_backend cpu`) and exact pyin option (`--f0_backend pyin`)
- Dense SE-ResNet-18 architecture, FocalLoss(0.75, 2.0, 0.05), AdamW(5e-4, wd=1e-4, fused),
  CosineAnnealingWarmRestarts(T_0=5, T_mult=2, eta_min=1e-6), AMP, grad-clip 1.0
- Feature-space augmentation, EER/AUC evaluation, checkpointing, all figures, and
  single-file inference demo.
"""

import argparse
import hashlib
import json
import math
import os
import random
import re
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from extract_features import (
    FEATURE_NAMES,
    GPUFeatureExtractor,
    N_FEATURES,
    SR,
    TARGET_LEN,
    extract_features_55,
    file_to_features,
    load_raw_audio,
    preprocess_audio,
)

# ── Defaults matching research_feat55_2021_(1).ipynb ──────────────────────────
DEFAULT_SEED = 42
DEFAULT_EPOCHS = 15
DEFAULT_BATCH_SIZE = 512
DEFAULT_MAX_PER_TRACK = 30_000
DEFAULT_DEV_FRAC = 0.25
DEFAULT_EXTRACT_BS = 64
DEFAULT_BASE_DIR = r"E:\ASV2021\datasets\mohammedabdeldayem\avsspoof-2021\versions\7"
DEFAULT_WORK_DIR = r"E:\ASV2021\working"

_FNAME_RE = re.compile(r"^(?:LA|DF|PA)_E_\d+$")
_ATK_RE = re.compile(r"^A\d{2}$")
_SUBSETS = {"progress", "eval", "hidden"}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def safe_num_workers():
    try:
        n_cpu = len(os.sched_getaffinity(0))
    except AttributeError:
        n_cpu = os.cpu_count() or 2
    return max(2, min(n_cpu, 4))


def build_track_paths(base_dir):
    return {
        "DF": dict(
            flac_dirs=[
                f"{base_dir}/ASVspoof2021_DF_eval_part00/ASVspoof2021_DF_eval/flac",
                f"{base_dir}/ASVspoof2021_DF_eval_part01/ASVspoof2021_DF_eval/flac",
                f"{base_dir}/ASVspoof2021_DF_eval_part02/ASVspoof2021_DF_eval/flac",
            ],
            meta=f"{base_dir}/DF-keys-full/keys/DF/CM/trial_metadata.txt",
            trl=f"{base_dir}/ASVspoof2021_DF_eval_part00/ASVspoof2021_DF_eval/ASVspoof2021.DF.cm.eval.trl.txt",
        ),
        "LA": dict(
            flac_dirs=[
                f"{base_dir}/ASVspoof2021_LA_eval/ASVspoof2021_LA_eval/flac",
            ],
            meta=f"{base_dir}/LA-keys-full/keys/LA/CM/trial_metadata.txt",
            trl=f"{base_dir}/ASVspoof2021_LA_eval/ASVspoof2021_LA_eval/ASVspoof2021.LA.cm.eval.trl.txt",
        ),
        "PA": dict(
            flac_dirs=[
                f"{base_dir}/ASVspoof2021_PA_eval_part00/ASVspoof2021_PA_eval/flac",
                f"{base_dir}/ASVspoof2021_PA_eval_part01/ASVspoof2021_PA_eval/flac",
                f"{base_dir}/ASVspoof2021_PA_eval_part02/ASVspoof2021_PA_eval/flac",
                f"{base_dir}/ASVspoof2021_PA_eval_part03/ASVspoof2021_PA_eval/flac",
            ],
            meta=f"{base_dir}/PA-keys-full/keys/PA/CM/trial_metadata.txt",
            trl=None,
        ),
    }


def check_dataset_paths(tracks):
    print("=== ASVspoof 2021 — Dataset Integrity Check ===\n")
    for tag, cfg in tracks.items():
        for d in cfg["flac_dirs"]:
            if os.path.isdir(d):
                n = len([f for f in os.listdir(d) if f.endswith(".flac")])
                print(f"  [{tag:2s}  OK] {Path(d).parents[0].name}/flac : {n:7d} flac files")
            else:
                print(f"  [{tag:2s}   X] NOT FOUND: {d}")
    print()
    for tag, cfg in tracks.items():
        status = "OK" if os.path.exists(cfg["meta"]) else "X"
        print(f"  [{status:2s}] {tag} metadata (full) : {cfg['meta']}")
        if cfg["trl"] is None:
            print(f"  [--] {tag} trl fallback    : not present in this dataset (OK)")
        else:
            t_status = "OK" if os.path.exists(cfg["trl"]) else "X"
            print(f"  [{t_status:2s}] {tag} trl fallback    : {cfg['trl']}")


def index_flacs(dirs):
    """basename (no .flac) -> full path using os.scandir."""
    index = {}
    for d in dirs:
        if not os.path.isdir(d):
            continue
        with os.scandir(d) as it:
            for e in it:
                if e.name.endswith(".flac"):
                    index[e.name[:-5]] = e.path
    return index


def parse_metadata(path, track):
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            t = line.split()
            if len(t) < 5:
                continue
            label = next((x for x in t if x in ("bonafide", "spoof")), None)
            fname = next((x for x in t if _FNAME_RE.match(x)), None)
            if label is None or fname is None:
                continue
            atk = next((x for x in t if _ATK_RE.match(x)), "-")
            if label == "spoof" and atk == "-":
                atk = "unk"
            rows.append({
                "track": track,
                "speaker_id": t[0],
                "audio_id": fname,
                "cond": t[2] if len(t) > 2 else "-",
                "attack_id": atk if label == "spoof" else "-",
                "key": label,
                "is_spoof": 1 if label == "spoof" else 0,
                "subset": next((x for x in t if x in _SUBSETS), ""),
            })
    return pd.DataFrame(rows)


def build_manifest(tracks, use_flags, dev_frac, seed, max_per_track=None):
    frames = []
    for track, cfg in tracks.items():
        if not use_flags[track]:
            continue
        if not os.path.isfile(cfg["meta"]):
            print(f"[{track}] metadata missing -> skipped ({cfg['meta']})")
            continue
        meta = parse_metadata(cfg["meta"], track)
        files = index_flacs(cfg["flac_dirs"])
        meta["file_path"] = meta["audio_id"].map(files)
        n_all = len(meta)
        meta = meta.dropna(subset=["file_path"]).reset_index(drop=True)
        if max_per_track and len(meta) > max_per_track:
            meta = meta.sample(n=max_per_track, random_state=seed).reset_index(drop=True)
        print(
            f"[{track}] metadata rows {n_all:,} | audio used {len(meta):,} | "
            f"bonafide {int((meta.is_spoof == 0).sum()):,} | spoof {int(meta.is_spoof.sum()):,}"
        )
        frames.append(meta)

    manifest = pd.concat(frames, ignore_index=True)
    assert len(manifest) > 0, "Protocol parsing produced 0 records. Check dataset paths."

    # Speaker-disjoint train / dev split (2021 has no train/dev partitions of its own)
    spk = manifest["speaker_id"].values
    speaker_disjoint = len(np.unique(spk)) >= 10
    if speaker_disjoint:
        gss = GroupShuffleSplit(n_splits=1, test_size=dev_frac, random_state=seed)
        _, dv_i = next(gss.split(manifest, groups=spk))
    else:
        print("WARNING: <10 speakers found, falling back to a random (not speaker-disjoint) split.")
        dv_i = np.random.RandomState(seed).permutation(len(manifest))[: int(len(manifest) * dev_frac)]
    manifest["partition"] = "train"
    manifest.loc[dv_i, "partition"] = "dev"

    print(f"\nTotal Parsed Records: {len(manifest):,}")
    summary_table = []
    for part in ["train", "dev"]:
        sub = manifest[manifest["partition"] == part]
        bon = int((sub["key"] == "bonafide").sum())
        spf = int((sub["key"] == "spoof").sum())
        summary_table.append({
            "Partition": part,
            "Total Utterances": len(sub),
            "Bonafide": bon,
            "Spoof": spf,
            "Spoof:Bonafide Ratio": f"{spf / max(bon, 1):.2f}:1",
        })
    print(pd.DataFrame(summary_table).to_string(index=False))
    print("\nPer-track composition:")
    print(pd.crosstab([manifest["track"], manifest["partition"]], manifest["key"]).to_string())
    for part in ["train", "dev"]:
        assert manifest.loc[manifest.partition == part, "key"].nunique() == 2, f"{part} split lacks a class"

    train_spks = set(manifest[manifest["partition"] == "train"]["speaker_id"].unique())
    dev_spks = set(manifest[manifest["partition"] == "dev"]["speaker_id"].unique())
    overlap = train_spks.intersection(dev_spks)
    print(f"\nUnique Speakers - Train: {len(train_spks)} | Dev: {len(dev_spks)} | Overlap: {len(overlap)}")
    if speaker_disjoint:
        assert len(overlap) == 0

    return manifest


def validate_gpu_extractor(extractor, manifest, n_per_class=4, tol=0.02):
    """Self-check GPU extractor against the CPU librosa reference on a few real files."""
    if extractor is None:
        print("Skipped GPU validation (FEATURE_BACKEND != gpu).")
        return None

    pick = pd.concat([
        manifest[(manifest.partition == "train") & (manifest.key == "bonafide")].head(n_per_class * 2),
        manifest[(manifest.partition == "train") & (manifest.key == "spoof")].head(n_per_class * 2),
    ])

    waves = []
    for p in pick["file_path"]:
        try:
            waves.append(preprocess_audio(load_raw_audio(p)))
            if len(waves) >= n_per_class * 2:
                break
        except Exception:
            continue

    if not waves:
        print("Validation skipped: could not load valid sample files.")
        return None

    ref = np.stack([extract_features_55(w) for w in waves])
    gpu = extractor(torch.from_numpy(np.stack(waves))).cpu().numpy()
    scale = np.maximum(np.abs(ref).mean(0), 1e-6)
    rel = (np.abs(gpu - ref) / scale).mean(0)

    table = pd.DataFrame({
        "feature": FEATURE_NAMES,
        "cpu_mean": ref.mean(0),
        "gpu_mean": gpu.mean(0),
        "rel_err": rel,
    })
    spectral = table.iloc[:52]
    bad = spectral[spectral.rel_err > tol]
    print(
        f"Spectral / MFCC / ZCR / RMS features (first 52): worst mean rel. error = "
        f"{spectral.rel_err.max():.4f} (tolerance {tol})"
    )
    if len(bad):
        print("  WARNING - above tolerance:\n" + bad.to_string(index=False))
        print('  -> set --feature_backend cpu if this matters for your results.')
    else:
        print("  OK - GPU spectral features match librosa.")

    print("\nF0 / jitter / shimmer (YIN vs pyin are different trackers, expect correlation not equality):")
    for j, name in zip(range(52, 55), FEATURE_NAMES[52:]):
        c = np.corrcoef(ref[:, j], gpu[:, j])[0, 1] if len(ref) > 3 else float("nan")
        print(f"  {name:14s} cpu {ref[:, j].mean():10.5f} | gpu {gpu[:, j].mean():10.5f} | corr {c:6.3f}")
    return table


class _AudioDecodeDataset(Dataset):
    """PyTorch fallback dataset for parallel audio decoding when TensorFlow is unavailable."""

    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        try:
            y = preprocess_audio(load_raw_audio(self.paths[idx]), is_train=False)
            if y.shape[0] != TARGET_LEN:
                return np.zeros(TARGET_LEN, dtype=np.float32), False
            return y.astype(np.float32), True
        except Exception:
            return np.zeros(TARGET_LEN, dtype=np.float32), False


def extract_all_gpu(paths, extractor, extract_bs, num_workers, use_tf=True):
    """Extract 55 features in batches on GPU.

    Uses TensorFlow tf.data + DLPack (as in the notebook) when available and `use_tf=True`;
    otherwise falls back to a PyTorch DataLoader.
    """
    tf_available = False
    if use_tf:
        try:
            import tensorflow as tf
            import tensorflow.experimental.dlpack as tf_dlpack
            import torch.utils.dlpack as torch_dlpack
            tf_available = True
        except ImportError:
            print("TensorFlow not installed; falling back to PyTorch DataLoader for audio decoding.")

    feats, oks = [], []
    total_batches = (len(paths) + extract_bs - 1) // extract_bs
    t_start = time.time()

    if tf_available:
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            try:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                print(f"Found {len(gpus)} GPU(s). TensorFlow GPU acceleration enabled.", flush=True)
            except RuntimeError as e:
                print(e, flush=True)

        def load_and_preprocess_wrapper(file_path):
            def _process(path_tensor):
                path_str = path_tensor.numpy().decode("utf-8")
                try:
                    raw_audio = load_raw_audio(path_str)
                    y = preprocess_audio(raw_audio, is_train=False)
                    if y.shape[0] != TARGET_LEN:
                        y = np.zeros(TARGET_LEN, dtype=np.float32)
                    return y.astype(np.float32), True
                except Exception:
                    return np.zeros(TARGET_LEN, dtype=np.float32), False

            wav, ok = tf.py_function(_process, [file_path], [tf.float32, tf.bool])
            wav.set_shape([TARGET_LEN])
            ok.set_shape([])
            return wav, ok

        dataset = tf.data.Dataset.from_tensor_slices(paths)
        dataset = dataset.map(load_and_preprocess_wrapper, num_parallel_calls=tf.data.AUTOTUNE)
        dataset = dataset.batch(extract_bs)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)

        for idx, (wav_batch, ok_batch) in enumerate(dataset):
            torch_wav = torch_dlpack.from_dlpack(tf_dlpack.to_dlpack(wav_batch))
            v = extractor(torch_wav)
            finite_mask = torch.isfinite(v).all(1)
            good = ok_batch.numpy() & finite_mask.cpu().numpy()
            feats.append(v.cpu().numpy())
            oks.append(good)
            if (idx + 1) % 50 == 0 or (idx + 1) == total_batches:
                elapsed = time.time() - t_start
                print(
                    f"Processed batch {idx + 1}/{total_batches} "
                    f"({((idx + 1) / total_batches) * 100:.1f}%) | Elapsed: {elapsed:.1f}s",
                    flush=True,
                )
    else:
        loader = DataLoader(
            _AudioDecodeDataset(paths),
            batch_size=extract_bs,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        for idx, (wav_batch, ok_batch) in enumerate(loader):
            v = extractor(wav_batch)
            finite_mask = torch.isfinite(v).all(1)
            good = ok_batch.numpy() & finite_mask.cpu().numpy()
            feats.append(v.cpu().numpy())
            oks.append(good)
            if (idx + 1) % 50 == 0 or (idx + 1) == total_batches:
                elapsed = time.time() - t_start
                print(
                    f"Processed batch {idx + 1}/{total_batches} "
                    f"({((idx + 1) / total_batches) * 100:.1f}%) | Elapsed: {elapsed:.1f}s",
                    flush=True,
                )

    X = np.concatenate(feats, axis=0)
    ok = np.concatenate(oks, axis=0)
    return X[ok].astype(np.float32), ok


def extract_all_cpu(paths, num_workers):
    """Original CPU librosa+pyin feature extraction path."""
    results = Parallel(n_jobs=num_workers)(
        delayed(file_to_features)(p) for p in tqdm(paths, desc="Extracting (CPU)")
    )
    ok = np.array([r is not None for r in results], dtype=bool)
    X = np.stack([r for r in results if r is not None]).astype(np.float32)
    return X, ok


# ── Model: SE-ResNet-18 (dense version for 55-D vector) ───────────────────────
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, max(channels // reduction, 4)),
            nn.ReLU(),
            nn.Linear(max(channels // reduction, 4), channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class ResBlock(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(in_dim, out_dim, bias=False),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim, bias=False),
            nn.BatchNorm1d(out_dim),
        )
        self.se = SEBlock(out_dim)
        self.skip = (
            nn.Identity()
            if in_dim == out_dim
            else nn.Sequential(nn.Linear(in_dim, out_dim, bias=False), nn.BatchNorm1d(out_dim))
        )

    def forward(self, x):
        return F.relu(self.se(self.body(x)) + self.skip(x))


class SEResNet18(nn.Module):
    def __init__(self, in_features=55, num_classes=2, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_features, 64, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )
        self.layer1 = nn.Sequential(ResBlock(64, 64), ResBlock(64, 64))
        self.layer2 = nn.Sequential(ResBlock(64, 128), ResBlock(128, 128))
        self.layer3 = nn.Sequential(ResBlock(128, 256), ResBlock(256, 256))
        self.fc_latent = nn.Linear(256, 64)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            self.fc_latent,
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def trunk(self, x):
        return self.layer3(self.layer2(self.layer1(self.stem(x))))

    def extract_latent(self, x):
        return self.fc_latent(self.trunk(x))

    def forward(self, x):
        return self.head(self.trunk(x))


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0, label_smoothing=0.05):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(
            logits, targets, reduction="none", label_smoothing=self.label_smoothing
        )
        p_t = torch.exp(-ce_loss)
        alpha_factor = torch.where(targets == 1, self.alpha, 1.0 - self.alpha)
        focal_loss = alpha_factor * ((1.0 - p_t) ** self.gamma) * ce_loss
        return focal_loss.mean()


def augment(x, noise_std=0.05, mask_p=0.05, apply_p=0.5):
    """Feature-space analogue of SpecAugment: gaussian jitter + random feature masking."""
    on = (torch.rand(x.size(0), 1, device=x.device) < apply_p).float()
    x = x + on * noise_std * torch.randn_like(x)
    keep = 1.0 - on * (torch.rand_like(x) < mask_p).float()
    return x * keep


def calculate_eer(y_true, y_score):
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    eer_val = float((fpr[idx] + fnr[idx]) / 2)
    optimal_thresh = float(np.clip(thresholds[idx], 0.0, 1.0))
    return eer_val, optimal_thresh


@torch.no_grad()
def evaluate_network(model, X, y, device, use_amp, bs=8192):
    model.eval()
    scores = []
    for i in range(0, len(X), bs):
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            scores.append(torch.softmax(model(X[i : i + bs]).float(), dim=1)[:, 1])
    scores = torch.cat(scores).cpu().numpy()
    targets = y.cpu().numpy()
    eer, thresh = calculate_eer(targets, scores)
    auc = float(roc_auc_score(targets, scores))
    return eer, thresh, auc, scores, targets


def features_for_file(path, feature_backend, extractor=None):
    """Single-file features using the SAME backend used for training."""
    y = preprocess_audio(load_raw_audio(path), is_train=False)
    if feature_backend == "gpu" and extractor is not None:
        return extractor(torch.from_numpy(y.astype(np.float32))[None]).cpu().numpy()[0]
    return extract_features_55(y)


def predict_audio_file(file_path, target_model, compute_device, threshold, feat_mean, feat_std, feature_backend, extractor=None):
    target_model.eval()
    v = features_for_file(file_path, feature_backend, extractor=extractor)
    v = (v[None, :] - feat_mean) / feat_std
    x = torch.from_numpy(v.astype(np.float32)).to(compute_device)
    with torch.no_grad():
        prob = torch.softmax(target_model(x).float(), dim=1)[0, 1].item()
    decision = "SPOOF (SYNTHETIC)" if prob >= threshold else "BONAFIDE (AUTHENTIC)"
    confidence = prob if prob >= threshold else 1.0 - prob
    return {
        "file_name": os.path.basename(file_path),
        "decision": decision,
        "spoof_probability": round(prob, 5),
        "confidence": f"{confidence * 100:.2f}%",
    }


def save_dataset_figures(manifest, fig_dir):
    # Figure 01: Class & track distribution
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    partitions = ["train", "dev"]
    bon_counts = [int(((manifest["partition"] == p) & (manifest["key"] == "bonafide")).sum()) for p in partitions]
    spf_counts = [int(((manifest["partition"] == p) & (manifest["key"] == "spoof")).sum()) for p in partitions]
    x_pos = np.arange(len(partitions))
    width = 0.35
    ax[0].bar(x_pos - width / 2, bon_counts, width, label="Bonafide (Authentic)", color="steelblue")
    ax[0].bar(x_pos + width / 2, spf_counts, width, label="Spoof (Synthetic)", color="firebrick")
    ax[0].set_xlabel("Dataset Partition", fontsize=12)
    ax[0].set_ylabel("Number of Utterances", fontsize=12)
    ax[0].set_title("ASVspoof 2021 Class Distribution (train / dev)", fontsize=13)
    ax[0].set_xticks(x_pos)
    ax[0].set_xticklabels([p.upper() for p in partitions], fontsize=11)
    ax[0].set_ylim(0, max(spf_counts) * 1.12)
    ax[0].legend(fontsize=11)
    ax[0].grid(axis="y", linestyle="--", alpha=0.4)
    off = max(spf_counts) * 0.015
    for i in range(len(partitions)):
        ax[0].text(x_pos[i] - width / 2, bon_counts[i] + off, f"{bon_counts[i]:,}", ha="center", fontsize=9)
        ax[0].text(x_pos[i] + width / 2, spf_counts[i] + off, f"{spf_counts[i]:,}", ha="center", fontsize=9)

    tracks_used = sorted(manifest["track"].unique())
    tb = [int(((manifest.track == t) & (manifest.key == "bonafide")).sum()) for t in tracks_used]
    ts = [int(((manifest.track == t) & (manifest.key == "spoof")).sum()) for t in tracks_used]
    xt = np.arange(len(tracks_used))
    ax[1].bar(xt - width / 2, tb, width, color="steelblue", label="Bonafide")
    ax[1].bar(xt + width / 2, ts, width, color="firebrick", label="Spoof")
    ax[1].set_xticks(xt)
    ax[1].set_xticklabels(tracks_used, fontsize=11)
    ax[1].set_xlabel("Track", fontsize=12)
    ax[1].set_title("Utterances per Track", fontsize=13)
    ax[1].legend(fontsize=11)
    ax[1].grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "01_class_distribution_breakdown.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 02: Speaker utterance distribution (dev top 30)
    dev_sub = manifest[manifest["partition"] == "dev"]
    spk_counts = dev_sub["speaker_id"].value_counts().head(30)
    plt.figure(figsize=(11, 4.5))
    plt.bar(spk_counts.index, spk_counts.values, color="teal", width=0.6)
    plt.xticks(rotation=90, fontsize=8)
    plt.xlabel("Speaker ID (Development Partition, top 30)", fontsize=11)
    plt.ylabel("Total Utterances Count", fontsize=11)
    plt.title("Utterances per Speaker in the ASVspoof 2021 Development Split", fontsize=12)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "02_speaker_utterance_distribution.png"), dpi=300, bbox_inches="tight")
    plt.close()


def save_feature_figures(Xtr, y_train, fig_dir):
    # Figure 03: Cohen's d
    b, s = Xtr[y_train == 0], Xtr[y_train == 1]
    pooled = np.sqrt((b.var(0) + s.var(0)) / 2) + 1e-8
    effect = (s.mean(0) - b.mean(0)) / pooled
    order = np.argsort(-np.abs(effect))

    plt.figure(figsize=(14, 5))
    plt.bar(np.arange(N_FEATURES), effect[order], color=["firebrick" if e > 0 else "steelblue" for e in effect[order]])
    plt.xticks(np.arange(N_FEATURES), [FEATURE_NAMES[i] for i in order], rotation=90, fontsize=8)
    plt.ylabel("Cohen's d (spoof - bonafide)", fontsize=11)
    plt.title(f"Class Separability of the {N_FEATURES} Extracted Acoustic Features", fontsize=12)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "03_feature_effect_size.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 05: Feature correlation matrix
    plt.figure(figsize=(8, 7))
    plt.imshow(np.corrcoef(Xtr.T), cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(label="Pearson r")
    plt.title(f"Correlation Matrix of the {N_FEATURES} Features (Train)", fontsize=12)
    plt.xlabel("Feature index")
    plt.ylabel("Feature index")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "05_feature_correlation_matrix.png"), dpi=300, bbox_inches="tight")
    plt.close()


def save_eval_figures(
    training_history,
    checkpoint,
    model,
    Xdv_t,
    ydv_t,
    final_scores,
    final_targets,
    optimal_thresh,
    predicted_binary,
    breakdown_df,
    dev_eval_df,
    attack_list,
    epochs,
    device,
    fig_dir,
):
    ep_list = [h["epoch"] for h in training_history]
    losses = [h["train_loss"] for h in training_history]
    eers = [h["val_eer"] * 100 for h in training_history]

    # Figure 07: Training loss trajectory
    plt.figure(figsize=(8, 5))
    plt.plot(ep_list, losses, color="steelblue", lw=2, marker="o", ms=4, label="Focal Training Loss")
    plt.xlabel("Epoch", fontsize=11)
    plt.ylabel("Loss Value", fontsize=11)
    plt.title(f"SE-ResNet-18 (55 features) Training Loss Trajectory across {epochs} Epochs", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "07_training_loss_trajectory.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 08: Dev EER progression
    plt.figure(figsize=(8, 5))
    plt.plot(ep_list, eers, color="firebrick", lw=2, marker="s", ms=4, label="Dev EER (%)")
    plt.axhline(min(eers), color="gray", linestyle="--", label=f"Lowest EER: {min(eers):.2f}%")
    plt.xlabel("Epoch", fontsize=11)
    plt.ylabel("Equal Error Rate (%)", fontsize=11)
    plt.title("SE-ResNet-18 Development Equal Error Rate (EER) Progression", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "08_dev_eer_progression_curve.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 09: ROC curve
    fpr, tpr, _ = roc_curve(final_targets, final_scores, pos_label=1)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color="darkviolet", lw=2, label=f"SE-ResNet-18 (AUC = {checkpoint['auc']:.4f})")
    plt.plot([0, 1], [0, 1], color="gray", linestyle=":", label="Random Chance (AUC = 0.5000)")
    plt.scatter(
        [checkpoint["eer"]],
        [1 - checkpoint["eer"]],
        color="crimson",
        s=60,
        zorder=5,
        label=f"EER Operating Point ({checkpoint['eer'] * 100:.2f}%)",
    )
    plt.xlabel("False Positive Rate (FPR)", fontsize=11)
    plt.ylabel("True Positive Rate (TPR)", fontsize=11)
    plt.title("ROC Curve on ASVspoof 2021 Development Split (SE-ResNet-18)", fontsize=12)
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "09_receiver_operating_characteristic_roc.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 10: Precision-Recall curve
    prec, rec, _ = precision_recall_curve(final_targets, final_scores, pos_label=1)
    plt.figure(figsize=(7, 6))
    plt.plot(rec, prec, color="teal", lw=2, label="Precision-Recall Trajectory")
    plt.xlabel("Recall", fontsize=11)
    plt.ylabel("Precision", fontsize=11)
    plt.title("Precision-Recall Curve on Development Split (SE-ResNet-18)", fontsize=12)
    plt.legend(loc="lower left", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "10_precision_recall_trajectory.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 11: Confusion matrix
    cm = confusion_matrix(final_targets, predicted_binary)
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title(f"Confusion Matrix (Threshold = {optimal_thresh:.4f})", fontsize=12)
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["Bonafide (0)", "Spoof (1)"], fontsize=10)
    plt.yticks(tick_marks, ["Bonafide (0)", "Spoof (1)"], fontsize=10)
    thresh_val = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > thresh_val else "black"
            plt.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color=color, fontsize=12, fontweight="bold")
    plt.ylabel("True Ground Truth", fontsize=11)
    plt.xlabel("Predicted Class", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "11_confusion_matrix_optimal_threshold.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 12: Posterior probability density
    bonafide_scores = final_scores[final_targets == 0]
    spoof_scores = final_scores[final_targets == 1]
    plt.figure(figsize=(9, 5))
    plt.hist(bonafide_scores, bins=60, density=True, alpha=0.6, color="steelblue", label=f"Bonafide Scores (N={len(bonafide_scores):,})")
    plt.hist(spoof_scores, bins=60, density=True, alpha=0.6, color="firebrick", label=f"Spoof Scores (N={len(spoof_scores):,})")
    plt.axvline(optimal_thresh, color="black", linestyle="--", lw=2, label=f"Optimal Decision Boundary ({optimal_thresh:.4f})")
    plt.xlabel("Predicted Spoof Posterior Probability", fontsize=11)
    plt.ylabel("Probability Density", fontsize=11)
    plt.title("Posterior Probability Density on Dev Split (SE-ResNet-18)", fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "12_posterior_probability_density.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 13: Attack taxonomy accuracy breakdown
    plt.figure(figsize=(12, 5))
    attack_labels = breakdown_df["Attack ID"].values
    accuracies = breakdown_df["Detection Accuracy (%)"].values
    bar_colors = ["firebrick" if str(a).startswith("A") else "steelblue" for a in attack_labels]
    bars = plt.bar(attack_labels, accuracies, color=bar_colors, width=0.55)
    plt.xlabel("Attack Algorithm Identifier", fontsize=11)
    plt.ylabel("Detection Accuracy (%)", fontsize=11)
    plt.title("SE-ResNet-18 Sensitivity Across ASVspoof 2021 Attacks", fontsize=12)
    plt.ylim(0, 105)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.1f}%", ha="center", fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "13_attack_taxonomy_accuracy_breakdown.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 14: SE channel recalibration weights (last SE block, layer3[1])
    model.eval()
    with torch.no_grad():
        h = model.layer3[0](model.layer2(model.layer1(model.stem(Xdv_t[:256]))))
        blk = model.layer3[1]
        channel_weights = blk.se.fc(blk.body(h)).cpu().numpy()
    mean_weights = channel_weights.mean(axis=0)
    plt.figure(figsize=(10, 4.5))
    plt.plot(np.arange(len(mean_weights)), mean_weights, color="darkviolet", lw=1.5)
    plt.xlabel("Final Residual Block Unit Index (256 units)", fontsize=11)
    plt.ylabel("Sigmoid Attention Weight [0, 1]", fontsize=11)
    plt.title("Squeeze-and-Excitation (SE) Adaptive Recalibration Distribution", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "14_squeeze_excitation_channel_weights.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 15: t-SNE latent embedding clusters
    sample_idx = []
    for atk in attack_list:
        sample_idx += dev_eval_df.index[dev_eval_df["attack_id"] == atk].tolist()[:100]
    sample_idx += dev_eval_df.index[dev_eval_df["key"] == "bonafide"].tolist()[:300]
    if len(sample_idx) > 30:
        sub_df = dev_eval_df.loc[sample_idx].reset_index(drop=True)
        with torch.no_grad():
            latent_matrix = model.extract_latent(
                Xdv_t[torch.tensor(sample_idx, device=device)]
            ).float().cpu().numpy()
        coords_2d = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(latent_matrix)
        plt.figure(figsize=(10, 8))
        is_bon = (sub_df["key"] == "bonafide").values
        plt.scatter(coords_2d[is_bon, 0], coords_2d[is_bon, 1], color="steelblue", alpha=0.8, s=35, label="Authentic (Bonafide)")
        cmap = plt.cm.tab20(np.linspace(0, 1, max(len(attack_list), 1)))
        for col, atk in zip(cmap, attack_list):
            m = (sub_df["attack_id"] == atk).values
            if m.sum() > 0:
                plt.scatter(coords_2d[m, 0], coords_2d[m, 1], color=col, alpha=0.8, s=35, label=f"Spoof {atk}")
        plt.xlabel("t-SNE Dimension 1", fontsize=11)
        plt.ylabel("t-SNE Dimension 2", fontsize=11)
        plt.title("t-SNE 2D Projection of 64-D Latent Embeddings (55-feature SE-ResNet)", fontsize=12)
        plt.legend(loc="best", fontsize=8, ncol=2)
        plt.grid(True, linestyle="--", alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "15_tsne_latent_embedding_clusters.png"), dpi=300, bbox_inches="tight")
        plt.close()

    # Figure 16: Feature attribution (Gradient x Input)
    model.eval()
    xs = Xdv_t[ydv_t == 1][:2000].clone().requires_grad_(True)
    model.zero_grad()
    model(xs)[:, 1].sum().backward()
    attr = (xs.grad * xs).abs().mean(0).detach().cpu().numpy()
    attr = attr / attr.sum()
    top = np.argsort(-attr)[:20]
    plt.figure(figsize=(10, 6))
    plt.barh(np.arange(20)[::-1], attr[top], color="firebrick")
    plt.yticks(np.arange(20)[::-1], [FEATURE_NAMES[i] for i in top], fontsize=9)
    plt.xlabel("Normalised |Gradient x Input| attribution", fontsize=11)
    plt.title(f"Top-20 Features Driving the Spoof Decision (of {N_FEATURES})", fontsize=12)
    plt.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "16_feature_attribution.png"), dpi=300, bbox_inches="tight")
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(
        description="SE-ResNet-18 on 55 Handcrafted Acoustic Features (ASVspoof 2021 DF+LA+PA)."
    )
    parser.add_argument("--base_dir", default=DEFAULT_BASE_DIR, help="Root path to ASVspoof 2021 dataset.")
    parser.add_argument("--work_dir", default=DEFAULT_WORK_DIR, help="Working directory for cache, checkpoint, figures.")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--extract_bs", type=int, default=DEFAULT_EXTRACT_BS)
    parser.add_argument("--max_per_track", type=int, default=DEFAULT_MAX_PER_TRACK, help="Max utterances per track (0 = no cap).")
    parser.add_argument("--dev_frac", type=float, default=DEFAULT_DEV_FRAC)
    parser.add_argument("--feature_backend", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--f0_backend", choices=["gpu", "pyin"], default="gpu")
    parser.add_argument("--no_df", action="store_true", help="Exclude DF track.")
    parser.add_argument("--no_la", action="store_true", help="Exclude LA track.")
    parser.add_argument("--no_pa", action="store_true", help="Exclude PA track.")
    parser.add_argument("--no_tf", action="store_true", help="Use PyTorch DataLoader instead of tf.data + DLPack.")
    parser.add_argument("--no_plots", action="store_true", help="Skip generating matplotlib figures.")
    parser.add_argument("--train_only_split", action="store_true", help="Train only on train split instead of combining train+dev as in notebook cell 22.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    num_workers = safe_num_workers()

    print(f"Compute Device: {device}")
    for i in range(torch.cuda.device_count()):
        vram = torch.cuda.get_device_properties(i).total_memory / 1e9
        print(f"    GPU {i}: {torch.cuda.get_device_name(i)} ({vram:.2f} GB VRAM)")
    if not use_amp:
        print("WARNING: no GPU detected - check your CUDA/PyTorch installation.")

    fig_dir = os.path.join(args.work_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    print(f"Workers: {num_workers} | figures -> {fig_dir}")

    # ── Dataset integrity & manifest ──────────────────────────────────────────
    tracks = build_track_paths(args.base_dir)
    check_dataset_paths(tracks)

    use_flags = {"DF": not args.no_df, "LA": not args.no_la, "PA": not args.no_pa}
    max_per_track = args.max_per_track if args.max_per_track > 0 else None
    manifest = build_manifest(tracks, use_flags, args.dev_frac, args.seed, max_per_track=max_per_track)

    if not args.no_plots:
        save_dataset_figures(manifest, fig_dir)

    # ── Feature extractor ─────────────────────────────────────────────────────
    extractor = (
        GPUFeatureExtractor(device, f0_backend=args.f0_backend)
        if args.feature_backend == "gpu"
        else None
    )
    print(
        "GPU extractor ready."
        if extractor is not None
        else "FEATURE_BACKEND = cpu (original librosa path)."
    )
    validate_gpu_extractor(extractor, manifest)

    # ── Extract once & cache to disk ──────────────────────────────────────────
    cache_path = os.path.join(args.work_dir, "features_55_2021.npz")
    cache_key = hashlib.md5(
        ("|".join(manifest["file_path"].tolist()) + f"|{args.feature_backend}|{args.f0_backend}").encode()
    ).hexdigest()

    t0 = time.time()
    cached = None
    if os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=False)
        if str(z["key"]) == cache_key:
            cached = (z["X_all"], z["ok_all"])
            print(f"Loaded cached 55-feature matrix from {cache_path}", flush=True)

    if cached is None:
        paths = manifest["file_path"].tolist()
        if args.feature_backend == "gpu":
            print(f"Extracting 55 features for {len(paths):,} files with GPU pipeline...", flush=True)
            X_all, ok_all = extract_all_gpu(
                paths, extractor, args.extract_bs, num_workers, use_tf=not args.no_tf
            )
        else:
            print(f"Extracting 55 features for {len(paths):,} files with CPU pipeline...", flush=True)
            X_all, ok_all = extract_all_cpu(paths, num_workers)
        np.savez_compressed(cache_path, X_all=X_all, ok_all=ok_all, key=np.array(cache_key))
    else:
        X_all, ok_all = cached

    assert X_all.shape[1] == N_FEATURES, f"Expected {N_FEATURES} features, got {X_all.shape[1]}"
    manifest_ok = manifest[ok_all].reset_index(drop=True)
    is_tr = (manifest_ok["partition"] == "train").values
    train_df = manifest_ok[is_tr].reset_index(drop=True)
    dev_df = manifest_ok[~is_tr].reset_index(drop=True)
    X_train, X_dev = X_all[is_tr], X_all[~is_tr]
    y_train = train_df["is_spoof"].values.astype(np.int64)
    y_dev = dev_df["is_spoof"].values.astype(np.int64)
    print(
        f"Done in {time.time() - t0:.0f}s | train {X_train.shape} | dev {X_dev.shape} | "
        f"dropped: {(~ok_all).sum()} files",
        flush=True,
    )

    # Standardise with TRAIN statistics only
    feat_mean = X_train.mean(axis=0, keepdims=True)
    feat_std = X_train.std(axis=0, keepdims=True) + 1e-6
    Xtr = ((X_train - feat_mean) / feat_std).astype(np.float32)
    Xdv = ((X_dev - feat_mean) / feat_std).astype(np.float32)

    if not args.no_plots:
        save_feature_figures(Xtr, y_train, fig_dir)

    # ── Move tensors to GPU ───────────────────────────────────────────────────
    Xtr_t = torch.from_numpy(Xtr).to(device)
    ytr_t = torch.from_numpy(y_train).to(device)
    Xdv_t = torch.from_numpy(Xdv).to(device)
    ydv_t = torch.from_numpy(y_dev).to(device)

    if args.train_only_split:
        X_fit_t, y_fit_t = Xtr_t, ytr_t
        split_label = "Train only"
    else:
        # Matches research_feat55_2021_(1).ipynb Cell 22 (combines train + dev)
        X_fit_t = torch.from_numpy(np.concatenate([Xtr, Xdv], axis=0)).to(device)
        y_fit_t = torch.from_numpy(np.concatenate([y_train, y_dev], axis=0)).to(device)
        split_label = "Train + Dev combined"

    batch_size = args.batch_size
    num_train_batches = math.ceil(len(X_fit_t) / batch_size)
    print(f"Total Batches per Epoch ({split_label}): {num_train_batches:,} | Total samples: {len(X_fit_t):,}")

    def train_batches(bs=batch_size):
        perm = torch.randperm(len(X_fit_t), device=device)
        for i in range(0, len(perm), bs):
            idx = perm[i : i + bs]
            if len(idx) < 2:  # BatchNorm needs >= 2 samples
                continue
            yield X_fit_t[idx], y_fit_t[idx]

    # ── Model, Loss, Optimizer, Scheduler ─────────────────────────────────────
    model = SEResNet18(in_features=N_FEATURES).to(device)
    print(f"Total Trainable Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    lr_init, lr_min, weight_decay = 5e-4, 1e-6, 1e-4
    criterion = FocalLoss(alpha=0.75, gamma=2.0, label_smoothing=0.05)
    try:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr_init, weight_decay=weight_decay, fused=use_amp)
    except Exception:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr_init, weight_decay=weight_decay)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=5, T_mult=2, eta_min=lr_min
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_checkpoint_path = os.path.join(args.work_dir, "se_resnet_feat55_2021_best.pth")
    history_path = os.path.join(args.work_dir, "se_resnet_feat55_2021_history.json")

    best_eer, best_auc, best_thresh = float("inf"), 0.0, 0.5
    training_history = []

    print("=" * 90)
    print(
        f"SE-ResNet-18 on 55 features | ASVspoof 2021 | {args.epochs} epochs | "
        f"bs {batch_size} | Device: {device} | AMP: {use_amp}"
    )
    print("=" * 90)

    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        run_loss = torch.zeros((), device=device)
        n_seen = 0

        for b_idx, (xb, yb) in enumerate(train_batches(), start=1):
            xb = augment(xb)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(xb)
                loss = criterion(outputs.float(), yb)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step((epoch - 1) + b_idx / num_train_batches)

            run_loss += loss.detach() * xb.size(0)
            n_seen += xb.size(0)

        train_loss = run_loss.item() / max(n_seen, 1)
        val_eer, val_thresh, val_auc, _, _ = evaluate_network(model, Xdv_t, ydv_t, device, use_amp)
        lr_now = optimizer.param_groups[0]["lr"]
        ep_time = time.time() - t_ep

        training_history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_eer": round(float(val_eer), 6),
            "val_auc": round(float(val_auc), 6),
            "val_thresh": round(float(val_thresh), 6),
            "learning_rate": float(lr_now),
            "time_sec": round(ep_time, 2),
        })

        is_best = val_eer < best_eer
        if is_best:
            best_eer, best_auc, best_thresh = float(val_eer), float(val_auc), float(val_thresh)
            torch.save({
                "epoch": epoch,
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "eer": best_eer,
                "auc": best_auc,
                "threshold": best_thresh,
                "train_loss": float(train_loss),
                "learning_rate": float(lr_now),
                "feature_names": FEATURE_NAMES,
                "feat_mean": feat_mean,
                "feat_std": feat_std,
                "feature_backend": args.feature_backend,
                "f0_backend": args.f0_backend,
                "model_architecture": "SE-ResNet-18-Feat55",
            }, best_checkpoint_path)

        print(
            f"Epoch [{epoch:02d}/{args.epochs}] | Loss {train_loss:.4f} | "
            f"Dev EER {val_eer * 100:.2f}% | AUC {val_auc:.4f} | Thr {val_thresh:.4f} | "
            f"LR {lr_now:.2e} | {ep_time:.1f}s{' [NEW BEST]' if is_best else ''}"
        )

    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(training_history, f, indent=2)

    print("=" * 90)
    print(f"Best Dev EER: {best_eer * 100:.2f}% | AUC: {best_auc:.4f} | Threshold: {best_thresh:.4f}")
    print(f"Model: {best_checkpoint_path}\nHistory: {history_path}")

    # ── Final evaluation using best checkpoint ────────────────────────────────
    checkpoint = torch.load(best_checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    _, optimal_thresh, _, final_scores, final_targets = evaluate_network(
        model, Xdv_t, ydv_t, device, use_amp
    )
    predicted_binary = (final_scores >= optimal_thresh).astype(int)

    acc = accuracy_score(final_targets, predicted_binary)
    p, r, f1, _ = precision_recall_fscore_support(final_targets, predicted_binary, average="binary")
    print(f"\nAccuracy:  {acc * 100:.2f}%")
    print(f"Precision: {p * 100:.2f}%")
    print(f"Recall:    {r * 100:.2f}%")
    print(f"F1-Score:  {f1:.4f}")

    dev_eval_df = dev_df.copy().reset_index(drop=True)
    dev_eval_df["spoof_score"] = final_scores
    dev_eval_df["predicted_label"] = predicted_binary

    attack_mapping = {
        "A16": "Same algorithm as A04 (2019 known attack)",
        "A19": "Same algorithm as A06 (2019 known attack)",
    }
    attack_list = sorted(a for a in dev_eval_df["attack_id"].unique() if a not in ("-", "unk"))
    print(f"\nAttacks present in the dev split: {attack_list}")

    breakdown_data = []
    for atk_id in attack_list:
        sub = dev_eval_df[dev_eval_df["attack_id"] == atk_id]
        if len(sub) == 0:
            continue
        breakdown_data.append({
            "Attack ID": atk_id,
            "Algorithm Family": attack_mapping.get(atk_id, "-"),
            "Total Utterances": len(sub),
            "Detection Accuracy (%)": round(float((sub["predicted_label"] == 1).mean()) * 100, 2),
            "Mean Spoof Score": round(float(sub["spoof_score"].mean()), 4),
        })
    bonafide_sub = dev_eval_df[dev_eval_df["key"] == "bonafide"]
    breakdown_data.append({
        "Attack ID": "Bonafide",
        "Algorithm Family": "Authentic Human Speech",
        "Total Utterances": len(bonafide_sub),
        "Detection Accuracy (%)": round(float((bonafide_sub["predicted_label"] == 0).mean()) * 100, 2),
        "Mean Spoof Score": round(float(bonafide_sub["spoof_score"].mean()), 4),
    })
    breakdown_df = pd.DataFrame(breakdown_data)
    print(breakdown_df.to_string(index=False))

    track_rows = []
    for trk in sorted(dev_eval_df["track"].unique()):
        sub = dev_eval_df[dev_eval_df["track"] == trk]
        if sub["is_spoof"].nunique() < 2:
            continue
        e, _ = calculate_eer(sub["is_spoof"].values, sub["spoof_score"].values)
        track_rows.append({
            "Track": trk,
            "Utterances": len(sub),
            "EER (%)": round(e * 100, 2),
            "AUC": round(float(roc_auc_score(sub["is_spoof"], sub["spoof_score"])), 4),
        })
    print("\nPer-track dev performance:")
    print(pd.DataFrame(track_rows).to_string(index=False))

    if not args.no_plots:
        save_eval_figures(
            training_history,
            checkpoint,
            model,
            Xdv_t,
            ydv_t,
            final_scores,
            final_targets,
            optimal_thresh,
            predicted_binary,
            breakdown_df,
            dev_eval_df,
            attack_list,
            args.epochs,
            device,
            fig_dir,
        )

    # ── Single-file inference sanity check ────────────────────────────────────
    bon_path = dev_df[dev_df["key"] == "bonafide"].iloc[0]["file_path"]
    spf_path = dev_df[dev_df["key"] == "spoof"].iloc[0]["file_path"]
    print("\nCase 1: Ground Truth Authentic Speech")
    print(json.dumps(predict_audio_file(bon_path, model, device, optimal_thresh, feat_mean, feat_std, args.feature_backend, extractor), indent=2))
    print("\nCase 2: Ground Truth Deepfake Speech")
    print(json.dumps(predict_audio_file(spf_path, model, device, optimal_thresh, feat_mean, feat_std, args.feature_backend, extractor), indent=2))


if __name__ == "__main__":
    main()
