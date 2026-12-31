"""55-feature acoustic extractor matching research_feat55_2021_(1).ipynb.

Provides:
- Audio loading & preprocessing (pre-emphasis, silence trim, crop/wrap-pad to 64000, peak norm)
- CPU reference extractor (`extract_features_55`) using librosa + pyin
- Batched PyTorch GPU extractor (`GPUFeatureExtractor`) using STFT, mel/MFCC,
  spectral stats, spectral contrast, ZCR, RMS, and a batched YIN pitch tracker
  for F0 / jitter / shimmer (or exact CPU pyin when `f0_backend='pyin'`).
"""

import math
import numpy as np
import soundfile as sf
import librosa
import scipy.fft
from joblib import Parallel, delayed

import torch
import torch.nn.functional as F

SR = 16_000
TARGET_LEN = 64_000
N_MFCC = 13

FEATURE_NAMES = (
    [f"mfcc{i + 1}_mean" for i in range(N_MFCC)] +       # 13
    [f"mfcc{i + 1}_std"  for i in range(N_MFCC)] +       # 13 -> 26
    ["centroid_mean", "centroid_std",
     "bandwidth_mean", "bandwidth_std",
     "rolloff_mean", "rolloff_std",
     "flatness_mean", "flatness_std"] +                  # 8  -> 34
    [f"contrast_b{i}_mean" for i in range(7)] +          # 7  -> 41
    [f"contrast_b{i}_std"  for i in range(7)] +          # 7  -> 48
    ["zcr_mean", "zcr_std", "rms_mean", "rms_std"] +     # 4  -> 52
    ["jitter_local", "shimmer_local", "f0_mean"]         # 3  -> 55
)
N_FEATURES = len(FEATURE_NAMES)
assert N_FEATURES == 55, f"Expected 55 features, got {N_FEATURES}"

FMIN = float(librosa.note_to_hz("C2"))
FMAX = float(librosa.note_to_hz("C7"))


def load_raw_audio(path, target_sr=SR):
    """Load raw audio using soundfile first, falling back to librosa if necessary."""
    try:
        y, sr = sf.read(path, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)  # Convert stereo to mono
    except Exception:
        y, sr = librosa.load(path, sr=None, mono=True)

    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    return y.astype(np.float32)


def preprocess_audio(y, is_train=False, target_len=TARGET_LEN, alpha=0.97, top_db=40):
    """Pre-emphasis filtering, silence trimming, length normalization, and peak scaling."""
    # Pre-emphasis filter
    y = np.concatenate([[y[0]], y[1:] - alpha * y[:-1]])

    # Silence trimming
    intervals = librosa.effects.split(y=y, top_db=top_db)
    if len(intervals):
        trimmed = np.concatenate([y[s:e] for s, e in intervals])
        if len(trimmed) > 1000:
            y = trimmed

    # Fixed-length cropping / padding
    n = len(y)
    if n >= target_len:
        start = np.random.randint(0, n - target_len + 1) if is_train else (n - target_len) // 2
        y = y[start:start + target_len]
    else:
        y = np.pad(y, (0, target_len - n), mode="wrap")

    # Peak normalization
    return (y / (np.max(np.abs(y)) + 1e-7)).astype(np.float32)


def extract_features_55(y, sr=SR, n_fft=1024, hop=256):
    """CPU reference: STFT shared extraction + voice quality features yielding 55 parameters."""
    S_mag = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop))
    mel = librosa.feature.melspectrogram(S=S_mag ** 2, sr=sr, n_mels=128, fmin=20, fmax=8000)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=N_MFCC)

    cen = librosa.feature.spectral_centroid(S=S_mag, sr=sr)
    bw  = librosa.feature.spectral_bandwidth(S=S_mag, sr=sr)
    ro  = librosa.feature.spectral_rolloff(S=S_mag, sr=sr)
    fl  = librosa.feature.spectral_flatness(S=S_mag)
    con = librosa.feature.spectral_contrast(S=S_mag, sr=sr, n_bands=6, fmin=100)
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=n_fft, hop_length=hop)
    rms = librosa.feature.rms(S=S_mag, frame_length=n_fft)

    # Pitch tracking (F0), jitter, and shimmer
    f0, _, _ = librosa.pyin(y, fmin=FMIN, fmax=FMAX, sr=sr, frame_length=n_fft, hop_length=hop)

    f0_mean, jitter, shimmer = 0.0, 0.0, 0.0
    if f0 is not None:
        min_len = min(len(f0), rms.shape[1])
        f0_slice = f0[:min_len]
        rms_slice = rms[0, :min_len]

        voiced_mask = ~np.isnan(f0_slice)
        voiced_f0 = f0_slice[voiced_mask]

        if len(voiced_f0) > 1:
            f0_mean = float(np.mean(voiced_f0))
            periods = 1.0 / voiced_f0
            jitter = float(np.mean(np.abs(np.diff(periods))) / (np.mean(periods) + 1e-7))

            rms_voiced = rms_slice[voiced_mask]
            if len(rms_voiced) > 1 and np.mean(rms_voiced) > 1e-7:
                shimmer = float(np.mean(np.abs(np.diff(rms_voiced))) / (np.mean(rms_voiced) + 1e-7))

    ms = lambda a: [float(a.mean()), float(a.std())]

    v = np.concatenate([
        mfcc.mean(axis=1),          # 13
        mfcc.std(axis=1),           # 13
        ms(cen),                    # 2
        ms(bw),                     # 2
        ms(ro),                     # 2
        ms(fl),                     # 2
        con.mean(axis=1),           # 7
        con.std(axis=1),            # 7
        ms(zcr),                    # 2
        ms(rms),                    # 2
        [jitter, shimmer, f0_mean], # 3
    ]).astype(np.float32)
    return v


def file_to_features(path):
    """Single-file CPU reference extraction returning a 55-D float32 array or None."""
    try:
        v = extract_features_55(preprocess_audio(load_raw_audio(path), is_train=False))
        return v if (v is not None and len(v) == N_FEATURES and np.isfinite(v).all()) else None
    except Exception:
        return None


def _pyin_vq_np(y, rms_row, sr=SR, n_fft=1024, hop=256):
    """Exact original pyin-based (jitter, shimmer, f0_mean) for one utterance (CPU)."""
    f0, _, _ = librosa.pyin(y, fmin=FMIN, fmax=FMAX, sr=sr, frame_length=n_fft, hop_length=hop)
    f0_mean, jitter, shimmer = 0.0, 0.0, 0.0
    if f0 is not None:
        min_len = min(len(f0), len(rms_row))
        f0_slice, rms_slice = f0[:min_len], rms_row[:min_len]
        voiced_mask = ~np.isnan(f0_slice)
        voiced_f0 = f0_slice[voiced_mask]
        if len(voiced_f0) > 1:
            f0_mean = float(np.mean(voiced_f0))
            periods = 1.0 / voiced_f0
            jitter = float(np.mean(np.abs(np.diff(periods))) / (np.mean(periods) + 1e-7))
            rms_voiced = rms_slice[voiced_mask]
            if len(rms_voiced) > 1 and np.mean(rms_voiced) > 1e-7:
                shimmer = float(np.mean(np.abs(np.diff(rms_voiced))) / (np.mean(rms_voiced) + 1e-7))
    return jitter, shimmer, f0_mean


class GPUFeatureExtractor:
    """Batched PyTorch version of extract_features_55.

    Input:  (B, 64000) float32 pre-processed waveforms
    Output: (B, 55) float32 feature tensor
    """

    YIN_THR = 0.15  # CMND threshold for "voiced"

    def __init__(self, device, sr=SR, n_fft=1024, hop=256, n_mfcc=N_MFCC, f0_backend="gpu"):
        self.dev = device
        self.sr = sr
        self.n_fft = n_fft
        self.hop = hop
        self.n_mfcc = n_mfcc
        self.f0_backend = f0_backend

        self.window = torch.hann_window(n_fft, periodic=True, device=device)
        mel_fb = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=128, fmin=20, fmax=8000)  # (128, 513)
        self.mel_fb = torch.from_numpy(mel_fb).float().to(device)
        dct = scipy.fft.dct(np.eye(128), axis=0, type=2, norm="ortho")[:n_mfcc]           # (13, 128)
        self.dct = torch.from_numpy(dct).float().to(device)
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
        self.freqs = torch.from_numpy(freqs).float().to(device)                           # (513,)
        self.freqs3 = self.freqs[None, :, None]                                           # (1, 513, 1)

        # Spectral-contrast band bins (same logic as librosa.feature.spectral_contrast, n_bands=6, fmin=100)
        n_bands, quantile = 6, 0.02
        octa = np.zeros(n_bands + 2)
        octa[1:] = 100.0 * (2.0 ** np.arange(0, n_bands + 1))
        self.bands = []
        for k, (lo, hi) in enumerate(zip(octa[:-1], octa[1:])):
            band = (freqs >= lo) & (freqs <= hi)
            idx = np.flatnonzero(band)
            if k > 0:
                band[idx[0] - 1] = True
            if k == n_bands:
                band[idx[-1] + 1:] = True
            sel = np.flatnonzero(band)
            sub = sel[:-1] if k < n_bands else sel
            q = int(max(np.rint(quantile * band.sum()), 1))
            self.bands.append((torch.from_numpy(sub).long().to(device), q))

    @staticmethod
    def _power_to_db(S, amin=1e-10, top_db=80.0):
        """librosa.power_to_db(ref=1.0, top_db=80) with one global max per item."""
        log_spec = 10.0 * torch.log10(torch.clamp(S, min=amin))
        ref_max = log_spec.flatten(1).amax(1).view(-1, *([1] * (S.dim() - 1)))
        return torch.maximum(log_spec, ref_max - top_db)

    def _yin(self, y):
        """Batched YIN pitch tracker."""
        B = y.shape[0]
        n_fft, hop, sr = self.n_fft, self.hop, self.sr
        W = n_fft // 2  # integration window (= pyin's win_length)
        t_min = int(math.floor(sr / FMAX))
        t_max = int(math.ceil(sr / FMIN))
        fr = F.pad(y, (n_fft // 2, n_fft // 2)).unfold(-1, n_fft, hop)  # (B, T, n_fft)
        T = fr.shape[1]
        fr = fr.reshape(B * T, n_fft)
        taus = torch.arange(t_max + 2, device=self.dev)                 # 0 .. t_max+1
        nf2 = 2 * n_fft
        A = torch.fft.rfft(fr[:, :W], n=nf2)
        X = torch.fft.rfft(fr, n=nf2)
        cross = torch.fft.irfft(A.conj() * X, n=nf2)[:, :t_max + 2]
        cs = F.pad(torch.cumsum(fr * fr, dim=1), (1, 0))
        d = cs[:, W:W + 1] + (cs[:, W + taus] - cs[:, taus]) - 2.0 * cross
        d = d.clamp_min(0.0)
        dsum = torch.cumsum(d[:, 1:], dim=1)
        cmnd = torch.ones_like(d)
        cmnd[:, 1:] = torch.where(
            dsum > 1e-6,
            d[:, 1:] * taus[1:] / dsum.clamp_min(1e-6),
            torch.ones_like(dsum),
        )

        rng = cmnd[:, t_min:t_max + 1]
        below = rng < self.YIN_THR
        has = below.any(1)
        first = below.to(torch.int32).argmax(1)  # first lag under threshold
        win = torch.arange(20, device=self.dev)
        idx = (first[:, None] + win[None]).clamp_max(rng.shape[1] - 1)
        dip = rng.gather(1, idx).argmin(1)       # bottom of that dip
        ti = (t_min + first + dip).clamp(t_min, t_max)
        c0 = cmnd.gather(1, ti[:, None])[:, 0]
        cm = cmnd.gather(1, (ti - 1)[:, None])[:, 0]
        cp = cmnd.gather(1, (ti + 1)[:, None])[:, 0]
        denom = cm - 2.0 * c0 + cp
        delta = torch.where(
            denom.abs() > 1e-9,
            0.5 * (cm - cp) / denom,
            torch.zeros_like(denom),
        ).clamp(-1.0, 1.0)
        f0 = sr / (ti.float() + delta)
        voiced = has & (f0 >= FMIN) & (f0 <= FMAX)
        return f0.view(B, T), voiced.view(B, T)

    def _voice_quality(self, y, rms):
        """jitter / shimmer / f0_mean vectorised over the batch."""
        f0, voiced = self._yin(y)
        B, T = f0.shape
        order = torch.sort((~voiced).to(torch.int32), dim=1, stable=True).indices
        f0s, rs = f0.gather(1, order), rms.gather(1, order)
        n = voiced.sum(1)
        pos = torch.arange(T, device=self.dev)[None]
        invf = (pos < n[:, None]).float()
        nf = n.clamp_min(1).float()
        dmask = (pos[:, :-1] < (n[:, None] - 1)).float()
        nd = dmask.sum(1).clamp_min(1.0)
        f0_mean = (f0s * invf).sum(1) / nf
        per = 1.0 / f0s.clamp_min(1e-6)
        mean_per = (per * invf).sum(1) / nf
        jit = ((per[:, 1:] - per[:, :-1]).abs() * dmask).sum(1) / nd / (mean_per + 1e-7)
        rms_mean = (rs * invf).sum(1) / nf
        shim = ((rs[:, 1:] - rs[:, :-1]).abs() * dmask).sum(1) / nd / (rms_mean + 1e-7)
        ok2 = n > 1
        ok3 = ok2 & (rms_mean > 1e-7)
        zero = torch.zeros_like(f0_mean)
        return (
            torch.where(ok2, jit, zero),
            torch.where(ok3, shim, zero),
            torch.where(ok2, f0_mean, zero),
        )

    @torch.no_grad()
    def __call__(self, y):
        y = y.to(self.dev, dtype=torch.float32)
        n_fft, hop = self.n_fft, self.hop
        S = torch.stft(
            y, n_fft=n_fft, hop_length=hop, win_length=n_fft,
            window=self.window, center=True, pad_mode="constant",
            return_complex=True,
        ).abs()  # (B, 513, T)
        T = S.shape[-1]

        # MFCC (librosa: power -> mel -> dB(top_db=80) -> DCT-II ortho)
        mel = torch.matmul(self.mel_fb, S ** 2)                # (B, 128, T)
        mfcc = torch.matmul(self.dct, self._power_to_db(mel))  # (B, 13, T)

        # Centroid / bandwidth / rolloff / flatness
        tot = S.sum(1, keepdim=True)
        Sn = torch.where(
            tot > torch.finfo(torch.float32).tiny,
            S / tot.clamp_min(1e-38),
            torch.zeros_like(S),
        )
        cen = (self.freqs3 * Sn).sum(1)  # (B, T)
        bw = ((Sn * (self.freqs3 - cen[:, None, :]).abs() ** 2).sum(1)).sqrt()
        cum = torch.cumsum(S, dim=1)
        first = (cum >= 0.85 * cum[:, -1:, :]).to(torch.int32).argmax(dim=1)
        ro = self.freqs[first]           # (B, T)
        St = torch.clamp(S ** 2, min=1e-10)
        fl = torch.exp(torch.log(St).mean(1)) / St.mean(1)

        # Spectral contrast (6 bands + residual = 7)
        valley, peak = [], []
        for sub, q in self.bands:
            sb = torch.sort(S[:, sub, :], dim=1).values
            valley.append(sb[:, :q].mean(1))
            peak.append(sb[:, -q:].mean(1))
        valley, peak = torch.stack(valley, 1), torch.stack(peak, 1)  # (B, 7, T)
        con = self._power_to_db(peak) - self._power_to_db(valley)

        # Zero-crossing rate
        yp = F.pad(y, (n_fft // 2, n_fft // 2))
        neg = yp < -1e-10
        chg = (neg[:, 1:] != neg[:, :-1]).to(torch.int32)
        csum = F.pad(torch.cumsum(chg, dim=1), (1, 0))
        starts = torch.arange(T, device=self.dev) * hop
        zcr = (csum[:, starts + n_fft - 1] - csum[:, starts]).float() / (n_fft - 1)  # (B, T)

        # RMS from the magnitude spectrogram (librosa.feature.rms(S=...))
        x = S ** 2
        x[:, 0, :] *= 0.5
        if n_fft % 2 == 0:
            x[:, -1, :] *= 0.5
        rms = torch.sqrt(2.0 * x.sum(1) / (n_fft ** 2))  # (B, T)

        # Jitter / shimmer / f0
        if self.f0_backend == "gpu":
            jit, shim, f0m = self._voice_quality(y, rms)
        else:
            ynp, rnp = y.cpu().numpy(), rms.cpu().numpy()
            vq = Parallel(n_jobs=-1)(
                delayed(_pyin_vq_np)(ynp[i], rnp[i]) for i in range(len(ynp))
            )
            vq = torch.tensor(vq, dtype=torch.float32, device=self.dev)
            jit, shim, f0m = vq[:, 0], vq[:, 1], vq[:, 2]

        ms = lambda a: torch.stack([a.mean(1), a.std(1, correction=0)], dim=1)
        return torch.cat([
            mfcc.mean(2), mfcc.std(2, correction=0),   # 13 + 13
            ms(cen), ms(bw), ms(ro), ms(fl),           # 8
            con.mean(2), con.std(2, correction=0),     # 7 + 7
            ms(zcr), ms(rms),                          # 4
            jit[:, None], shim[:, None], f0m[:, None], # 3
        ], dim=1)                                      # (B, 55)


def extract_features(samples, sample_rate=SR):
    """Compatibility wrapper returning dict with vector, featureMap, and meta."""
    y = np.asarray(samples, dtype=np.float32)
    if len(y) == 0:
        return {
            "vector": [0.0] * N_FEATURES,
            "featureMap": {},
            "meta": {"frames": 0, "durationSec": 0.0},
        }
    if sample_rate != SR:
        y = librosa.resample(y, orig_sr=sample_rate, target_sr=SR).astype(np.float32)
    y_proc = preprocess_audio(y, is_train=False)
    vec = extract_features_55(y_proc, sr=SR)
    return {
        "vector": vec.tolist(),
        "featureMap": dict(zip(FEATURE_NAMES, [float(x) for x in vec])),
        "meta": {"frames": int(math.ceil(len(y_proc) / 256)), "durationSec": float(len(y) / SR)},
    }
