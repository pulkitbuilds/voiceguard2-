// 55-feature acoustic extractor matching `research_feat55_2021_(1).ipynb` and
// `scripts/extract_features.py` (pure JS, zero native deps — runs identically in
// browser and Node.js).
//
// Pipeline:
//   pre-emphasis (0.97) -> silence trim (top_db=40) -> center-crop/wrap-pad to 64000
//   -> peak normalize -> Hann STFT (n_fft=1024, hop=256) -> 128-mel MFCC (13 mean/std)
//   + spectral centroid/bandwidth/rolloff(85%)/flatness (mean/std)
//   + spectral contrast (6 octave bands + residual = 7 mean/std)
//   + ZCR/RMS (mean/std)
//   + YIN pitch tracker (jitter_local, shimmer_local, f0_mean).

const { fft } = require('./fft');

const SR = 16000;
const TARGET_LEN = 64000;
const N_FFT = 1024;
const HOP = 256;
const N_BINS = N_FFT / 2 + 1; // 513
const N_MELS = 128;
const N_MFCC = 13;
const FMIN = 65.40639132514966; // C2
const FMAX = 2093.004522404789; // C7
const YIN_THR = 0.15;

const FEATURE_NAMES = [
  ...Array.from({ length: N_MFCC }, (_, i) => `mfcc${i + 1}_mean`),   // 13
  ...Array.from({ length: N_MFCC }, (_, i) => `mfcc${i + 1}_std`),    // 13 -> 26
  'centroid_mean', 'centroid_std',
  'bandwidth_mean', 'bandwidth_std',
  'rolloff_mean', 'rolloff_std',
  'flatness_mean', 'flatness_std',                                    // 8  -> 34
  ...Array.from({ length: 7 }, (_, i) => `contrast_b${i}_mean`),      // 7  -> 41
  ...Array.from({ length: 7 }, (_, i) => `contrast_b${i}_std`),       // 7  -> 48
  'zcr_mean', 'zcr_std', 'rms_mean', 'rms_std',                       // 4  -> 52
  'jitter_local', 'shimmer_local', 'f0_mean',                         // 3  -> 55
];

// --- Slaney mel scale (matches librosa default htk=False) --------------------
function hzToMelSlaney(hz) {
  const fSp = 200.0 / 3.0;
  const minLogHz = 1000.0;
  const minLogMel = minLogHz / fSp;
  const logStep = Math.log(6.4) / 27.0;
  if (hz >= minLogHz) {
    return minLogMel + Math.log(hz / minLogHz) / logStep;
  }
  return hz / fSp;
}

function melToHzSlaney(mel) {
  const fSp = 200.0 / 3.0;
  const minLogHz = 1000.0;
  const minLogMel = minLogHz / fSp;
  const logStep = Math.log(6.4) / 27.0;
  if (mel >= minLogMel) {
    return minLogHz * Math.exp(logStep * (mel - minLogMel));
  }
  return fSp * mel;
}

// Lazy-cached filterbanks and window tables
let _cache = null;
function getTables(sr) {
  if (_cache && _cache.sr === sr) return _cache;

  const hann = new Float64Array(N_FFT);
  for (let i = 0; i < N_FFT; i++) {
    hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / N_FFT)); // periodic=True
  }

  const freqs = new Float64Array(N_BINS);
  for (let k = 0; k < N_BINS; k++) freqs[k] = (k * sr) / N_FFT;

  // Mel filterbank (librosa.filters.mel with norm='slaney', htk=False)
  const melMin = hzToMelSlaney(20);
  const melMax = hzToMelSlaney(8000);
  const melPts = new Float64Array(N_MELS + 2);
  for (let i = 0; i < N_MELS + 2; i++) {
    melPts[i] = melToHzSlaney(melMin + ((melMax - melMin) * i) / (N_MELS + 1));
  }
  const melFb = Array.from({ length: N_MELS }, (_, m) => {
    const f = new Float64Array(N_BINS);
    const left = melPts[m];
    const center = melPts[m + 1];
    const right = melPts[m + 2];
    const enorm = 2.0 / Math.max(right - left, 1e-12);
    for (let k = 0; k < N_BINS; k++) {
      const fk = freqs[k];
      if (fk >= left && fk <= center && center > left) {
        f[k] = ((fk - left) / (center - left)) * enorm;
      } else if (fk > center && fk <= right && right > center) {
        f[k] = ((right - fk) / (right - center)) * enorm;
      }
    }
    return f;
  });

  // Orthonormal DCT-II matrix (13 x 128)
  const dct = Array.from({ length: N_MFCC }, (_, k) => {
    const row = new Float64Array(N_MELS);
    const scale = k === 0 ? Math.sqrt(1 / N_MELS) : Math.sqrt(2 / N_MELS);
    for (let n = 0; n < N_MELS; n++) {
      row[n] = scale * Math.cos((Math.PI * k * (n + 0.5)) / N_MELS);
    }
    return row;
  });

  // Spectral contrast bands (n_bands=6, fmin=100, quantile=0.02)
  const nBands = 6;
  const quantile = 0.02;
  const octa = new Float64Array(nBands + 2);
  octa[0] = 0;
  for (let i = 0; i <= nBands; i++) octa[i + 1] = 100.0 * Math.pow(2, i);

  const bands = [];
  for (let k = 0; k <= nBands; k++) {
    const lo = octa[k];
    const hi = octa[k + 1];
    const mask = new Uint8Array(N_BINS);
    let firstIdx = -1;
    let lastIdx = -1;
    for (let i = 0; i < N_BINS; i++) {
      if (freqs[i] >= lo && freqs[i] <= hi) {
        mask[i] = 1;
        if (firstIdx === -1) firstIdx = i;
        lastIdx = i;
      }
    }
    if (k > 0 && firstIdx > 0) mask[firstIdx - 1] = 1;
    if (k === nBands && lastIdx >= 0) {
      for (let i = lastIdx + 1; i < N_BINS; i++) mask[i] = 1;
    }
    const sel = [];
    for (let i = 0; i < N_BINS; i++) {
      if (mask[i]) sel.push(i);
    }
    const sub = k < nBands ? sel.slice(0, -1) : sel;
    const q = Math.max(Math.round(quantile * sel.length), 1);
    bands.push({ sub, q });
  }

  _cache = { sr, hann, freqs, melFb, dct, bands };
  return _cache;
}

function preprocessAudio(raw, targetLen = TARGET_LEN, alpha = 0.97, topDb = 40) {
  const nRaw = raw.length;
  if (nRaw === 0) return new Float32Array(targetLen);

  // Pre-emphasis
  const y = new Float32Array(nRaw);
  y[0] = raw[0];
  for (let i = 1; i < nRaw; i++) y[i] = raw[i] - alpha * raw[i - 1];

  // Energy-based silence trimming (~librosa.effects.split top_db=40)
  const frameLen = 2048;
  const hopLen = 512;
  let maxEnergy = 0;
  const energies = [];
  for (let s = 0; s < nRaw; s += hopLen) {
    const end = Math.min(nRaw, s + frameLen);
    let sumSq = 0;
    for (let i = s; i < end; i++) sumSq += y[i] * y[i];
    const e = sumSq / Math.max(1, end - s);
    energies.push({ s, end, e });
    if (e > maxEnergy) maxEnergy = e;
  }
  const thr = maxEnergy * Math.pow(10, -topDb / 10);
  let trimmedCount = 0;
  for (const fr of energies) {
    if (fr.e >= thr) trimmedCount += Math.min(hopLen, fr.end - fr.s);
  }
  let sig = y;
  if (trimmedCount > 1000 && maxEnergy > 1e-10) {
    const kept = new Float32Array(trimmedCount);
    let pos = 0;
    for (const fr of energies) {
      if (fr.e >= thr) {
        const len = Math.min(hopLen, fr.end - fr.s);
        for (let i = 0; i < len && pos < kept.length; i++) kept[pos++] = y[fr.s + i];
      }
    }
    sig = kept.subarray(0, pos);
  }

  // Center-crop or wrap-pad to targetLen
  const out = new Float32Array(targetLen);
  if (sig.length >= targetLen) {
    const start = Math.floor((sig.length - targetLen) / 2);
    out.set(sig.subarray(start, start + targetLen));
  } else {
    for (let i = 0; i < targetLen; i++) out[i] = sig[i % sig.length];
  }

  // Peak normalize
  let peak = 0;
  for (let i = 0; i < targetLen; i++) {
    const a = Math.abs(out[i]);
    if (a > peak) peak = a;
  }
  const denom = peak + 1e-7;
  for (let i = 0; i < targetLen; i++) out[i] /= denom;
  return out;
}

function powerToDb(matrix, amin = 1e-10, topDb = 80.0) {
  // matrix: array of Float64Array frames (T x C)
  let maxDb = -Infinity;
  const out = new Array(matrix.length);
  for (let t = 0; t < matrix.length; t++) {
    const row = matrix[t];
    const db = new Float64Array(row.length);
    for (let c = 0; c < row.length; c++) {
      const v = 10.0 * Math.log10(Math.max(row[c], amin));
      db[c] = v;
      if (v > maxDb) maxDb = v;
    }
    out[t] = db;
  }
  const floorDb = maxDb - topDb;
  for (let t = 0; t < out.length; t++) {
    const db = out[t];
    for (let c = 0; c < db.length; c++) {
      if (db[c] < floorDb) db[c] = floorDb;
    }
  }
  return out;
}

function meanStd(arr) {
  const n = arr.length;
  if (n === 0) return [0, 0];
  let sum = 0;
  for (let i = 0; i < n; i++) sum += arr[i];
  const m = sum / n;
  let sq = 0;
  for (let i = 0; i < n; i++) {
    const d = arr[i] - m;
    sq += d * d;
  }
  return [m, Math.sqrt(sq / n)];
}

function yinFrame(frame, sr) {
  const W = N_FFT >> 1; // 512
  const tMin = Math.floor(sr / FMAX);
  const tMax = Math.ceil(sr / FMIN);
  const d = new Float64Array(tMax + 2);
  const cmnd = new Float64Array(tMax + 2);
  cmnd[0] = 1;

  let runSum = 0;
  for (let tau = 1; tau <= tMax + 1; tau++) {
    let diff = 0;
    for (let j = 0; j < W; j++) {
      const tmp = frame[j] - frame[j + tau];
      diff += tmp * tmp;
    }
    d[tau] = diff;
    runSum += diff;
    cmnd[tau] = runSum > 1e-6 ? (diff * tau) / runSum : 1;
  }

  let first = -1;
  for (let tau = tMin; tau <= tMax; tau++) {
    if (cmnd[tau] < YIN_THR) {
      first = tau;
      break;
    }
  }
  if (first === -1) return null;

  let bestTau = first;
  let bestVal = cmnd[first];
  const limit = Math.min(tMax, first + 19);
  for (let tau = first + 1; tau <= limit; tau++) {
    if (cmnd[tau] < bestVal) {
      bestVal = cmnd[tau];
      bestTau = tau;
    }
  }

  const c0 = cmnd[bestTau];
  const cm = cmnd[bestTau - 1];
  const cp = cmnd[bestTau + 1];
  const denom = cm - 2 * c0 + cp;
  let delta = Math.abs(denom) > 1e-9 ? (0.5 * (cm - cp)) / denom : 0;
  if (delta > 1) delta = 1;
  if (delta < -1) delta = -1;
  const f0 = sr / (bestTau + delta);
  if (f0 < FMIN || f0 > FMAX) return null;
  return f0;
}

function extractFeatures(rawSamples, sampleRate = SR) {
  const input = rawSamples instanceof Float32Array ? rawSamples : Float32Array.from(rawSamples || []);
  if (input.length === 0) {
    return {
      vector: new Array(FEATURE_NAMES.length).fill(0),
      featureMap: Object.fromEntries(FEATURE_NAMES.map((n) => [n, 0])),
      meta: { frames: 0, voicedFrames: 0, durationSec: 0 },
    };
  }

  const sr = sampleRate || SR;
  const y = preprocessAudio(input, TARGET_LEN);
  const { hann, freqs, melFb, dct, bands } = getTables(sr);

  // Center-pad with N_FFT/2 zeros on both sides (matches torch.stft center=True, pad_mode='constant')
  const pad = N_FFT >> 1;
  const yp = new Float64Array(y.length + 2 * pad);
  for (let i = 0; i < y.length; i++) yp[i + pad] = y[i];

  const T = Math.floor((yp.length - N_FFT) / HOP) + 1;

  const melPowerFrames = new Array(T);
  const peakFrames = new Array(T);
  const valleyFrames = new Array(T);
  const cen = new Float64Array(T);
  const bw = new Float64Array(T);
  const ro = new Float64Array(T);
  const fl = new Float64Array(T);
  const zcr = new Float64Array(T);
  const rms = new Float64Array(T);
  const f0Arr = new Float64Array(T);
  const voicedArr = new Uint8Array(T);

  const re = new Float64Array(N_FFT);
  const im = new Float64Array(N_FFT);
  const mag = new Float64Array(N_BINS);
  const magSq = new Float64Array(N_BINS);

  for (let t = 0; t < T; t++) {
    const start = t * HOP;

    // ZCR & YIN pitch on unwindowed centered frame
    let crossings = 0;
    let prevNeg = yp[start] < -1e-10;
    for (let i = 1; i < N_FFT; i++) {
      const curNeg = yp[start + i] < -1e-10;
      if (curNeg !== prevNeg) crossings++;
      prevNeg = curNeg;
    }
    zcr[t] = crossings / (N_FFT - 1);

    const frameView = yp.subarray(start, start + N_FFT);
    const f0 = yinFrame(frameView, sr);
    if (f0 !== null) {
      f0Arr[t] = f0;
      voicedArr[t] = 1;
    }

    // Window + FFT
    for (let i = 0; i < N_FFT; i++) {
      re[i] = yp[start + i] * hann[i];
      im[i] = 0;
    }
    const spec = fft(re, im);

    let sumMag = 0;
    let sumFreqMag = 0;
    let sumLogPow = 0;
    let sumPow = 0;
    let rmsSum = 0;

    for (let k = 0; k < N_BINS; k++) {
      const m = Math.sqrt(spec.re[k] * spec.re[k] + spec.im[k] * spec.im[k]);
      const p = m * m;
      mag[k] = m;
      magSq[k] = p;
      sumMag += m;
      sumFreqMag += freqs[k] * m;
      const pc = p > 1e-10 ? p : 1e-10;
      sumLogPow += Math.log(pc);
      sumPow += pc;
      rmsSum += (k === 0 || k === N_BINS - 1) ? 0.5 * p : p;
    }

    // RMS (librosa.feature.rms(S=...))
    rms[t] = Math.sqrt((2.0 * rmsSum) / (N_FFT * N_FFT));

    // Centroid & Bandwidth
    const cVal = sumMag > 1e-30 ? sumFreqMag / sumMag : 0;
    cen[t] = cVal;
    let varSum = 0;
    if (sumMag > 1e-30) {
      for (let k = 0; k < N_BINS; k++) {
        const d = freqs[k] - cVal;
        varSum += (mag[k] / sumMag) * d * d;
      }
    }
    bw[t] = Math.sqrt(varSum);

    // Rolloff (85%)
    const thrRo = 0.85 * sumMag;
    let cum = 0;
    let roFreq = freqs[N_BINS - 1];
    for (let k = 0; k < N_BINS; k++) {
      cum += mag[k];
      if (cum >= thrRo) {
        roFreq = freqs[k];
        break;
      }
    }
    ro[t] = roFreq;

    // Flatness
    fl[t] = Math.exp(sumLogPow / N_BINS) / (sumPow / N_BINS);

    // Mel power
    const melRow = new Float64Array(N_MELS);
    for (let m = 0; m < N_MELS; m++) {
      const filt = melFb[m];
      let s = 0;
      for (let k = 0; k < N_BINS; k++) {
        if (filt[k] > 0) s += filt[k] * magSq[k];
      }
      melRow[m] = s;
    }
    melPowerFrames[t] = melRow;

    // Spectral contrast peaks / valleys
    const pkRow = new Float64Array(7);
    const vlRow = new Float64Array(7);
    for (let b = 0; b < 7; b++) {
      const { sub, q } = bands[b];
      const vals = new Float64Array(sub.length);
      for (let i = 0; i < sub.length; i++) vals[i] = mag[sub[i]];
      vals.sort();
      let vSum = 0;
      let pSum = 0;
      for (let i = 0; i < q; i++) {
        vSum += vals[i];
        pSum += vals[vals.length - 1 - i];
      }
      vlRow[b] = vSum / q;
      pkRow[b] = pSum / q;
    }
    valleyFrames[t] = vlRow;
    peakFrames[t] = pkRow;
  }

  // MFCC: global power_to_db(mel, top_db=80) -> DCT-II ortho
  const melDb = powerToDb(melPowerFrames);
  const mfccMeans = new Array(N_MFCC).fill(0);
  const mfccStds = new Array(N_MFCC).fill(0);
  const tmpCol = new Float64Array(T);
  for (let c = 0; c < N_MFCC; c++) {
    const row = dct[c];
    for (let t = 0; t < T; t++) {
      let s = 0;
      const dbFrame = melDb[t];
      for (let m = 0; m < N_MELS; m++) s += row[m] * dbFrame[m];
      tmpCol[t] = s;
    }
    const [m, sd] = meanStd(tmpCol);
    mfccMeans[c] = m;
    mfccStds[c] = sd;
  }

  // Spectral contrast: power_to_db(peak) - power_to_db(valley)
  const pkDb = powerToDb(peakFrames);
  const vlDb = powerToDb(valleyFrames);
  const conMeans = new Array(7).fill(0);
  const conStds = new Array(7).fill(0);
  for (let b = 0; b < 7; b++) {
    for (let t = 0; t < T; t++) tmpCol[t] = pkDb[t][b] - vlDb[t][b];
    const [m, sd] = meanStd(tmpCol);
    conMeans[b] = m;
    conStds[b] = sd;
  }

  // Voice quality (F0 mean, jitter, shimmer) over voiced frames
  const voicedF0 = [];
  const voicedRms = [];
  for (let t = 0; t < T; t++) {
    if (voicedArr[t]) {
      voicedF0.push(f0Arr[t]);
      voicedRms.push(rms[t]);
    }
  }
  let f0Mean = 0;
  let jitterLocal = 0;
  let shimmerLocal = 0;
  if (voicedF0.length > 1) {
    let f0Sum = 0;
    let pSum = 0;
    const periods = new Float64Array(voicedF0.length);
    for (let i = 0; i < voicedF0.length; i++) {
      f0Sum += voicedF0[i];
      periods[i] = 1.0 / voicedF0[i];
      pSum += periods[i];
    }
    f0Mean = f0Sum / voicedF0.length;
    const meanPeriod = pSum / voicedF0.length;
    let pDiff = 0;
    for (let i = 1; i < periods.length; i++) pDiff += Math.abs(periods[i] - periods[i - 1]);
    jitterLocal = (pDiff / (periods.length - 1)) / (meanPeriod + 1e-7);

    let rSum = 0;
    for (let i = 0; i < voicedRms.length; i++) rSum += voicedRms[i];
    const rMean = rSum / voicedRms.length;
    if (rMean > 1e-7) {
      let rDiff = 0;
      for (let i = 1; i < voicedRms.length; i++) rDiff += Math.abs(voicedRms[i] - voicedRms[i - 1]);
      shimmerLocal = (rDiff / (voicedRms.length - 1)) / (rMean + 1e-7);
    }
  }

  const [cenMean, cenStd] = meanStd(cen);
  const [bwMean, bwStd] = meanStd(bw);
  const [roMean, roStd] = meanStd(ro);
  const [flMean, flStd] = meanStd(fl);
  const [zcrMean, zcrStd] = meanStd(zcr);
  const [rmsMean, rmsStd] = meanStd(rms);

  const vector = [
    ...mfccMeans,
    ...mfccStds,
    cenMean, cenStd,
    bwMean, bwStd,
    roMean, roStd,
    flMean, flStd,
    ...conMeans,
    ...conStds,
    zcrMean, zcrStd,
    rmsMean, rmsStd,
    jitterLocal, shimmerLocal, f0Mean,
  ].map((v) => (Number.isFinite(v) ? v : 0));

  const featureMap = {};
  FEATURE_NAMES.forEach((name, i) => {
    featureMap[name] = vector[i];
  });

  return {
    vector,
    featureMap,
    meta: {
      frames: T,
      voicedFrames: voicedF0.length,
      durationSec: input.length / sr,
    },
  };
}

module.exports = {
  FEATURE_NAMES,
  SR,
  TARGET_LEN,
  preprocessAudio,
  extractFeatures,
};
