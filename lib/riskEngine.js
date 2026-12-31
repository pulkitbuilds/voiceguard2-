// Real-Time Risk Scoring Engine (aligned with 55-D SE-ResNet-18 featureMap)
// Combines the SE-ResNet-18 spoof probability with explainable acoustic
// heuristics and call context into a 0-100 impersonation risk score.

const RISK_LEVELS = [
  { max: 30, level: 'LOW', color: 'safe', label: 'Likely genuine' },
  { max: 60, level: 'MEDIUM', color: 'warn', label: 'Some anomalies detected' },
  { max: 80, level: 'HIGH', color: 'danger', label: 'Likely synthetic / cloned voice' },
  { max: 101, level: 'CRITICAL', color: 'danger', label: 'High-confidence impersonation' },
];

function classifyRiskLevel(score) {
  return RISK_LEVELS.find((r) => score < r.max);
}

function getFeat(featureMap, primary, fallback, defVal = 0) {
  if (typeof featureMap[primary] === 'number') return featureMap[primary];
  if (fallback && typeof featureMap[fallback] === 'number') return featureMap[fallback];
  return defVal;
}

function evaluateHeuristics(featureMap) {
  const flags = [];

  const jitter = getFeat(featureMap, 'jitter_local', 'jitter', 1);
  const shimmer = getFeat(featureMap, 'shimmer_local', 'shimmer', 1);
  const flatness = getFeat(featureMap, 'flatness_mean', 'spectralFlatnessMean', 0);
  const rolloff = getFeat(featureMap, 'rolloff_mean', 'spectralRolloffMean', 0);
  const rmsStd = getFeat(featureMap, 'rms_std', 'rmsStd', 1);
  const f0Mean = getFeat(featureMap, 'f0_mean', 'pitchMean', 0);

  if (f0Mean > 0 && jitter < 0.015) {
    flags.push({
      id: 'low_jitter',
      severity: 'high',
      message: 'Pitch period is unnaturally stable (very low jitter) — consistent with neural TTS.',
    });
  }
  if (f0Mean > 0 && shimmer < 0.025) {
    flags.push({
      id: 'low_shimmer',
      severity: 'medium',
      message: 'Amplitude shows little natural micro-variation (low shimmer).',
    });
  }
  if (flatness > 0.25) {
    flags.push({
      id: 'spectral_flatness',
      severity: 'medium',
      message: 'Spectrum is abnormally flat/noise-like, a common vocoder artifact.',
    });
  }
  if (rolloff > 5200) {
    flags.push({
      id: 'hf_artifact',
      severity: 'low',
      message: 'Elevated high-frequency spectral rolloff suggestive of synthesis/upsampling artifacts.',
    });
  }
  if (rmsStd < 0.015) {
    flags.push({
      id: 'flat_energy',
      severity: 'low',
      message: 'Abnormally uniform energy contour (minimal breath/pause variation).',
    });
  }

  return flags;
}

/**
 * Calibrate raw SE-ResNet-18 softmax probability around its optimal EER threshold.
 *
 * ASVspoof 2021 is heavily imbalanced (~10:1 spoof:bonafide) and trained with
 * FocalLoss(alpha=0.75), which shifts raw spoof probabilities upward so the
 * true decision boundary sits at `threshold` (~0.7461) instead of 0.50.
 *
 * Mapping:
 *   [0, threshold]   -> [0, 50]   (predicted BONAFIDE)
 *   [threshold, 1.0] -> [50, 100] (predicted SPOOF)
 */
function calibrateProbability(prob, threshold = 0.5) {
  const p = Math.max(0, Math.min(1, prob ?? 0));
  const thr = Math.max(0.05, Math.min(0.95, threshold ?? 0.5));
  if (p < thr) {
    return (p / thr) * 50;
  }
  return 50 + ((p - thr) / (1 - thr)) * 50;
}

function scoreRisk(spoofProbability, featureMap, context = {}, options = {}) {
  const threshold = typeof options.threshold === 'number' ? options.threshold : 0.746139;
  const heuristicFlags = evaluateHeuristics(featureMap);

  const severityWeight = { high: 18, medium: 10, low: 5 };
  let heuristicPoints = heuristicFlags.reduce((sum, f) => sum + severityWeight[f.severity], 0);
  heuristicPoints = Math.min(heuristicPoints, 60);

  // Calibrate raw probability against the model's EER threshold before blending
  const calibratedMlScore = calibrateProbability(spoofProbability, threshold);
  const modelDecision = spoofProbability >= threshold ? 'SPOOF' : 'BONAFIDE';

  // Blend: calibrated SE-ResNet-18 (60%) + explainable acoustic heuristics (40%).
  // Giving heuristics 40% weight prevents domain shift on unseen live microphones
  // (when all acoustic telemetry is normal) from falsely escalating a real voice
  // into HIGH/CRITICAL solely due to the ASVspoof 2021 spoof-heavy class prior.
  let baseScore = 0.60 * calibratedMlScore + 0.40 * heuristicPoints;

  // Heuristic safety floor when multiple red flags trigger together
  if (heuristicPoints >= 40 && baseScore < 60) {
    baseScore = 60;
  } else if (heuristicPoints >= 28 && baseScore < 35) {
    baseScore = 35;
  }

  const contextAdjustments = [];
  if (context.highValueTransaction) {
    baseScore *= 1.15;
    contextAdjustments.push('High-value transaction context: +15% escalation.');
  }
  if (context.knownContact === false) {
    baseScore *= 1.1;
    contextAdjustments.push('Caller not in verified contact list: +10% escalation.');
  }
  if (context.callChannel === 'voip') {
    baseScore *= 1.05;
    contextAdjustments.push('VoIP origin (higher spoofing prevalence): +5% escalation.');
  }

  const score = Math.max(0, Math.min(100, Math.round(baseScore)));
  const tier = classifyRiskLevel(score);
  const recommendations = buildRecommendations(tier.level, context);

  return {
    score,
    level: tier.level,
    color: tier.color,
    summary: tier.label,
    spoofProbability,
    calibratedMlScore: Math.round(calibratedMlScore),
    threshold,
    modelDecision,
    heuristicPoints,
    heuristicFlags,
    contextAdjustments,
    recommendations,
  };
}

function buildRecommendations(level, context) {
  const base = [];
  if (level === 'LOW') {
    base.push('No action required. Continue standard call handling.');
  } else if (level === 'MEDIUM') {
    base.push('Proceed with caution.', 'Ask an out-of-band knowledge question the caller could not have scripted.');
  } else if (level === 'HIGH') {
    base.push(
      'Pause any sensitive request (fund transfer, credential/OTP disclosure).',
      'Trigger secondary verification: call back on a known-good number.',
      'Notify the security/fraud desk of this session.'
    );
  } else {
    base.push(
      'Block or hold the transaction immediately.',
      'Escalate to a supervisor / fraud response team now.',
      'Require multi-factor, in-person, or video verification before proceeding.',
      'Log and retain (feature-only) evidence per the privacy & compliance policy.'
    );
  }
  if (context.highValueTransaction && (level === 'HIGH' || level === 'CRITICAL')) {
    base.push('Freeze the pending high-value transaction pending manual review.');
  }
  return base;
}

module.exports = { scoreRisk, calibrateProbability, evaluateHeuristics, classifyRiskLevel, RISK_LEVELS };
