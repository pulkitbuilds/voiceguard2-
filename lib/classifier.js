// Pure-JS dense SE-ResNet-18 inference for 55 handcrafted acoustic features.
// Weights are exported from `se_resnet_feat55_2021_best.pth` (BatchNorm1d folded
// into preceding Linear layers for exact eval-mode parity and fast cold starts).

const weights = require('./model_weights.json');

function relu(x) {
  return x > 0 ? x : 0;
}

function sigmoid(x) {
  if (x > 40) return 1;
  if (x < -40) return 0;
  return 1 / (1 + Math.exp(-x));
}

function softmax2(a, b) {
  const m = a > b ? a : b;
  const ea = Math.exp(a - m);
  const eb = Math.exp(b - m);
  const s = ea + eb;
  return [ea / s, eb / s];
}

function standardize(vector, mean, std) {
  const out = new Float64Array(mean.length);
  for (let i = 0; i < mean.length; i++) {
    out[i] = (vector[i] - mean[i]) / ((std[i] || 1e-6));
  }
  return out;
}

function linear(layer, x) {
  const { inDim, outDim, W, b } = layer;
  const out = new Float64Array(outDim);
  for (let o = 0; o < outDim; o++) {
    let s = b[o];
    const rowOffset = o * inDim;
    for (let i = 0; i < inDim; i++) {
      s += W[rowOffset + i] * x[i];
    }
    out[o] = s;
  }
  return out;
}

function linearRelu(layer, x) {
  const out = linear(layer, x);
  for (let i = 0; i < out.length; i++) out[i] = relu(out[i]);
  return out;
}

function resBlock(blk, x) {
  const h1 = linearRelu(blk.fc1, x);
  const h2 = linear(blk.fc2, h1);

  // Squeeze-and-Excitation channel recalibration
  const seHidden = linearRelu(blk.se0, h2);
  const seGate = linear(blk.se2, seHidden);
  const skip = blk.skip ? linear(blk.skip, x) : x;

  const out = new Float64Array(h2.length);
  for (let i = 0; i < h2.length; i++) {
    out[i] = relu(h2[i] * sigmoid(seGate[i]) + skip[i]);
  }
  return out;
}

/**
 * @param {number[]} featureVector - 55-D ordered vector per lib/audioFeatures.js FEATURE_NAMES
 * @returns {{ spoofProbability: number, bonafideProbability: number, logits: number[], latent: number[], threshold: number, isSpoof: boolean }}
 */
function classify(featureVector) {
  const { mean, std, stem, blocks, fcLatent, headOut, threshold } = weights;

  if (!Array.isArray(featureVector) || featureVector.length !== mean.length) {
    throw new Error(
      `classifier: feature vector length ${featureVector?.length} does not match model input dim ${mean.length}`
    );
  }

  let h = standardize(featureVector, mean, std);
  h = linearRelu(stem, h);
  for (let i = 0; i < blocks.length; i++) {
    h = resBlock(blocks[i], h);
  }

  const latent = linear(fcLatent, h);
  const latentRelu = new Float64Array(latent.length);
  for (let i = 0; i < latent.length; i++) latentRelu[i] = relu(latent[i]);

  const logits = linear(headOut, latentRelu);
  const [bonafideProbability, spoofProbability] = softmax2(logits[0], logits[1]);
  const thr = typeof threshold === 'number' ? threshold : 0.5;

  return {
    spoofProbability,
    bonafideProbability,
    logits: [logits[0], logits[1]],
    latent: Array.from(latent),
    threshold: thr,
    isSpoof: spoofProbability >= thr,
  };
}

module.exports = { classify, weights };
