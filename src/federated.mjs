/**
 * Federated Isles — a tiny, deterministic federated-learning simulation.
 *
 * Three islands each hold a biased slice of 2-D "tide data". They train the
 * same four-parameter logistic classifier locally, send ONLY the four weights
 * to the lighthouse, which averages them and broadcasts the new "sea chart".
 *
 * Everything is plain maths and plain JSON. No network, no DOM.
 */

export const MAX_ROUNDS = 10;
export const ISLAND_POINTS = 36;
export const LOCAL_STEPS_PER_ROUND = 1;
export const LEARNING_RATE = 1.5;
export const L2_PENALTY = 0.001;
export const LABEL_NOISE = 0.03;
export const ISLAND_HALF_WIDTH = 0.36;
export const TEST_SEED = 123;
export const TEST_POINTS = 9000;

export const ISLANDS = Object.freeze([
  Object.freeze({ id: "west", name: "西屿", subtitle: "拾贝湾", color: "#ef5b3f", soft: "#ffe0d6" }),
  Object.freeze({ id: "middle", name: "中洲", subtitle: "听潮台", color: "#168d81", soft: "#d5f0e8" }),
  Object.freeze({ id: "east", name: "东岬", subtitle: "晒盐场", color: "#d99514", soft: "#ffefc4" }),
]);

export const SEAS = Object.freeze([
  Object.freeze({ id: "moonlit", name: "月光海", seed: 72, note: "三座岛各守着一个弯道，谁也没见过完整的海岸线。" }),
  Object.freeze({ id: "amber", name: "琥珀湾", seed: 65, note: "这里的海岸线绕得更远，各岛的盲区也换了一副模样。" }),
  Object.freeze({ id: "pine", name: "松针海峡", seed: 33, note: "换一片海，就换一套训练样本；只有算法没有变。" }),
  Object.freeze({ id: "evening", name: "晚风湾", seed: 30, note: "刚起航时并不聪明，正好看清每一轮共识怎样长出来。" }),
]);

export const LABELS = Object.freeze({
  molu: Object.freeze({ id: 0, name: "月贝", glyph: "○", color: "#2e6ea6" }),
  reef: Object.freeze({ id: 1, name: "夜礁", glyph: "△", color: "#1b3a44" }),
});

/** Deterministic 32-bit PRNG. */
export function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * The unknown rule the islands are trying to learn together.
 * A gently curved coast: night reefs lie below the parabola.
 * x = "潮纹" (shell whorl), y = "微光" (shell shimmer).
 */
export function truthLabel(x, y) {
  return y < 0.85 * x * x + 0.22 * x - 0.30 ? 1 : 0;
}

/** Linearise the curved boundary with one quadratic feature. Four numbers total. */
export function features(x, y) {
  return [1, x, y, (x * x - 0.38) / 0.34];
}

export function sigmoid(z) {
  if (z > 30) return 1;
  if (z < -30) return 0;
  return 1 / (1 + Math.exp(-z));
}

export function linearScore(weights, f) {
  return weights[0] * f[0] + weights[1] * f[1] + weights[2] * f[2] + weights[3] * f[3];
}

export function predictClass(weights, x, y) {
  return linearScore(weights, features(x, y)) > 0 ? 1 : 0;
}

export function predictProbability(weights, x, y) {
  return sigmoid(linearScore(weights, features(x, y)));
}

/**
 * 36 private observations per island. `skew` is 0–100:
 * 100 → every point comes from the island's own strip of the feature map;
 * 0   → every island sees a uniform sample of the whole sea.
 */
export function makeIslandData(seed, skew = 100) {
  const rng = mulberry32(seed >>> 0);
  const all = [];
  for (let k = 0; k < 3; k++) {
    const points = [];
    let guard = 0;
    while (points.length < ISLAND_POINTS) {
      if (guard++ > 100000) throw new Error("Could not sample island data.");
      const local = rng() * 100 < skew;
      const x = local ? (k - 1) * 0.72 + ISLAND_HALF_WIDTH * (rng() * 2 - 1) : rng() * 2 - 1;
      const y = (rng() * 2 - 1) * 0.95;
      if (Math.abs(x) > 0.99) continue;
      const noisy = (rng() < LABEL_NOISE) === true;
      const label = (truthLabel(x, y) === 1) !== noisy ? 1 : 0;
      points.push({ x, y, label });
    }
    all.push(points);
  }
  return all;
}

/** A balanced, fixed hold-out set used for every model so numbers are comparable. */
export function makeTestSet(seed = TEST_SEED) {
  const rng = mulberry32(seed >>> 0);
  const points = [];
  for (let i = 0; i < TEST_POINTS; i++) {
    const x = rng() * 2 - 1;
    const y = rng() * 2 - 1;
    points.push({ x, y, label: truthLabel(x, y) });
  }
  return points;
}

/** Mean logistic loss with a tiny L2 nudge on the three non-bias weights. */
export function loss(weights, points) {
  let total = 0;
  for (const point of points) {
    const p = predictProbability(weights, point.x, point.y);
    const clipped = Math.min(1 - 1e-12, Math.max(1e-12, p));
    total += point.label === 1 ? -Math.log(clipped) : -Math.log(1 - clipped);
  }
  let reg = 0;
  for (let i = 1; i < weights.length; i++) reg += weights[i] * weights[i];
  return total / points.length + 0.5 * L2_PENALTY * reg;
}

/** One full-batch local gradient-descent step. Returns a new weight vector. */
export function localStep(weights, points, { lr = LEARNING_RATE, l2 = L2_PENALTY } = {}) {
  const gradient = weights.map((value, index) => (index === 0 ? 0 : l2 * value));
  for (const point of points) {
    const f = features(point.x, point.y);
    const error = sigmoid(linearScore(weights, f)) - point.label;
    for (let i = 0; i < weights.length; i++) gradient[i] += (error * f[i]) / points.length;
  }
  return weights.map((value, index) => value - lr * gradient[index]);
}

/** A client studies its own data for `steps` gradient steps, starting from `start`. */
export function trainLocally(start, points, steps) {
  let weights = start.slice();
  for (let step = 0; step < steps; step++) weights = localStep(weights, points);
  return weights;
}

export function accuracy(weights, points) {
  let correct = 0;
  for (const point of points) {
    if (predictClass(weights, point.x, point.y) === point.label) correct++;
  }
  return points.length === 0 ? 0 : correct / points.length;
}

export function mean(values) {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

/** Weighted coordinate-wise average — the entire "federation" in three lines. */
export function averageWeights(weightVectors, sampleCounts) {
  const total = sampleCounts.reduce((sum, count) => sum + count, 0);
  if (total <= 0) throw new Error("Cannot aggregate zero samples.");
  return weightVectors[0].map((_, dimension) =>
    weightVectors.reduce((sum, weights, index) => sum + weights[dimension] * sampleCounts[index], 0) / total,
  );
}

/**
 * Build a complete experiment for one sea and one heterogeneity setting.
 * `localOnlyWeights` are what each island would learn if it never shared a thing:
 * same initial weights, same total number of local steps as a 10-round federation.
 */
export function createSimulation({ seed = SEAS[0].seed, skew = 100 } = {}) {
  const data = makeIslandData(seed, skew);
  const testSet = makeTestSet(TEST_SEED);
  const localOnlyWeights = data.map((points) => trainLocally([0, 0, 0, 0], points, MAX_ROUNDS * LOCAL_STEPS_PER_ROUND));
  const soloAccuracies = localOnlyWeights.map((weights) => accuracy(weights, testSet));
  return {
    seed,
    skew,
    islands: ISLANDS.map((meta, index) => ({ ...meta, data: data[index], sampleCount: data[index].length })),
    testSet,
    weights: [0, 0, 0, 0],
    round: 0,
    history: [],
    localOnlyWeights,
    soloAccuracies,
    avgLocalAccuracy: mean(soloAccuracies),
    // These weights encode y < 0.85x² + 0.22x - 0.30 exactly, in our feature system.
    targetAccuracy: accuracy([0.023, 0.22, -1, 0.289], testSet),
    lastLocalUpdates: null,
  };
}

/**
 * One communication round: clone → fit locally → average 4 numbers per island →
 * evaluate the new global chart on the untouched hold-out sea.
 */
export function runRound(state) {
  if (state.round >= MAX_ROUNDS) return state;
  const localUpdates = state.islands.map((island) =>
    trainLocally(state.weights, island.data, LOCAL_STEPS_PER_ROUND),
  );
  const weights = averageWeights(localUpdates, state.islands.map((island) => island.sampleCount));
  const score = accuracy(weights, state.testSet);
  const previous = state.history.at(-1)?.accuracy ?? state.avgLocalAccuracy;
  const entry = {
    round: state.round + 1,
    accuracy: score,
    delta: score - previous,
    weights,
    localUpdates,
  };
  return {
    ...state,
    round: state.round + 1,
    weights,
    history: [...state.history, entry],
    lastLocalUpdates: localUpdates,
  };
}

/** y of the decision boundary at a given x, or null when the model ignores y. */
export function boundaryY(weights, x) {
  if (Math.abs(weights[2]) < 1e-10) return null;
  const q = (x * x - 0.38) / 0.34;
  return -(weights[0] + weights[1] * x + weights[3] * q) / weights[2];
}

/** Human-friendly confidence for how much the centre understands a given sample. */
export function confidenceFor(weights, x, y) {
  const p = predictProbability(weights, x, y);
  return Math.max(p, 1 - p);
}
