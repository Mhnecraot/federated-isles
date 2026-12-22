import test from "node:test";
import assert from "node:assert/strict";

import {
  MAX_ROUNDS,
  ISLAND_POINTS,
  ISLANDS,
  SEAS,
  TEST_POINTS,
  mulberry32,
  truthLabel,
  features,
  sigmoid,
  linearScore,
  predictClass,
  predictProbability,
  makeIslandData,
  makeTestSet,
  loss,
  localStep,
  trainLocally,
  accuracy,
  mean,
  averageWeights,
  createSimulation,
  runRound,
  boundaryY,
  confidenceFor,
} from "../src/federated.mjs";

const DEFAULT_SEED = SEAS[0].seed;
const clamped = (value) => Math.max(0, Math.min(1, value));

test("random streams and datasets are deterministic", () => {
  for (const seed of [0, 1, 72, 0xffffffff]) {
    const a = mulberry32(seed);
    const b = mulberry32(seed);
    const seqA = Array.from({ length: 8 }, () => a());
    const seqB = Array.from({ length: 8 }, () => b());
    assert.deepEqual(seqA, seqB);
    assert.ok(seqA.every((v) => v >= 0 && v < 1));
  }
  assert.notDeepEqual(Array.from({ length: 5 }, mulberry32(1)), Array.from({ length: 5 }, mulberry32(2)));
  assert.deepEqual(makeIslandData(DEFAULT_SEED, 100), makeIslandData(DEFAULT_SEED, 100));
  assert.notDeepEqual(makeIslandData(DEFAULT_SEED, 100), makeIslandData(DEFAULT_SEED, 0));
});

test("the hidden coast is learnable with four weights and a quadratic feature", () => {
  const testSet = makeTestSet();
  assert.equal(testSet.length, TEST_POINTS);
  assert.ok(testSet.some((p) => p.label === 0) && testSet.some((p) => p.label === 1));
  const perfect = [0.023, 0.22, -1, 0.289];
  assert.equal(accuracy(perfect, testSet), 1);
  for (let i = 0; i <= 20; i++) {
    const x = -1 + i / 10;
    const trueY = 0.85 * x * x + 0.22 * x - 0.3;
    assert.ok(Math.abs(boundaryY(perfect, x) - trueY) < 1e-12);
    assert.equal(predictClass(perfect, x, trueY - 0.01), 1);
    assert.equal(predictClass(perfect, x, trueY + 0.01), 0);
  }
  assert.equal(boundaryY([0, 0, 0, 0], 0), null);
  assert.equal(sigmoid(0), 0.5);
  assert.equal(sigmoid(1000), 1);
  assert.equal(sigmoid(-1000), 0);
  assert.ok(sigmoid(3) > 0.5 && sigmoid(-3) < 0.5);
  assert.equal(features(0, 0)[0], 1);
  assert.equal(features(0, 0)[2], 0);
  assert.equal(features(0, 0)[3], -0.38 / 0.34);
  for (let x = -1; x <= 1; x += 0.25) {
    for (let y = -1; y <= 1; y += 0.25) {
      const p = predictProbability(perfect, x, y);
      assert.ok(p >= 0 && p <= 1);
      assert.ok(confidenceFor(perfect, x, y) >= 0.5 && confidenceFor(perfect, x, y) <= 1);
      assert.equal(predictClass(perfect, x, y), linearScore(perfect, features(x, y)) > 0 ? 1 : 0);
    }
  }
});

test("each island really does hold only its own stretch of sea", () => {
  const data = makeIslandData(DEFAULT_SEED, 100);
  assert.equal(data.length, 3);
  const ranges = [[-0.99, -0.36], [-0.36, 0.36], [0.36, 0.99]];
  data.forEach((points, index) => {
    assert.equal(points.length, ISLAND_POINTS);
    assert.ok(points.some((p) => p.label === 0));
    assert.ok(points.some((p) => p.label === 1));
    assert.ok(points.every((p) => p.x >= ranges[index][0] - 1e-12 && p.x <= ranges[index][1] + 1e-12));
    assert.ok(points.every((p) => Math.abs(p.y) <= 0.95));
    assert.ok(points.some((p) => truthLabel(p.x, p.y) !== p.label), "label noise should exist");
  });
  const iid = makeIslandData(DEFAULT_SEED, 0);
  iid.forEach((points) => {
    assert.ok(Math.max(...points.map((p) => p.x)) - Math.min(...points.map((p) => p.x)) > 1.2);
  });
  assert.equal(iid.flat().length, 3 * ISLAND_POINTS);
});

test("one gradient step lowers the loss and never mutates the starting weights", () => {
  const data = makeIslandData(DEFAULT_SEED, 100).flat();
  const start = [0, 0, 0, 0];
  const after = localStep(start, data);
  assert.deepEqual(start, [0, 0, 0, 0]);
  assert.equal(after.length, 4);
  assert.ok(after.every(Number.isFinite));
  assert.ok(loss(after, data) < loss(start, data));
  assert.ok(Math.abs(loss(start, data) - Math.log(2)) < 1e-12);
  const longer = trainLocally(start, data, 12);
  assert.ok(loss(longer, data) < loss(after, data));
  assert.deepEqual(start, [0, 0, 0, 0]);
  assert.equal(localStep(start, data, { lr: 0 }).every((v) => v === 0), true);
});

test("federated averaging is weighted coordinate-wise averaging", () => {
  assert.deepEqual(averageWeights([[1, 2], [3, 4]], [1, 1]), [2, 3]);
  assert.deepEqual(averageWeights([[1, 2], [3, 4]], [1, 3]), [2.5, 3.5]);
  assert.deepEqual(averageWeights([[1, 2]], [36]), [1, 2]);
  assert.throws(() => averageWeights([[1, 2]], [0]));
  assert.equal(mean([1, 2, 6]), 3);
  assert.equal(accuracy([0, 0, 0, 0], [{ x: 0.1, y: 0.4, label: 1 }, { x: -0.5, y: -0.2, label: 0 }]), 0.5);
});

test("the default sea needs federation: local islands start biased and the consensus rises", () => {
  let state = createSimulation({ seed: DEFAULT_SEED, skew: 100 });
  assert.equal(state.round, 0);
  assert.deepEqual(state.weights, [0, 0, 0, 0]);
  assert.equal(state.history.length, 0);
  assert.equal(state.targetAccuracy, 1);
  assert.equal(state.islands.length, 3);
  assert.deepEqual(state.islands.map((island) => island.sampleCount), [36, 36, 36]);
  assert.ok(state.avgLocalAccuracy < 0.89);
  assert.deepEqual(state.soloAccuracies, state.localOnlyWeights.map((w) => accuracy(w, state.testSet)));
  assert.ok(Math.abs(state.avgLocalAccuracy - mean(state.soloAccuracies)) < 1e-15);
  assert.ok(state.soloAccuracies[2] < state.soloAccuracies[0], "east island is the weakest solo on this sea");

  const initial = JSON.stringify(state);
  const round1 = runRound(state);
  assert.equal(JSON.stringify(state), initial, "runRound must not mutate its input");
  assert.equal(round1.round, 1);
  assert.equal(state.round, 0);
  assert.equal(round1.history.length, 1);
  assert.ok(Math.abs(round1.history[0].accuracy - 0.8738888888888889) < 1e-12);
  const expectedAverage = averageWeights(round1.history[0].localUpdates, [36, 36, 36]);
  round1.weights.forEach((value, index) => assert.ok(Math.abs(value - expectedAverage[index]) < 1e-15));
  assert.equal(round1.history[0].localUpdates.length, 3);
  assert.ok(round1.history[0].localUpdates.every((update) => update.length === 4));
  assert.ok(round1.history[0].localUpdates.flat().every(Number.isFinite));
  assert.ok(Math.abs(round1.history[0].delta - (round1.history[0].accuracy - state.avgLocalAccuracy)) < 1e-15);

  state = round1;
  for (let round = 2; round <= MAX_ROUNDS; round++) {
    const previous = state;
    state = runRound(state);
    assert.equal(state.round, round);
    assert.equal(state.history.length, round);
    assert.ok(Math.abs(state.history.at(-1).delta - (state.history.at(-1).accuracy - previous.history.at(-1).accuracy)) < 1e-15);
    assert.ok(state.weights.every(Number.isFinite));
  }
  const history = state.history.map((entry) => entry.accuracy);
  assert.ok(Math.abs(history.at(-1) - 0.978) < 1e-12);
  assert.ok(history.every((value, index) => index === 0 || value > 0.8));
  assert.ok(history[7] > history[0]);
  assert.ok(history[8] < history[7], "the default run has a tiny realistic dip at the end");
  assert.ok(state.weights[2] < -1.5 && state.weights[2] > -2.2);
  assert.ok(history.at(-1) > state.avgLocalAccuracy + 0.1, "federation should add ten points on the default sea");
  assert.ok(loss(state.weights, state.testSet) < loss([0, 0, 0, 0], state.testSet));
  assert.equal(runRound(state), state, "a finished run must not run an eleventh round");
});

test("heterogeneity matters: IID data lets solo islands catch up, skew hurts them", () => {
  function runToEnd(config) {
    let state = createSimulation(config);
    for (let i = 0; i < MAX_ROUNDS; i++) state = runRound(state);
    return state;
  }
  const iid = runToEnd({ seed: DEFAULT_SEED, skew: 0 });
  const nonIid = runToEnd({ seed: DEFAULT_SEED, skew: 100 });
  assert.ok(iid.avgLocalAccuracy > 0.93);
  assert.ok(iid.avgLocalAccuracy > nonIid.avgLocalAccuracy + 0.06);
  assert.ok(iid.history.at(-1).accuracy > iid.avgLocalAccuracy);
  assert.ok(nonIid.history.at(-1).accuracy > nonIid.avgLocalAccuracy + 0.1);
  assert.ok(nonIid.history.at(-1).accuracy - nonIid.avgLocalAccuracy > iid.history.at(-1).accuracy - iid.avgLocalAccuracy + 0.05);
  assert.equal(iid.history.length, MAX_ROUNDS);
  assert.ok(iid.history.some((entry, i) => i > 0 && entry.delta < 0), "even IID can wobble near the end");
});

test("every curated sea is a complete, repeatable lesson", () => {
  assert.equal(SEAS.length, 4);
  assert.equal(new Set(SEAS.map((sea) => sea.id)).size, SEAS.length);
  assert.equal(new Set(SEAS.map((sea) => sea.seed)).size, SEAS.length);
  for (const sea of SEAS) {
    let state = createSimulation({ seed: sea.seed, skew: 100 });
    assert.equal(state.islands[0].id, ISLANDS[0].id);
    for (let i = 0; i < MAX_ROUNDS; i++) state = runRound(state);
    const gain = state.history.at(-1).accuracy - state.avgLocalAccuracy;
    assert.ok(state.history.at(-1).accuracy > 0.92, `${sea.name} final accuracy`);
    assert.ok(gain > 0.05, `${sea.name} federation gain`);
    assert.ok(state.avgLocalAccuracy < 0.93, `${sea.name} local baseline before federation`);
    const again = (() => {
      let s = createSimulation({ seed: sea.seed, skew: 100 });
      for (let i = 0; i < MAX_ROUNDS; i++) s = runRound(s);
      return s;
    })();
    assert.deepEqual(again.history.map((h) => h.accuracy), state.history.map((h) => h.accuracy));
  }
});

test("clamping confidence keeps probabilities sane in extreme regions", () => {
  const w = [0.3, 0.4, -1, 0.5];
  for (let i = 0; i < 40; i++) {
    const x = -1 + i * 0.05;
    const y = 1 - i * 0.05;
    const c = confidenceFor(w, x, y);
    assert.ok(Number.isFinite(c) && c >= 0.5 && c <= 1);
  }
});
