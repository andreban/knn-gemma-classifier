import test from 'node:test';
import assert from 'node:assert/strict';
import {
  cosineSimilarity,
  cosineDistance,
  euclideanDistance,
  manhattanDistance,
  truncateDimension,
  normalizeVector,
  reduceTo2D,
} from '../src/utils/vectorMath.js';
import { KNNClassifier } from '../src/knn.js';

test('Vector Math - Cosine Similarity & Distance', () => {
  const v1 = [1, 0, 0];
  const v2 = [1, 0, 0];
  const v3 = [0, 1, 0];
  const v4 = [-1, 0, 0];

  assert.strictEqual(cosineSimilarity(v1, v2), 1);
  assert.strictEqual(cosineDistance(v1, v2), 0);
  assert.strictEqual(cosineSimilarity(v1, v3), 0);
  assert.strictEqual(cosineDistance(v1, v3), 1);
  assert.strictEqual(cosineSimilarity(v1, v4), -1);
  assert.strictEqual(cosineDistance(v1, v4), 2);
});

test('Vector Math - Euclidean & Manhattan Distance', () => {
  const v1 = [0, 0];
  const v2 = [3, 4];

  assert.strictEqual(euclideanDistance(v1, v2), 5); // 3-4-5 triangle
  assert.strictEqual(manhattanDistance(v1, v2), 7); // 3 + 4
});

test('Vector Math - Truncate Dimension (Matryoshka)', () => {
  const v = [1, 2, 3, 4, 5, 6];
  const truncated = truncateDimension(v, 3, false);
  assert.deepStrictEqual(truncated, [1, 2, 3]);

  const truncatedNormalized = truncateDimension(v, 3, true);
  assert.strictEqual(truncatedNormalized.length, 3);
  const mag = Math.sqrt(1 + 4 + 9);
  assert.ok(Math.abs(truncatedNormalized[0] - 1 / mag) < 1e-5);
});

test('Vector Math - 2D Projection', () => {
  const vectors = [
    [1, 2, 3, 4],
    [2, 3, 4, 5],
    [5, 4, 3, 2],
  ];
  const points = reduceTo2D(vectors);
  assert.strictEqual(points.length, 3);
  assert.ok(points[0].x !== undefined && points[0].y !== undefined);
});

test('KNNClassifier - Classification Logic', () => {
  const knn = new KNNClassifier({ k: 3, metric: 'cosine', weighting: 'uniform' });

  // Add sample embeddings (3-dimensional for test simplicity)
  knn.addSample({ id: '1', text: 'Positive item 1', label: 'Positive', rawEmbedding: [0.9, 0.1, 0.0] });
  knn.addSample({ id: '2', text: 'Positive item 2', label: 'Positive', rawEmbedding: [0.8, 0.2, 0.1] });
  knn.addSample({ id: '3', text: 'Negative item 1', label: 'Negative', rawEmbedding: [0.0, 0.9, 0.1] });
  knn.addSample({ id: '4', text: 'Negative item 2', label: 'Negative', rawEmbedding: [0.1, 0.8, 0.2] });

  // Query vector close to Positive samples
  const queryPos = [0.95, 0.05, 0.0];
  const resultPos = knn.predict(queryPos);

  assert.strictEqual(resultPos.predictedLabel, 'Positive');
  assert.strictEqual(resultPos.kUsed, 3);
  assert.strictEqual(resultPos.neighbors.length, 3);

  // Query vector close to Negative samples
  const queryNeg = [0.05, 0.95, 0.0];
  const resultNeg = knn.predict(queryNeg);

  assert.strictEqual(resultNeg.predictedLabel, 'Negative');
});
