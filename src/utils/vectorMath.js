/**
 * Vector Mathematics utilities for kNN classification and EmbeddingGemma processing.
 */

/**
 * Calculates dot product of two equal-length vectors.
 * @param {number[]} vecA
 * @param {number[]} vecB
 * @returns {number}
 */
export function dotProduct(vecA, vecB) {
  if (vecA.length !== vecB.length) {
    throw new Error(`Vector dimension mismatch: ${vecA.length} vs ${vecB.length}`);
  }
  let sum = 0;
  for (let i = 0; i < vecA.length; i++) {
    sum += vecA[i] * vecB[i];
  }
  return sum;
}

/**
 * Calculates vector magnitude (L2 norm).
 * @param {number[]} vec
 * @returns {number}
 */
export function magnitude(vec) {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) {
    sumSq += vec[i] * vec[i];
  }
  return Math.sqrt(sumSq);
}

/**
 * Normalizes vector to unit length (L2 norm = 1).
 * @param {number[]} vec
 * @returns {number[]}
 */
export function normalizeVector(vec) {
  const mag = magnitude(vec);
  if (mag === 0) return vec.slice();
  return vec.map((val) => val / mag);
}

/**
 * Cosine similarity between two vectors (-1 to 1).
 * @param {number[]} vecA
 * @param {number[]} vecB
 * @returns {number}
 */
export function cosineSimilarity(vecA, vecB) {
  const magA = magnitude(vecA);
  const magB = magnitude(vecB);
  if (magA === 0 || magB === 0) return 0;
  return dotProduct(vecA, vecB) / (magA * magB);
}

/**
 * Cosine distance (0 to 2, where 0 means identical).
 * @param {number[]} vecA
 * @param {number[]} vecB
 * @returns {number}
 */
export function cosineDistance(vecA, vecB) {
  return 1 - cosineSimilarity(vecA, vecB);
}

/**
 * Euclidean distance between two vectors.
 * @param {number[]} vecA
 * @param {number[]} vecB
 * @returns {number}
 */
export function euclideanDistance(vecA, vecB) {
  if (vecA.length !== vecB.length) {
    throw new Error(`Vector dimension mismatch: ${vecA.length} vs ${vecB.length}`);
  }
  let sumSq = 0;
  for (let i = 0; i < vecA.length; i++) {
    const diff = vecA[i] - vecB[i];
    sumSq += diff * diff;
  }
  return Math.sqrt(sumSq);
}

/**
 * Manhattan (L1) distance between two vectors.
 * @param {number[]} vecA
 * @param {number[]} vecB
 * @returns {number}
 */
export function manhattanDistance(vecA, vecB) {
  if (vecA.length !== vecB.length) {
    throw new Error(`Vector dimension mismatch: ${vecA.length} vs ${vecB.length}`);
  }
  let sum = 0;
  for (let i = 0; i < vecA.length; i++) {
    sum += Math.abs(vecA[i] - vecB[i]);
  }
  return sum;
}

/**
 * Truncates vector to target dimension (Matryoshka representation learning support)
 * and optionally re-normalizes.
 * @param {number[]} vec
 * @param {number} targetDim
 * @param {boolean} normalize
 * @returns {number[]}
 */
export function truncateDimension(vec, targetDim, normalize = true) {
  if (!targetDim || targetDim >= vec.length) {
    return normalize ? normalizeVector(vec) : vec.slice();
  }
  const truncated = vec.slice(0, targetDim);
  return normalize ? normalizeVector(truncated) : truncated;
}

/**
 * Computes distance between two vectors given metric name.
 * @param {number[]} vecA
 * @param {number[]} vecB
 * @param {'cosine'|'euclidean'|'manhattan'} metric
 * @returns {number}
 */
export function calculateDistance(vecA, vecB, metric = 'cosine') {
  switch (metric.toLowerCase()) {
    case 'cosine':
      return cosineDistance(vecA, vecB);
    case 'euclidean':
      return euclideanDistance(vecA, vecB);
    case 'manhattan':
      return manhattanDistance(vecA, vecB);
    default:
      throw new Error(`Unsupported distance metric: ${metric}`);
  }
}

/**
 * Simple 2D projection via Principal Component Analysis (PCA) for visual scatter plot.
 * Reduces an array of N-dimensional vectors to 2D [x, y] normalized points (-1 to 1 range).
 * @param {number[][]} vectors
 * @returns {{x: number, y: number}[]}
 */
export function reduceTo2D(vectors) {
  if (!vectors || vectors.length === 0) return [];
  const numVectors = vectors.length;
  const dim = vectors[0].length;

  if (numVectors === 1) {
    return [{ x: 0, y: 0 }];
  }

  // 1. Compute Mean Vector
  const mean = new Array(dim).fill(0);
  for (let i = 0; i < numVectors; i++) {
    for (let d = 0; d < dim; d++) {
      mean[d] += vectors[i][d];
    }
  }
  for (let d = 0; d < dim; d++) {
    mean[d] /= numVectors;
  }

  // 2. Center Data
  const centered = vectors.map((v) => v.map((val, d) => val - mean[d]));

  // 3. Approximate Top 2 Principal Components using Power Iteration
  function getTopEigenvector(data, numIter = 20, excludeVec = null) {
    let u = new Array(dim).fill(0).map(() => Math.random() - 0.5);
    u = normalizeVector(u);

    for (let iter = 0; iter < numIter; iter++) {
      // Orthogonalize against excludeVec if present
      if (excludeVec) {
        const proj = dotProduct(u, excludeVec);
        for (let d = 0; d < dim; d++) {
          u[d] -= proj * excludeVec[d];
        }
      }
      u = normalizeVector(u);

      // Covariance multiplication: v = X^T * X * u
      const Xu = new Array(data.length).fill(0);
      for (let i = 0; i < data.length; i++) {
        Xu[i] = dotProduct(data[i], u);
      }

      const v = new Array(dim).fill(0);
      for (let i = 0; i < data.length; i++) {
        for (let d = 0; d < dim; d++) {
          v[d] += data[i][d] * Xu[i];
        }
      }

      const mag = magnitude(v);
      if (mag === 0) break;
      u = v.map((val) => val / mag);
    }
    return u;
  }

  const pc1 = getTopEigenvector(centered, 25, null);
  const pc2 = getTopEigenvector(centered, 25, pc1);

  // 4. Project centered data onto PC1 and PC2
  const points = centered.map((v) => ({
    x: dotProduct(v, pc1),
    y: dotProduct(v, pc2),
  }));

  // Normalize points to fit nicely in [-1, 1] bounding box
  let maxDist = 0;
  points.forEach((p) => {
    const dist = Math.sqrt(p.x * p.x + p.y * p.y);
    if (dist > maxDist) maxDist = dist;
  });

  const scale = maxDist > 0 ? 1 / maxDist : 1;

  return points.map((p) => ({
    x: parseFloat((p.x * scale).toFixed(4)),
    y: parseFloat((p.y * scale).toFixed(4)),
  }));
}
