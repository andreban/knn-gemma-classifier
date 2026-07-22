import {
  calculateDistance,
  truncateDimension,
  reduceTo2D,
} from './utils/vectorMath.js';

/**
 * k-Nearest Neighbors (kNN) Classifier with EmbeddingGemma support.
 */
export class KNNClassifier {
  /**
   * @param {Object} config
   * @param {number} [config.k=3]
   * @param {'cosine'|'euclidean'|'manhattan'} [config.metric='cosine']
   * @param {'uniform'|'distance'} [config.weighting='distance']
   * @param {number} [config.matryoshkaDim=768]
   */
  constructor(config = {}) {
    this.k = config.k || 3;
    this.metric = config.metric || 'cosine';
    this.weighting = config.weighting || 'distance';
    this.matryoshkaDim = config.matryoshkaDim || 768;
    this.samples = []; // Array of { id, text, label, rawEmbedding }
  }

  /**
   * Updates classifier runtime configuration.
   * @param {Object} newConfig
   */
  configure(newConfig = {}) {
    if (newConfig.k !== undefined) this.k = Math.max(1, parseInt(newConfig.k, 10));
    if (newConfig.metric !== undefined) this.metric = newConfig.metric;
    if (newConfig.weighting !== undefined) this.weighting = newConfig.weighting;
    if (newConfig.matryoshkaDim !== undefined) {
      this.matryoshkaDim = parseInt(newConfig.matryoshkaDim, 10);
    }
  }

  /**
   * Adds a single sample to training dataset.
   * @param {Object} sample
   * @param {string} sample.id
   * @param {string} sample.text
   * @param {string} sample.label
   * @param {number[]} sample.rawEmbedding
   */
  addSample({ id, text, label, rawEmbedding }) {
    if (!id || !text || !label || !Array.isArray(rawEmbedding)) {
      throw new Error('Invalid sample format. Requires id, text, label, and rawEmbedding.');
    }
    this.samples.push({
      id: String(id),
      text,
      label,
      rawEmbedding,
    });
  }

  /**
   * Sets or replaces the dataset samples.
   * @param {Array<{id: string, text: string, label: string, rawEmbedding: number[]}>} samples
   */
  setSamples(samples) {
    this.samples = [];
    samples.forEach((s) => this.addSample(s));
  }

  /**
   * Clears all samples.
   */
  clearSamples() {
    this.samples = [];
  }

  /**
   * Returns list of unique labels present in dataset.
   * @returns {string[]}
   */
  getUniqueLabels() {
    return Array.from(new Set(this.samples.map((s) => s.label)));
  }

  /**
   * Predicts class label for target embedding using current kNN settings.
   * @param {number[]} targetEmbedding - Full raw embedding vector
   * @param {Object} [overrideOptions] - Optional per-query parameter overrides
   * @returns {Object} Prediction details & top-k breakdown
   */
  predict(targetEmbedding, overrideOptions = {}) {
    if (this.samples.length === 0) {
      throw new Error('Cannot run prediction on an empty dataset.');
    }

    const k = overrideOptions.k !== undefined ? Math.max(1, parseInt(overrideOptions.k, 10)) : this.k;
    const metric = overrideOptions.metric || this.metric;
    const weighting = overrideOptions.weighting || this.weighting;
    const targetDim = overrideOptions.matryoshkaDim || this.matryoshkaDim;

    const actualK = Math.min(k, this.samples.length);

    // 1. Truncate target embedding according to Matryoshka dimension
    const processedTargetVec = truncateDimension(targetEmbedding, targetDim, true);

    // 2. Compute distance from target to all dataset samples
    const scoredSamples = this.samples.map((sample) => {
      const sampleVec = truncateDimension(sample.rawEmbedding, targetDim, true);
      const dist = calculateDistance(processedTargetVec, sampleVec, metric);
      
      // Calculate similarity score (0 to 1 for display)
      let similarity;
      if (metric === 'cosine') {
        similarity = Math.max(0, 1 - dist);
      } else {
        similarity = 1 / (1 + dist);
      }

      return {
        id: sample.id,
        text: sample.text,
        label: sample.label,
        distance: dist,
        similarity: parseFloat(similarity.toFixed(4)),
        truncatedEmbedding: sampleVec,
      };
    });

    // 3. Sort by distance ascending (nearest first)
    scoredSamples.sort((a, b) => a.distance - b.distance);

    // 4. Extract top-k nearest neighbors
    const nearestNeighbors = scoredSamples.slice(0, actualK);

    // 5. Aggregate votes / weights per class label
    const labelScores = {};
    const uniqueLabels = this.getUniqueLabels();
    uniqueLabels.forEach((label) => {
      labelScores[label] = 0;
    });

    let totalWeight = 0;
    const eps = 1e-6; // Small epsilon to avoid division by zero

    nearestNeighbors.forEach((neighbor) => {
      let weight = 1;
      if (weighting === 'distance') {
        // Inverse distance weighting
        weight = 1 / (neighbor.distance + eps);
      }
      labelScores[neighbor.label] = (labelScores[neighbor.label] || 0) + weight;
      totalWeight += weight;
    });

    // 6. Normalize vote scores into probabilities / confidence percentages
    const voteDistribution = {};
    let topLabel = null;
    let highestScore = -1;

    Object.keys(labelScores).forEach((label) => {
      const score = labelScores[label];
      const probability = totalWeight > 0 ? score / totalWeight : 0;
      voteDistribution[label] = {
        score: parseFloat(score.toFixed(4)),
        probability: parseFloat(probability.toFixed(4)),
        percentage: parseFloat((probability * 100).toFixed(2)),
      };

      if (score > highestScore) {
        highestScore = score;
        topLabel = label;
      }
    });

    // 7. Generate 2D PCA projection for dataset samples + target query
    const allVectors = [processedTargetVec, ...this.samples.map(s => truncateDimension(s.rawEmbedding, targetDim, true))];
    const points2D = reduceTo2D(allVectors);

    const query2D = points2D[0];
    const sample2DPoints = this.samples.map((s, idx) => ({
      id: s.id,
      text: s.text,
      label: s.label,
      isNeighbor: nearestNeighbors.some((n) => n.id === s.id),
      x: points2D[idx + 1].x,
      y: points2D[idx + 1].y,
    }));

    return {
      predictedLabel: topLabel,
      confidence: voteDistribution[topLabel] ? voteDistribution[topLabel].probability : 0,
      confidencePercentage: voteDistribution[topLabel] ? voteDistribution[topLabel].percentage : 0,
      kUsed: actualK,
      metricUsed: metric,
      weightingUsed: weighting,
      dimensionUsed: targetDim,
      neighbors: nearestNeighbors.map((n, rank) => ({
        rank: rank + 1,
        id: n.id,
        text: n.text,
        label: n.label,
        distance: parseFloat(n.distance.toFixed(4)),
        similarity: n.similarity,
      })),
      voteDistribution,
      visualization: {
        query: query2D,
        points: sample2DPoints,
      },
    };
  }
}
