/**
 * Evaluation Metrics utilities for kNN classification benchmarks.
 */

/**
 * Calculates Accuracy, Per-Class Precision, Recall, F1-Score, and Confusion Matrix.
 * @param {Array<{id: string, trueLabel: string, predictedLabel: string}>} results
 * @param {string[]} labels
 */
export function evaluatePredictions(results, labels) {
  const total = results.length;
  let correctCount = 0;

  // Initialize Confusion Matrix: matrix[trueLabel][predictedLabel]
  const matrix = {};
  labels.forEach((l1) => {
    matrix[l1] = {};
    labels.forEach((l2) => {
      matrix[l1][l2] = 0;
    });
  });

  const misclassified = [];

  results.forEach((r) => {
    const isCorrect = r.trueLabel === r.predictedLabel;
    if (isCorrect) correctCount++;
    else misclassified.push(r);

    if (matrix[r.trueLabel] && matrix[r.trueLabel][r.predictedLabel] !== undefined) {
      matrix[r.trueLabel][r.predictedLabel]++;
    }
  });

  const accuracy = total > 0 ? correctCount / total : 0;

  // Per-class metrics
  const classMetrics = {};
  labels.forEach((label) => {
    let tp = 0; // True Positives
    let fp = 0; // False Positives
    let fn = 0; // False Negatives

    results.forEach((r) => {
      if (r.predictedLabel === label && r.trueLabel === label) tp++;
      else if (r.predictedLabel === label && r.trueLabel !== label) fp++;
      else if (r.predictedLabel !== label && r.trueLabel === label) fn++;
    });

    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

    classMetrics[label] = {
      tp,
      fp,
      fn,
      precision: parseFloat(precision.toFixed(4)),
      recall: parseFloat(recall.toFixed(4)),
      f1Score: parseFloat(f1.toFixed(4)),
    };
  });

  // Calculate Macro F1
  const f1Scores = Object.values(classMetrics).map((m) => m.f1Score);
  const macroF1 = f1Scores.length > 0 ? f1Scores.reduce((a, b) => a + b, 0) / f1Scores.length : 0;

  return {
    total,
    correctCount,
    accuracy: parseFloat(accuracy.toFixed(4)),
    accuracyPercentage: parseFloat((accuracy * 100).toFixed(2)),
    macroF1: parseFloat(macroF1.toFixed(4)),
    matrix,
    classMetrics,
    misclassified,
  };
}

/**
 * Splits an array into train and test sets given ratio (e.g. 0.8 for 80% train, 20% test).
 * @template T
 * @param {T[]} items
 * @param {number} trainRatio - Float between 0.1 and 0.9
 * @param {number} [seed=42] - Pseudo-random seed for reproducible split
 * @returns {{train: T[], test: T[]}}
 */
export function trainTestSplit(items, trainRatio = 0.75, seed = 42) {
  // Pseudo-random shuffle using LCG random seed
  function seededRandom(s) {
    let x = Math.sin(s++) * 10000;
    return x - Math.floor(x);
  }

  const shuffled = items.slice();
  let currentSeed = seed;

  for (let i = shuffled.length - 1; i > 0; i--) {
    const j = Math.floor(seededRandom(currentSeed++) * (i + 1));
    [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
  }

  const trainSize = Math.max(1, Math.floor(shuffled.length * trainRatio));
  return {
    train: shuffled.slice(0, trainSize),
    test: shuffled.slice(trainSize),
  };
}
