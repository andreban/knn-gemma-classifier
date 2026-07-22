/**
 * Main module exports for EmbeddingGemma kNN Classifier library.
 */
export { KNNClassifier } from './knn.js';
export { embeddingService, EmbeddingService } from './embeddings.js';
export { getDataset, AVAILABLE_DATASETS } from './datasets.js';
export { fetchDataset } from './fetcher.js';
export * from './utils/vectorMath.js';
export * from './utils/metrics.js';
