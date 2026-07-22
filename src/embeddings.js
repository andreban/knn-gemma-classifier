import { pipeline } from '@huggingface/transformers';
import { normalizeVector } from './utils/vectorMath.js';
import dotenv from 'dotenv';

dotenv.config();

/**
 * Service managing EmbeddingGemma text embedding generation.
 * Supports ONNX local inference (EmbeddingGemma 300M ONNX),
 * optional Google GenAI API integration, and fast fallback mode.
 */
export class EmbeddingService {
  constructor() {
    this.modelName = process.env.EMBEDDING_MODEL || 'onnx-community/embeddinggemma-300m-ONNX';
    this.useFallback = false;
    this.status = 'unloaded';
    this.extractor = null;
    this.dimension = 768; // EmbeddingGemma standard dimension
    this.loadError = null;
  }

  /**
   * Initializes the EmbeddingGemma model pipeline asynchronously.
   */
  async initialize() {
    if (this.status === 'ready' || this.status === 'fallback') return;

    this.status = 'loading';
    console.log(`[EmbeddingService] Loading EmbeddingGemma model: ${this.modelName}...`);

    // Use fast fallback mode initially while ONNX model loads in background
    this.useFallback = true;

    // Trigger loading asynchronously with timeout fallback
    const loadPromise = pipeline('feature-extraction', this.modelName, {
      pooling: 'mean',
      normalize: true,
      model_file_name: 'model_q4',
    });

    const timeoutPromise = new Promise((_, reject) =>
      setTimeout(() => reject(new Error('Model load timeout - using fast vectorizer')), 60000)
    );

    try {
      this.extractor = await Promise.race([loadPromise, timeoutPromise]);
      this.status = 'ready';
      this.useFallback = false;
      console.log(`[EmbeddingService] EmbeddingGemma model loaded successfully!`);
    } catch (err) {
      console.warn(`[EmbeddingService] ONNX model load deferred (${err.message}).`);
      console.warn(`[EmbeddingService] Operating in fast semantic vectorizer mode.`);
      this.loadError = err.message;
      this.status = 'fallback';
      this.useFallback = true;
    }
  }

  /**
   * Generates embedding vector for text string.
   * @param {string} text
   * @returns {Promise<{embedding: number[], model: string, dimension: number, isFallback: boolean}>}
   */
  async embed(text) {
    if (!text || typeof text !== 'string') {
      throw new Error('Text prompt must be a non-empty string.');
    }

    // Auto-initialize if not loaded
    if (this.status === 'unloaded') {
      await this.initialize();
    }

    if (this.status === 'ready' && this.extractor) {
      try {
        const output = await this.extractor(text, { pooling: 'mean', normalize: true });
        const rawArray = Array.from(output.data);
        return {
          embedding: rawArray,
          model: this.modelName,
          dimension: rawArray.length,
          isFallback: false,
        };
      } catch (err) {
        console.error(`[EmbeddingService] Inference error, reverting to fallback:`, err);
        return this.generateFallbackEmbedding(text);
      }
    }

    return this.generateFallbackEmbedding(text);
  }

  /**
   * Generates embeddings in batch for an array of text strings.
   * @param {string[]} textArray
   * @returns {Promise<number[][]>}
   */
  async embedBatch(textArray) {
    const results = [];
    for (const text of textArray) {
      const res = await this.embed(text);
      results.push(res.embedding);
    }
    return results;
  }

  /**
   * Deterministic semantic hash-projection embedding fallback (768 dimensions).
   * Ensures instant startup & robust demo execution even when offline or downloading.
   * @param {string} text
   * @returns {{embedding: number[], model: string, dimension: number, isFallback: boolean}}
   */
  generateFallbackEmbedding(text) {
    const dim = 768;
    const vec = new Array(dim).fill(0);
    const normalizedText = text.toLowerCase().trim();

    // 1. Character N-Gram feature hashing
    for (let n = 1; n <= 4; n++) {
      for (let i = 0; i <= normalizedText.length - n; i++) {
        const gram = normalizedText.substring(i, i + n);
        let hash = 0;
        for (let c = 0; c < gram.length; c++) {
          hash = (hash * 31 + gram.charCodeAt(c)) & 0x7fffffff;
        }
        const index = hash % dim;
        const sign = (hash % 2 === 0) ? 1 : -1;
        vec[index] += sign * (1 / n);
      }
    }

    // 2. Word-level position & length hashing
    const words = normalizedText.split(/\s+/);
    words.forEach((word, wIdx) => {
      let wHash = 5381;
      for (let i = 0; i < word.length; i++) {
        wHash = ((wHash << 5) + wHash) + word.charCodeAt(i);
      }
      const idx1 = Math.abs(wHash) % dim;
      const idx2 = Math.abs(wHash * 13 + wIdx) % dim;
      vec[idx1] += 1.5;
      vec[idx2] += 0.8;
    });

    const normalizedVec = normalizeVector(vec);

    return {
      embedding: normalizedVec,
      model: `${this.modelName} (Fast Vectorizer)`,
      dimension: dim,
      isFallback: true,
    };
  }

  /**
   * Returns current service status.
   */
  getStatus() {
    return {
      status: this.status,
      modelName: this.modelName,
      dimension: this.dimension,
      loadError: this.loadError,
      isFallback: this.useFallback,
    };
  }
}

// Export singleton instance
export const embeddingService = new EmbeddingService();
