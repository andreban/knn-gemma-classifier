import fs from 'node:fs';
import path from 'node:path';

const CACHE_DIR = path.resolve(process.cwd(), '.cache');
const CACHE_FILE = path.join(CACHE_DIR, 'embeddings.json');

/**
 * Loads embedding cache from disk.
 * @returns {Record<string, number[]>}
 */
export function loadCache() {
  try {
    if (!fs.existsSync(CACHE_DIR)) {
      fs.mkdirSync(CACHE_DIR, { recursive: true });
    }
    if (fs.existsSync(CACHE_FILE)) {
      const data = fs.readFileSync(CACHE_FILE, 'utf-8');
      return JSON.parse(data);
    }
  } catch (err) {
    console.warn(`[Cache] Warning reading cache file:`, err.message);
  }
  return {};
}

/**
 * Saves embedding cache to disk.
 * @param {Record<string, number[]>} cache
 */
export function saveCache(cache) {
  try {
    if (!fs.existsSync(CACHE_DIR)) {
      fs.mkdirSync(CACHE_DIR, { recursive: true });
    }
    fs.writeFileSync(CACHE_FILE, JSON.stringify(cache, null, 2), 'utf-8');
  } catch (err) {
    console.warn(`[Cache] Warning writing cache file:`, err.message);
  }
}
