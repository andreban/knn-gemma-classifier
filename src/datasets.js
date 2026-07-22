import { fetchDataset } from './fetcher.js';

/**
 * Registry of available open benchmark datasets.
 */
export const AVAILABLE_DATASETS = {
  sst2: {
    id: 'sst2',
    name: 'SST-2 (Stanford Sentiment Treebank)',
    source: 'HuggingFace (stanfordnlp/sst2)',
    description: 'Binary sentiment classification on movie review phrases from the SST-2 dataset.',
  },
  ag_news: {
    id: 'ag_news',
    name: 'AG News Corpus',
    source: 'HuggingFace (fancyzhx/ag_news)',
    description: 'Topic classification into World, Sports, Business, and Sci/Tech.',
  },
  emotion: {
    id: 'emotion',
    name: 'Emotion Classification (SetFit/emotion)',
    source: 'HuggingFace (SetFit/emotion)',
    description: 'Fine-grained emotion classification into sadness, joy, love, anger, fear, and surprise.',
  },
  banking77: {
    id: 'banking77',
    name: 'Banking77 Customer Intent',
    source: 'HuggingFace (mteb/banking77)',
    description: 'Fine-grained customer intent classification across 77 domain-specific banking classes.',
  },
};

/**
 * Dynamically loads/downloads dataset items using dataset fetcher.
 * @param {string} datasetId - Dataset key (e.g. 'sst2', 'ag_news', 'emotion', 'banking77')
 * @param {number|'all'} [sampleLimit='all'] - Number of rows to load/download, or 'all' for full split
 * @returns {Promise<{id: string, name: string, description: string, labels: string[], items: Array<{id: string, text: string, label: string}>}>}
 */
export async function getDataset(datasetId = 'sst2', sampleLimit = 'all') {
  const key = AVAILABLE_DATASETS[datasetId] ? datasetId : 'sst2';
  return await fetchDataset(key, sampleLimit);
}
