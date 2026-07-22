import fs from 'node:fs';
import path from 'node:path';

const DATA_DIR = path.resolve(process.cwd(), 'data');

if (!fs.existsSync(DATA_DIR)) {
  fs.mkdirSync(DATA_DIR, { recursive: true });
}

/**
 * Dataset mappings for HuggingFace Datasets Server API.
 */
const DATASET_SOURCES = {
  sst2: {
    name: 'SST-2 (Stanford Sentiment Treebank)',
    hfDataset: 'stanfordnlp/sst2',
    split: 'validation', // 872 items in validation split
    mapRow: (row, idx) => ({
      id: `sst2_${idx}`,
      text: row.sentence.trim(),
      label: row.label === 1 ? 'Positive' : 'Negative',
    }),
    labels: ['Positive', 'Negative'],
  },
  ag_news: {
    name: 'AG News Corpus',
    hfDataset: 'fancyzhx/ag_news',
    split: 'test', // 7,600 items in test split
    mapRow: (row, idx) => {
      const labelNames = ['World', 'Sports', 'Business', 'Sci/Tech'];
      return {
        id: `ag_${idx}`,
        text: row.text.replace(/\\b/g, ' ').trim(),
        label: labelNames[row.label] || 'World',
      };
    },
    labels: ['World', 'Sports', 'Business', 'Sci/Tech'],
  },
  emotion: {
    name: 'Emotion Classification (SetFit/emotion)',
    hfDataset: 'SetFit/emotion',
    split: 'validation', // 2,000 items in validation split
    mapRow: (row, idx) => ({
      id: `emo_${idx}`,
      text: row.text.trim(),
      label: row.label_text || 'sadness',
    }),
    labels: ['sadness', 'joy', 'love', 'anger', 'fear', 'surprise'],
  },
  banking77: {
    name: 'Banking77 Customer Intent',
    hfDataset: 'mteb/banking77',
    split: 'test', // 3,076 items in test split
    mapRow: (row, idx) => ({
      id: `bank_${idx}`,
      text: row.text.trim(),
      label: row.label_text || 'card_arrival',
    }),
    labels: [], // Dynamically populated from labels in dataset
  },
};

/**
 * Fetches dataset rows from HuggingFace API with automatic pagination and local disk caching.
 * @param {string} datasetKey
 * @param {number|'all'} [limit='all'] - Number of items to fetch, or 'all' for complete split
 */
export async function fetchDataset(datasetKey, limit = 'all') {
  const source = DATASET_SOURCES[datasetKey];
  if (!source) {
    throw new Error(`Unknown dataset key: ${datasetKey}. Available: ${Object.keys(DATASET_SOURCES).join(', ')}`);
  }

  const limitTag = limit === 'all' || limit === 0 ? 'full' : String(limit);
  const filePath = path.join(DATA_DIR, `${datasetKey}_${limitTag}.json`);

  // Return local cached dataset file if available
  if (fs.existsSync(filePath)) {
    try {
      const content = fs.readFileSync(filePath, 'utf-8');
      const parsed = JSON.parse(content);
      if (parsed.items && (limit === 'all' || parsed.items.length >= limit)) {
        console.log(`📦 Loaded ${parsed.items.length} items from local file data/${datasetKey}_${limitTag}.json`);
        return parsed;
      }
    } catch (e) {
      // Re-fetch if cache corrupt
    }
  }

  console.log(`📡 Fetching ${limitTag === 'full' ? 'FULL dataset' : limit + ' items'} for '${source.name}' (${source.split} split) from HuggingFace API...`);

  const pageSize = 100;
  const allItems = [];
  const uniqueLabelsSet = new Set();
  let offset = 0;
  let totalRows = Infinity;

  while (offset < totalRows) {
    if (limit !== 'all' && limit > 0 && offset >= limit) break;

    const fetchLen = limit === 'all' || limit === 0 ? pageSize : Math.min(pageSize, limit - offset);
    const url = `https://datasets-server.huggingface.co/rows?dataset=${source.hfDataset}&config=default&split=${source.split}&offset=${offset}&length=${fetchLen}`;

    const response = await fetch(url);
    if (!response.ok) {
      console.warn(`\nWarning: Stopped downloading at offset ${offset}. Status: ${response.status}`);
      break;
    }
    const data = await response.json();
    if (data.num_rows_total) {
      totalRows = data.num_rows_total;
    }

    if (!data.rows || data.rows.length === 0) break;

    data.rows.forEach((r, idx) => {
      const mapped = source.mapRow(r.row, offset + idx);
      allItems.push(mapped);
      uniqueLabelsSet.add(mapped.label);
    });

    offset += data.rows.length;
    process.stdout.write(`  Downloaded ${allItems.length}${totalRows < Infinity ? '/' + totalRows : ''} items...\r`);
  }

  console.log(`\n✔ Downloaded complete split: ${allItems.length} total dataset items.`);

  const labels = source.labels && source.labels.length > 0 ? source.labels : Array.from(uniqueLabelsSet);

  const datasetObj = {
    id: datasetKey,
    name: source.name,
    source: `HuggingFace Dataset (${source.hfDataset}, ${source.split} split)`,
    description: `Open benchmark dataset containing ${allItems.length} samples across ${labels.length} class labels.`,
    labels,
    items: allItems,
  };

  fs.writeFileSync(filePath, JSON.stringify(datasetObj, null, 2), 'utf-8');
  return datasetObj;
}

// CLI Execution if called directly
if (process.argv[1] && process.argv[1].endsWith('fetcher.js')) {
  const key = process.argv[2] || 'sst2';
  const limit = process.argv[3] === 'all' ? 'all' : (parseInt(process.argv[3], 10) || 'all');
  fetchDataset(key, limit)
    .then(() => console.log('Dataset fetch complete!'))
    .catch((err) => console.error('Fetch error:', err.message));
}
