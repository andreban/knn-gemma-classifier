import fs from 'node:fs';
import path from 'node:path';
import { embeddingService } from './embeddings.js';
import { KNNClassifier } from './knn.js';
import { getDataset } from './datasets.js';
import { trainTestSplit, evaluatePredictions } from './utils/metrics.js';
import { loadCache, saveCache } from './utils/cache.js';

// ANSI Color formatting
const colors = {
  reset: '\x1b[0m',
  bold: '\x1b[1m',
  dim: '\x1b[2m',
  green: '\x1b[32m',
  yellow: '\x1b[33m',
  blue: '\x1b[34m',
  magenta: '\x1b[35m',
  cyan: '\x1b[36m',
  red: '\x1b[31m',
  bgBlue: '\x1b[44m',
};

async function runBenchmark() {
  console.log(`\n${colors.bold}${colors.cyan}===============================================================${colors.reset}`);
  console.log(`${colors.bold}${colors.cyan} 📊 EmbeddingGemma kNN Benchmark: Train/Test Evaluation Pipeline ${colors.reset}`);
  console.log(`${colors.bold}${colors.cyan}===============================================================${colors.reset}\n`);

  // 1. Parse Command Line Options
  const args = parseArgs(process.argv.slice(2));
  const datasetKey = args.dataset || 'sst2';
  const limit = args.limit || 500;
  const trainRatio = args.ratio || 0.8;
  const k = args.k || 3;
  const metric = args.metric || 'cosine';
  const matryoshkaDim = args.dim || 768;
  const weighting = args.weighting || 'distance';

  // Dynamically download/load dataset with requested sample limit
  const dataset = await getDataset(datasetKey, limit);

  console.log(`${colors.bold}Dataset:${colors.reset}       ${colors.yellow}${dataset.name}${colors.reset} (${dataset.source})`);
  console.log(`${colors.bold}Total Items:${colors.reset}   ${dataset.items.length}`);
  console.log(`${colors.bold}Parameters:${colors.reset}    k=${k}, metric=${metric}, dim=${matryoshkaDim}d, weighting=${weighting}\n`);

  // 2. Initialize Embedding Model & Load Cache
  process.stdout.write(`${colors.dim}Initializing EmbeddingGemma model...${colors.reset}\r`);
  await embeddingService.initialize();
  process.stdout.write(`\r${colors.green}✔ Embedding engine ready!${colors.reset}\n\n`);

  const cache = loadCache();
  let cacheHits = 0;

  async function getOrComputeEmbedding(text) {
    const cacheKey = `${embeddingService.modelName}_${text}`;
    if (cache[cacheKey]) {
      cacheHits++;
      return cache[cacheKey];
    }
    const res = await embeddingService.embed(text);
    cache[cacheKey] = res.embedding;
    return res.embedding;
  }

  // 3. Train / Test Split
  const { train: trainItems, test: testItems } = trainTestSplit(dataset.items, trainRatio, 42);

  console.log(`---------------------------------------------------------------`);
  console.log(`🔪 ${colors.bold}Dataset Split:${colors.reset}`);
  console.log(`   • ${colors.green}Training Set:${colors.reset} ${trainItems.length} items (${(trainRatio * 100).toFixed(0)}%)`);
  console.log(`   • ${colors.magenta}Testing Set:${colors.reset}  ${testItems.length} items (${((1 - trainRatio) * 100).toFixed(0)}%)`);
  console.log(`---------------------------------------------------------------\n`);

  // 4. Create and store embeddings for Training Set
  console.log(`🧠 ${colors.bold}Step 1: Generating & storing embeddings for Training Set...${colors.reset}`);
  const classifier = new KNNClassifier({ k, metric, weighting, matryoshkaDim });

  const trainSamples = [];
  for (let i = 0; i < trainItems.length; i++) {
    const item = trainItems[i];
    process.stdout.write(`  Embedding training items: ${i + 1}/${trainItems.length}\r`);
    const rawEmbedding = await getOrComputeEmbedding(item.text);
    trainSamples.push({
      id: item.id,
      text: item.text,
      label: item.label,
      rawEmbedding,
    });
  }

  classifier.setSamples(trainSamples);
  console.log(`\n${colors.green}✔ Stored ${trainSamples.length} training vectors in kNN index.${colors.reset}\n`);

  // 5. Run kNN predictions on Test Set
  console.log(`🔍 ${colors.bold}Step 2: Evaluating kNN predictions on Test Set items...${colors.reset}`);
  const predictions = [];

  for (let i = 0; i < testItems.length; i++) {
    const testItem = testItems[i];
    process.stdout.write(`  Evaluating test items: ${i + 1}/${testItems.length}\r`);
    const targetEmbedding = await getOrComputeEmbedding(testItem.text);
    const result = classifier.predict(targetEmbedding, { k, metric, weighting, matryoshkaDim });

    predictions.push({
      id: testItem.id,
      text: testItem.text,
      trueLabel: testItem.label,
      predictedLabel: result.predictedLabel,
      confidence: result.confidencePercentage,
      neighbors: result.neighbors,
    });
  }

  // Save updated embedding cache
  saveCache(cache);

  // 6. Compute Evaluation Metrics & Confusion Matrix
  const evalResults = evaluatePredictions(predictions, dataset.labels);

  // 7. Output Terminal Report
  console.log(`\n\n===============================================================`);
  console.log(`🎯 ${colors.bold}${colors.cyan}BENCHMARK RESULTS REPORT${colors.reset}`);
  console.log(`===============================================================`);
  console.log(`${colors.bold}Accuracy:${colors.reset}              ${colors.green}${colors.bold}${evalResults.accuracyPercentage}%${colors.reset} (${evalResults.correctCount}/${evalResults.total} correct)`);
  console.log(`${colors.bold}Macro F1-Score:${colors.reset}        ${colors.yellow}${evalResults.macroF1}${colors.reset}`);
  console.log(`${colors.dim}Embedding Cache Hits:${colors.reset}  ${cacheHits}/${trainItems.length + testItems.length}`);

  // Per-class metrics table
  console.log(`\n${colors.bold}Per-Class Metrics:${colors.reset}`);
  console.log(`  ${'Class Label'.padEnd(20)} | ${'Precision'.padStart(10)} | ${'Recall'.padStart(10)} | ${'F1-Score'.padStart(10)}`);
  console.log(`  ---------------------+------------+------------+-----------`);
  Object.keys(evalResults.classMetrics).forEach((lbl) => {
    const m = evalResults.classMetrics[lbl];
    console.log(`  ${lbl.padEnd(20)} | ${m.precision.toFixed(4).padStart(10)} | ${m.recall.toFixed(4).padStart(10)} | ${m.f1Score.toFixed(4).padStart(10)}`);
  });

  // Confusion Matrix
  console.log(`\n${colors.bold}Confusion Matrix:${colors.reset} (Rows: True, Columns: Predicted)`);
  const colHeader = dataset.labels.map((l) => l.substring(0, 10).padStart(10)).join(' ');
  console.log(`  ${''.padEnd(16)} ${colHeader}`);
  dataset.labels.forEach((rowLabel) => {
    const rowVals = dataset.labels.map((colLabel) => {
      const val = evalResults.matrix[rowLabel][colLabel] || 0;
      return String(val).padStart(10);
    }).join(' ');
    console.log(`  ${rowLabel.padEnd(16)} ${rowVals}`);
  });

  // 8. Write Detailed Markdown Artifact Report File
  generateMarkdownReport(dataset, evalResults, { trainCount: trainItems.length, testCount: testItems.length, k, metric, matryoshkaDim, weighting });

  console.log(`\n===============================================================\n`);
}

function generateMarkdownReport(dataset, evalResults, params) {
  const reportPath = path.resolve(process.cwd(), 'benchmark_report.md');

  const matrixHeader = dataset.labels.map((l) => `\`${l}\``).join(' | ');
  const matrixDivider = dataset.labels.map(() => '---').join(' | ');
  const matrixRows = dataset.labels.map((rowLabel) => {
    const vals = dataset.labels.map((colLabel) => evalResults.matrix[rowLabel][colLabel] || 0).join(' | ');
    return `| **\`${rowLabel}\`** | ${vals} |`;
  }).join('\n');

  const classRows = Object.keys(evalResults.classMetrics).map((lbl) => {
    const m = evalResults.classMetrics[lbl];
    return `| **\`${lbl}\`** | ${(m.precision * 100).toFixed(2)}% | ${(m.recall * 100).toFixed(2)}% | ${m.f1Score} | ${m.tp} | ${m.fp} | ${m.fn} |`;
  }).join('\n');

  const misclassifiedRows = evalResults.misclassified.slice(0, 15).map((m, idx) => {
    return `| ${idx + 1} | "${m.text.replace(/\|/g, '\\|')}" | \`${m.trueLabel}\` | \`${m.predictedLabel}\` | ${m.confidence}% |`;
  }).join('\n');

  const markdown = `# 📊 EmbeddingGemma kNN Benchmark Report

## 📝 Experiment Overview

- **Dataset**: **${dataset.name}** (\`${dataset.source}\`)
- **Total Dataset Size**: **${dataset.items.length}** items
- **Training Set Size**: **${params.trainCount}** items
- **Test Set Size**: **${params.testCount}** items
- **Model Engine**: **EmbeddingGemma 300M ONNX** (\`onnx-community/embeddinggemma-300m-ONNX\`)
- **Classifier Parameters**:
  - **$k$ Nearest Neighbors**: \`${params.k}\`
  - **Distance Metric**: \`${params.metric}\`
  - **Matryoshka Dimension**: \`${params.matryoshkaDim}d\`
  - **Distance Weighting**: \`${params.weighting}\`

---

## 🎯 Overall Performance Summary

> [!NOTE]
> Evaluation results computed by indexing the **${params.trainCount}** training embedding vectors into the kNN classifier and testing on **${params.testCount}** unseen test samples.

| Metric | Score |
| :--- | :--- |
| **Accuracy** | **${evalResults.accuracyPercentage}%** (${evalResults.correctCount} / ${evalResults.total}) |
| **Macro F1-Score** | **${evalResults.macroF1}** |

---

## 📈 Per-Class Performance Metrics

| Class Label | Precision | Recall | F1-Score | True Positives | False Positives | False Negatives |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
${classRows}

---

## 🔲 Confusion Matrix

*Rows represent True Labels; Columns represent Predicted Labels.*

| True \\ Predicted | ${matrixHeader} |
| :--- | ${matrixDivider} |
${matrixRows}

---

## ⚠️ Sample Misclassifications Analysis

${evalResults.misclassified.length > 0 ? `
| # | Test Prompt Text | True Label | Predicted Label | Confidence |
| :-: | :--- | :---: | :---: | :---: |
${misclassifiedRows}
` : '*No misclassifications detected! 100% accuracy achieved.*'}

---
*Report generated automatically by EmbeddingGemma kNN Classifier benchmark pipeline.*
`;

  fs.writeFileSync(reportPath, markdown, 'utf-8');
  console.log(`\n📄 ${colors.bold}${colors.green}Benchmark report saved to:${colors.reset} benchmark_report.md`);
}

function parseArgs(args) {
  const result = { dataset: 'sst2', limit: 'all', ratio: 0.8, k: 3, metric: 'cosine', dim: 768, weighting: 'distance' };
  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if (arg === '--dataset' && args[i + 1]) result.dataset = args[++i];
    else if (arg === '--limit' && args[i + 1]) {
      const val = args[++i];
      result.limit = val === 'all' || val === '0' ? 'all' : parseInt(val, 10);
    }
    else if (arg === '--ratio' && args[i + 1]) result.ratio = parseFloat(args[++i]);
    else if (arg === '--k' && args[i + 1]) result.k = parseInt(args[++i], 10);
    else if (arg === '--metric' && args[i + 1]) result.metric = args[++i];
    else if (arg === '--dim' && args[i + 1]) result.dim = parseInt(args[++i], 10);
  }
  return result;
}

runBenchmark().catch((err) => {
  console.error('Benchmark Error:', err);
  process.exit(1);
});
