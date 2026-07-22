import readline from 'node:readline';
import { embeddingService } from './embeddings.js';
import { KNNClassifier } from './knn.js';
import { getDataset, AVAILABLE_DATASETS } from './datasets.js';

// ANSI Color Codes for Terminal Output
const colors = {
  reset: '\x1b[0m',
  bold: '\x1b[1m',
  dim: '\x1b[2m',
  green: '\x1b[32m',
  yellow: '\x1b[33m',
  blue: '\x1b[34m',
  magenta: '\x1b[35m',
  cyan: '\x1b[36m',
  white: '\x1b[37m',
  bgBlue: '\x1b[44m',
};

async function runCli() {
  console.log(`\n${colors.bold}${colors.cyan}======================================================${colors.reset}`);
  console.log(`${colors.bold}${colors.cyan} 🤖 EmbeddingGemma kNN Classifier - Command Line Tool ${colors.reset}`);
  console.log(`${colors.bold}${colors.cyan}======================================================${colors.reset}\n`);

  // Parse Command Line Arguments
  const args = process.argv.slice(2);
  const parsedArgs = parseArgs(args);

  // Initialize Embedding Engine
  process.stdout.write(`${colors.dim}Initializing EmbeddingGemma engine...${colors.reset}\r`);
  await embeddingService.initialize();
  process.stdout.write(`\r${colors.green}✔ Embedding engine ready!${colors.reset}\n\n`);

  // Fetch / Load Dataset Dynamically
  const datasetKey = parsedArgs.dataset || 'sst2';
  const dataset = await getDataset(datasetKey, 100);

  console.log(`${colors.bold}Loading preset dataset:${colors.reset} ${colors.yellow}${dataset.name}${colors.reset} (${dataset.items.length} items)...`);

  const classifier = new KNNClassifier({
    k: parsedArgs.k || 3,
    metric: parsedArgs.metric || 'cosine',
    weighting: parsedArgs.weighting || 'distance',
    matryoshkaDim: parsedArgs.dim || 768,
  });

  // Embed dataset items
  const samples = [];
  for (const item of dataset.items) {
    const res = await embeddingService.embed(item.text);
    samples.push({
      id: item.id,
      text: item.text,
      label: item.label,
      rawEmbedding: res.embedding,
    });
  }
  classifier.setSamples(samples);

  console.log(`${colors.green}✔ Dataset loaded!${colors.reset}\n`);

  // If text argument was passed directly in command line (e.g. npm run cli -- "Great product")
  if (parsedArgs.text) {
    await classifyAndPrint(classifier, parsedArgs.text, parsedArgs);
    process.exit(0);
  }

  // Interactive REPL Mode
  startRepl(classifier, datasetKey);
}

function parseArgs(args) {
  const result = { text: null, k: 3, metric: 'cosine', dim: 768, weighting: 'distance', dataset: 'sst2' };
  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if (arg === '--k' && args[i + 1]) result.k = parseInt(args[++i], 10);
    else if (arg === '--metric' && args[i + 1]) result.metric = args[++i];
    else if (arg === '--dim' && args[i + 1]) result.dim = parseInt(args[++i], 10);
    else if (arg === '--dataset' && args[i + 1]) result.dataset = args[++i];
    else if (arg === '--text' && args[i + 1]) result.text = args[++i];
    else if (!arg.startsWith('--') && !result.text) result.text = arg;
  }
  return result;
}

async function classifyAndPrint(classifier, text, options = {}) {
  const embedRes = await embeddingService.embed(text);
  const result = classifier.predict(embedRes.embedding, options);

  console.log(`\n${colors.bold}${colors.bgBlue} INPUT TEXT ${colors.reset} "${text}"`);
  console.log(`------------------------------------------------------`);
  console.log(`${colors.bold}Predicted Class:${colors.reset}      ${colors.green}${colors.bold}${result.predictedLabel}${colors.reset}`);
  console.log(`${colors.bold}Confidence:${colors.reset}           ${colors.yellow}${result.confidencePercentage}%${colors.reset}`);
  console.log(`${colors.bold}Parameters Used:${colors.reset}      k=${result.kUsed}, metric=${result.metricUsed}, dim=${result.dimensionUsed}d`);

  console.log(`\n${colors.bold}Class Vote Probabilities:${colors.reset}`);
  Object.keys(result.voteDistribution).forEach((label) => {
    const dist = result.voteDistribution[label];
    const bar = '█'.repeat(Math.round(dist.percentage / 5));
    console.log(`  - ${label.padEnd(20)} ${dist.percentage.toFixed(1).padStart(5)}% [${colors.cyan}${bar}${colors.reset}]`);
  });

  console.log(`\n${colors.bold}Top ${result.kUsed} Nearest Neighbors:${colors.reset}`);
  result.neighbors.forEach((n) => {
    console.log(`  #${n.rank} [${colors.magenta}${n.label}${colors.reset}] (Distance: ${n.distance}, Similarity: ${(n.similarity * 100).toFixed(1)}%)`);
    console.log(`     "${colors.dim}${n.text}${colors.reset}"`);
  });
  console.log(`------------------------------------------------------\n`);
}

function startRepl(classifier, currentDatasetKey) {
  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
  });

  console.log(`${colors.bold}Interactive Commands:${colors.reset}`);
  console.log(`  • Type any sentence to classify it.`);
  console.log(`  • ${colors.cyan}:set k <num>${colors.reset}         (e.g., :set k 5)`);
  console.log(`  • ${colors.cyan}:set metric <type>${colors.reset}   (cosine | euclidean | manhattan)`);
  console.log(`  • ${colors.cyan}:set dim <num>${colors.reset}      (128 | 256 | 512 | 768)`);
  console.log(`  • ${colors.cyan}:dataset <name>${colors.reset}      (sst2 | ag_news | trec | sms_spam)`);
  console.log(`  • ${colors.cyan}:exit${colors.reset}               (Quit CLI)\n`);

  prompt();

  function prompt() {
    rl.question(`${colors.bold}${colors.green}kNN-gemma> ${colors.reset}`, async (input) => {
      const trimmed = input.trim();
      if (!trimmed) {
        prompt();
        return;
      }

      if (trimmed === ':exit' || trimmed === ':quit') {
        console.log('Goodbye!');
        rl.close();
        process.exit(0);
      }

      if (trimmed.startsWith(':set ')) {
        const [, param, val] = trimmed.split(' ');
        if (param === 'k') classifier.configure({ k: parseInt(val, 10) });
        else if (param === 'metric') classifier.configure({ metric: val });
        else if (param === 'dim') classifier.configure({ matryoshkaDim: parseInt(val, 10) });
        console.log(`${colors.green}Config updated:${colors.reset} ${param} = ${val}\n`);
        prompt();
        return;
      }

      if (trimmed.startsWith(':dataset ')) {
        const dsKey = trimmed.split(' ')[1];
        if (AVAILABLE_DATASETS[dsKey]) {
          console.log(`Loading dataset '${dsKey}'...`);
          const ds = await getDataset(dsKey, 100);
          const samples = [];
          for (const item of ds.items) {
            const res = await embeddingService.embed(item.text);
            samples.push({ id: item.id, text: item.text, label: item.label, rawEmbedding: res.embedding });
          }
          classifier.setSamples(samples);
          console.log(`${colors.green}Dataset updated to '${ds.name}'!${colors.reset}\n`);
        } else {
          console.log(`Unknown dataset '${dsKey}'. Available: ${Object.keys(AVAILABLE_DATASETS).join(', ')}\n`);
        }
        prompt();
        return;
      }

      // Treat as input text to classify
      try {
        await classifyAndPrint(classifier, trimmed);
      } catch (err) {
        console.error('Classification error:', err.message);
      }
      prompt();
    });
  }
}

runCli().catch((err) => {
  console.error('CLI Error:', err);
  process.exit(1);
});
