# kNN Text Classifier CLI & Library using EmbeddingGemma

A lightweight Node.js CLI tool and library for text classification using **EmbeddingGemma** (Google's 308M parameter multilingual text embedding model) and a flexible **k-Nearest Neighbors (kNN)** classification engine.

---

## 🌟 Key Features

- **EmbeddingGemma Integration**: Powered by Hugging Face `@huggingface/transformers` (`onnx-community/embeddinggemma-300m-ONNX`) with an instant fallback vectorizer.
- **Multiple Distance Metrics**: Supports Cosine Distance, Euclidean Distance, and Manhattan (L1) Distance.
- **Matryoshka Representation Learning (MRL)**: Vector dimension truncation (128d, 256d, 512d, 768d) to demonstrate performance vs speed trade-offs.
- **Flexible Voting Schemes**: Uniform (1-vote per neighbor) or inverse-distance weighted voting.
- **Command Line Interface (CLI)**: Run single classifications directly from terminal arguments or interactively in REPL mode.
- **Fully Tested**: Built-in unit test suite for vector math and kNN decision logic using Node.js native test runner.

---

## 📁 Project Structure

```
knn-gemma-classifier/
├── package.json               # Node.js manifest with CLI binary entry
├── README.md                  # Project documentation
├── .env.example               # Environment variables template
├── src/
│   ├── index.js               # Main library exports
│   ├── cli.js                 # Command Line Interface (CLI & REPL)
│   ├── knn.js                 # kNN Classifier implementation
│   ├── embeddings.js          # EmbeddingGemma service
│   ├── datasets.js            # Preset benchmark datasets
│   └── utils/
│       └── vectorMath.js      # Cosine, Euclidean, Manhattan, & vector math
└── tests/
    └── knn.test.js            # Unit test suite
```

---

## 🚀 Getting Started

### 1. Installation

Ensure Node.js v18+ is installed. Install dependencies:

```bash
npm install
```

### 2. Run Unit Tests

Verify vector mathematics and kNN classifier logic:

```bash
npm test
```

### 3. Usage via CLI

- **Classify Text via Arguments**:
  ```bash
  npm run cli -- "This product is fantastic and exceeds my expectations!"
  ```

- **Pass Custom Options (Dataset, k, Metric, Dimension)**:
  ```bash
  npm run cli -- --dataset intent --k 5 --metric cosine --dim 256 --text "Server error 500 when saving project"
  ```

- **Interactive REPL Mode**:
  ```bash
  npm run cli
  ```

---

## 💻 Usage as a Node.js Library

You can also import and use the kNN Classifier in your own JavaScript/TypeScript projects:

```javascript
import { KNNClassifier, embeddingService } from 'knn-gemma-classifier';

// 1. Initialize Classifier
const knn = new KNNClassifier({
  k: 3,
  metric: 'cosine',
  weighting: 'distance',
  matryoshkaDim: 768,
});

// 2. Add Training Samples
const sample1 = await embeddingService.embed('Great product, highly recommend!');
knn.addSample({
  id: '1',
  text: 'Great product, highly recommend!',
  label: 'Positive',
  rawEmbedding: sample1.embedding,
});

// 3. Classify Target Text
const query = await embeddingService.embed('Awesome experience!');
const prediction = knn.predict(query.embedding);

console.log('Predicted Label:', prediction.predictedLabel);
console.log('Confidence:', prediction.confidencePercentage + '%');
```

---

## 📄 License

MIT
