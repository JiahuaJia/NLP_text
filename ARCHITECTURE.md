# Architecture

## Data Flow

```
20 Newsgroups (18,846 docs)
        │
        ▼
  Sample 10,000 docs (random_state=42)
        │
        ▼
  Train/Test Split (80/20, stratified)
        │
        ├──────────────────────┐
        ▼                      ▼
   Part 1: Sparse           Part 2: Dense
   Features                 Embeddings
        │                      │
   CountVectorizer         SentenceTransformer
   TfidfVectorizer         (all-MiniLM-L6-v2)
        │                      │
        ▼                      ▼
   4 Classifiers           4 Classifiers
   (MNB, LR, SVM, RF)     (MNB, LR, SVM, RF)
        │                      │
        ▼                      ▼
   Accuracy, Macro-F1      Accuracy, Macro-F1
   Confusion Matrix        Confusion Matrix
                               │
                               ▼
                          Part 3: Clustering
                               │
                          KMeans (Elbow Method)
                               │
                          Top-Level Clusters
                               │
                          LLM Label Generation
                          (OpenAI gpt-4o-mini)
                               │
                          Sub-Clustering (2 largest)
                          3 sub-clusters each
                               │
                          2-Level Topic Tree
```

## Module Responsibilities

| Notebook | Responsibility |
|----------|---------------|
| `part1_classic_classification.ipynb` | BoW/TF-IDF vectorization, train 4 classifiers via sklearn Pipelines, evaluation metrics, confusion matrix |
| `part2_embedding_classification.ipynb` | SentenceTransformer encoding, train same 4 classifiers on dense vectors, comparison with Part 1 |
| `part3_topic_clustering.ipynb` | KMeans clustering with elbow method, LLM label generation via OpenAI API, sub-clustering, topic tree display |

## Key Design Decisions

- **Same random seed (42)** across all notebooks ensures identical data splits for fair comparison
- **`all-MiniLM-L6-v2`** chosen for embeddings: lightweight (80MB), fast, 384-dim output, good general-purpose quality
- **`gpt-4o-mini`** for label generation: cheap, fast, sufficient for generating short topic labels
- **MinMaxScaler for MNB on embeddings**: MultinomialNB requires non-negative features; embeddings contain negatives, so we scale to [0,1] and note the limitation
- **sklearn Pipeline** used in Part 1 to prevent data leakage (vectorizer fits only on training data)
- **Headers/footers/quotes removed** from 20 Newsgroups to force models to learn from content, not metadata
