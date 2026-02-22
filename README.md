# NLP Text Classification & Clustering Pipeline

End-to-end NLP pipeline on the 20 Newsgroups dataset (10,000 documents, 20 classes). Compares classic sparse features (BoW/TF-IDF) vs SentenceTransformer embeddings for classification, then performs topic clustering with LLM-generated labels.

## Setup

```bash
pip install -r requirements.txt
export OPENAI_API_KEY="your-key-here"  # Required for Part 3 only
```

## How to Run

Open each notebook in Jupyter and run all cells:

```bash
jupyter notebook
```

### Part 1 — Classic Classification (`part1_classic_classification.ipynb`)
- Loads 10,000 documents from 20 Newsgroups
- Trains 8 pipelines: 2 vectorizers (BoW, TF-IDF) × 4 models (MultinomialNB, Logistic Regression, Linear SVM, Random Forest)
- Reports accuracy and macro-F1 for each combination
- Shows confusion matrix and top confused class pairs

### Part 2 — Embedding Classification (`part2_embedding_classification.ipynb`)
- Embeds documents using SentenceTransformer (`all-MiniLM-L6-v2`)
- Trains the same 4 classifiers on 384-dim embeddings
- Compares results with Part 1

### Part 3 — Topic Clustering (`part3_topic_clustering.ipynb`)
- Uses SentenceTransformer embeddings for semantic clustering
- Determines optimal K using the elbow method (K < 10)
- Generates topic labels for each cluster using OpenAI GPT-4o-mini
- Sub-clusters the 2 largest clusters into 3 sub-topics each
- Displays a 2-level topic tree

## Project Structure

```
NLP_text/
├── README.md                              # This file
├── ARCHITECTURE.md                        # Data flow & design decisions
├── requirements.txt                       # Python dependencies
├── part1_classic_classification.ipynb     # BoW/TF-IDF classification
├── part2_embedding_classification.ipynb   # Embedding classification
└── part3_topic_clustering.ipynb           # Clustering + topic tree
```

## Requirements

- Python 3.10+
- See `requirements.txt` for packages
- OpenAI API key (for Part 3 label generation)
