# Code

This folder has the notebook I used for NLP Homework 2.

## File

- `HW02_Word_Embeddings.ipynb` — the main notebook, run it top to bottom

## Setup

Before running anything install these:

```
pip install datasets
pip install "numpy==1.26.4" "scipy==1.12.0" "gensim==4.3.3"
pip install wefe
```

The version pinning for numpy, scipy, and gensim is important, I ran into conflicts without it.

## What the Notebook Does

### 1. Load the Dataset
Downloads Simple English Wikipedia from HuggingFace (about 241,800 articles). Nothing special here, just loading the data and checking it looks right.

### 2. Preprocess
Lowercases the text and removes punctuation, then tokenizes it. This runs for a few minutes.

### 3. Train Word2Vec Models
Trains two models using gensim:
- CBOW — took about 9 minutes
- Skip-gram — took longer, about 34 minutes

Both are saved to Google Drive after training so you don't have to retrain if Colab restarts. If you're running this yourself, change the save_dir path to wherever you want to save them.

### 4. Load Pre-trained Models
Downloads GloVe and fastText using gensim's downloader. These are large files (GloVe is ~376MB, fastText is ~958MB) so give it some time.

### 5. Run Queries
Runs 5 queries on all 4 models and prints the results:
- Most similar to "piano"
- Most similar to "ocean"
- king - man + woman
- paris - france + germany
- son - boy + girl

### 6. Bias Analysis
Uses WEFE to run WEAT bias tests on all 4 models. Tests gender-career bias, gender-science bias, and an age bias extension I added. Results are shown as a heatmap.

### 7. Text Classification
Downloads the IMDb dataset and trains two logistic regression classifiers: one using TF-IDF features and one using averaged Skip-gram embeddings. Prints accuracy and a comparison at the end.

## Notes

- Mount Google Drive before training or you'll lose the models if Colab disconnects
- The whole notebook takes about an 1.5 hours to run from scratch, mostly because of training
- If you already have the models saved, just reload them from Drive and skip the training cells
