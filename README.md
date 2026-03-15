# NLP Homework 2: Word Embeddings

Course: Natural Language Processing


Semester: Winter 2026

---

## Overview

This repository contains my work for NLP Homework 2, which explores word embeddings — how they represent meaning, how they compare to sparse methods, and what social biases they encode.

## Repository Structure

```
├── README.md           ← you are here
├── Report.md           ← full written report
└── Code/
    ├── README.md       ← how to run the code
    └── HW02_Word_Embeddings.ipynb   ← main Google Colab notebook
```

## What This Assignment Covers

1. Training two Word2Vec models (CBOW and Skip-gram) on Simple English Wikipedia
2. Comparing them to two pre-trained embeddings (GloVe and fastText)
3. Running semantic similarity and analogy queries on all four models
4. Measuring bias using the WEFE framework (WEAT)
5. Comparing a sparse TF-IDF classifier to a dense averaged-embeddings classifier on IMDb sentiment analysis

## Quick Summary of Results

| Task | Result |
|------|--------|
| Vocabulary size (trained models) | 148,437 words |
| Best analogy model | fastText (queen: 0.78, daughter: 0.91) |
| Strongest bias found | CBOW — Gender vs Career/Family (0.73) |
| TF-IDF classifier accuracy | 87.9% (50,000 features) |
| Dense embeddings classifier accuracy | 79.8% (300 features) |

## How to Use

See `Code/README.md` for setup instructions and how to run the notebook step by step.

## Report

See `Report.md` for the full written report covering embeddings, bias analysis, classification results, and reflections.

## Contact

**Chaima Zaghouani**  
Email: chaimaza@umich.edu  
GitHub: [@Chaima-Zaghouani](https://github.com/Chaima-Zaghouani)

## License & Copyright

This project is for educational purposes as part of the NLP course at UM-Flint, Winter 2026.

The Simple English Wikipedia dataset was loaded via the HuggingFace datasets hub. Original source: https://simple.wikipedia.org/wiki/Simple_English_Wikipedia

The IMDb Large Movie Review Dataset is from: Andrew L. Maas, Raymond E. Daly, Peter T. Pham, Dan Huang, Andrew Y. Ng, and Christopher Potts. (2011). "Learning Word Vectors for Sentiment Analysis." The 49th Annual Meeting of the Association for Computational Linguistics (ACL 2011). Dataset: https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz
