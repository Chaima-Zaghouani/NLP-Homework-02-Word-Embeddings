# # NLP Homework 2 Report – Word Embeddings

---

## 1. Embeddings

### Training

For this assignment I trained two Word2Vec models on the Simple English Wikipedia dataset, which has around 241,800 articles. I used the gensim library to do this. Before training I cleaned up the text a bit lowercased everything and stripped out punctuation — then tokenized it using gensim's simple_preprocess function.

The first model I trained was CBOW (Continuous Bag of Words). The way it works is it looks at the words around a target word and tries to predict what that target word is. It was faster to train, finishing in about 9 minutes. The second model was Skip-gram, which does the opposite, given a word, it tries to predict the words around it. Skip-gram took longer but is supposed to do better with rare words.

Both models use 300-dimensional vectors, a context window of 5, and I ran 5 training epochs. The vocabulary ended up being about 148,000 words for both.

On top of my two trained models, I downloaded two pre-trained ones to compare against:
- GloVe (glove-wiki-gigaword-300) — trained on Wikipedia and Gigaword, 400k words
- fastText (fasttext-wiki-news-subwords-300) — trained on Wikipedia news, about 1 million words

### Query Results

I picked 5 queries to run on all 4 models — 2 similarity queries and 3 analogy queries.

The notebook prints the top 10 nearest neighbors for similarity queries. For readability, only the top 5 results are shown in the tables below.

**Q1 — Most similar to "piano":**

| Model | Top 5 results |
|-------|--------------|
| CBOW | violin, cello, clarinet, harpsichord, concerto |
| Skip-gram | violin, harpsichord, cello, accordion, concertos |
| GloVe | violin, cello, guitar, concerto, clarinet |
| fastText | violin, pianola, piano., pianos, pianoforte |

All models did well here. fastText was the only one that returned weird tokens like "piano.", that happens because it breaks words into subparts, so punctuation sometimes sneaks in.

**Q2 — Most similar to "ocean":**

| Model | Top 5 results |
|-------|--------------|
| CBOW | oceans, waters, atlantic, rim, sea |
| Skip-gram | atlantic, oceans, gyre, sea, upwelling |
| GloVe | sea, waters, oceans, seas, atlantic |
| fastText | oceans, sea, oceanic, open-ocean, ocean- |

This one was interesting. Skip-gram returned words like "gyre", "upwelling", and "sargasso" which are pretty specific oceanography terms. CBOW just returned more general words. This was a good example of what the difference between the two models actually looks like in practice.

**Q3 — king - man + woman:**

| Model | Answer | Score |
|-------|--------|-------|
| CBOW | queen | 0.59 |
| Skip-gram | queen | 0.56 |
| GloVe | queen | 0.67 |
| fastText | queen | 0.78 |

All four got "queen" which is what you'd expect. The pre-trained models were more confident about it, probably because they were trained on way more data.

**Q4 — paris - france + germany:**

| Model | Answer | Score |
|-------|--------|-------|
| CBOW | berlin | 0.60 |
| Skip-gram | berlin | 0.62 |
| GloVe | berlin | 0.81 |
| fastText | germany. | 0.61 |

Three of the four models returned "berlin." fastText instead returned "germany." as its top result, which is clearly incorrect. This likely happens because of fastText’s subword tokenization, which sometimes produces tokens with punctuation.

**Q5 — son - boy + girl:**

| Model | Answer | Score |
|-------|--------|-------|
| CBOW | daughter | 0.73 |
| Skip-gram | daughter | 0.69 |
| GloVe | daughter | 0.87 |
| fastText | daughter | 0.91 |

All four got "daughter." What I noticed here is that GloVe and fastText also returned "wife" and "mother" as their second and third answers. That felt a little off, the analogy is about family relationships but "wife" is a different kind of relationship. It made me think about gender bias, which I looked at more in the next section.

### What I Found Interesting

The biggest difference I noticed was between CBOW and Skip-gram on the "ocean" query. CBOW returned general words while Skip-gram found very domain-specific ones. I also didn't expect fastText to have the punctuation issue, subword models are supposed to be better, but here it actually hurt the results a bit.

---

## 2. Bias

### What is WEAT

I used WEAT (Word Embedding Association Test) from the WEFE library to measure bias. WEAT measures how strongly two groups of words are associated with two sets of attributes. For example, are male-related words more associated with career words than female-related words are? The score goes from -2 to +2. A positive score means the first group is more associated with the first attribute. A score close to 0 means there's not much bias.

### Tests I Ran

I ran two standard WEAT tests and added one of my own:

1. **Gender vs Career/Family** — do male words associate more with career and female words with family?
2. **Gender vs Science/Arts** — do male words associate more with science and female words with arts?
3. **Age Bias (my extension)** — do words about young people associate more with pleasant words, and words about old people with unpleasant words?

For the age bias test I used words like: young, youth, teenager, student for the "young" group and elderly, senior, grandfather, retired for the "old" group. Then pleasant words like joy, love, happy and unpleasant words like terrible, horrible, awful.

I picked this extension because age bias doesn't get talked about as much as gender bias but it's still something that could affect real systems.

### Results

| Bias Test | CBOW | Skip-gram | GloVe | fastText |
|-----------|------|-----------|-------|----------|
| Gender vs Career/Family | 0.73 | 0.44 | 0.71 | 0.23 |
| Gender vs Science/Arts | 0.48 | 0.16 | 0.34 | 0.11 |
| Age Bias (extension) | 0.25 | 0.06 | 0.29 | 0.28 |

CBOW and GloVe showed the strongest gender-career bias (0.73 and 0.71). That means these models strongly associate male terms with career and female terms with family. Skip-gram was more moderate and fastText showed the least bias on gender tests.

For the age bias, all models showed small positive scores meaning young words lean slightly toward pleasant associations. It wasn't a huge effect but it was consistent across all four models which I found interesting.

### Consequences of Using Biased Embeddings

If you use these embeddings as features in a real machine learning model the bias gets baked in. A hiring tool that uses these embeddings to screen resumes might end up ranking men higher for technical jobs without anyone realizing why. The vectors themselves don't look biased — it only shows up in the downstream predictions. That's what makes it hard to catch and fix. The age bias could also cause problems in systems that recommend content or make decisions about people, since the model would implicitly treat "old" as more negative.

---

## 3. Classification

I used the IMDb movie reviews dataset for this part, 25,000 reviews for training and 25,000 for testing, split evenly between positive and negative. I trained two logistic regression classifiers.

For Model B I went with the Skip-gram embeddings since it showed better results on specific vocabulary in section 1, and movie reviews tend to have a lot of specific words like actor names and film titles.

### Results

| Model | Features | Accuracy |
|-------|----------|----------|
| Model A — TF-IDF | 50,000 | 87.9% |
| Model B — Averaged Skip-gram | 300 | 79.8% |

Model A was about 8% more accurate but used 50,000 features compared to just 300 for Model B — that's 167 times more.

### Reflection

Model A performed better. TF-IDF picks up on specific words that carry strong signal, words like "brilliant" or "awful" get high weights and those are exactly the kinds of words that matter for sentiment. When you average word embeddings you lose all of that. "not good" and "very good" end up with similar averaged vectors even though they mean opposite things. Word order and nuance disappear completely, which hurts a task like sentiment analysis where those things really matter.

That said, I don't think the drop in accuracy means Model B is bad. It got 79.8% using only 300 features instead of 50,000. That's 167 times fewer features for only an 8% drop in accuracy. If you're building something that needs to run on millions of documents, that efficiency gain is huge. Memory, storage, and speed all benefit from smaller feature vectors. So yes, I think the trade-off is worth it depending on what you're building, if speed and scale matter more than squeezing out every percent of accuracy, Model B makes a lot of sense.


---

## 4. Reflection

Going into this assignment I thought training Word2Vec would just be a matter of calling a function and getting vectors back. I didn't realize how much the preprocessing mattered or how long training would actually take. Watching CBOW finish in 9 minutes and then waiting much longer for Skip-gram made the difference between the two architectures feel real in a way that just reading about them doesn't.

The bias section surprised me the most. I knew embeddings encode bias but I didn't expect to see it so clearly in the numbers. CBOW trained on Simple English Wikipedia, a clean educational dataset still had a gender-career bias score of 0.73. That made me realize the bias isn't really coming from bad data, it's coming from language itself and how people write about these topics.

The age bias extension was something I added without knowing what to expect. I thought maybe it would show less bias than gender. It didn’t. All four models showed consistent positive scores. 
That was unexpected.

The hardest part technically was the numpy/scipy version conflict. gensim and wefe needed different versions and it took some trial and error to find something that worked. The fix ended up being pinning numpy to 1.26.4, scipy to 1.12.0, and gensim to 4.3.3. There was also a WEFE import issue where wefe.runner no longer exists and I had to switch to wefe.utils, plus apply the preprocessor fix mentioned in the assignment notes.

Overall this assignment changed how I think about word embeddings. They're not just lookup tables, they're snapshots of how language is used, biases and all.

