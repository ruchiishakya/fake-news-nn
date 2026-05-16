# 📰 Fake News Detection — Neural Network on 44,898 Headlines

> *97.5% accuracy. 224 wrong predictions. The model was 77.6% confident 
> on those mistakes. Here is the honest story.*

**Author:** Ruchi Shakya | BSc. Data Science, Kathmandu University  
**GitHub:** [ruchiishakya](https://github.com/ruchiishakya)  
**Email:** ruchis4491@gmail.com

---

##  💭 The Question

Can a neural network detect fake news just from the headline — not the full article?

This project builds and honestly evaluates a binary classifier on 44,898 real news 
articles. It does not just report accuracy. It asks: what do the mistakes actually 
mean, and how confident was the model when it was wrong?

---

##  🗂️ Dataset

- **Source:** [Fake and Real News Dataset — Kaggle](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
- **Size:** 44,898 articles — 23,481 fake / 21,417 real
- **Input used:** Only the `title` column — not the full article text

> Download `Fake.csv` and `True.csv` from the link above and place them 
> in a `data/` folder before running.

---

##  🔧 Model Architecture

**First attempt:**
Title → Tokenizer (10,000 words, max length 50)
→ Embedding (32 dims) → GlobalAveragePooling
→ Dense (64, relu) + Dropout (0.3)
→ Dense (1, sigmoid)

**After overfitting fix:**

→ Dense (32, relu) + Dropout (0.5)
  → Early Stopping (patience=2)

---

##  Results — Plain English

Out of **8,980 articles the model had never seen:**

| Result | Count |
|---|---|
| 🟢 Fake news correctly caught | 4,591 |
| 🟢 Real news correctly cleared | 4,165 |
| 🔴 Fake news MISSED — said "real" | 119 |
| 🟠 Real news wrongly flagged — said "fake" | 105 |

- 🎯 **Overall accuracy: 97.5%**
- 🔍 **Fake catch rate: 97.5%**
- ❗ **Wrong predictions: 224**
- 😬 **Average confidence when wrong: 77.6%**

The most honest finding: the model was nearly 78% confident on its 224 mistakes.
It was not uncertain — it was wrong and sure about it.

---

## 🔎 What I Found

###  📐 Finding 1 — Fake headlines are 47% longer

| Type | Average words |
|---|---|
| Fake news | 14.7 words |
| Real news | 10.0 words |

Fake news uses longer, more dramatic headlines to grab attention.
Real news is concise and factual.

###  🗣️ Finding 2 — Completely different vocabulary

**Fake news** targets people with emotional language:
trump, video, obama, hillary, watch, breaking, clinton

**Real news** reports on institutions with neutral language:
says, house, senate, court, bill, state, russia, china

Fake news attacks individuals. Real news covers systems.

###  📉 Finding 3 — Overfitting detected and fixed

First model trained for 10 epochs showed clear overfitting after epoch 5 —
validation loss rose while training loss kept dropping.

Fix: smaller Dense layer, stronger Dropout, Early Stopping with patience=2.
Training stopped at epoch 7. The improvement is real but subtle — this dataset
has very distinct linguistic patterns that even simple models learn quickly.

---

## 📈 Visualizations

### Problem — overfitting detected after epoch 5
![Overfitting](visuals/training_overfit.png)

### Fix applied — early stopping, smoother curves
![Early Stopping](visuals/training_earlystop.png)

### Headline length — fake headlines are longer
![Headline Length](visuals/headline_length.png)

### Top words — fake vs real vocabulary
![Top Words](visuals/top_words.png)

### Confidence analysis — wrong but sure
![Confidence](visuals/confidence_analysis.png)

---

## ⚙️ How to Run

```bash
git clone https://github.com/ruchiishakya/fake-news-nn
cd fake-news-nn
pip install -r requirements.txt
jupyter notebook notebook/fake_news_nn.ipynb
```

---

## 🛠️ Stack

`Python` · `TensorFlow / Keras` · `scikit-learn` · `pandas`  
`numpy` · `matplotlib` · `Jupyter`

---

## 💡 What I Learned

High accuracy hides real problems.

97.5% sounds impressive. But 224 articles got through — and the model was nearly 
78% confident on those mistakes. In a system serving millions of readers, confident 
wrong answers are more dangerous than uncertain ones.

The right question is never *"how accurate is my model?"*  
It is *"what kind of mistakes is it making, and how sure is it when it is wrong?"*

---

## 🚀 Future Work

- Use full article text instead of just the title
- Try LSTM or transformer-based models (BERT)
- Test on Nepali language news datasets
- Build a simple web interface for real-time detection
