# 💬 Sentiment Analysis — NLP Text Classifier

A Python NLP project that classifies text (reviews, tweets, opinions) as **Positive**, **Negative**, or **Neutral** using a full text preprocessing pipeline and three trained ML models. Includes an interactive web UI where you can analyze any text in real time.

---

## 🖥️ Web UI Preview

> Run the app → open `http://127.0.0.1:5000`

- Paste any text (review, tweet, sentence) into the box
- Click **Analyze Sentiment** — get an instant prediction
- See **confidence scores** for all three classes with animated bars
- Inspect how your text looks **after preprocessing**
- Try the built-in example chips to explore the model

---

## 🔍 What This Project Does

### Full NLP Preprocessing Pipeline
Raw text → cleaned tokens in 5 steps:
1. **Lowercase** — normalize all characters
2. **Remove noise** — URLs, @mentions, #hashtags, punctuation, numbers
3. **Tokenize** — split into individual words
4. **Remove stopwords** — drop common words like "the", "is", "and"
5. **Stemming** — reduce words to root form (`running` → `run`, `loved` → `love`)

### TF-IDF Feature Extraction
- Converts cleaned text into a numeric matrix of **3,000 features**
- Uses **unigrams + bigrams** (single words and two-word phrases)
- Rare words get higher weight than common ones

### Three ML Models Trained & Compared
| Model | Accuracy |
|---|---|
| **Logistic Regression** | ~75% ✅ |
| Naive Bayes | ~72% |
| Linear SVM | ~72% |

### Live Web UI
- Built with **Flask** — a lightweight Python web framework
- REST API endpoint at `/predict` accepts any text and returns JSON
- Dark-themed responsive frontend with confidence bar charts

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| `pandas` | Data loading and manipulation |
| `nltk` | Stopwords list, PorterStemmer for stemming |
| `scikit-learn` TF-IDF | Text → numeric feature vectors |
| `scikit-learn` models | Logistic Regression, Naive Bayes, Linear SVM |
| `matplotlib` + `seaborn` | Confusion matrix + dashboard chart |
| `Flask` | Web server + REST API |

---

## 🚀 How to Run

**1. Clone the repo**
```bash
git clone https://github.com/YOUR_USERNAME/sentiment-analyzer.git
cd sentiment-analyzer
```

**2. Install dependencies**
```bash
pip install pandas scikit-learn nltk flask matplotlib seaborn
```

**3. Run the app**
```bash
python sentiment_analyzer.py
```

**4. Open your browser**
```
http://127.0.0.1:5000
```

---

## 📁 Project Structure

```
sentiment-analyzer/
│
├── sentiment_analyzer.py     # Full NLP pipeline + Flask web app
├── sentiment_reviews.csv     # 180 labelled reviews (60 per class)
├── sentiment_dashboard.png   # Model comparison chart (auto-generated)
└── README.md
```

---

## 📊 Dataset

**sentiment_reviews.csv** — 180 reviews, balanced across 3 classes

| Column | Description |
|---|---|
| `id` | Unique row ID |
| `text` | Raw review/sentence text |
| `sentiment` | Label: `positive`, `negative`, or `neutral` |

Examples:
- `positive` → *"This movie was absolutely brilliant and I loved every second"*
- `negative` → *"Complete waste of money, nothing like what was advertised"*
- `neutral`  → *"It was okay, had some good moments but also some slow parts"*

---

## 💡 Key Insights

- **Logistic Regression** outperforms Naive Bayes and SVM on this dataset
- **Bigrams** (two-word phrases) significantly improve accuracy over single words
- Words like *"absolut brilliant"*, *"complet wast"*, *"okay noth"* are strong sentiment signals after stemming
- Neutral class is hardest to classify — it often borrows vocabulary from both positive and negative

---

## 🧠 What I Learned

- How to build a full **NLP preprocessing pipeline** from scratch
- What **TF-IDF** is and why it works better than raw word counts
- What **stemming** does and when to use it vs lemmatization
- How to **compare multiple classifiers** on the same task
- How to read a **confusion matrix** — which classes get confused most
- How to expose an ML model as a **REST API** with Flask

---

*This is Project 4 of 5 in my Python Data/ML learning roadmap.*
