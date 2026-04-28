# ============================================================
#  Sentiment Analysis — NLP Pipeline + Web UI
#  Skills: NLP text preprocessing, TF-IDF, scikit-learn,
#          model comparison, Flask
#  Run:    python sentiment_analyzer.py
#          Open → http://127.0.0.1:5000
# ============================================================

# ── 1. IMPORTS ───────────────────────────────────────────────
import re
import string
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

# NLP
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# ML
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (classification_report, confusion_matrix,
                              accuracy_score)
from flask import Flask, request, jsonify, render_template_string

# ── 2. TEXT PREPROCESSING ────────────────────────────────────
# This is the core NLP skill: cleaning raw text before modelling

stemmer = PorterStemmer()

try:
    STOPWORDS = set(stopwords.words("english"))
except LookupError:
    # Fallback built-in list if NLTK data unavailable
    STOPWORDS = {
        "i","me","my","we","our","you","your","he","him","his","she","her",
        "it","its","they","them","their","what","this","that","these","those",
        "am","is","are","was","were","be","been","being","have","has","had",
        "do","does","did","a","an","the","and","but","if","or","as","of","at",
        "by","for","with","about","into","through","to","from","up","in","out",
        "on","off","then","so","than","too","very","can","will","just","now",
        "s","t","don","should","re","ve","ll","d","m","ain","won","not"
    }

def preprocess(text: str) -> str:
    """
    Full NLP preprocessing pipeline:
    1. Lowercase
    2. Remove URLs, mentions, punctuation, numbers
    3. Tokenize (split into words)
    4. Remove stopwords
    5. Stem (reduce words to root form)
    """
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)        # remove URLs
    text = re.sub(r"@\w+|#\w+", "", text)             # remove @mentions #hashtags
    text = re.sub(r"[^a-z\s]", "", text)              # remove punctuation & numbers
    text = re.sub(r"\s+", " ", text).strip()          # collapse whitespace
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 2]
    tokens = [stemmer.stem(t) for t in tokens]        # stemming
    return " ".join(tokens)

# ── 3. LOAD & PREPROCESS DATA ────────────────────────────────
df = pd.read_csv("sentiment_reviews.csv")
print(f"Dataset: {len(df)} reviews | Classes: {df['sentiment'].value_counts().to_dict()}")

df["clean_text"] = df["text"].apply(preprocess)

print("\nPreprocessing example:")
sample = df.iloc[0]
print(f"  Original : {sample['text']}")
print(f"  Cleaned  : {sample['clean_text']}")
print(f"  Label    : {sample['sentiment']}")

# ── 4. FEATURE EXTRACTION: TF-IDF ────────────────────────────
# TF-IDF = Term Frequency × Inverse Document Frequency
# Gives higher weight to words that are rare but meaningful
tfidf = TfidfVectorizer(
    max_features=3000,     # top 3000 most useful words
    ngram_range=(1, 2),    # include single words AND two-word phrases
    min_df=2               # ignore words appearing in fewer than 2 docs
)

X = tfidf.fit_transform(df["clean_text"])
y = df["sentiment"]

print(f"\nTF-IDF matrix shape: {X.shape}  (reviews × features)")

# ── 5. TRAIN / TEST SPLIT ────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")

# ── 6. TRAIN 3 MODELS ────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Naive Bayes":         MultinomialNB(alpha=0.5),
    "Linear SVM":          LinearSVC(max_iter=2000, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = {"accuracy": acc, "model": model, "preds": y_pred}
    print(f"\n── {name}  (Accuracy: {acc:.1%}) ──")
    print(classification_report(y_test, y_pred, target_names=["negative","neutral","positive"]))

best_name = max(results, key=lambda k: results[k]["accuracy"])
best_model = results[best_name]["model"]
print(f"\n🏆 Best model: {best_name}  ({results[best_name]['accuracy']:.1%} accuracy)")

# ── 7. TOP WORDS PER SENTIMENT ────────────────────────────────
print("\nTop 10 words per sentiment class:")
feature_names = tfidf.get_feature_names_out()
for sentiment in ["positive", "negative", "neutral"]:
    subset = df[df["sentiment"] == sentiment]["clean_text"]
    vec = CountVectorizer(vocabulary=tfidf.vocabulary_)
    counts = vec.fit_transform(subset).sum(axis=0).A1
    top_idx = counts.argsort()[-10:][::-1]
    top_words = [feature_names[i] for i in top_idx]
    print(f"  {sentiment:10s}: {', '.join(top_words)}")

# ── 8. PREDICT CUSTOM TEXT ───────────────────────────────────
def predict_sentiment(text: str):
    """Predict sentiment of any raw text string."""
    cleaned = preprocess(text)
    vec     = tfidf.transform([cleaned])
    label   = best_model.predict(vec)[0]

    # Confidence via decision_function or predict_proba
    if hasattr(best_model, "predict_proba"):
        probs  = best_model.predict_proba(vec)[0]
        classes = best_model.classes_
        conf = dict(zip(classes, [round(float(p)*100, 1) for p in probs]))
    else:
        scores = best_model.decision_function(vec)[0]
        exp    = np.exp(scores - scores.max())
        probs  = exp / exp.sum()
        classes = best_model.classes_
        conf = dict(zip(classes, [round(float(p)*100, 1) for p in probs]))

    return {"label": label, "confidence": conf, "cleaned": cleaned}

examples = [
    "This was absolutely fantastic, I loved every single moment!",
    "Terrible product, broke immediately and customer service was useless.",
    "It was okay, nothing special but not bad either.",
    "Wow, completely blown away by how good this turned out to be!",
    "Meh, pretty average experience overall, could be better or worse.",
]
print("\n── Custom Predictions ──")
for ex in examples:
    result = predict_sentiment(ex)
    print(f"  [{result['label'].upper():8s}] {ex[:60]}")

# ── 9. GENERATE VISUALISATION ────────────────────────────────
sns.set_theme(style="darkgrid", palette="muted")
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Sentiment Analysis — Model Dashboard", fontsize=16, fontweight="bold")

# Chart 1: Class distribution
ax1 = axes[0]
counts = df["sentiment"].value_counts()
colors = ["#27ae60","#e74c3c","#3498db"]
ax1.bar(counts.index, counts.values, color=colors)
ax1.set_title("Dataset Class Distribution")
ax1.set_ylabel("Count")
for i, (label, val) in enumerate(counts.items()):
    ax1.text(i, val + 1, str(val), ha="center", fontweight="bold")

# Chart 2: Model accuracy comparison
ax2 = axes[1]
names = list(results.keys())
accs  = [results[n]["accuracy"] for n in names]
bar_colors = ["gold" if n == best_name else "lightsteelblue" for n in names]
bars = ax2.bar(names, accs, color=bar_colors)
ax2.set_title("Model Accuracy Comparison")
ax2.set_ylabel("Accuracy")
ax2.set_ylim(0, 1.1)
ax2.tick_params(axis="x", rotation=12)
for bar, val in zip(bars, accs):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f"{val:.1%}", ha="center", fontsize=9, fontweight="bold")

# Chart 3: Confusion matrix for best model
ax3 = axes[2]
cm = confusion_matrix(y_test, results[best_name]["preds"],
                      labels=["negative","neutral","positive"])
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax3,
            xticklabels=["neg","neu","pos"],
            yticklabels=["neg","neu","pos"])
ax3.set_title(f"Confusion Matrix\n({best_name})")
ax3.set_xlabel("Predicted")
ax3.set_ylabel("Actual")

plt.tight_layout()
plt.savefig("sentiment_dashboard.png", dpi=150, bbox_inches="tight")
print("\n✅ Chart saved → sentiment_dashboard.png")

# ── 10. FLASK WEB UI ─────────────────────────────────────────
app = Flask(__name__)

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>💬 Sentiment Analyzer</title>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:'Segoe UI',sans-serif;background:#0f0f1a;color:#e0e0e0;min-height:100vh}
  header{background:linear-gradient(135deg,#1a1a2e,#16213e);padding:2rem;text-align:center;border-bottom:2px solid #9b59b6}
  header h1{font-size:2.2rem;color:#9b59b6;letter-spacing:2px}
  header p{color:#aaa;margin-top:0.4rem}
  .container{max-width:780px;margin:2rem auto;padding:0 1.5rem}
  .card{background:#1a1a2e;border:1px solid #2a2a4a;border-radius:14px;padding:1.8rem;margin-bottom:1.5rem}
  .card h2{color:#9b59b6;margin-bottom:1rem;font-size:1.05rem;letter-spacing:1px}
  textarea{width:100%;padding:1rem;border-radius:10px;border:1px solid #333;background:#0f0f1a;
    color:#e0e0e0;font-size:1rem;resize:vertical;min-height:120px;font-family:inherit}
  textarea:focus{outline:none;border-color:#9b59b6}
  button{width:100%;margin-top:1rem;padding:0.9rem;border:none;border-radius:10px;
    background:linear-gradient(135deg,#9b59b6,#6c3483);color:white;
    font-size:1rem;font-weight:700;cursor:pointer;letter-spacing:1px;transition:opacity .2s}
  button:hover{opacity:0.85}
  .result-box{display:none;background:#16213e;border:2px solid #2a2a4a;border-radius:12px;padding:1.5rem;margin-top:1.2rem}
  .result-box.positive{border-color:#27ae60}
  .result-box.negative{border-color:#e74c3c}
  .result-box.neutral {border-color:#3498db}
  .emoji{font-size:3rem;text-align:center;display:block;margin-bottom:0.5rem}
  .label{text-align:center;font-size:1.6rem;font-weight:800;letter-spacing:2px;margin-bottom:1rem}
  .label.positive{color:#27ae60}
  .label.negative{color:#e74c3c}
  .label.neutral {color:#3498db}
  .bars{margin-top:1rem}
  .bar-row{margin-bottom:0.6rem}
  .bar-label{display:flex;justify-content:space-between;font-size:0.85rem;margin-bottom:0.2rem;color:#aaa}
  .bar-track{background:#2a2a4a;border-radius:20px;height:10px;overflow:hidden}
  .bar-fill{height:100%;border-radius:20px;transition:width 0.6s ease}
  .bar-fill.positive{background:#27ae60}
  .bar-fill.negative{background:#e74c3c}
  .bar-fill.neutral {background:#3498db}
  .cleaned{margin-top:1rem;padding:0.8rem;background:#0f0f1a;border-radius:8px;font-size:0.8rem;color:#666}
  .examples{display:flex;flex-wrap:wrap;gap:0.5rem;margin-top:0.8rem}
  .chip{background:#1e1e3a;border:1px solid #333;border-radius:20px;padding:0.4rem 0.85rem;
    font-size:0.8rem;cursor:pointer;transition:border-color .2s;color:#ccc}
  .chip:hover{border-color:#9b59b6;color:#fff}
  .model-badge{text-align:center;color:#666;font-size:0.78rem;margin-top:0.8rem}
  .spinner{display:none;text-align:center;padding:1rem;color:#9b59b6}
</style>
</head>
<body>
<header>
  <h1>💬 Sentiment Analyzer</h1>
  <p>NLP-powered text classification · Built with Python + scikit-learn</p>
</header>
<div class="container">
  <div class="card">
    <h2>ANALYZE ANY TEXT</h2>
    <textarea id="inputText" placeholder="Type or paste any review, tweet, or sentence here..."></textarea>
    <div class="examples">
      <span class="chip" onclick="setExample(this)">This was absolutely amazing!</span>
      <span class="chip" onclick="setExample(this)">Terrible, completely broke after one day.</span>
      <span class="chip" onclick="setExample(this)">It was okay, nothing special.</span>
      <span class="chip" onclick="setExample(this)">Best experience I have ever had!</span>
      <span class="chip" onclick="setExample(this)">Not great, not awful either.</span>
      <span class="chip" onclick="setExample(this)">Absolutely horrible, do not buy this.</span>
    </div>
    <button onclick="analyze()">⚡ ANALYZE SENTIMENT</button>
  </div>

  <div class="spinner" id="spinner">Analyzing...</div>

  <div class="result-box" id="resultBox">
    <span class="emoji" id="emoji"></span>
    <div class="label" id="labelText"></div>
    <div class="bars" id="barsDiv"></div>
    <div class="cleaned" id="cleanedText"></div>
    <div class="model-badge" id="modelBadge"></div>
  </div>

  <div class="card">
    <h2>HOW IT WORKS</h2>
    <p style="color:#aaa;line-height:1.7;font-size:0.9rem">
      1. <strong style="color:#9b59b6">Preprocessing</strong> — lowercase, remove punctuation, strip stopwords, stem words<br>
      2. <strong style="color:#9b59b6">TF-IDF Vectorization</strong> — convert cleaned text into a numeric vector of 3,000 features<br>
      3. <strong style="color:#9b59b6">Classification</strong> — the best trained model predicts Positive / Negative / Neutral<br>
      4. <strong style="color:#9b59b6">Confidence scores</strong> — shows how certain the model is for each class
    </p>
  </div>
</div>

<script>
const EMOJIS = {positive:"😊", negative:"😠", neutral:"😐"};

function setExample(el){ document.getElementById('inputText').value = el.textContent; }

async function analyze(){
  const text = document.getElementById('inputText').value.trim();
  if(!text){ alert('Please enter some text first!'); return; }
  document.getElementById('spinner').style.display='block';
  document.getElementById('resultBox').style.display='none';

  const res  = await fetch('/predict', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({text})
  });
  const data = await res.json();
  document.getElementById('spinner').style.display='none';

  const box = document.getElementById('resultBox');
  box.className = 'result-box ' + data.label;
  box.style.display = 'block';
  document.getElementById('emoji').textContent = EMOJIS[data.label];
  const lbl = document.getElementById('labelText');
  lbl.textContent = data.label.toUpperCase();
  lbl.className = 'label ' + data.label;

  const conf = data.confidence;
  const order = ['positive','negative','neutral'];
  document.getElementById('barsDiv').innerHTML = order.map(cls => `
    <div class="bar-row">
      <div class="bar-label"><span>${cls.charAt(0).toUpperCase()+cls.slice(1)}</span><span>${conf[cls]}%</span></div>
      <div class="bar-track"><div class="bar-fill ${cls}" style="width:${conf[cls]}%"></div></div>
    </div>
  `).join('');

  document.getElementById('cleanedText').textContent = '🔍 After preprocessing: "' + data.cleaned + '"';
  document.getElementById('modelBadge').textContent = 'Model: {{ best_name }}';
}
</script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML, best_name=best_name)

@app.route("/predict", methods=["POST"])
def api_predict():
    data = request.get_json()
    text = data.get("text", "")
    result = predict_sentiment(text)
    return jsonify(result)

# ── 11. RUN ───────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n✅  Sentiment Analyzer ready!")
    print("    Open your browser → http://127.0.0.1:5000\n")
    app.run(debug=True)
