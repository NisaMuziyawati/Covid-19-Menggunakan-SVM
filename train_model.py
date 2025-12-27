import pandas as pd
import re
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline

# =========================
# CLEANING
# =========================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# =========================
# AUTO LABELING
# =========================
positive_words = ["baik", "sembuh", "aman", "sehat", "dukung", "bagus", "positif"]
negative_words = ["buruk", "mati", "takut", "parah", "sakit", "covid", "meninggal"]

def auto_label(text):
    pos = sum(word in text for word in positive_words)
    neg = sum(word in text for word in negative_words)
    return 1 if pos >= neg else 0

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("covid19_indonesian_tweets.csv")

df["clean_text"] = df["tweet"].apply(clean_text)
df["label"] = df["clean_text"].apply(auto_label)

X = df["clean_text"]
y = df["label"]

# =========================
# TRAIN MODEL
# =========================
model = make_pipeline(
    TfidfVectorizer(max_features=3000),
    LinearSVC()
)

print("⏳ Training model, sabar bentar...")
model.fit(X, y)

joblib.dump(model, "svm_covid.pkl")
print("✅ Model berhasil disimpan: svm_covid.pkl")
