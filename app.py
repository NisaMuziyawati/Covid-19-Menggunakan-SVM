import streamlit as st
import pandas as pd
import re
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from wordcloud import WordCloud
from sklearn.metrics import accuracy_score, confusion_matrix

# =========================
# CONFIG (HARUS PALING ATAS)
# =========================
st.set_page_config(
    page_title="Analisis Sentimen COVID-19 (SVM)",
    layout="wide"
)

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (6, 4)

# =========================
# CSS UI
# =========================
st.markdown("""
<style>
.main {
    background-color: #0f172a;
}
[data-testid="stSidebar"] {
    background-color: #020617;
    border-right: 1px solid #1f2937;
}
.metric-card {
    background-color: #020617;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.6);
    text-align: center;
    color: #e5e7eb;
}
</style>
""", unsafe_allow_html=True)

# =========================
# LOAD MODEL & DATA
# =========================
@st.cache_resource
def load_model():
    return joblib.load("svm_covid.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("covid19_indonesian_tweets.csv")

model = load_model()
df = load_data()

# =========================
# PREPROCESSING
# =========================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["tweet"].apply(clean_text)

# =========================
# AUTO LABELING (VISUAL SAJA)
# =========================
positive_words = ["baik", "sembuh", "aman", "sehat", "dukung", "bagus", "positif"]
negative_words = ["buruk", "mati", "takut", "parah", "sakit", "covid", "meninggal"]

def auto_label(text):
    pos = sum(word in text for word in positive_words)
    neg = sum(word in text for word in negative_words)
    return 1 if pos >= neg else 0

df["label"] = df["clean_text"].apply(auto_label)

# =========================
# SIDEBAR
# =========================
st.sidebar.markdown("## 🦠 COVID-19 Sentiment App")
st.sidebar.caption("TF-IDF + SVM (Linear Kernel)")

menu = st.sidebar.radio(
    "📌 Menu Utama",
    ["🏠 Dashboard", "📈 Evaluasi Model", "☁️ WordCloud", "🧪 Prediksi Sentimen"]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "Aplikasi ini menganalisis sentimen publik "
    "terhadap pandemi COVID-19 berdasarkan tweet "
    "berbahasa Indonesia."
)

# =========================
# HEADER
# =========================
st.title("📊 Analisis Sentimen COVID-19 Twitter")
st.caption("Metode: TF-IDF + Support Vector Machine (Linear Kernel)")

# =========================
# DASHBOARD
# =========================
if menu == "🏠 Dashboard":

    st.markdown("## 📊 Ringkasan Analisis Sentimen")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <h3>📄 Total Tweet</h3>
            <h2>{len(df):,}</h2>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <h3>😊 Positif</h3>
            <h2>{(df['label']==1).sum():,}</h2>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <h3>😟 Negatif</h3>
            <h2>{(df['label']==0).sum():,}</h2>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.bar_chart(df["label"].value_counts())

    with col2:
        st.markdown("""
        **Interpretasi:**
        - Sentimen negatif mendominasi
        - Mencerminkan kecemasan publik
        """)

    st.info(
        "📌 **Insight:** Percakapan publik di Twitter selama pandemi "
        "lebih banyak bernuansa negatif."
    )

# =========================
# EVALUASI MODEL
# =========================
elif menu == "📈 Evaluasi Model":

    st.subheader("📈 Evaluasi Model")
    st.caption(
        "Evaluasi dilakukan dengan membandingkan hasil prediksi "
        "model terhadap label sentimen."
    )

    X = df["clean_text"]
    y_true = df["label"]
    y_pred = model.predict(X)

    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    c1, c2 = st.columns([1, 2])
    c1.metric("Akurasi Model", f"{acc:.2%}")

    with c2:
        fig, ax = plt.subplots()
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Negatif", "Positif"],
            yticklabels=["Negatif", "Positif"]
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)

# =========================
# WORDCLOUD
# =========================
elif menu == "☁️ WordCloud":

    st.subheader("☁️ WordCloud Sentimen")
    st.caption(
        "Visualisasi kata yang paling sering muncul "
        "pada masing-masing sentimen."
    )

    c1, c2 = st.columns(2)

    with c1:
        text_pos = " ".join(df[df["label"] == 1]["clean_text"])
        wc_pos = WordCloud(width=600, height=400, background_color="white").generate(text_pos)
        fig, ax = plt.subplots()
        ax.imshow(wc_pos)
        ax.axis("off")
        st.pyplot(fig)

    with c2:
        text_neg = " ".join(df[df["label"] == 0]["clean_text"])
        wc_neg = WordCloud(width=600, height=400, background_color="white").generate(text_neg)
        fig, ax = plt.subplots()
        ax.imshow(wc_neg)
        ax.axis("off")
        st.pyplot(fig)

# =========================
# PREDIKSI SENTIMEN
# =========================
elif menu == "🧪 Prediksi Sentimen":

    st.subheader("🧪 Prediksi Sentimen Tweet")

    with st.form("form_prediksi"):
        text = st.text_area(
            "Masukkan teks tweet",
            placeholder="Contoh: kasus covid makin parah dan banyak yang meninggal"
        )
        submit = st.form_submit_button("Prediksi")

    if submit:
        if text.strip() == "":
            st.warning("Teks tidak boleh kosong")
        else:
            pred = model.predict([clean_text(text)])[0]
            score = abs(model.decision_function([clean_text(text)])[0])

            if pred == 1:
                st.success("😊 Sentimen Positif")
            else:
                st.error("😟 Sentimen Negatif")

            st.caption(f"Tingkat Keyakinan Model: {score:.2f}")

# =========================
# DATASET (OPSIONAL)
# =========================
with st.expander("📂 Lihat Dataset (Opsional)"):
    st.dataframe(df.head(20))
