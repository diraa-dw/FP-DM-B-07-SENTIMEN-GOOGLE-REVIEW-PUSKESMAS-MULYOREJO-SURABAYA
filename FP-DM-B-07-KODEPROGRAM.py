import re
from collections import Counter
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

# ==========================================
# KONFIGURASI HALAMAN & STYLE UI LIGHT MODERN
# ==========================================
st.set_page_config(
    page_title="FP-DM-B-07 | Analisis Sentimen Puskesmas Mulyorejo",
    page_icon="⚡",
    layout="wide",
)

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif;
            color: #0f172a;
        }

        h1, h2, h3, .stSubheader {
            font-family: 'Space Grotesk', sans-serif !important;
            letter-spacing: -0.02em;
            color: #0f172a !important;
        }

        .stApp {
            background:
                radial-gradient(circle at 8% 8%, rgba(244, 114, 182, 0.16) 0%, transparent 36%),
                radial-gradient(circle at 92% 12%, rgba(129, 140, 248, 0.18) 0%, transparent 40%),
                radial-gradient(circle at 50% 96%, rgba(52, 211, 153, 0.12) 0%, transparent 42%),
                linear-gradient(180deg, #f8fafc 0%, #f1f5f9 100%);
            color: #0f172a;
        }

        header[data-testid="stHeader"] {
            background: transparent !important;
        }

        .block-container {
            padding-top: 3.4rem !important;
            padding-bottom: 3rem;
        }

        .genz-hero {
            background: linear-gradient(125deg, #4f46e5 0%, #7c3aed 48%, #ec4899 100%);
            border-radius: 26px;
            padding: 28px 32px;
            margin-bottom: 18px;
            box-shadow: 0 20px 42px -18px rgba(124, 58, 237, 0.45);
            border: 1px solid rgba(255, 255, 255, 0.25);
        }

        .genz-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 12px;
        }

        .genz-pill {
            background: rgba(255, 255, 255, 0.2);
            border: 1px solid rgba(255, 255, 255, 0.35);
            color: #ffffff;
            font-size: 12px;
            font-weight: 700;
            padding: 4px 12px;
            border-radius: 999px;
        }

        .genz-hero h1 {
            color: #ffffff !important;
            -webkit-text-fill-color: #ffffff !important;
            font-size: 1.88rem !important;
            font-weight: 800 !important;
            margin: 0 0 8px 0 !important;
            line-height: 1.22 !important;
        }

        .genz-hero p {
            color: #f8fafc !important;
            font-size: 0.96rem !important;
            margin: 0 !important;
            opacity: 0.95;
        }

        .genz-summary-banner {
            background: rgba(255, 255, 255, 0.92);
            backdrop-filter: blur(12px);
            border: 1px solid #e2e8f0;
            border-left: 5px solid #ec4899;
            border-radius: 20px;
            padding: 15px 20px;
            color: #1e293b;
            font-size: 0.94rem;
            line-height: 1.6;
            margin-bottom: 20px;
            box-shadow: 0 10px 26px -14px rgba(15, 23, 42, 0.1);
        }

        .genz-kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 14px;
            margin-bottom: 22px;
        }

        @media (max-width: 900px) {
            .genz-kpi-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }

        .genz-kpi-card {
            border-radius: 22px;
            padding: 18px 20px;
            border: 1px solid #e2e8f0;
            box-shadow: 0 12px 26px -16px rgba(15, 23, 42, 0.14);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }

        .genz-kpi-card:hover {
            transform: translateY(-3px);
            box-shadow: 0 16px 32px -14px rgba(124, 58, 237, 0.22);
        }

        .kpi-indigo { background: linear-gradient(145deg, #eef2ff 0%, #ffffff 100%); border-left: 4px solid #6366f1; }
        .kpi-emerald { background: linear-gradient(145deg, #ecfdf5 0%, #ffffff 100%); border-left: 4px solid #10b981; }
        .kpi-rose { background: linear-gradient(145deg, #fff1f2 0%, #ffffff 100%); border-left: 4px solid #f43f5e; }
        .kpi-cyan { background: linear-gradient(145deg, #ecfeff 0%, #ffffff 100%); border-left: 4px solid #06b6d4; }

        .genz-kpi-label {
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #475569;
            margin-bottom: 6px;
        }

        .genz-kpi-value {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.65rem;
            font-weight: 700;
            color: #0f172a;
            line-height: 1.15;
        }

        div[data-testid="stTabs"] [data-baseweb="tab-list"] {
            gap: 8px;
            background: rgba(255, 255, 255, 0.9);
            padding: 7px;
            border-radius: 20px;
            border: 1px solid #e2e8f0;
            margin-bottom: 18px;
            box-shadow: 0 8px 20px -14px rgba(15, 23, 42, 0.1);
        }

        div[data-testid="stTabs"] [data-baseweb="tab"] {
            height: 44px;
            border-radius: 14px;
            padding: 0 18px;
            font-weight: 700;
            color: #475569 !important;
            background: transparent;
        }

        div[data-testid="stTabs"] [aria-selected="true"] {
            background: linear-gradient(135deg, #ec4899 0%, #7c3aed 100%) !important;
            color: #ffffff !important;
            box-shadow: 0 10px 22px -8px rgba(236, 72, 153, 0.5);
        }

        div[data-testid="stTabs"] [aria-selected="true"] p {
            color: #ffffff !important;
        }

        div[data-testid="stPlotlyChart"] > div {
            border-radius: 20px;
            overflow: hidden;
            background: #ffffff;
            border: 1px solid #e2e8f0;
            box-shadow: 0 12px 28px -16px rgba(15, 23, 42, 0.12);
        }

        div[data-testid="stDataFrame"] {
            border-radius: 18px;
            overflow: hidden;
            background: #ffffff;
            border: 1px solid #e2e8f0;
            box-shadow: 0 10px 24px -16px rgba(15, 23, 42, 0.1);
        }

        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #ec4899 0%, #7c3aed 100%);
            color: #ffffff !important;
            border: none;
            border-radius: 14px;
            padding: 0.6rem 1.45rem;
            font-weight: 700;
            box-shadow: 0 12px 24px -10px rgba(236, 72, 153, 0.55);
        }

        .stDownloadButton > button {
            border-radius: 14px;
            font-weight: 700;
            border: 1px solid #cbd5e1;
            background: #ffffff;
            color: #0f172a !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

FILE_KLASIFIKASI = "FP-DM-B-07-HASIL-KLASIFIKASI.xlsx"
SENTIMENT_COLORS = {
    "Positif": "#16A34A",
    "Negatif": "#E11D48",
    "Netral": "#64748B",
}
GENERIC_WORDS = {"health", "center", "community", "service", "mulyorejo", "clinic"}

NEGATIONS = {"no", "not", "nor", "never", "neither"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - NEGATIONS

TYPO_MAP = {
    "dissapointed": "disappointed",
    "dissapoint": "disappoint",
    "experince": "experience",
    "comunity": "community",
    "healt": "health",
    "servise": "service",
    "wont": "will not",
    "cant": "can not",
    "dont": "do not",
    "doesnt": "does not",
    "didnt": "did not",
    "isnt": "is not",
    "arent": "are not",
    "wasnt": "was not",
    "werent": "were not",
}


def simple_stem(word: str) -> str:
    for suffix in ["ing", "ed", "ly", "ies", "s"]:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            if suffix == "ies":
                return word[:-3] + "y"
            return word[: -len(suffix)]
    return word


def preprocess_text(text: str) -> str:
    t = str(text).lower()
    t = re.sub(r"http\S+|www\S+|@\w+|#\w+", " ", t)
    t = re.sub(r"[^a-z'\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    tokens = []
    for tok in t.split():
        tok_clean = tok.strip("'")
        if tok_clean in TYPO_MAP:
            for sub in TYPO_MAP[tok_clean].split():
                if sub not in STOP_WORDS and len(sub) > 1:
                    tokens.append(simple_stem(sub))
            continue
        if tok_clean not in STOP_WORDS and len(tok_clean) > 1:
            tokens.append(simple_stem(tok_clean))
    return " ".join(tokens)


def get_ngrams(text: str, n: int = 1, hide_generic: bool = False):
    words = [w for w in str(text).split() if not (hide_generic and w in GENERIC_WORDS)]
    if n == 1:
        return words
    return [f"{words[i]} {words[i+1]}" for i in range(len(words) - 1)]


def style_plotly_fig(fig, title: str, height: int = 415):
    fig.update_layout(
        template="plotly_white",
        title=dict(
            text=title,
            font=dict(family="Space Grotesk, sans-serif", size=15, color="#0f172a"),
            x=0.03,
            y=0.95,
        ),
        height=height,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f8fafc",
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#1e293b", size=12),
        margin=dict(l=24, r=24, t=72, b=28),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(255, 255, 255, 0.92)",
            bordercolor="#cbd5e1",
            borderwidth=1,
            font=dict(color="#0f172a", size=11.5),
            title=dict(font=dict(color="#0f172a", size=11.5)),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor="#cbd5e1",
        tickfont=dict(color="#334155"),
        title_font=dict(color="#0f172a"),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#e2e8f0",
        linecolor="#cbd5e1",
        tickfont=dict(color="#334155"),
        title_font=dict(color="#0f172a"),
    )
    return fig


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    xls = pd.ExcelFile(path)
    df = pd.read_excel(path, sheet_name=xls.sheet_names[0])
    df["teks_bersih"] = df["teks_bersih"].fillna("").astype(str)
    df["teks_ulasan"] = df["teks_ulasan"].fillna("").astype(str)
    return df


@st.cache_resource
def train_models(df: pd.DataFrame):
    df_model = df[df["teks_bersih"].str.strip() != ""].copy()
    X = df_model["teks_bersih"]
    y = df_model["label_final"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=1500, min_df=2)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    candidates = {
        "Linear SVM": LinearSVC(dual="auto", random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Multinomial Naive Bayes": MultinomialNB(),
    }

    metrics_rows = []
    fitted_models = {}
    labels_order = sorted(y.unique().tolist())

    for name, clf in candidates.items():
        clf.fit(X_train_vec, y_train)
        preds = clf.predict(X_test_vec)
        fitted_models[name] = clf
        metrics_rows.append(
            {
                "Model": name,
                "Accuracy": round(accuracy_score(y_test, preds), 4),
                "Macro F1": round(f1_score(y_test, preds, average="macro", zero_division=0), 4),
                "Weighted F1": round(f1_score(y_test, preds, average="weighted", zero_division=0), 4),
                "preds": preds,
                "cm": confusion_matrix(y_test, preds, labels=labels_order),
                "report": classification_report(y_test, preds, output_dict=True, zero_division=0),
            }
        )

    metrics_df = (
        pd.DataFrame([{k: v for k, v in r.items() if k not in {"preds", "cm", "report"}} for r in metrics_rows])
        .sort_values(by="Macro F1", ascending=False)
        .reset_index(drop=True)
    )
    return vectorizer, fitted_models, metrics_rows, metrics_df, labels_order


# ==========================================
# HEADER & LOAD DATA
# ==========================================
st.markdown(
    """
    <div class="genz-hero">
        <div class="genz-pill-row">
            <span class="genz-pill">⚡ FINAL PROJECT DATA MINING</span>
            <span class="genz-pill">KELAS B • KELOMPOK 07</span>
            <span class="genz-pill">CRISP-DM PIPELINE</span>
        </div>
        <h1>Dashboard Analisis Sentimen Ulasan Puskesmas Mulyorejo Surabaya</h1>
        <p>Eksplorasi ulasan pasien, perbandingan performa model klasifikasi, analisis error, dan uji coba prediksi real-time.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    df = load_data(FILE_KLASIFIKASI)
except FileNotFoundError:
    st.error(f"File `{FILE_KLASIFIKASI}` tidak ditemukan di folder yang sama dengan `app.py`.")
    st.stop()

vectorizer, fitted_models, metrics_rows, metrics_df, labels_order = train_models(df)
svm_acc = metrics_df.loc[metrics_df["Model"] == "Linear SVM", "Accuracy"].values[0] * 100
svm_f1 = metrics_df.loc[metrics_df["Model"] == "Linear SVM", "Macro F1"].values[0]

pos_count = int((df["prediksi_sentimen"] == "Positif").sum())
neg_count = int((df["prediksi_sentimen"] == "Negatif").sum())
neu_count = int((df["prediksi_sentimen"] == "Netral").sum())

# Ringkasan singkat & KPI utama
st.markdown(
    f"""
    <div class="genz-summary-banner">
        <strong>⚡ Ringkasan Singkat:</strong> Dari <strong>{len(df)}</strong> ulasan bersih Puskesmas Mulyorejo Surabaya, hasil klasifikasi memprediksi
        <strong>{pos_count} Positif</strong>, <strong>{neg_count} Negatif</strong>,
        dan <strong>{neu_count} Netral</strong>. Model terbaik <strong>Linear SVM</strong> mencapai akurasi <strong>{svm_acc:.2f}%</strong>
        (Macro F1 <strong>{svm_f1:.4f}</strong>) pada data uji.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="genz-kpi-grid">
        <div class="genz-kpi-card kpi-indigo">
            <div class="genz-kpi-label">Total Data Bersih</div>
            <div class="genz-kpi-value">{len(df)} Ulasan</div>
        </div>
        <div class="genz-kpi-card kpi-emerald">
            <div class="genz-kpi-label">Prediksi Positif</div>
            <div class="genz-kpi-value">{pos_count}</div>
        </div>
        <div class="genz-kpi-card kpi-rose">
            <div class="genz-kpi-label">Prediksi Negatif</div>
            <div class="genz-kpi-value">{neg_count}</div>
        </div>
        <div class="genz-kpi-card kpi-cyan">
            <div class="genz-kpi-label">Best Model (Linear SVM)</div>
            <div class="genz-kpi-value">{svm_acc:.2f}% Acc</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# NAVIGASI TAB
# ==========================================
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. EDA & Pola Ulasan",
        "2. Evaluasi & Klasifikasi",
        "3. Eksplorasi & Filter Data",
        "4. Uji Prediksi Teks Baru",
    ]
)

# ------------------------------------------
# TAB 1: EDA & POLA ULASAN
# ------------------------------------------
with tab1:
    st.subheader("Komposisi Sentimen per Rating & Tahap Pelabelan")
    c_left, c_right = st.columns(2)

    with c_left:
        ct = pd.crosstab(df["rating"], df["prediksi_sentimen"])
        for col in ["Positif", "Negatif", "Netral"]:
            if col not in ct.columns:
                ct[col] = 0
        ct = ct[["Positif", "Negatif", "Netral"]].reset_index()

        fig_rating = go.Figure()
        for sent in ["Positif", "Negatif", "Netral"]:
            fig_rating.add_trace(
                go.Bar(
                    x=ct["rating"].astype(str),
                    y=ct[sent],
                    name=sent,
                    marker_color=SENTIMENT_COLORS[sent],
                    text=ct[sent],
                    textposition="inside",
                    textfont=dict(color="#ffffff", weight="bold"),
                )
            )
        fig_rating.update_layout(barmode="stack", xaxis_title="Rating", yaxis_title="Jumlah Ulasan")
        style_plotly_fig(fig_rating, "Prediksi Sentimen per Rating (1 - 5)")
        st.plotly_chart(fig_rating, width="stretch")

    with c_right:
        stages = (
            pd.DataFrame(
                {
                    "Label Awal": df["label_awal"].value_counts(),
                    "Label Final": df["label_final"].value_counts(),
                    "Prediksi Model": df["prediksi_sentimen"].value_counts(),
                }
            )
            .fillna(0)
            .astype(int)
            .reindex(["Positif", "Negatif", "Netral"])
            .fillna(0)
            .astype(int)
        )
        stages_long = stages.reset_index().melt(
            id_vars="index", var_name="Tahap", value_name="Jumlah"
        ).rename(columns={"index": "Kategori"})

        fig_stages = px.bar(
            stages_long,
            x="Kategori",
            y="Jumlah",
            color="Tahap",
            barmode="group",
            text="Jumlah",
            color_discrete_sequence=["#38BDF8", "#7C3AED", "#EC4899"],
        )
        fig_stages.update_traces(textposition="outside", textfont=dict(color="#0f172a", weight="bold"))
        fig_stages.update_layout(
            xaxis_title="Kategori Sentimen",
            yaxis_title="Jumlah Ulasan",
            yaxis=dict(range=[0, stages_long["Jumlah"].max() * 1.18]),
        )
        style_plotly_fig(fig_stages, "Perbandingan Distribusi Label Awal, Final, & Prediksi")
        st.plotly_chart(fig_stages, width="stretch")

    st.divider()
    st.subheader("Kata / Frasa Dominan per Sentimen")
    o1, o2, o3 = st.columns([1.2, 1.2, 1.6])
    ngram_choice = o1.radio("Jenis N-gram:", ["Unigram (1 kata)", "Bigram (2 kata)"], horizontal=True)
    top_n = o2.slider("Jumlah kata/frasa teratas:", min_value=5, max_value=15, value=10)
    hide_gen = o3.checkbox("Sembunyikan kata umum puskesmas (health, center, community, service, clinic)", value=True)

    n_val = 1 if "Unigram" in ngram_choice else 2
    pos_counter, neg_counter = Counter(), Counter()
    for _, row in df.iterrows():
        grams = get_ngrams(row["teks_bersih"], n=n_val, hide_generic=hide_gen)
        if row["prediksi_sentimen"] == "Positif":
            pos_counter.update(grams)
        elif row["prediksi_sentimen"] == "Negatif":
            neg_counter.update(grams)

    w_left, w_right = st.columns(2)
    with w_left:
        top_pos = pd.DataFrame(pos_counter.most_common(top_n), columns=["Istilah", "Jumlah"]).iloc[::-1]
        fig_pos = px.bar(
            top_pos,
            x="Jumlah",
            y="Istilah",
            orientation="h",
            text="Jumlah",
            color_discrete_sequence=[SENTIMENT_COLORS["Positif"]],
        )
        fig_pos.update_traces(textposition="outside", textfont=dict(color="#0f172a", weight="bold"))
        max_p = top_pos["Jumlah"].max() if len(top_pos) > 0 else 1
        fig_pos.update_layout(
            xaxis_title="Frekuensi",
            yaxis_title="",
            showlegend=False,
            xaxis=dict(range=[0, max_p * 1.16]),
        )
        style_plotly_fig(fig_pos, f"Top {top_n} {ngram_choice.split()[0]} — Positif", height=435)
        st.plotly_chart(fig_pos, width="stretch")

    with w_right:
        top_neg = pd.DataFrame(neg_counter.most_common(top_n), columns=["Istilah", "Jumlah"]).iloc[::-1]
        fig_neg = px.bar(
            top_neg,
            x="Jumlah",
            y="Istilah",
            orientation="h",
            text="Jumlah",
            color_discrete_sequence=[SENTIMENT_COLORS["Negatif"]],
        )
        fig_neg.update_traces(textposition="outside", textfont=dict(color="#0f172a", weight="bold"))
        max_n = top_neg["Jumlah"].max() if len(top_neg) > 0 else 1
        fig_neg.update_layout(
            xaxis_title="Frekuensi",
            yaxis_title="",
            showlegend=False,
            xaxis=dict(range=[0, max_n * 1.16]),
        )
        style_plotly_fig(fig_neg, f"Top {top_n} {ngram_choice.split()[0]} — Negatif", height=435)
        st.plotly_chart(fig_neg, width="stretch")

# ------------------------------------------
# TAB 2: EVALUASI & KLASIFIKASI
# ------------------------------------------
with tab2:
    st.subheader("Perbandingan Model pada Data Uji (Split 80:20 Stratified)")
    m_col1, m_col2 = st.columns([1.15, 1.35])

    with m_col1:
        st.dataframe(metrics_df, width="stretch", hide_index=True)

    with m_col2:
        melted = metrics_df.melt(
            id_vars="Model",
            value_vars=["Accuracy", "Macro F1", "Weighted F1"],
            var_name="Metrik",
            value_name="Skor",
        )
        fig_models = px.bar(
            melted,
            x="Model",
            y="Skor",
            color="Metrik",
            barmode="group",
            text="Skor",
            color_discrete_sequence=["#4F46E5", "#EC4899", "#10B981"],
        )
        fig_models.update_traces(
            texttemplate="%{text:.3f}",
            textposition="outside",
            textfont=dict(color="#0f172a", weight="bold"),
        )
        fig_models.update_layout(xaxis_title="", yaxis_title="Skor Evaluasi", yaxis=dict(range=[0, 1.18]))
        style_plotly_fig(fig_models, "Perbandingan Skor Evaluasi Model (Data Uji)", height=435)
        st.plotly_chart(fig_models, width="stretch")

    st.divider()
    selected_model = st.selectbox(
        "Pilih model untuk detail Confusion Matrix & Classification Report:",
        [r["Model"] for r in metrics_rows],
        index=0,
    )
    info = next(r for r in metrics_rows if r["Model"] == selected_model)

    cm_col, rep_col = st.columns(2)
    with cm_col:
        cm_arr = info["cm"]
        max_val = max(int(cm_arr.max()), 1)
        z_norm = []
        text_colors = []

        for r_idx in range(len(labels_order)):
            row_z = []
            row_txt = []
            for c_idx in range(len(labels_order)):
                val = int(cm_arr[r_idx][c_idx])
                ratio = min(val / max_val, 1.0)
                if val == 0:
                    row_z.append(0.0)
                    row_txt.append("#94a3b8")
                elif r_idx == c_idx:
                    row_z.append(0.55 + 0.45 * ratio)
                    row_txt.append("#ffffff")
                else:
                    row_z.append(0.25 + 0.35 * ratio)
                    row_txt.append("#ffffff" if ratio > 0.25 else "#881337")
            z_norm.append(row_z)
            text_colors.append(row_txt)

        fig_cm = go.Figure(
            data=go.Heatmap(
                z=z_norm,
                x=labels_order,
                y=labels_order,
                colorscale=[
                    [0.0, "#f1f5f9"],
                    [0.24, "#f1f5f9"],
                    [0.25, "#fda4af"],
                    [0.45, "#e11d48"],
                    [0.54, "#e11d48"],
                    [0.55, "#22c55e"],
                    [1.0, "#15803d"],
                ],
                zmin=0,
                zmax=1,
                showscale=False,
                hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>Jumlah: %{customdata}<extra></extra>",
                customdata=cm_arr,
            )
        )

        annotations = []
        for r_idx, y_lbl in enumerate(labels_order):
            for c_idx, x_lbl in enumerate(labels_order):
                val = int(cm_arr[r_idx][c_idx])
                annotations.append(
                    dict(
                        x=x_lbl,
                        y=y_lbl,
                        text=f"<b>{val}</b>",
                        showarrow=False,
                        font=dict(size=15, color=text_colors[r_idx][c_idx]),
                    )
                )

        fig_cm.update_layout(annotations=annotations)
        fig_cm.update_xaxes(side="bottom", title_text="Prediksi")
        fig_cm.update_yaxes(autorange="reversed", title_text="Aktual (label_final)")
        style_plotly_fig(fig_cm, f"Confusion Matrix — {selected_model}", height=395)
        st.plotly_chart(fig_cm, width="stretch")

    with rep_col:
        st.markdown("**Classification Report (Data Uji)**")
        rep_df = pd.DataFrame(info["report"]).transpose().round(4)
        st.dataframe(rep_df, width="stretch")

    st.divider()
    st.subheader("Error Analysis: Perbedaan label_final vs prediksi_sentimen (Keseluruhan Data)")
    diffs = df[df["label_final"] != df["prediksi_sentimen"]]
    st.write(f"Ditemukan **{len(diffs)}** baris berbeda dari **{len(df)}** data bersih.")
    if len(diffs) > 0:
        st.dataframe(
            diffs[["author", "rating", "label_final", "prediksi_sentimen", "teks_ulasan"]],
            width="stretch",
            hide_index=True,
        )

# ------------------------------------------
# TAB 3: EKSPLORASI & FILTER DATA
# ------------------------------------------
with tab3:
    st.subheader("Filter & Unduh Data Ulasan")
    f1, f2, f3 = st.columns(3)
    sent_opts = sorted(df["prediksi_sentimen"].unique().tolist())
    rate_opts = sorted(df["rating"].unique().tolist())

    sel_sent = f1.multiselect("Prediksi Sentimen:", sent_opts, default=sent_opts)
    sel_rate = f2.multiselect("Rating:", rate_opts, default=rate_opts)
    kw = f3.text_input("Cari kata kunci di teks ulasan:", "").strip()

    sub_df = df[df["prediksi_sentimen"].isin(sel_sent) & df["rating"].isin(sel_rate)].copy()
    if kw:
        sub_df = sub_df[sub_df["teks_ulasan"].str.contains(re.escape(kw), case=False, na=False)]

    st.write(f"Menampilkan **{len(sub_df)}** dari **{len(df)}** ulasan.")
    st.dataframe(
        sub_df[["author", "rating", "waktu_ulasan", "teks_ulasan", "teks_bersih", "label_final", "prediksi_sentimen"]],
        width="stretch",
        hide_index=True,
    )

    csv_bytes = sub_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="⬇️ Download Data Terfilter (CSV)",
        data=csv_bytes,
        file_name="FP-DM-B-07-FILTERED-ULASAN.csv",
        mime="text/csv",
    )

# ------------------------------------------
# TAB 4: UJI PREDIKSI TEKS BARU
# ------------------------------------------
with tab4:
    st.subheader("Uji Prediksi Sentimen pada Ulasan Baru")
    user_input = st.text_area(
        "Masukkan teks ulasan (bahasa Inggris sesuai bahasa dataset):",
        value="The doctor explained clearly and the staff were very helpful, though waiting time was a bit long.",
        height=100,
    )
    chosen_model = st.selectbox("Pilih model:", list(fitted_models.keys()), index=0)

    if st.button("Jalankan Prediksi", type="primary"):
        cleaned = preprocess_text(user_input)
        st.caption(f"Hasil `teks_bersih`: `{cleaned if cleaned else '(kosong setelah preprocessing)'}`")
        if cleaned.strip():
            vec = vectorizer.transform([cleaned])
            pred = fitted_models[chosen_model].predict(vec)[0]
            msg = f"Hasil Prediksi (**{chosen_model}**): **{pred}**"
            if pred == "Negatif":
                st.error(msg)
            elif pred == "Positif":
                st.success(msg)
            else:
                st.info(msg)
        else:
            st.warning("Teks tidak menyisakan kata bermakna setelah preprocessing.")