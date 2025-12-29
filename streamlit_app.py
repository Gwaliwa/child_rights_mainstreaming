import re, json, math, io, zipfile
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st
import yaml

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

st.set_page_config(page_title="Child Rights Mainstreaming – CSV Generator", layout="wide")
st.title("Child Rights Mainstreaming – CSV Generator")
st.caption("Generates evidence sentences + scores + summaries for CPD / COAR / Policy, with downloads for audit/validation.")

# ------------------ Load locked config + dimensions ------------------
with open("config.yaml", "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

with open("dimensions_keywords.json", "r", encoding="utf-8") as f:
    DIMENSIONS = json.load(f)

MODEL_NAME = CFG["model_name"]
SIM_THRESHOLD = float(CFG["similarity_threshold"])
WEIGHTS = CFG["weights"]
MIN_SENT_CHARS = int(CFG.get("min_sentence_chars", 20))
INSTITUTIONAL_MARKERS = [x.lower() for x in CFG.get("institutional_markers", [])]

_SENT_SPLIT_RE = re.compile(r"(?<=[\.\!\?])\s+(?=[A-Z0-9])")

# Evidence schema (includes context fields for validation/audit)
EVIDENCE_COLS = [
    "doc_name", "doc_type", "policy_category", "dimension",
    "sentence", "weight", "similarity", "match_type",
    "country", "region", "year"
]
SCORES_COLS = ["doc_name", "doc_type", "policy_category", "dimension", "RawWeight", "final_score"]
SUMMARY_COLS = ["doc_type", "policy_category", "dimension", "mean", "median", "n_docs"]

def normalize_text(s):
    return re.sub(r"\s+", " ", str(s or "")).strip()

def split_sentences(text: str) -> List[str]:
    parts = _SENT_SPLIT_RE.split(normalize_text(text))
    return [p for p in parts if len(p) >= MIN_SENT_CHARS]

def year_from_filename(fn: str) -> Optional[int]:
    m = re.search(r"(19\d{2}|20\d{2})", str(fn))
    return int(m.group(1)) if m else None

def pick_policy_category(filename: str) -> str:
    base = str(filename).strip()
    if not base:
        return "Unknown"
    token = re.split(r"[_\- ]+", base)[0]
    return token if token else "Unknown"

def keyword_hit(sentence: str, kws: List[str]):
    s = sentence.lower()
    for kw in kws:
        kw = str(kw or "").strip()
        if not kw:
            continue
        if kw.lower() in s:
            w = float(WEIGHTS.get("semantic", 0.2))
            if len(kw.split()) >= 2:
                w = float(WEIGHTS.get("phrase", 0.25))
            if any(m in s for m in INSTITUTIONAL_MARKERS):
                w = max(w, float(WEIGHTS.get("institutional", 0.3)))
            return True, w, "keyword"
    return False, 0.0, ""

@st.cache_resource(show_spinner=False)
def load_model():
    if SentenceTransformer is None:
        raise RuntimeError("sentence-transformers not installed. Run: pip install -r requirements.txt")
    return SentenceTransformer(MODEL_NAME)

def embed(model, texts: List[str]) -> np.ndarray:
    return np.array(model.encode(texts, show_progress_bar=False, normalize_embeddings=True))

def minmax(df: pd.DataFrame, gcols, vcol):
    def _n(g):
        vmin, vmax = float(g[vcol].min()), float(g[vcol].max())
        g["final_score"] = 0.0 if vmin == vmax else 4.0 * (g[vcol] - vmin) / (vmax - vmin)
        return g
    if df.empty:
        return df.assign(final_score=pd.Series(dtype=float))
    return df.groupby(gcols, as_index=False).apply(_n).reset_index(drop=True)

@dataclass
class EvidenceRow:
    doc_name: str
    doc_type: str
    policy_category: str
    dimension: str
    sentence: str
    weight: float
    similarity: float
    match_type: str
    country: str
    region: str
    year: Optional[int]

def process(
    df: pd.DataFrame,
    doc_type: str,
    text_col: str,
    name_col: str,
    country_col: Optional[str] = None,
    region_col: Optional[str] = None,
    year_col: Optional[str] = None,
    include_policy_category: bool = False,
    use_semantic: bool = True,
):
    model = load_model()

    # Pre-embed keywords per dimension (anchors)
    dim_emb = {d: embed(model, [str(k) for k in kws]) for d, kws in DIMENSIONS.items()}

    rows: List[EvidenceRow] = []

    for _, r in df.iterrows():
        doc_name = str(r.get(name_col, "")).strip()
        text = str(r.get(text_col, "")).strip()
        if not doc_name and not text:
            continue

        country = str(r.get(country_col, "")).strip() if country_col else ""
        region = str(r.get(region_col, "")).strip() if region_col else ""

        year = None
        if year_col:
            try:
                y = r.get(year_col, None)
                if pd.notna(y) and str(y).strip():
                    year = int(float(y))
            except Exception:
                year = None
        if year is None:
            year = year_from_filename(doc_name)

        policy_category = pick_policy_category(doc_name) if include_policy_category else ""

        sents = split_sentences(text)
        if not sents:
            continue

        sent_emb = embed(model, sents) if (use_semantic and sents) else None

        for i, s in enumerate(sents):
            for d, kws in DIMENSIONS.items():
                hit, w, mt = keyword_hit(s, kws)
                if hit:
                    rows.append(EvidenceRow(doc_name, doc_type, policy_category, d, s, float(w), 1.0, mt, country, region, year))
                elif use_semantic:
                    sims = np.dot(dim_emb[d], sent_emb[i])
                    m = float(sims.max()) if sims.size else 0.0
                    if m >= SIM_THRESHOLD:
                        rows.append(EvidenceRow(doc_name, doc_type, policy_category, d, s, float(WEIGHTS.get("semantic", 0.2)), m, "semantic", country, region, year))

    ev = pd.DataFrame([r.__dict__ for r in rows])
    if ev.empty:
        ev = pd.DataFrame(columns=EVIDENCE_COLS)
    else:
        for c in EVIDENCE_COLS:
            if c not in ev.columns:
                ev[c] = ""
        ev = ev[EVIDENCE_COLS]

    if ev.empty:
        sc = pd.DataFrame(columns=SCORES_COLS)
        sm = pd.DataFrame(columns=SUMMARY_COLS)
        return ev, sc, sm

    sc = ev.groupby(["doc_name", "doc_type", "policy_category", "dimension"], as_index=False)["weight"].sum().rename(columns={"weight": "RawWeight"})
    sc = minmax(sc, ["doc_type", "policy_category", "dimension"], "RawWeight")
    sc = sc[SCORES_COLS]

    sm = sc.groupby(["doc_type", "policy_category", "dimension"], as_index=False).agg(
        mean=("final_score", "mean"),
        median=("final_score", "median"),
        n_docs=("doc_name", "nunique"),
    )
    sm = sm[SUMMARY_COLS]
    return ev, sc, sm

# ---------------- UI ----------------
st.sidebar.header("Inputs")
use_semantic = st.sidebar.checkbox("Use semantic matching", value=True)

cpd_file = st.sidebar.file_uploader("CPD (.xlsx)", type=["xlsx"])
coar_file = st.sidebar.file_uploader("COAR (.xlsx)", type=["xlsx"])
policy_file = st.sidebar.file_uploader("Policy (.xlsx)", type=["xlsx"])

def load_xlsx(file):
    return pd.read_excel(file) if file is not None else None

def avg_text_len(series: pd.Series) -> float:
    s = series.fillna("").astype(str)
    return float(s.map(len).mean()) if len(s) else 0.0

def pick_cols(df, label, key_prefix):
    cols = list(df.columns)
    st.subheader(f"{label} configuration")
    st.write("Preview", df.head(3))

    name_col = st.selectbox(f"{label}: document name/filename column", cols, index=0, key=f"{key_prefix}_name")

    preferred = ["content", "context", "extracted_relevent_text", "text", "body", "paragraphs"]
    guess = 1 if len(cols) > 1 else 0
    for p in preferred:
        if p in cols:
            guess = cols.index(p)
            break

    text_col = st.selectbox(f"{label}: extracted text/content column", cols, index=guess, key=f"{key_prefix}_text")

    country_col = st.selectbox(f"{label}: country column (optional)", ["(none)"] + cols, index=0, key=f"{key_prefix}_country")
    region_col = st.selectbox(f"{label}: region column (optional)", ["(none)"] + cols, index=0, key=f"{key_prefix}_region")
    year_col = st.selectbox(f"{label}: year column (optional)", ["(none)"] + cols, index=0, key=f"{key_prefix}_year")

    if name_col == text_col:
        st.error(f"{label}: filename column and text column cannot be the same.")

    mean_len = avg_text_len(df[text_col])
    st.caption(f"{label}: average length of selected text column ≈ {mean_len:.0f} characters.")
    if mean_len < 80:
        st.warning(f"{label}: selected text column looks very short (avg < 80 chars). You may have selected an ID column.")

    return {
        "name_col": name_col,
        "text_col": text_col,
        "country_col": None if country_col == "(none)" else country_col,
        "region_col": None if region_col == "(none)" else region_col,
        "year_col": None if year_col == "(none)" else year_col,
        "valid": (name_col != text_col),
    }

cfg = {}
valid_all = True

cpd_df = load_xlsx(cpd_file)
coar_df = load_xlsx(coar_file)
policy_df = load_xlsx(policy_file)

if cpd_df is not None:
    cfg["cpd"] = pick_cols(cpd_df, "CPD", "cpd")
    valid_all = valid_all and cfg["cpd"]["valid"]
if coar_df is not None:
    cfg["coar"] = pick_cols(coar_df, "COAR", "coar")
    valid_all = valid_all and cfg["coar"]["valid"]
if policy_df is not None:
    cfg["policy"] = pick_cols(policy_df, "Policy", "policy")
    valid_all = valid_all and cfg["policy"]["valid"]

st.divider()
run = st.button("Run analysis", type="primary", disabled=(not cfg or not valid_all))

if run:
    outputs = {}

    with st.spinner("Running analysis... (first run may download the embedding model)"):
        if cpd_df is not None:
            c = cfg["cpd"]
            ev, sc, sm = process(
                cpd_df, "CPD",
                c["text_col"], c["name_col"],
                c["country_col"], c["region_col"], c["year_col"],
                include_policy_category=False,
                use_semantic=use_semantic,
            )
            outputs["all_evidence_sentences_cpd.csv"] = ev
            outputs["all_scores_cpd.csv"] = sc
            outputs["summary_by_doc_type_and_dimension_cpd.csv"] = sm

        if coar_df is not None:
            c = cfg["coar"]
            ev, sc, sm = process(
                coar_df, "COAR",
                c["text_col"], c["name_col"],
                c["country_col"], c["region_col"], c["year_col"],
                include_policy_category=False,
                use_semantic=use_semantic,
            )
            outputs["all_evidence_sentences_coars.csv"] = ev
            outputs["all_scores_coars.csv"] = sc
            outputs["summary_by_doc_type_and_dimension_coars.csv"] = sm

        if policy_df is not None:
            c = cfg["policy"]
            ev, sc, sm = process(
                policy_df, "Policy",
                c["text_col"], c["name_col"],
                c["country_col"], c["region_col"], c["year_col"],
                include_policy_category=True,
                use_semantic=use_semantic,
            )
            outputs["all_evidence_sentences_policy.csv"] = ev
            outputs["all_scores_policy.csv"] = sc
            outputs["summary_by_doc_type_and_dimension_policy.csv"] = sm

    st.success(f"Generated {len(outputs)} output file(s).")

    st.markdown("### Outputs (preview)")
    for fname, df in outputs.items():
        st.write(f"**{fname}** — rows: {len(df):,}")
        st.dataframe(df.head(10), use_container_width=True)

    # Download everything as ZIP
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for fname, df in outputs.items():
            z.writestr(fname, df.to_csv(index=False))
    st.download_button("Download ALL outputs (ZIP)", buf.getvalue(), "crm_all_outputs.zip", "application/zip")

    # Individual downloads
    st.markdown("### Individual downloads")
    for fname, df in outputs.items():
        st.download_button(f"Download {fname}", df.to_csv(index=False).encode("utf-8"), fname, "text/csv")
