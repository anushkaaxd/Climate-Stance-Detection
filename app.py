"""Simple Streamlit UI for the Hindi/Bengali climate-stance classifier.

Run:
    .venv\\Scripts\\streamlit.exe run app.py
"""

import io
import time
import hashlib
from collections import Counter

import pandas as pd
import streamlit as st

from main import StanceClassifier

st.set_page_config(page_title="Climate Stance · Hindi / Bengali", page_icon="🌍", layout="centered")

LABELS = ("in_favour", "against", "neutral")
ICON = {"in_favour": "✅", "against": "❌", "neutral": "➖"}
NAME = {"in_favour": "In favour", "against": "Against", "neutral": "Neutral"}
RENDER = {"in_favour": st.success, "against": st.error, "neutral": st.info}

EXAMPLES = {
    "Hindi · favour": "जलवायु परिवर्तन एक वास्तविक संकट है, सरकार को तुरंत कार्बन उत्सर्जन कम करना चाहिए।",
    "Hindi · against": "जलवायु परिवर्तन सिर्फ एक अफवाह है, वैज्ञानिक पैसे के लिए झूठ बोल रहे हैं।",
    "Hindi · neutral": "जलवायु परिवर्तन पर अगले महीने एक सेमिनार आयोजित किया जाएगा।",
    "Bengali · favour": "জলবায়ু পরিবর্তন একটি বাস্তব সংকট, সরকারকে অবিলম্বে কার্বন নিঃসরণ কমাতে হবে।",
    "Bengali · against": "জলবায়ু পরিবর্তন শুধু একটা গুজব, বিজ্ঞানীরা টাকার জন্য মিথ্যা বলছে।",
    "Bengali · neutral": "আগামী মাসে জলবায়ু পরিবর্তন নিয়ে একটি সেমিনার হবে।",
}


@st.cache_resource(show_spinner="Loading the model — first visit only, then it stays in memory…")
def get_classifier() -> StanceClassifier:
    return StanceClassifier()


def use_example(text: str) -> None:
    st.session_state.comment = text


def decide(evidence: dict, scale: float) -> tuple[str, float, dict]:
    """Turn raw favour/against evidence into a label at a given neutral weight."""
    pf, pa = evidence["favour"], evidence["against"]
    neu = max(0.0, 1.0 - max(pf, pa)) * scale
    scores = {"in_favour": pf, "against": pa, "neutral": neu}
    total = sum(scores.values()) or 1.0
    scores = {k: v / total for k, v in scores.items()}
    label = max(scores, key=scores.get)
    return label, scores[label], scores


def classify_many(texts: list[str]) -> list[dict]:
    clf = get_classifier()
    results: list[dict] = []
    chunk = 64
    bar = st.progress(0.0, text="Classifying…")
    for start in range(0, len(texts), chunk):
        batch = texts[start : start + chunk]
        results.extend(clf.predict_many(batch))
        done = start + len(batch)
        bar.progress(min(1.0, done / len(texts)), text=f"Classifying… {done}/{len(texts)}")
    bar.empty()
    return results


@st.cache_data
def read_csv(data: bytes) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(data), encoding=encoding)
        except Exception:
            continue
    raise ValueError("Could not read the file as CSV.")


def show_summary(results: list[dict]) -> None:
    total = len(results)
    counts = Counter(r["label"] for r in results)
    cols = st.columns(3)
    for col, label in zip(cols, LABELS):
        n = counts.get(label, 0)
        pct = 100.0 * n / total if total else 0.0
        col.metric(f"{ICON[label]} {NAME[label]}", f"{n} ({pct:.1f}%)")


st.title("🌍 Climate-change stance")
st.caption("Is this Hindi or Bengali comment **in favour**, **against**, or **neutral** about climate change?")

# Load the model now, while the page is drawing, instead of on the first click.
# st.cache_resource keeps it for the life of the process, so this is free after
# the first run; the spinner above only appears on an actual cache miss.
get_classifier()

tab_single, tab_csv = st.tabs(["Single comment", "CSV file"])

with tab_single:
    if "comment" not in st.session_state:
        st.session_state.comment = ""

    st.text_area("Comment", key="comment", height=130, placeholder="यहाँ हिंदी या बांग्ला में टिप्पणी लिखें…")

    st.write("Try an example:")
    cols = st.columns(3)
    for i, (name, text) in enumerate(EXAMPLES.items()):
        cols[i % 3].button(name, on_click=use_example, args=(text,), use_container_width=True)

    if st.button("Classify", type="primary", use_container_width=True, key="classify_one"):
        text = st.session_state.comment.strip()
        if not text:
            st.warning("Write a comment first.")
        else:
            with st.spinner("Classifying…"):
                result = get_classifier().predict(text)

            RENDER[result["label"]](
                f"{ICON[result['label']]} **{NAME[result['label']]}** — confidence {result['confidence']:.1%}"
            )
            st.caption(f"Detected language: `{result['language']}`")

            st.write("**Scores**")
            for label in LABELS:
                score = result["scores"][label]
                st.write(f"{NAME[label]} — {score:.1%}")
                st.progress(score)

with tab_csv:
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])

    if uploaded is None:
        st.info("Upload a CSV, pick the comment column, then classify.")
    else:
        file_key = hashlib.sha256(uploaded.getvalue()).hexdigest()
        if st.session_state.get("csv_key") != file_key:
            st.session_state["csv_key"] = file_key
            st.session_state.pop("csv_results", None)

        try:
            df = read_csv(uploaded.getvalue())
        except Exception as exc:
            st.error(str(exc))
            df = None

        if df is not None and len(df.columns):
            default = next(
                (i for i, c in enumerate(df.columns) if str(c).lower() in ("text", "comment")), 0
            )
            column = st.selectbox("Column containing the comment", list(df.columns), index=default)
            st.caption(f"{len(df)} rows · {df[column].notna().sum()} non-empty comments")

            if st.button("Classify file", type="primary", use_container_width=True, key="classify_csv"):
                texts = df[column].fillna("").astype(str).tolist()
                if not any(t.strip() for t in texts):
                    st.warning("That column is empty.")
                else:
                    start = time.perf_counter()
                    st.session_state["csv_results"] = classify_many(texts)
                    st.session_state["csv_seconds"] = time.perf_counter() - start
                    st.session_state["result_column"] = column

            results = st.session_state.get("csv_results")
            if results and st.session_state.get("result_column") == column:
                method = st.radio("Classification method", ["Original facets", "Direct claim NLI", "Hybrid NLI + facets"], horizontal=True)
                scale = st.slider(
                    "Neutral sensitivity",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.3,
                    step=0.05,
                    help="Lower = more In favour / Against. Higher = more Neutral.",
                )

                tuned = []
                for r in results:
                    label, conf, scores = decide(r["evidence"], scale)
                    if method != "Original facets":
                        scores = r["direct"] if method == "Direct claim NLI" else {k: (scores[k] + r["direct"][k])/2 for k in LABELS}
                        label = max(scores, key=scores.get)
                        conf = scores[label]
                    tuned.append({**r, "label": label, "confidence": conf, "scores": scores})

                st.subheader("Summary")
                show_summary(tuned)

                if scale == 0.0 and Counter(r["label"] for r in tuned).get("against", 0) == 0:
                    st.warning(
                        "Even with neutral switched off, no comment reaches 'Against'. "
                        "That means the model finds no opposition evidence in the text — "
                        "check the 'against' column below, and check the language column "
                        "says hi/bn (not 'other')."
                    )

                st.subheader("Per comment")
                table = pd.DataFrame(
                    [
                        {
                            "comment": r["text"],
                            "language": r["language"],
                            "label": r["label"],
                            "confidence": round(r["confidence"], 3),
                            "favour": round(r["scores"]["in_favour"], 3),
                            "against": round(r["scores"]["against"], 3),
                            "neutral": round(r["scores"]["neutral"], 3),
                        }
                        for r in tuned
                    ]
                )
                st.dataframe(table, use_container_width=True, hide_index=True)

                st.caption(f"Inference (all methods, includes cache hits): {st.session_state.get('csv_seconds',0):.2f} seconds")
                from evaluation import normalize, metrics
                options = ["No ground truth"] + list(df.columns)
                truth_col = st.selectbox("Ground-truth label column", options, index=options.index("stance") if "stance" in options else 0)
                if truth_col != "No ground truth":
                    truth = [normalize(v) for v in df[truth_col]]
                    valid = [i for i,t in enumerate(truth) if t is not None and str(df[column].fillna("").iloc[i]).strip()]
                    if valid:
                        y = [truth[i] for i in valid]
                        pred = [tuned[i]["label"] for i in valid]
                        m, cm = metrics(y,pred)
                        st.subheader("Evaluation")
                        st.caption(f"{len(valid)} labelled non-empty rows; {len(df)-len(valid)} excluded. Slider tuning on these rows is not independent test evaluation.")
                        for c,(k,v) in zip(st.columns(4),m.items()): c.metric(k,f"{v:.1%}")
                        st.write("Confusion matrix (actual rows, predicted columns)")
                        st.dataframe(pd.DataFrame(cm,index=LABELS,columns=LABELS))
                        comparison=[]
                        for name in ["Original facets (0.30)","Direct claim NLI","Hybrid (0.30)"]:
                            pp=[]
                            for i in valid:
                                r=results[i]; _,_,sc=decide(r["evidence"],0.3)
                                if name.startswith("Direct"): sc=r["direct"]
                                elif name.startswith("Hybrid"): sc={k:(sc[k]+r["direct"][k])/2 for k in LABELS}
                                pp.append(max(sc,key=sc.get))
                            mm,_=metrics(y,pp); comparison.append({"Method":name,**{k:round(v*100,2) for k,v in mm.items()}})
                        st.write("Fixed-method comparison (%)")
                        st.dataframe(pd.DataFrame(comparison),hide_index=True)
                        if "language" in df:
                            rows=[]
                            for lang in df["language"].dropna().unique():
                                ix=[i for i in valid if df["language"].iloc[i]==lang]
                                if ix:
                                    mm,_=metrics([truth[i] for i in ix],[tuned[i]["label"] for i in ix]); rows.append({"Language":lang,"Rows":len(ix),**{k:round(v*100,2) for k,v in mm.items()}})
                            st.write("Language-wise evaluation (%)"); st.dataframe(pd.DataFrame(rows),hide_index=True)
                        table["actual"] = truth
                    else: st.warning("No recognized ground-truth labels.")
                st.download_button("Download predictions",table.to_csv(index=False).encode("utf-8-sig"),"predictions.csv","text/csv")
