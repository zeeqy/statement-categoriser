"""Streamlit demo. Run: uv run streamlit run app/streamlit_app.py

Synthetic data only on the hosted demo. Uploaded PDFs are parsed in memory / a temp file
that is deleted straight away; nothing is stored.
"""

import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # works even if the package isn't installed

from statements.categorise.service import build_categoriser, categorise, make_llm  # noqa: E402
from statements.parser import ParseError, parse  # noqa: E402
from statements.synth.generator import generate  # noqa: E402
from statements.synth.render_pdf import render_maybank  # noqa: E402

st.set_page_config(page_title="Statement categoriser", page_icon="🧾", layout="wide")


@st.cache_resource(show_spinner="Training the categoriser on synthetic data...")
def model():
    return build_categoriser(llm=make_llm())


def parse_bytes(data: bytes):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "statement.pdf"
        p.write_bytes(data)
        return parse(p)


@st.cache_data(show_spinner="Rendering a synthetic Maybank-style statement...")
def sample_pdf(months: int, seed: int) -> bytes:
    df = generate(months=months, seed=seed, opening_balance=2500.0)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "sample.pdf"
        render_maybank(df, p, opening_balance=2500.0)
        return p.read_bytes()


st.title("🧾 Malaysian bank statement categoriser")
st.caption(
    "PDF → transactions → balance check → category. Rules first, a TF-IDF model next, "
    "and an LLM only for rows the model is unsure about. **All data here is synthetic.**"
)

if model().llm is None:
    st.info(
        "**LLM step is off here.** The hosted demo has no Ollama, so rows the TF-IDF model is "
        "unsure about keep the model's best guess instead of going to the LLM. On new merchants "
        "that scores 0.887 macro-F1, against 0.926 for the full hybrid with the LLM. Run it "
        "locally with Ollama and `LLM_BACKEND=ollama` for the full hybrid."
    )

tab_demo, tab_results = st.tabs(["Try it", "Model comparison"])

with tab_demo:
    src = st.radio(
        "Statement", ["Synthetic sample", "Upload a PDF (Maybank layout)"], horizontal=True
    )
    if src == "Synthetic sample":
        c1, c2 = st.columns(2)
        months = c1.slider("Months", 1, 6, 3)
        seed = c2.number_input("Seed (a different fake person)", 100, 999, 101)
        pdf_bytes = sample_pdf(months, int(seed))
        st.download_button("Download the sample PDF", pdf_bytes, "synthetic_statement.pdf")
    else:
        st.info("Processed in memory and deleted straight away. Nothing is stored.")
        up = st.file_uploader("Statement PDF", type="pdf")
        pdf_bytes = up.getvalue() if up else None

    if pdf_bytes:
        try:
            res = parse_bytes(pdf_bytes)
        except ParseError as e:
            st.error(str(e))
            st.stop()

        tx = categorise(model(), res.transactions)
        bad = int((~tx.reconciles).sum())
        m = st.columns(4)
        m[0].metric("Transactions", len(tx))
        m[1].metric("Rows failing balance check", bad)
        m[2].metric("Closing balance matches", "yes" if res.closing_ok else "no")
        m[3].metric("Sent to LLM", f"{(tx.source == 'llm').mean():.0%}")
        if bad:
            st.warning("Some rows don't reconcile with the running balance; check them below.")

        out = tx[tx.direction == "DR"].copy()
        out["month"] = pd.to_datetime(out.date).dt.to_period("M").astype(str)
        c1, c2 = st.columns(2)
        by_cat = out.groupby("category", as_index=False).amount.sum().sort_values("amount")
        c1.plotly_chart(
            px.bar(
                by_cat,
                x="amount",
                y="category",
                orientation="h",
                title="Spending by category",
                labels={"amount": "RM"},
            ),
            width="stretch",
        )
        by_month = out.groupby(["month", "category"], as_index=False).amount.sum()
        c2.plotly_chart(
            px.bar(
                by_month,
                x="month",
                y="amount",
                color="category",
                title="Spending per month",
                labels={"amount": "RM"},
            ),
            width="stretch",
        )
        st.dataframe(
            tx[
                [
                    "date",
                    "description",
                    "direction",
                    "amount",
                    "balance",
                    "category",
                    "source",
                    "reconciles",
                ]
            ],
            width="stretch",
            hide_index=True,
        )
        st.download_button("Download CSV", tx.to_csv(index=False), "transactions.csv")

with tab_results:
    metrics = ROOT / "reports" / "metrics.json"
    if metrics.exists():
        st.markdown(
            "Same held-out test sets for every model. The **unseen-merchant** split holds out "
            "whole shops, like a new merchant appearing on your statement."
        )
        for r in json.loads(metrics.read_text()):
            rows = [
                {"model": k, **{c: v.get(c) for c in ("accuracy", "macro_f1", "ms_per_1k")}}
                for k, v in r["models"].items()
            ]
            st.subheader(f"{r['split'].replace('_', ' ')} split (test {r['n_test']} rows)")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            img = ROOT / "reports" / f"confusion_{r['split']}.png"
            if img.exists():
                st.image(str(img), width=520)
    else:
        st.write("Run `uv run statements evaluate` to create the reports.")
