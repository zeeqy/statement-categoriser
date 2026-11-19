"""Compare all categorisers on the same held-out sets and write reports/.

Run: uv run statements evaluate            (uses local Ollama for the LLM step)
     uv run statements evaluate --no-llm   (skip the LLM step)
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from statements import CATEGORIES
from statements.categorise.data import build_dataset, split_random, split_unseen_merchants
from statements.categorise.hybrid import combine
from statements.categorise.llm import LLMCategoriser, estimate_claude_cost_per_1k
from statements.categorise.models import EmbeddingCategoriser, TfidfCategoriser
from statements.categorise.rules import RulesCategoriser

THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
TARGET_PRECISION = 0.98  # model must be this accurate on rows it keeps (tuned on validation)


def scores(y, pred) -> dict:
    return {
        "accuracy": round(accuracy_score(y, pred), 4),
        "macro_f1": round(
            f1_score(y, pred, average="macro", labels=CATEGORIES, zero_division=0), 4
        ),
    }


def _timed(fn, *a):
    t = time.perf_counter()
    out = fn(*a)
    return out, time.perf_counter() - t


def pick_threshold(conf: np.ndarray, correct: np.ndarray) -> float:
    for t in THRESHOLDS:
        kept = conf >= t
        if kept.any() and correct[kept].mean() >= TARGET_PRECISION:
            return t
    return THRESHOLDS[-1]


def run_split(
    name: str, train: pd.DataFrame, test: pd.DataFrame, use_llm: bool, llm=None, val_split=None
) -> dict:
    # validation mirrors the test split, so the hybrid threshold is tuned on the same kind of
    # rows it will meet (seen merchants vs new merchants); never on the test set
    val_split = val_split or (lambda d: split_random(d, test_frac=0.15, seed=1))
    fit_df, val_df = val_split(train)
    y_test = test.category.tolist()
    res: dict = {"split": name, "n_train": len(train), "n_test": len(test), "models": {}}
    per_1k = lambda s: round(1000 * s / len(test) * 1000, 1)  # noqa: E731  ms per 1k rows

    rules = RulesCategoriser()
    (r_lab, _), dt = _timed(rules.predict_with_conf, test)
    res["models"]["rules"] = scores(y_test, r_lab) | {"ms_per_1k": per_1k(dt), "usd_per_1k": 0}

    fitted, val_f1, val_pred = {}, {}, {}
    for cls in (TfidfCategoriser, EmbeddingCategoriser):
        m = cls().fit(fit_df, fit_df.category)  # fit without validation rows to tune on them
        v_lab, v_conf = m.predict_with_conf(val_df)
        val_f1[m.name] = f1_score(val_df.category, v_lab, average="macro")
        val_pred[m.name] = (v_lab, v_conf)
        _, fit_s = _timed(m.fit, train, train.category)  # refit on all training rows
        (lab, conf), dt = _timed(m.predict_with_conf, test)
        res["models"][m.name] = scores(y_test, lab) | {
            "ms_per_1k": per_1k(dt),
            "usd_per_1k": 0,
            "fit_s": round(fit_s, 2),
        }
        fitted[m.name] = (m, lab, conf)

    llm_lab = None
    if use_llm:
        llm = llm or LLMCategoriser()
        before = (llm.usage.calls, llm.usage.seconds, llm.usage.input_tokens)
        llm_lab = llm.predict(test)
        calls = llm.usage.calls - before[0]
        secs = llm.usage.seconds - before[1]
        res["models"]["llm_zero_shot"] = scores(y_test, llm_lab) | {
            "ms_per_1k": round(1000 * secs / calls * 1000, 1),
            "usd_per_1k": 0,
            "backend": f"{llm.backend.name}:{getattr(llm.backend, 'model', '')}",
            "avg_input_tokens": round((llm.usage.input_tokens - before[2]) / calls, 1),
        }

    # Hybrid: best ML model on validation, threshold tuned on validation
    best = max(val_f1, key=val_f1.get)
    model, m_lab, m_conf = fitted[best]
    v_lab, v_conf = val_pred[best]
    thr = pick_threshold(v_conf, np.array(v_lab) == val_df.category.to_numpy())
    hits = rules.match(test)
    h_lab, src = combine(hits, m_lab, m_conf, llm_lab, thr)
    share = {s: round(src.count(s) / len(src), 4) for s in ("rules", "model", "llm")}
    res["models"]["hybrid"] = scores(y_test, h_lab) | {
        "model": best,
        "threshold": thr,
        "routing": share,
    }
    if llm_lab is not None:
        llm_ms = res["models"]["llm_zero_shot"]["ms_per_1k"]
        res["models"]["hybrid"]["ms_per_1k"] = round(
            res["models"][best]["ms_per_1k"] + share["llm"] * llm_ms, 1
        )
        res["hybrid_sweep"] = []
        for t in THRESHOLDS:
            lab_t, src_t = combine(hits, m_lab, m_conf, llm_lab, t)
            res["hybrid_sweep"].append(
                {"threshold": t, "llm_share": round(src_t.count("llm") / len(src_t), 4)}
                | scores(y_test, lab_t)
            )
    res["claude_haiku_est_usd_per_1k"] = round(estimate_claude_cost_per_1k(test), 4)
    res["confusion_hybrid"] = confusion_matrix(y_test, h_lab, labels=CATEGORIES).tolist()
    return res


def write_reports(results: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    lines = ["# Categoriser comparison (synthetic data)", ""]
    for r in results:
        lines += [
            f"## {r['split']} split  (train {r['n_train']}, test {r['n_test']})",
            "",
            "| model | accuracy | macro-F1 | ms / 1k rows | USD / 1k rows |",
            "|---|---|---|---|---|",
        ]
        for name, m in r["models"].items():
            lines.append(
                f"| {name} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} | "
                f"{m.get('ms_per_1k', '-')} | {m.get('usd_per_1k', 0)} |"
            )
        h = r["models"]["hybrid"]
        lines += [
            "",
            f"Hybrid uses `{h['model']}` with threshold {h['threshold']}; routing {h['routing']}.",
            f"Claude Haiku 5.5 would cost about **${r['claude_haiku_est_usd_per_1k']} "
            "per 1,000 rows** (estimate from prompt length, not measured).",
            "",
        ]
        if "hybrid_sweep" in r:
            lines += [
                "| threshold | share sent to LLM | accuracy | macro-F1 |",
                "|---|---|---|---|",
            ]
            lines += [
                f"| {s['threshold']} | {s['llm_share']:.1%} | {s['accuracy']:.3f} | "
                f"{s['macro_f1']:.3f} |"
                for s in r["hybrid_sweep"]
            ]
            lines.append("")
    (out / "results.md").write_text("\n".join(lines))
    _plot_confusions(results, out)


def _plot_confusions(results: list[dict], out: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    for r in results:
        cm = np.array(r["confusion_hybrid"])
        norm = cm / cm.sum(1, keepdims=True).clip(min=1)
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(CATEGORIES)), CATEGORIES, rotation=45, ha="right")
        ax.set_yticks(range(len(CATEGORIES)), CATEGORIES)
        for i in range(len(CATEGORIES)):
            for j in range(len(CATEGORIES)):
                if cm[i, j]:
                    ax.text(
                        j,
                        i,
                        cm[i, j],
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if norm[i, j] > 0.5 else "black",
                    )
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"Hybrid confusion matrix - {r['split']} split")
        fig.tight_layout()
        fig.savefig(out / f"confusion_{r['split']}.png", dpi=120)
        plt.close(fig)


def main(use_llm: bool = True, out: Path = Path("reports"), personas: int = 6) -> list[dict]:
    df = build_dataset(personas=personas)
    llm = LLMCategoriser() if use_llm else None
    results = [
        run_split("random", *split_random(df), use_llm, llm),
        run_split(
            "unseen_merchant",
            *split_unseen_merchants(df),
            use_llm,
            llm,
            val_split=lambda d: split_unseen_merchants(d, frac=0.2, seed=1),
        ),
    ]
    write_reports(results, out)
    return results
