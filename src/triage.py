"""Confidence-routed triage for financial newswire.

The question this answers is not "how accurate is the classifier". It is the
question a team that sells analyst capacity actually has to answer:

    how much of the queue can we automate, at an accuracy the client will
    accept, and what does the remainder cost in analyst time?

So the model is deliberately ordinary -- TF-IDF over a linear classifier --
and the work is in the routing, the evaluation and the failure analysis. A
better model would move the numbers; it would not change the shape of the
decision, which is the thing being demonstrated.

Everything is deterministic: same data, same split, same numbers.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import corpus

# Seconds an analyst spends reading and tagging one newswire item.
# ASSUMPTION, not measured. Tested across 30-90s in the memo.
SECONDS_PER_DOC = 45.0


@dataclass(frozen=True)
class Routed:
    """One test document after routing."""
    doc_id: str
    truth: str
    predicted: str
    confidence: float
    automated: bool

    @property
    def correct(self) -> bool:
        return self.truth == self.predicted


class TriageModel:
    """TF-IDF + multinomial logistic regression, with calibrated-ish scores.

    class_weight="balanced" is deliberate. Without it the classifier is
    dominated by `earn` and `acq`, which are 81% of the corpus, and the tail
    categories -- the ones a client is usually paying attention to -- get
    almost no gradient.
    """

    def __init__(self, c: float = 10.0) -> None:
        self.vec = TfidfVectorizer(sublinear_tf=True, min_df=2,
                                   stop_words="english", ngram_range=(1, 2))
        self.clf = LogisticRegression(max_iter=2000, C=c,
                                      class_weight="balanced")

    def fit(self, docs: list[corpus.Doc]) -> "TriageModel":
        X = self.vec.fit_transform([d.text for d in docs])
        self.clf.fit(X, [d.label for d in docs])
        return self

    def route(self, docs: list[corpus.Doc], threshold: float) -> list[Routed]:
        """Predict, then send low-confidence documents to a human."""
        X = self.vec.transform([d.text for d in docs])
        proba = self.clf.predict_proba(X)
        idx = proba.argmax(axis=1)
        conf = proba.max(axis=1)
        pred = self.clf.classes_[idx]
        return [Routed(d.doc_id, d.label, p, float(c), bool(c >= threshold))
                for d, p, c in zip(docs, pred, conf)]


# --- what the routing is worth -----------------------------------------------

def outcome(routed: list[Routed], seconds_per_doc: float = SECONDS_PER_DOC) -> dict:
    """Coverage, accuracy on the automated stream, and analyst time."""
    n = len(routed)
    auto = [r for r in routed if r.automated]
    esc = [r for r in routed if not r.automated]
    errors = [r for r in auto if not r.correct]
    manual_hours = n * seconds_per_doc / 3600
    actual_hours = len(esc) * seconds_per_doc / 3600
    return {
        "documents": n,
        "automated": len(auto),
        "coverage": round(len(auto) / n, 4),
        "escalated": len(esc),
        "accuracy_on_automated": round(
            sum(r.correct for r in auto) / len(auto), 4) if auto else float("nan"),
        "errors_reaching_client": len(errors),
        "analyst_hours_if_fully_manual": round(manual_hours, 1),
        "analyst_hours_with_triage": round(actual_hours, 1),
        "analyst_hours_saved_pct": round((1 - actual_hours / manual_hours) * 100, 1),
    }


def sweep(model: TriageModel, docs: list[corpus.Doc],
          thresholds: list[float]) -> list[dict]:
    """The coverage/accuracy curve the operating point is chosen from."""
    rows = []
    for t in thresholds:
        row = outcome(model.route(docs, t))
        row["threshold"] = t
        rows.append(row)
    return rows


def operating_point(rows: list[dict], required_accuracy: float) -> dict | None:
    """Highest coverage that still meets an accuracy commitment.

    This is the inversion that matters commercially: a client does not ask
    for a threshold, they ask for an accuracy. Coverage is what falls out.
    """
    ok = [r for r in rows if r["accuracy_on_automated"] >= required_accuracy]
    return max(ok, key=lambda r: r["coverage"]) if ok else None


# --- where a single accuracy number hides the problem -------------------------

BIG = ("earn", "acq")


def headline_vs_tail(routed: list[Routed]) -> dict:
    """Accuracy on the two dominant categories against everything else.

    `earn` and `acq` are 81% of the corpus, so an overall accuracy figure is
    mostly a measurement of those two. The tail is where the judgment is.
    """
    big = [r for r in routed if r.truth in BIG]
    tail = [r for r in routed if r.truth not in BIG]
    acc = lambda rs: round(sum(r.correct for r in rs) / len(rs), 4)
    return {
        "share_of_volume_big": round(len(big) / len(routed), 4),
        "accuracy_overall": acc(routed),
        "accuracy_big_two": acc(big),
        "accuracy_tail": acc(tail),
        "gap_points": round((acc(big) - acc(tail)) * 100, 1),
    }


def escalation_by_category(routed: list[Routed]) -> list[dict]:
    """Which categories the router sends back, without being told which are hard."""
    cats = sorted({r.truth for r in routed})
    out = []
    for c in cats:
        rs = [r for r in routed if r.truth == c]
        esc = [r for r in rs if not r.automated]
        out.append({"category": c, "documents": len(rs), "escalated": len(esc),
                    "escalation_rate": round(len(esc) / len(rs), 4)})
    return sorted(out, key=lambda r: -r["escalation_rate"])


def confusions(routed: list[Routed], top: int = 5) -> list[dict]:
    """The error pairs, which is where the domain knowledge sits."""
    from collections import Counter
    wrong = Counter((r.truth, r.predicted) for r in routed if not r.correct)
    return [{"true": a, "predicted": b, "count": n}
            for (a, b), n in wrong.most_common(top)]
