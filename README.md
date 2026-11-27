# Newswire triage: automating a queue without automating the mistakes

Confidence-routed document classification on **Reuters-21578 financial newswire**, built for an **Evalueserve Data & AI application**. The question it answers is not "how accurate is the model" but the one a team selling analyst capacity has to answer: **how much of the queue can we automate, at an accuracy the client will accept, and what does the rest cost in analyst time?**

📄 **[Full memo](reports/memo.md)** · [Model and routing](src/triage.py) · [Corpus loader](src/corpus.py) · [Tests](tests/test_triage.py)

---

## Three findings

**1. The headline accuracy is mostly measuring two categories.** Overall accuracy is **96.85%** against a 49.47% majority-class baseline. But `earn` and `acq` are **81.3% of the volume**, and the other six categories run **8.1 points worse** — 98.37% against 90.24%. The single number answers a question nobody asked.

**2. The biggest error pair is a judgment call, not a modelling gap.** `interest` misread as `money-fx` is **16 of 69 errors — 23% of everything wrong.** Both are monetary-policy stories sharing almost all their vocabulary. The distinction is what the story is *about*, which is exactly the kind of thing domain knowledge supplies and a general-purpose model does not.

**3. Sending 11% of the queue to a human removes 80% of the errors.**

| Accuracy committed | Automated | Errors reaching client | Analyst time saved |
| --- | ---: | ---: | ---: |
| None — automate everything | 100% | **69** | 100% |
| **99.0%** | **88.6%** | **14** | **88.6%** |
| 99.5% | 78.9% | 6 | 78.9% |
| 99.9% | 32.4% | 0 | 32.4% |

A client asks for an accuracy, not a threshold, so coverage is what falls out. On the 2,189-document test queue, fully manual review is **27.4 analyst hours**; with triage at the 99% point it is **3.1**.

## The property that makes it safe

Nothing tells the router which categories are hard. On confidence alone it escalates **58.3% of `ship`** and **4.7% of `earn`** — twelve times more of the worst-performing category than the easiest. When the mix shifts toward harder documents the escalation rate rises by itself, and the error rate doesn't. A fixed sampling rate would sample the easy categories just as hard.

## Honest about scope

Reuters is multi-label and **15.1%** of documents carry more than one topic; this keeps single-label documents in the top ten categories, **71.3%** of the corpus. That restriction **silently removed two of the ten** — `wheat` and `corn` almost never appear without `grain`. I found it after the fact, and it is now a test, because shipping a model described as covering ten categories while it covers eight is the kind of error that survives a long time.

The split is the corpus authors' own ModApte split, so evaluation is out-of-time by construction.

## Run it

```bash
pip install scikit-learn pytest
python -m pytest -q        # 13 tests, ~20s
```

The corpus downloads itself on first use. The tests assert the findings, not just the plumbing — if the escalation stops self-targeting, if the accuracy gap closes, or if the operating points move, the build breaks rather than the memo quietly becoming wrong.

---

Built by Pavitra Seth. The model is deliberately ordinary — TF-IDF over logistic regression — because a better one would move the numbers without changing the shape of the decision.
