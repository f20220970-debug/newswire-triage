# Automating a newswire queue without automating the mistakes

**Built for an Evalueserve Data & AI application.** The brief I set myself came from Pallab Kumar Deb's line about domain-led AI — *"AI built into the specific judgment calls our clients face every day, not AI that just looks good in a demo."* A demo reports accuracy. A decision reports how much of the queue you can hand to a machine, at an accuracy the client will accept, and what the rest costs in analyst time.

**Data:** Reuters-21578 financial newswire, 10,788 documents, using the corpus authors' own ModApte split — so the evaluation is out-of-time by construction and nothing can leak. Code in [`src/`](../src), checks in [`tests/`](../tests).

---

## What I restricted, and what it cost

Reuters is multi-label: **15.1%** of documents carry more than one topic. Confidence routing needs a single decision per document, so I kept documents with exactly one of the ten most frequent categories — **7,690 of 10,788, or 71.3%**.

**That restriction silently removed two of the ten categories.** `wheat` and `corn` almost never appear without `grain` alongside them, so under a single-label rule they vanish entirely. I found this after the fact and it is now asserted as a test, because shipping a model described as covering ten categories while it covers eight is the kind of error that survives a long time.

The remaining eight split 5,501 train / 2,189 test.

## The headline number is misleading

| Measure | Result |
| --- | ---: |
| Overall accuracy | **96.85%** |
| Majority-class baseline | 49.47% |
| Accuracy on `earn` + `acq` | **98.37%** |
| Accuracy on the other six | **90.24%** |

**`earn` and `acq` are 81.3% of the volume.** So "96.9% accurate" is largely a measurement of two categories, and the six that remain — shipping, monetary policy, interest rates, trade, crude, grain — run **8.1 points worse**. Those are usually the ones a client is actually watching.

Reporting the single figure would not be wrong. It would just answer a question nobody asked.

## Where the errors are is a domain problem, not a modelling one

The largest single error pair is **`interest` misread as `money-fx` — 16 of 69 errors, 23% of everything the model gets wrong.** Both are monetary-policy stories and share almost all their vocabulary: central banks, rates, currency, intervention. A general-purpose model has no way to separate them, because the distinction isn't lexical — it's a judgment about what the story is *about*.

That is the case for domain-led AI stated concretely. More training data on these two categories would help a little. Knowing that a story about a central bank defending a currency is `money-fx` and a story about the same bank's policy rate is `interest` is what an analyst brings.

## The decision: coverage against an accuracy commitment

A client doesn't ask for a confidence threshold. They ask for an accuracy. So the useful inversion is: **given an accuracy you'll commit to, how much can you automate?**

| Accuracy committed | Threshold | Automated | Errors reaching client | Analyst time saved |
| --- | ---: | ---: | ---: | ---: |
| None (automate everything) | — | 100% | **69** | 100% |
| 99.0% | 0.80 | **88.6%** | **14** | **88.6%** |
| 99.5% | 0.90 | 78.9% | 6 | 78.9% |
| 99.9% | 0.99 | 32.4% | 0 | 32.4% |

**The line worth acting on is the second one.** Sending **11.4%** of the queue to a human removes **80% of the errors** that would otherwise reach the client — 69 down to 14. The last stretch is expensive: going from 99.0% to 99.9% costs another 56 points of coverage to remove the remaining 14 errors.

On the 2,189-document test queue at an assumed 45 seconds per document, fully manual review is **27.4 analyst hours**. With triage at the 99% operating point it is **3.1 hours**.

## The router finds the hard categories on its own

Nothing tells the system which topics are difficult. It escalates on confidence alone — and the escalation rate tracks difficulty almost exactly:

| Category | Escalated at the 99% operating point |
| --- | ---: |
| ship | **58.3%** |
| money-fx | 42.5% |
| interest | 40.7% |
| grain | 30.0% |
| crude | 19.8% |
| trade | 14.7% |
| acq | 10.1% |
| earn | **4.7%** |

**Twelve times more of `ship` goes to a human than `earn`.** This is the property that makes the design defensible in production: when the mix shifts toward harder stories, the escalation rate rises by itself and the error rate doesn't. A fixed per-category rule would not do that, and a fixed sampling rate would sample the easy categories just as hard as the difficult ones.

## What I would check before this went near a client

1. **Multi-label.** 15% of real documents have more than one topic, and I excluded them. A production version routes on per-label confidence; the operating point would move.
2. **Whether the confidence is calibrated.** It is ranked well enough to route on, which is all this uses, but I haven't measured whether 0.80 means 80%. If the commitment is contractual, that needs isotonic calibration and a reliability curve.
3. **The 45-second assumption.** It changes the hours, not the decision — the share of time saved is identical at 30s and 90s, which is asserted as a test. Real handling time by category would sharpen the business case.
4. **Drift.** Reuters is a 1987 corpus read in one pass. A live queue needs the escalation rate itself monitored: a rising rate is the early signal that the language has moved.
5. **What an error costs by category.** All 69 errors count equally here. They won't in practice, and an asymmetric cost changes the operating point more than a better model would.

## What this does not claim

- The model is ordinary on purpose. TF-IDF over logistic regression, no tuning beyond `class_weight="balanced"`. A transformer would lift the numbers and would not change the shape of the decision, which is the point being made.
- Accuracy figures are on a single out-of-time split, not cross-validated across periods.
- Analyst time is an assumption, labelled as one.
- The corpus is 1987 financial newswire. It stands in for a document queue; it is not evidence about any current client's documents.
