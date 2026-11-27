"""Tests that fail if the findings stop holding.

These are not smoke tests. Each one asserts a claim the memo makes, so that
a change to the model, the split or the routing that would invalidate the
write-up breaks the build instead of quietly shipping.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import corpus  # noqa: E402
import triage  # noqa: E402


@pytest.fixture(scope="module")
def fitted():
    docs = corpus.load()
    train, test = corpus.split(docs)
    return triage.TriageModel().fit(train), test


# --- the data, and what the scope restriction costs --------------------------

def test_split_is_the_corpus_authors_own():
    """Out-of-time by construction: training/ predates test/."""
    train, test = corpus.split(corpus.load())
    assert len(train) == 5501
    assert len(test) == 2189
    assert all(d.split == "training" for d in train)
    assert all(d.split == "test" for d in test)


def test_scope_restriction_is_reported_not_hidden():
    r = corpus.scope_report()
    assert r["documents_in_corpus"] == 10788
    assert r["multi_label_share"] == 0.151
    assert r["share_kept"] == 0.7128


def test_two_of_the_top_ten_categories_do_not_survive():
    """wheat and corn are almost always co-labelled with grain.

    Naming ten categories and shipping eight would be a quiet error, so it is
    asserted here instead.
    """
    present = {d.label for d in corpus.load()}
    assert present == {"earn", "acq", "money-fx", "grain",
                       "crude", "trade", "interest", "ship"}
    assert {"wheat", "corn"} <= set(corpus.TOP10)
    assert not {"wheat", "corn"} & present


def test_the_corpus_is_dominated_by_two_categories():
    _, test = corpus.split(corpus.load())
    big = [d for d in test if d.label in triage.BIG]
    assert round(len(big) / len(test), 3) == 0.813


# --- the model ----------------------------------------------------------------

def test_beats_the_majority_class_baseline_by_a_wide_margin(fitted):
    model, test = fitted
    routed = model.route(test, threshold=0.0)
    overall = sum(r.correct for r in routed) / len(routed)
    majority = max(sum(1 for d in test if d.label == c) for c in {d.label for d in test}) / len(test)
    assert round(overall, 4) == 0.9685
    assert round(majority, 4) == 0.4947


# --- the finding: a single accuracy number hides the tail ---------------------

def test_overall_accuracy_hides_an_eight_point_gap(fitted):
    model, test = fitted
    v = triage.headline_vs_tail(model.route(test, threshold=0.0))
    assert v["accuracy_big_two"] == 0.9837
    assert v["accuracy_tail"] == 0.9024
    assert v["gap_points"] == 8.1
    assert v["accuracy_overall"] > v["accuracy_tail"]


# --- the finding: routing buys accuracy cheaply -------------------------------

def test_escalating_one_in_nine_removes_four_in_five_errors(fitted):
    model, test = fitted
    everything = triage.outcome(model.route(test, 0.0))
    routed = triage.outcome(model.route(test, 0.8))
    assert everything["errors_reaching_client"] == 69
    assert routed["errors_reaching_client"] == 14
    assert routed["coverage"] == 0.8858
    # ~11% of volume to a human, ~80% of errors removed.
    assert 1 - routed["errors_reaching_client"] / everything["errors_reaching_client"] > 0.79


def test_accuracy_commitment_inverts_to_a_coverage(fitted):
    model, test = fitted
    rows = triage.sweep(model, test, [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99])
    assert triage.operating_point(rows, 0.99)["coverage"] == 0.8858
    assert triage.operating_point(rows, 0.995)["coverage"] == 0.7894
    assert triage.operating_point(rows, 0.999)["coverage"] == 0.3243


def test_coverage_falls_as_the_accuracy_promise_rises(fitted):
    model, test = fitted
    rows = triage.sweep(model, test, [0.5, 0.7, 0.9, 0.99])
    covs = [r["coverage"] for r in rows]
    accs = [r["accuracy_on_automated"] for r in rows]
    assert covs == sorted(covs, reverse=True)
    assert accs == sorted(accs)


# --- the finding: the router discovers which categories are hard --------------

def test_escalation_self_targets_the_difficult_categories(fitted):
    model, test = fitted
    rates = {r["category"]: r["escalation_rate"]
             for r in triage.escalation_by_category(model.route(test, 0.8))}
    assert rates["ship"] == 0.5833
    assert rates["earn"] == 0.0471
    # Nothing tells the router which categories are hard; it escalates the
    # worst-performing one more than twelve times as often as the easiest.
    assert rates["ship"] / rates["earn"] > 12


def test_the_largest_error_pair_is_two_monetary_policy_topics(fitted):
    model, test = fitted
    top = triage.confusions(model.route(test, 0.0), top=1)[0]
    assert (top["true"], top["predicted"]) == ("interest", "money-fx")
    assert top["count"] == 16


# --- analyst capacity ---------------------------------------------------------

def test_analyst_hours_scale_with_the_escalated_queue_only(fitted):
    model, test = fitted
    o = triage.outcome(model.route(test, 0.8))
    assert o["analyst_hours_if_fully_manual"] == 27.4
    assert o["analyst_hours_with_triage"] == 3.1
    assert o["analyst_hours_saved_pct"] == 88.6


def test_time_assumption_changes_hours_but_not_the_decision(fitted):
    """The 45s figure is an assumption; the operating point must not depend on it."""
    model, test = fitted
    routed = model.route(test, 0.8)
    fast = triage.outcome(routed, seconds_per_doc=30)
    slow = triage.outcome(routed, seconds_per_doc=90)
    assert fast["analyst_hours_saved_pct"] == slow["analyst_hours_saved_pct"]
    assert fast["analyst_hours_with_triage"] < slow["analyst_hours_with_triage"]
