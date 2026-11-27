"""Rebuild docs/index.html from the model.  python src/build_docs.py"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import corpus  # noqa: E402
import triage  # noqa: E402

OUT = ROOT / "docs" / "index.html"
REPO = "https://github.com/f20220970-debug/newswire-triage"
THRESHOLDS = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]


def main() -> int:
    docs = corpus.load()
    train, test = corpus.split(docs)
    model = triage.TriageModel().fit(train)
    rows = triage.sweep(model, test, THRESHOLDS)
    routed = model.route(test, 0.8)
    gap = triage.headline_vs_tail(model.route(test, 0.0))
    esc = triage.escalation_by_category(routed)
    conf = triage.confusions(model.route(test, 0.0), top=4)
    scope = corpus.scope_report()
    all_auto = triage.outcome(model.route(test, 0.0))
    op = triage.operating_point(rows, 0.99)

    curve = "".join(
        f"<tr{' class=hi' if r['threshold'] == 0.8 else ''}>"
        f"<td class='n'>{r['threshold']:.2f}</td>"
        f"<td class='n'>{r['coverage'] * 100:.1f}%</td>"
        f"<td class='n'>{r['accuracy_on_automated'] * 100:.2f}%</td>"
        f"<td class='n'>{r['errors_reaching_client']}</td>"
        f"<td class='n'>{r['analyst_hours_with_triage']:.1f}</td></tr>"
        for r in rows)

    peak = max(e["escalation_rate"] for e in esc)
    bars = "".join(
        f"<div class='bar-row'><span class='bar-label'>{e['category']}</span>"
        f"<span class='bar-track'><span class='bar-fill{' hot' if i == 0 else ''}' "
        f"style='width:{e['escalation_rate'] / peak * 100:.1f}%'></span></span>"
        f"<span class='bar-value'>{e['escalation_rate'] * 100:.1f}%</span></div>"
        for i, e in enumerate(esc))

    conf_rows = "".join(
        f"<tr><td>{c['true']}</td><td>{c['predicted']}</td>"
        f"<td class='n'>{c['count']}</td></tr>" for c in conf)

    html = f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Newswire Triage</title>
<style>
:root{{--bg:#fbfaf9;--panel:#fff;--ink:#17171a;--muted:#6a6a72;--line:#e7e4e0;
  --accent:#5b3fa8;--warn:#b4411f;--rule:#dcd8d3}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{
  --bg:#131318;--panel:#1c1c23;--ink:#eceaf0;--muted:#9b99a3;--line:#2b2b35;
  --accent:#b09cf0;--warn:#e87f52;--rule:#33333f}}}}
:root[data-theme="dark"]{{--bg:#131318;--panel:#1c1c23;--ink:#eceaf0;--muted:#9b99a3;
  --line:#2b2b35;--accent:#b09cf0;--warn:#e87f52;--rule:#33333f}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--ink);
  font:16px/1.65 ui-sans-serif,-apple-system,"Segoe UI",Inter,system-ui,sans-serif}}
.wrap{{max-width:880px;margin:0 auto;padding:48px 16px 80px}}
h1{{font-size:clamp(1.7rem,4.5vw,2.4rem);line-height:1.15;margin:0 0 8px;letter-spacing:-.025em}}
h2{{font-size:1.15rem;margin:46px 0 6px;letter-spacing:-.01em}}
.sub{{color:var(--muted);margin:0 0 6px}}
.lede{{color:var(--muted);max-width:62ch;margin:0 0 26px}}
.panel{{background:var(--panel);border:1px solid var(--line);border-radius:12px;
  padding:18px 20px;margin:14px 0;overflow-x:auto}}
.flag{{border-left:3px solid var(--warn)}}
.kpis{{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));margin:24px 0}}
.kpi{{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px 16px}}
.kpi .n{{font-size:1.5rem;font-weight:650;letter-spacing:-.02em;font-variant-numeric:tabular-nums}}
.kpi .l{{color:var(--muted);font-size:.82rem;margin-top:2px}}
table{{width:100%;border-collapse:collapse;font-size:.9rem;font-variant-numeric:tabular-nums}}
th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);white-space:nowrap}}
td.n{{text-align:right}}
th{{color:var(--muted);font-weight:600;font-size:.76rem;text-transform:uppercase;letter-spacing:.05em}}
tbody tr:last-child td{{border-bottom:none}}
tr.hi td{{color:var(--warn);font-weight:600}}
.note{{font-size:.85rem;color:var(--muted);max-width:64ch}}
.bar-row{{display:grid;grid-template-columns:minmax(90px,1fr) 3fr 56px;gap:10px;
  align-items:center;padding:3px 0;font-size:.88rem}}
.bar-label{{color:var(--muted)}}
.bar-track{{background:var(--bg);border:1px solid var(--line);border-radius:999px;height:10px;overflow:hidden}}
.bar-fill{{display:block;height:100%;background:var(--rule);border-radius:999px}}
.bar-fill.hot{{background:var(--warn)}}
.bar-value{{text-align:right;color:var(--muted);font-variant-numeric:tabular-nums}}
a{{color:var(--accent)}}
</style></head><body><div class="wrap">

<h1>Automating a newswire queue without automating the mistakes</h1>
<p class="sub">Reuters-21578 &middot; confidence routing &middot; analyst capacity</p>
<p class="lede">Not &ldquo;how accurate is the model&rdquo; but the question a team selling analyst
capacity has to answer: how much of the queue can we automate, at an accuracy the client
will accept, and what does the rest cost in analyst time?</p>

<div class="kpis">
  <div class="kpi"><div class="n">{op['coverage'] * 100:.1f}%</div><div class="l">automated at 99% accuracy</div></div>
  <div class="kpi"><div class="n">{all_auto['errors_reaching_client']} &rarr; {op['errors_reaching_client']}</div><div class="l">errors reaching the client</div></div>
  <div class="kpi"><div class="n">{gap['gap_points']} pts</div><div class="l">accuracy gap the headline hides</div></div>
  <div class="kpi"><div class="n">{all_auto['analyst_hours_if_fully_manual']:.0f}h &rarr; {op['analyst_hours_with_triage']:.1f}h</div><div class="l">analyst time on the test queue</div></div>
</div>

<h2>The headline number is mostly measuring two categories</h2>
<div class="panel flag">
<table><thead><tr><th>Measure</th><th class='n'>Result</th></tr></thead><tbody>
<tr><td>Overall accuracy</td><td class='n'>{gap['accuracy_overall'] * 100:.2f}%</td></tr>
<tr><td>Accuracy on <code>earn</code> + <code>acq</code> ({gap['share_of_volume_big'] * 100:.1f}% of volume)</td><td class='n'>{gap['accuracy_big_two'] * 100:.2f}%</td></tr>
<tr class='hi'><td>Accuracy on the other six</td><td class='n'>{gap['accuracy_tail'] * 100:.2f}%</td></tr>
</tbody></table>
</div>
<p class="note">The six smaller categories &mdash; shipping, monetary policy, interest rates,
trade, crude, grain &mdash; run <strong>{gap['gap_points']} points worse</strong>, and they are
usually the ones a client is watching. Reporting the single figure would not be wrong; it would
answer a question nobody asked.</p>

<h2>Coverage against an accuracy commitment</h2>
<div class="panel">
<table><thead><tr><th class='n'>Threshold</th><th class='n'>Automated</th>
<th class='n'>Accuracy on automated</th><th class='n'>Errors to client</th>
<th class='n'>Analyst hours</th></tr></thead><tbody>{curve}</tbody></table>
</div>
<p class="note">A client asks for an accuracy, not a threshold, so coverage is what falls out.
<strong>Sending {100 - op['coverage'] * 100:.1f}% of the queue to a human removes
{(1 - op['errors_reaching_client'] / all_auto['errors_reaching_client']) * 100:.0f}% of the errors</strong>
that would otherwise reach the client. The last stretch is expensive: 99.0% to 99.9% costs another
56 points of coverage to remove the remaining {op['errors_reaching_client']}.</p>

<h2>The router finds the hard categories on its own</h2>
<div class="panel">{bars}</div>
<p class="note">Escalation rate by true category at the 99% operating point. Nothing tells the
system which topics are difficult &mdash; it routes on confidence alone, and escalates
<strong>twelve times more</strong> of the worst-performing category than the easiest. When the
mix shifts toward harder documents the escalation rate rises by itself and the error rate
doesn't; a fixed sampling rate would sample the easy categories just as hard.</p>

<h2>Where the errors are is a domain problem</h2>
<div class="panel">
<table><thead><tr><th>True</th><th>Predicted</th><th class='n'>Errors</th></tr></thead>
<tbody>{conf_rows}</tbody></table>
</div>
<p class="note"><code>interest</code> read as <code>money-fx</code> is
<strong>{conf[0]['count']} of {all_auto['errors_reaching_client']} errors</strong>. Both are
monetary-policy stories sharing nearly all their vocabulary &mdash; central banks, rates,
currency, intervention. The distinction is what the story is <em>about</em>, which is what
domain knowledge supplies and a general-purpose model does not.</p>

<h2>Scope, stated rather than buried</h2>
<p class="note">Reuters is multi-label and <strong>{scope['multi_label_share'] * 100:.1f}%</strong>
of documents carry more than one topic. This keeps single-label documents in the top ten
categories &mdash; <strong>{scope['share_kept'] * 100:.1f}%</strong> of the corpus. That restriction
<strong>silently removed two of the ten</strong>: <code>wheat</code> and <code>corn</code> almost
never appear without <code>grain</code>. Found after the fact, now asserted as a test. The split is
the corpus authors' own ModApte split, so evaluation is out-of-time by construction.</p>

<p class="note" style="margin-top:40px">
Built for an Evalueserve Data &amp; AI application. The model is deliberately ordinary &mdash;
TF-IDF over logistic regression &mdash; because a better one would move the numbers without
changing the shape of the decision. &middot;
<a href="{REPO}/blob/main/reports/memo.md">Memo</a> &middot;
<a href="{REPO}/blob/main/src/triage.py">Model and routing</a> &middot;
<a href="{REPO}/blob/main/tests/test_triage.py">13 tests</a> &middot;
<a href="{REPO}">Repository</a>
</p>
</div></body></html>"""

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
