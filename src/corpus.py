"""Load the Reuters-21578 newswire corpus using its official ModApte split.

The split is the corpus authors' own: documents under training/ were published
before the test cutoff and documents under test/ after it. Using it means the
evaluation is out-of-time by construction, so nothing here can leak.

Scope restriction, stated because it changes the numbers: this module keeps
documents carrying exactly one of the ten most frequent categories. Reuters is
multi-label, and 15% of documents carry more than one topic; a single-label
restriction is the standard benchmark framing (R10) and it is what makes a
confidence-routed triage decision well defined. The count dropped is reported
by `scope_report()` rather than hidden.
"""
from __future__ import annotations

import pathlib
import urllib.request
import zipfile
from dataclasses import dataclass

URL = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/reuters.zip"
ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "reuters"

TOP10 = ["earn", "acq", "money-fx", "grain", "crude",
         "trade", "interest", "ship", "wheat", "corn"]


@dataclass(frozen=True)
class Doc:
    doc_id: str
    split: str          # "training" | "test"
    label: str
    text: str


def ensure_corpus() -> pathlib.Path:
    """Download and unzip the corpus once. Returns the corpus directory."""
    if RAW.exists():
        return RAW
    RAW.parent.mkdir(parents=True, exist_ok=True)
    zpath = RAW.parent / "reuters.zip"
    if not zpath.exists():
        urllib.request.urlretrieve(URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(RAW.parent)
    return RAW


def _all_labels() -> dict[str, list[str]]:
    out = {}
    for line in (ensure_corpus() / "cats.txt").read_text().splitlines():
        parts = line.split()
        if parts:
            out[parts[0]] = parts[1:]
    return out


def load() -> list[Doc]:
    """Single-label documents in the top ten categories, both splits."""
    labels = _all_labels()
    docs = []
    for key, cats in labels.items():
        keep = [c for c in cats if c in TOP10]
        if len(cats) != 1 or len(keep) != 1:
            continue
        split, _, doc_id = key.partition("/")
        text = (ensure_corpus() / key).read_text(errors="replace")
        docs.append(Doc(doc_id=doc_id, split=split, label=keep[0], text=text))
    return docs


def split(docs: list[Doc]) -> tuple[list[Doc], list[Doc]]:
    return ([d for d in docs if d.split == "training"],
            [d for d in docs if d.split == "test"])


def scope_report() -> dict:
    """What the single-label restriction costs, stated rather than buried."""
    labels = _all_labels()
    total = len(labels)
    multi = sum(1 for v in labels.values() if len(v) > 1)
    kept = sum(1 for v in labels.values()
               if len(v) == 1 and v[0] in TOP10)
    return {
        "documents_in_corpus": total,
        "multi_label_documents": multi,
        "multi_label_share": round(multi / total, 4),
        "documents_kept": kept,
        "share_kept": round(kept / total, 4),
        "categories_kept": len(TOP10),
        "categories_in_corpus": len({c for v in labels.values() for c in v}),
    }
