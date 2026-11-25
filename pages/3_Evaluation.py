"""Evaluation — a report card for the extractor against a gold-standard answer key.

Upload your hand-labelled *gold* JSONs and the extractor's *predicted* JSONs
(matched by filename), and this page compares them field-by-field with light
normalisation, reporting:
  - field-level accuracy (fraction of all fields correct),
  - full-document accuracy (fraction of reports where EVERY field is correct),
  - a per-field breakdown (which fields the model botches), and
  - every specific mismatch (report · field: expected vs got).

It's a pure scorer — no extraction happens here (that needs your configured provider
on the main page). Run extraction on the extractor page, download the results, then
drop the JSONs (or the whole results .zip) in here next to your gold answer key.
"""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from pathlib import Path

import streamlit as st

from page_state import keep_widget_state

st.set_page_config(page_title="Evaluation", page_icon=":material/fact_check:", layout="wide")
keep_widget_state()  # keep the extractor's settings when this page is visited

_NUM_RE = re.compile(r"^\s*-?\d+(?:\.\d+)?\s*%?\s*$")


def _normalize(value):
    """Case/number/whitespace-insensitive form so 80 == '80%' and 'Positive' == 'positive'."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        s = value.strip().lower()
        if _NUM_RE.match(s):
            return float(re.search(r"-?\d+(?:\.\d+)?", s).group())
        return re.sub(r"\s+", " ", s)
    if isinstance(value, list):
        return [_normalize(v) for v in value]
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in sorted(value.items())}
    return value


def _match(gold_value, pred_value) -> bool:
    g, p = _normalize(gold_value), _normalize(pred_value)
    if isinstance(g, float) and isinstance(p, float):
        return abs(g - p) <= 1e-6
    if g in (None, "") and p in (None, ""):  # both "absent"
        return True
    return g == p


def _short(value, limit: int = 80) -> str:
    if value is None:
        return "(missing)"
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _load_jsons(files, from_zip: bool = False):
    """Load {filename_stem: dict} from uploaded .json files (or .zip of them)."""
    loaded: dict = {}
    errors: list[str] = []
    for f in files or []:
        if from_zip and f.name.lower().endswith(".zip"):
            try:
                archive = zipfile.ZipFile(io.BytesIO(f.getvalue()))
                for member in archive.namelist():
                    if member.endswith(".json") and Path(member).name != "summary.json":
                        try:
                            loaded[Path(member).stem] = json.loads(archive.read(member).decode("utf-8"))
                        except Exception as exc:  # noqa: BLE001
                            errors.append(f"{member}: {exc}")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{f.name}: {exc}")
            continue
        try:
            loaded[Path(f.name).stem] = json.loads(f.getvalue().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{f.name}: {exc}")
    return loaded, errors


st.title(":material/fact_check: Evaluation")
st.caption(
    "Grade the extractor against a gold-standard answer key. Upload your labelled **gold** "
    "JSONs and the extractor's **predicted** JSONs (or its results `.zip`), matched by filename."
)

left, right = st.columns(2)
gold_files = left.file_uploader(
    "Gold JSONs (your answer key)", type=["json"], accept_multiple_files=True, key="ev_gold"
)
pred_files = right.file_uploader(
    "Predicted JSONs or results .zip (extractor output)",
    type=["json", "zip"], accept_multiple_files=True, key="ev_pred",
)

gold, gold_err = _load_jsons(gold_files)
pred, pred_err = _load_jsons(pred_files, from_zip=True)
for err in gold_err + pred_err:
    st.warning(f"Skipped an unreadable file — {err}", icon=":material/warning:")

common = sorted(set(gold) & set(pred))
only_gold = sorted(set(gold) - set(pred))

if not common:
    st.info(
        "Upload matching **gold** and **predicted** JSONs (same filename) to run the evaluation.",
        icon=":material/info:",
    )
    if gold or pred:
        st.caption(f"Loaded {len(gold)} gold and {len(pred)} predicted, but no filenames match.")
    st.stop()

if only_gold:
    shown = ", ".join(only_gold[:8]) + ("…" if len(only_gold) > 8 else "")
    st.caption(f"{len(only_gold)} gold report(s) had no matching prediction: {shown}")

# --- score ---
# Each graded field ends in one of five ways. An empty field that is empty in the gold
# file too counts as correct for accuracy, and most fields of a schema are empty in most
# reports, so accuracy alone looks better than the extraction is: the values the gold file
# holds ("found") and the values the model gave ("right") are scored apart.
KINDS = ("correct", "wrong", "missed", "invented", "both_empty")
KIND_LABELS = {
    "wrong": "wrong value",
    "missed": "missed (gold has a value, prediction none)",
    "invented": "invented (prediction has a value, gold none)",
}


def _is_empty(value) -> bool:
    """Nothing recorded: null, an empty or blank string, an empty list or object."""
    if isinstance(value, str):
        return not value.strip()
    return value is None or (isinstance(value, (list, dict)) and not value)


def _outcome(gold_value, pred_value) -> str:
    gold_empty, pred_empty = _is_empty(gold_value), _is_empty(pred_value)
    if gold_empty and pred_empty:
        return "both_empty"
    if gold_empty:
        return "invented"
    if pred_empty:
        return "missed"
    return "correct" if _match(gold_value, pred_value) else "wrong"


def _share(numerator: int, denominator: int) -> float | None:
    return round(100 * numerator / denominator, 1) if denominator else None


per_field: dict[str, dict[str, int]] = {}   # field -> count of each outcome
mismatches: list[dict] = []
per_report: list[dict] = []
perfect_reports = 0

for stem in common:
    gold_doc, pred_doc = gold[stem], pred[stem]
    if not isinstance(gold_doc, dict):
        continue
    report_correct = 0
    fields = list(gold_doc.keys())
    for field in fields:
        gold_value = gold_doc.get(field)
        pred_value = pred_doc.get(field) if isinstance(pred_doc, dict) else None
        kind = _outcome(gold_value, pred_value)
        counts = per_field.setdefault(field, dict.fromkeys(KINDS, 0))
        counts[kind] += 1
        if kind in ("correct", "both_empty"):
            report_correct += 1
        else:
            mismatches.append(
                {"report": stem, "field": field, "kind": KIND_LABELS[kind],
                 "expected": _short(gold_value), "got": _short(pred_value)}
            )
    is_perfect = bool(fields) and report_correct == len(fields)
    perfect_reports += int(is_perfect)
    per_report.append(
        {"report": stem, "fields": len(fields), "correct": report_correct, "perfect": is_perfect}
    )

totals = {kind: sum(counts[kind] for counts in per_field.values()) for kind in KINDS}
total_fields = sum(totals.values())
field_accuracy = (totals["correct"] + totals["both_empty"]) / total_fields if total_fields else 0.0
doc_accuracy = perfect_reports / len(common) if common else 0.0
found = _share(totals["correct"], totals["correct"] + totals["wrong"] + totals["missed"])
right = _share(totals["correct"], totals["correct"] + totals["wrong"] + totals["invented"])

st.subheader("Scorecard")
cards = st.columns(4)
cards[0].metric("Field accuracy", f"{field_accuracy:.1%}", border=True)
cards[1].metric("Full-document accuracy", f"{doc_accuracy:.1%}", border=True)
cards[2].metric("Reports evaluated", len(common), border=True)
cards[3].metric("Fields evaluated", total_fields, border=True)
cards = st.columns(4)
cards[0].metric(
    "Gold values found", "–" if found is None else f"{found:.1f}%", border=True,
    help="Of the fields that have a value in the gold file, the share the model filled with that value (recall).",
)
cards[1].metric(
    "Model values right", "–" if right is None else f"{right:.1f}%", border=True,
    help="Of the fields the model filled, the share whose value matches the gold file (precision).",
)
cards[2].metric("Missed values", totals["missed"], border=True,
                help="The gold file has a value; the model left the field empty.")
cards[3].metric("Invented values", totals["invented"], border=True,
                help="The model gave a value where the gold file has none.")

st.subheader("Per-field results")
field_rows = sorted(
    (
        {
            "field": name,
            "accuracy": _share(counts["correct"] + counts["both_empty"], sum(counts.values())),
            "found": _share(counts["correct"], counts["correct"] + counts["wrong"] + counts["missed"]),
            "right": _share(counts["correct"], counts["correct"] + counts["wrong"] + counts["invented"]),
            **{kind: counts[kind] for kind in KINDS},
            "total": sum(counts.values()),
        }
        for name, counts in per_field.items()
    ),
    # Most errors first, so the fields to fix are at the top.
    key=lambda row: (-(row["wrong"] + row["missed"] + row["invented"]), row["accuracy"] or 0),
)
st.dataframe(
    field_rows, hide_index=True, width="stretch",
    column_config={
        "field": st.column_config.TextColumn("Field", pinned=True),
        "accuracy": st.column_config.ProgressColumn("Accuracy", min_value=0, max_value=100, format="%.0f%%"),
        "found": st.column_config.NumberColumn("Gold values found", format="%.0f%%",
                                               help="Recall: of the gold values, the share found."),
        "right": st.column_config.NumberColumn("Model values right", format="%.0f%%",
                                               help="Precision: of the model's values, the share right."),
        "correct": st.column_config.NumberColumn("Correct value"),
        "wrong": st.column_config.NumberColumn("Wrong value"),
        "missed": st.column_config.NumberColumn("Missed"),
        "invented": st.column_config.NumberColumn("Invented"),
        "both_empty": st.column_config.NumberColumn("Both empty"),
        "total": st.column_config.NumberColumn("Total"),
    },
)

st.subheader(f"Mismatches ({len(mismatches)})")
if mismatches:
    st.dataframe(
        mismatches, hide_index=True, width="stretch",
        column_config={
            "report": st.column_config.TextColumn("Report"),
            "field": st.column_config.TextColumn("Field"),
            "kind": st.column_config.TextColumn("Kind"),
            "expected": st.column_config.TextColumn("Expected (gold)"),
            "got": st.column_config.TextColumn("Got (predicted)"),
        },
    )
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=["report", "field", "kind", "expected", "got"])
    writer.writeheader()
    writer.writerows(mismatches)
    st.download_button(
        "Download mismatches (.csv)", buffer.getvalue().encode("utf-8"),
        "eval_mismatches.csv", "text/csv",
    )
else:
    st.success("No mismatches — every graded field matched the gold answer key.", icon=":material/check_circle:")

with st.expander("Per-report detail"):
    st.dataframe(
        per_report, hide_index=True, width="stretch",
        column_config={
            "report": st.column_config.TextColumn("Report"),
            "fields": st.column_config.NumberColumn("Fields"),
            "correct": st.column_config.NumberColumn("Correct"),
            "perfect": st.column_config.CheckboxColumn("All correct"),
        },
    )

st.caption(
    "Matching is case-insensitive with number/whitespace normalisation (`80` = `80%`, "
    "`Positive` = `positive`). Null, an empty string and an empty list all count as empty. "
    "Free-text fields are compared as normalised strings, so wording differences (e.g. `DLBCL` "
    "vs the full name) count as mismatches — keep your gold labels and the schema consistent. "
    "Only fields present in each gold file are graded; extra predicted fields are ignored. "
    "Accuracy counts a field empty in both files as correct; \"Gold values found\" (recall) and "
    "\"Model values right\" (precision) leave those out."
)
