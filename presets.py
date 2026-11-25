"""The schemas shipped with the app: their label, instructions and recommended settings.

One list for every page. The extractor (app.py) shows the labels in its "Schema preset"
dropdown and, when a preset is picked, selects the instructions that belong to it and
sets the five options in `settings` (pre-screen, splitting, long documents, the
analysis step and the PDF mode; the other sidebar options keep their values). The
Schema builder never saves over these files.

`settings` keys are the sidebar widgets' keys. `document` is what the extraction prompt
calls the text; the pathology presets keep "pathology report", the wording their results
were validated with.
"""

from __future__ import annotations

from dataclasses import dataclass, field

DEFAULT_INSTRUCTIONS = "(default)"  # config/instructions.txt
# Stands for the app's default PDF mode (Surya OCR when it is installed); app.py resolves it.
DEFAULT_PDF_MODE = "default"

# Every preset sets all five options, so what a preset gives does not depend on the
# preset picked before it (a paper preset's "Native text only" must not stay on for
# the next one). These are the app's defaults, right for immunohistochemistry reports.
_IHC = {
    "prescreen_skip": True,
    "split_multi_report_files": True,
    "long_doc_mode": True,
    "reason_first": False,
    "pdf_input_mode": DEFAULT_PDF_MODE,
}
# One clinical document or record that must stay whole. The pre-screen only lets
# immunohistochemistry reports through, so it is off for everything else.
_WHOLE = {**_IHC, "prescreen_skip": False, "split_multi_report_files": False}
# A published paper: whole, in one call, from its own text.
_PAPER = {**_WHOLE, "long_doc_mode": False, "reason_first": False, "pdf_input_mode": "native"}

# What the settings are called in the sidebar, for the note shown after a preset sets them.
SETTING_LABELS = {
    "prescreen_skip": "Pre-screen and skip non-pathology documents",
    "split_multi_report_files": "Split files with multiple reports",
    "long_doc_mode": "Read long documents in parts",
    "reason_first": "Analyse before filling the fields",
    "pdf_input_mode": "PDF text preparation",
}
SETTING_VALUE_LABELS = {
    "native": "Native text only",
    "force_surya": "Force Surya OCR",
    "auto_ocr_fallback": "Auto: native text, OCR if short or low quality",
}


@dataclass(frozen=True)
class Preset:
    label: str
    instructions: str = DEFAULT_INSTRUCTIONS  # file stem in config/instructions/
    document: str = "pathology report"
    settings: dict = field(default_factory=dict)


PRESETS: dict[str, Preset] = {
    "schema.json": Preset("Full — all dedicated marker fields", settings=_IHC),
    "schema_fast.json": Preset("Fast / free-form — metadata + all-markers catch-all", settings=_IHC),
    "schema_ukr.json": Preset("Ukrainian — full", settings=_IHC),
    "ebv_markers.json": Preset("EBV markers — EBER, LMP1, EBNA coded 0/1/2", instructions="ebv_final_instruction", settings=_IHC),
    "ebv_new_v2.json": Preset("EBV status — report type, EBV result, diagnosis", instructions="ebv_new_v2", settings=_IHC),
    "schema_discharge.json": Preset(
        "Discharge summary — registry registration fields",
        instructions="discharge_summary", document="discharge summary", settings={**_IHC, "prescreen_skip": False},
    ),
    "schema_timeline.json": Preset(
        "Clinical timeline — dated events from discharge / lab / CT / PET-CT / pathology",
        instructions="clinical_timeline", document="clinical document", settings={**_IHC, "prescreen_skip": False},
    ),
    "schema_lupia.json": Preset(
        "LUPIAE study — REDCap variables, importable",
        instructions="lupia", document="patient record", settings={**_WHOLE, "reason_first": True},
    ),
    "schema_page_check.json": Preset(
        "Page check — is each item written on the target page",
        instructions="page_check", document="medical document", settings={**_WHOLE, "long_doc_mode": False},
    ),
    "schema_page_check_core.json": Preset(
        "LUPIAE core fields with the page of each value",
        instructions="page_check_core", document="medical document", settings={**_WHOLE, "long_doc_mode": False},
    ),
    "schema_meta_analysis.json": Preset(
        "Meta-analysis — study description and every numerical result",
        instructions="meta_analysis", document="published paper", settings=_PAPER,
    ),
    "schema_pet_meta_analysis.json": Preset(
        "PET meta-analysis — REDCap registry variables, importable",
        instructions="pet_meta_analysis", document="published paper", settings=_PAPER,
    ),
}

# Compared case-insensitively: macOS and Windows disks treat Schema.json and schema.json alike.
BUILTIN_SCHEMAS = frozenset(name.lower() for name in PRESETS)
DEFAULT_DOCUMENT = "pathology report"


def document_kind(schema_name: str | None) -> str:
    """What the extraction prompt calls the text for this schema preset."""
    preset = PRESETS.get(schema_name or "")
    return preset.document if preset else DEFAULT_DOCUMENT
