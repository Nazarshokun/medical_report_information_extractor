"""App-level checks: saved-OCR reuse (in a temporary copy of the app with its own ocr_cache/),
the Evaluation page, the Schema builder's built-in protection, and page switching.
No model, no network; Surya is replaced by a stand-in that fails if anything starts it.

    .venv-surya/bin/python -B scripts/check_pages_and_ocr_reuse.py
"""
import hashlib, json, os, shutil, sys, tempfile
from pathlib import Path
from types import SimpleNamespace

APP_DIR = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="mrie_test_"))
for name in ("app.py", "presets.py", "page_state.py", "extraction_types.py"):
    shutil.copy(APP_DIR / name, TMP / name)
shutil.copytree(APP_DIR / "config", TMP / "config")
shutil.copytree(APP_DIR / "pages", TMP / "pages")
shutil.copytree(APP_DIR / ".streamlit", TMP / ".streamlit")
os.chdir(TMP)
sys.path.insert(0, str(TMP))

import fitz
import openai
import surya.inference
import streamlit as st
from streamlit.testing.v1 import AppTest


class NoSurya:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("Surya was started")


surya.inference.SuryaInferenceManager = NoSurya
EXTRACT_USERS: list[str] = []


class FakeCompletions:
    def create(self, **kwargs):
        EXTRACT_USERS.append(kwargs["messages"][1]["content"])
        return SimpleNamespace(usage=None, choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content='{"final_diagnosis": "x"}', model_extra={}))])


class FakeOpenAI:
    def __init__(self, base_url=None, api_key=None, **_):
        self.base_url = base_url
        self.chat = SimpleNamespace(completions=FakeCompletions())


openai.OpenAI = FakeOpenAI
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(ok)
    print(("ok    " if ok else "FAIL  ") + name + ("" if ok or not detail else f"   [{detail}]"))


# A "scan": a page with a drawing and no text layer.
doc = fitz.open(); page = doc.new_page(); page.draw_rect(fitz.Rect(72, 100, 300, 300), fill=(0.5, 0.5, 0.5))
SCAN = doc.tobytes(); doc.close()
sha = hashlib.sha256(SCAN).hexdigest()
from importlib.metadata import version
from surya.settings import settings as surya_settings
settings = {"engine": "surya", "version": version("surya-ocr"), "dpi": max(int(surya_settings.IMAGE_DPI_HIGHRES), 72), "max_pages": 150}
cache = TMP / "ocr_cache"; cache.mkdir()
(cache / f"scan__{sha[:8]}.json").write_text(json.dumps({
    "schema_version": 2, "source_file": "scan.pdf", "report_name": "scan.pdf", "sha256": sha, "engine": "pdf-surya",
    "n_chars": 40, "ts": 0,
    "text": "[Page 1]\nIMMUNOHISTOCHEMISTRY: CD30 positive, ALK negative", "ocr_settings": settings,
    # A note of the run that saved it, as records saved before 2026-11-25 may carry.
    "warnings": ["Surya OCR (on-device, llama.cpp) was used for this report.", "Not sent to Claude as a PDF file: an old run's note."],
}), encoding="utf-8")


def fresh() -> AppTest:
    at = AppTest.from_file(str(TMP / "app.py"), default_timeout=120)
    at.run()
    at.selectbox(key="provider").set_value("Custom (OpenAI-compatible)").run()
    at.text_input(key="base_url").set_value("http://127.0.0.1:9/v1")
    at.text_input(key="model_text").set_value("fake-model")
    for key in ("prescreen_skip", "split_multi_report_files"):
        at.checkbox(key=key).uncheck()
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def run_with_pdf(at, name: str, data: bytes):
    uploader = next(u for u in at.file_uploader if u.label.startswith("Upload PDF report files"))
    uploader.set_value([(name, data, "application/pdf")])
    EXTRACT_USERS.clear(); st.cache_data.clear()
    next(b for b in at.button if b.label == "Extract structured information").click()
    at.run()
    return at.session_state["last_run"]["results"][0]


# --- 1. saved OCR reuse in a run (Surya modes) -----------------------------------------------------------
at = fresh()
surya_mode = any("Force Surya" in label for label in at.selectbox(key="pdf_input_mode").options)
check("Surya modes offered here", surya_mode)
at.selectbox(key="pdf_input_mode").set_value("force_surya").run()
result = run_with_pdf(at, "renamed_scan.pdf", SCAN)
check("the saved text is used, Surya is not started", result.success and "CD30 positive" in result.prepared_text and result.text_extraction_method == "pdf-surya",
      f"{result.text_extraction_method} {result.preparation_warnings}")
check("the result says the text was reused", any("was reused" in w for w in result.preparation_warnings), str(result.preparation_warnings))
check("an old run's note saved with the record is not brought back", not any("Not sent to Claude" in w for w in result.preparation_warnings), str(result.preparation_warnings))
check("the model got the saved text", any("CD30 positive" in u for u in EXTRACT_USERS))
check("no duplicate record was written for the new name", sorted(p.name for p in cache.iterdir()) == [f"scan__{sha[:8]}.json"], str(sorted(p.name for p in cache.iterdir())))
at.checkbox(key="reuse_saved_ocr").uncheck()
at.run()
result = run_with_pdf(at, "renamed_scan.pdf", SCAN)
check("with reuse off, OCR is tried again; Surya failing to start fails that file, not the run", (not result.success) and any("Surya" in w for w in result.preparation_warnings) and not any("was reused" in w for w in result.preparation_warnings), str(result.preparation_warnings))
check("no exception", not at.exception, str([e.value for e in at.exception]))

# A PDF read from its own text is not OCR'd, so nothing is saved for it.
doc = fitz.open(); page = doc.new_page(); page.insert_text((72, 100), "PATHOLOGY REPORT. Immunohistochemistry: CD20 positive, CD3 negative. " * 3, fontsize=9)
BORN_DIGITAL = doc.tobytes(); doc.close()
at = fresh()
at.selectbox(key="pdf_input_mode").set_value("native").run()
before = sorted(p.name for p in cache.iterdir())
result = run_with_pdf(at, "digital.pdf", BORN_DIGITAL)
check("native text: extracted, and no record is written to ocr_cache/", result.success and sorted(p.name for p in cache.iterdir()) == before, str(sorted(p.name for p in cache.iterdir())))

# --- 2. Evaluation page ---------------------------------------------------------------------------------------
ev = AppTest.from_file(str(TMP / "pages" / "3_Evaluation.py"), default_timeout=60)
ev.run()
gold = {"cd20": "positive", "cd3": "negative", "ki67": 80, "alk": None, "bcl6": None, "notes": []}
pred = {"cd20": "Positive", "cd3": None, "ki67": "80%", "alk": "negative", "bcl6": None, "notes": None}
ev.file_uploader(key="ev_gold").set_value([("r1.json", json.dumps(gold).encode(), "application/json")])
ev.file_uploader(key="ev_pred").set_value([("r1.json", json.dumps(pred).encode(), "application/json")])
ev.run()
metrics = {m.label: m.value for m in ev.metric}
check("evaluation: no exception", not ev.exception, str([e.value for e in ev.exception]))
check("accuracy counts both-empty as correct (4 of 6)", metrics.get("Field accuracy") == "66.7%", str(metrics))
check("gold values found: 2 of 3 (cd3 missed)", metrics.get("Gold values found") == "66.7%", str(metrics))
check("model values right: 2 of 3 (alk invented)", metrics.get("Model values right") == "66.7%", str(metrics))
check("missed 1, invented 1", metrics.get("Missed values") == "1" and metrics.get("Invented values") == "1", str(metrics))
kinds = sorted(ev.dataframe[1].value["kind"].tolist()) if len(ev.dataframe) > 1 else []
check("mismatch kinds listed", kinds == ["invented (prediction has a value, gold none)", "missed (gold has a value, prediction none)"], str(kinds))

# --- 3. Schema builder: built-in presets are protected -------------------------------------------------------
sb = AppTest.from_file(str(TMP / "pages" / "1_Schema_builder.py"), default_timeout=60)
sb.run()
sb.text_input(key="sb_preset_name").set_value("schema_pet_meta_analysis").run()
next(b for b in sb.button if "Save preset" in b.label).click().run()
check("saving over a shipped preset is refused", any("built-in preset" in e.value for e in sb.error), str([e.value for e in sb.error]))
check("the shipped file is unchanged", (TMP / "config" / "schema_pet_meta_analysis.json").read_bytes() == (APP_DIR / "config" / "schema_pet_meta_analysis.json").read_bytes())

# --- 4. page switching keeps the settings ------------------------------------------------------------------------
at = AppTest.from_file(str(TMP / "app.py"), default_timeout=120)
at.run()
at.selectbox(key="schema_preset").set_value("schema_meta_analysis.json").run()
for target in ("pages/1_Schema_builder.py", "pages/2_Instructions_manager.py", "pages/3_Evaluation.py"):
    at.switch_page(target).run()
    check(f"switch to {target}: no exception", not at.exception, str([e.value for e in at.exception]))
at.switch_page("app.py").run()
check("back on the extractor: preset and its settings kept",
      at.selectbox(key="schema_preset").value == "schema_meta_analysis.json" and at.selectbox(key="instructions_preset").value == "meta_analysis"
      and at.checkbox(key="prescreen_skip").value is False and not at.exception)

shutil.rmtree(TMP)
print(f"\n{sum(RESULTS)} of {len(RESULTS)} checks passed")
sys.exit(0 if all(RESULTS) else 1)
