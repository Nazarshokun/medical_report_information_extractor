"""Headless end-to-end checks of the extractor page with a fake OpenAI-compatible server.

    .venv-surya/bin/python -B scripts/check_app_flow.py

Provider "Custom" on 127.0.0.1:9, so nothing reaches LM Studio (the app manages LM Studio
only for its own provider) and the fake client answers every request. Text uploads only:
no PDF, so no OCR runs, and nothing is written to ocr_cache/.
"""
import json, os, sys
from pathlib import Path
from types import SimpleNamespace

APP_DIR = str(Path(__file__).resolve().parent.parent)
os.chdir(APP_DIR)
sys.path.insert(0, APP_DIR)

import openai
import streamlit as st
from streamlit.runtime.scriptrunner_utils.exceptions import StopException
from streamlit.testing.v1 import AppTest

CALLS: list[dict] = []
MODE = {"stop_at_extraction": None}
ANSWER = json.dumps({"final_diagnosis": "x"})


class FakeCompletions:
    def create(self, **kwargs):
        system = kwargs["messages"][0]["content"]
        user = kwargs["messages"][1]["content"]
        kind = "triage" if "fast document classifier" in system else "split" if "report_starts" in user else "extract"
        CALLS.append({"kind": kind, "user": user})
        if kind == "triage":
            text = "not_report" if "COVER LETTER" in user else "pathology"
        elif kind == "split":
            text = '{"report_starts": [1]}'
        else:
            if MODE["stop_at_extraction"] is not None and sum(c["kind"] == "extract" for c in CALLS) == MODE["stop_at_extraction"]:
                raise StopException()  # what pressing Stop does to the script thread
            text = ANSWER
        return SimpleNamespace(usage=None, choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=text, model_extra={}))])


class FakeOpenAI:
    def __init__(self, base_url=None, api_key=None, **_):
        self.base_url = base_url
        self.chat = SimpleNamespace(completions=FakeCompletions())
        self.models = SimpleNamespace(list=lambda: [])


openai.OpenAI = FakeOpenAI
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(ok)
    print(("ok    " if ok else "FAIL  ") + name + ("" if ok or not detail else f"   [{detail}]"))


def fresh() -> AppTest:
    at = AppTest.from_file("app.py", default_timeout=120)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    at.selectbox(key="provider").set_value("Custom (OpenAI-compatible)").run()
    at.text_input(key="base_url").set_value("http://127.0.0.1:9/v1")
    at.text_input(key="model_text").set_value("fake-model")
    at.checkbox(key="save_ocr_reusable").uncheck()
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def upload_texts(at, texts: dict[str, str]):
    uploader = next(u for u in at.file_uploader if u.label.startswith("Upload plaintext report files"))
    uploader.set_value([(name, body.encode(), "text/plain") for name, body in texts.items()])


def run(at):
    CALLS.clear()
    st.cache_data.clear()
    next(b for b in at.button if b.label == "Extract structured information").click()
    at.run()
    return at


REPORT = "PATHOLOGY REPORT\nImmunohistochemistry: CD20 positive, CD3 negative. Ki-67 80%.\nDiagnosis: DLBCL"

# --- 1. preset settings follow the schema preset ----------------------------------------------------
at = fresh()
at.selectbox(key="schema_preset").set_value("schema_lupia.json").run()
check("LUPIAE preset: its instructions", at.selectbox(key="instructions_preset").value == "lupia")
check("LUPIAE preset: pre-screen and split off, analysis on",
      at.checkbox(key="prescreen_skip").value is False and at.checkbox(key="split_multi_report_files").value is False
      and at.checkbox(key="reason_first").value is True)
check("the change is named under the dropdown", any("Set for this preset" in c.value for c in at.caption), str([c.value for c in at.caption][:6]))
at.text_area(key="instructions_text").set_value("My own edited instructions.").run()
at.selectbox(key="schema_preset").set_value("schema_timeline.json").run()
check("edited instructions are kept on a preset change", at.text_area(key="instructions_text").value == "My own edited instructions."
      and at.selectbox(key="instructions_preset").value == "lupia")
check("...and the note says so", any("edited instructions were kept" in c.value for c in at.caption))
at.selectbox(key="schema_preset").set_value("schema.json").run()
check("back to the IHC preset: pre-screen and split on again, analysis off",
      at.checkbox(key="prescreen_skip").value and at.checkbox(key="split_multi_report_files").value and not at.checkbox(key="reason_first").value)
check("no exception", not at.exception, str([e.value for e in at.exception]))

# --- 1b. a preset gives the same options whichever preset was picked before it --------------------
at = fresh()
surya_offered = any("Force Surya" in label for label in at.selectbox(key="pdf_input_mode").options)
default_mode = "force_surya" if surya_offered else "auto_ocr_fallback"
at.selectbox(key="schema_preset").set_value("schema_meta_analysis.json").run()
check("paper preset: Native text only, long documents off", at.selectbox(key="pdf_input_mode").value == "native" and at.checkbox(key="long_doc_mode").value is False)
at.selectbox(key="schema_preset").set_value("schema_lupia.json").run()
check("after a paper preset, LUPIAE puts the default PDF mode and long documents back",
      at.selectbox(key="pdf_input_mode").value == default_mode and at.checkbox(key="long_doc_mode").value is True,
      f"{at.selectbox(key='pdf_input_mode').value} {at.checkbox(key='long_doc_mode').value}")
at.selectbox(key="schema_preset").set_value("schema_timeline.json").run()
check("after LUPIAE, the timeline preset turns the analysis step off again", at.checkbox(key="reason_first").value is False)
at.selectbox(key="schema_preset").set_value("schema_meta_analysis.json").run()
at.selectbox(key="schema_preset").set_value("schema.json").run()
check("after a paper preset, the IHC preset puts the default PDF mode back", at.selectbox(key="pdf_input_mode").value == default_mode)
check("no exception", not at.exception, str([e.value for e in at.exception]))

# --- 2. all documents are screened before the first extraction ---------------------------------------
at = fresh()
upload_texts(at, {"a.txt": REPORT + "\nCase A", "b.txt": "COVER LETTER to the registry", "c.txt": REPORT + "\nCase C"})
run(at)
kinds = [c["kind"] for c in CALLS if c["kind"] != "split"]
check("screening first, then the extractions back to back", kinds == ["triage", "triage", "triage", "extract", "extract"], str(kinds))
results = at.session_state["last_run"]["results"]
check("results in file order, the cover letter skipped", [r.report_name for r in results] == ["a.txt", "b.txt", "c.txt"]
      and results[1].status_label == "not_report" and results[0].status_label in ("valid", "schema-warning"), str([(r.report_name, r.status_label) for r in results]))
check("the run is marked complete", at.session_state["last_run"]["complete"] is True)
check("the prompt still says pathology report for the IHC preset",
      next(c for c in CALLS if c["kind"] == "extract")["user"].startswith("Extract structured information from this pathology report."))

# --- 3. a stopped run keeps what it finished ----------------------------------------------------------
at = fresh()
at.checkbox(key="prescreen_skip").uncheck()
upload_texts(at, {f"r{i}.txt": REPORT + f"\nCase {i}" for i in range(4)})
MODE["stop_at_extraction"] = 3
run(at)
MODE["stop_at_extraction"] = None
last = at.session_state["last_run"]
check("stopped at the third extraction: two results kept", len(last["results"]) == 2 and last["complete"] is False and last["expected"] == 4,
      f"{len(last['results'])} {last.get('complete')} {last.get('expected')}")
at.run()  # the next rerun, after the stop
check("the results panel says the run did not finish", any("did not finish" in w.value for w in at.warning), str([w.value[:60] for w in at.warning]))

# --- 4. a big batch is shown 25 reports at a time ----------------------------------------------------------
at = fresh()
at.checkbox(key="prescreen_skip").uncheck()
at.checkbox(key="split_multi_report_files").uncheck()
upload_texts(at, {f"case{i:02d}.txt": REPORT + f"\nCase {i}" for i in range(30)})
run(at)
check("30 results", len(at.session_state["last_run"]["results"]) == 30)
check("a page picker for the details", any(s.label.startswith("Reports shown below (of 30)") for s in at.selectbox))
check("25 report expanders on the first page", len([e for e in at.expander if e.label.startswith("case")]) == 25, str(len(at.expander)))
at.selectbox(key="results_page").set_value("26–30").run()
check("the second page shows the other 5", len([e for e in at.expander if e.label.startswith("case")]) == 5)
check("no exception", not at.exception, str([e.value for e in at.exception]))

# --- 5. the same text twice is screened once (cached) -------------------------------------------------
at = fresh()
upload_texts(at, {"a.txt": REPORT, "copy.txt": REPORT})
run(at)
check("identical texts: one pre-screen call, two extractions", [c["kind"] for c in CALLS if c["kind"] != "split"] == ["triage", "extract", "extract"], str([c["kind"] for c in CALLS]))
print(f"\n{sum(RESULTS)} of {len(RESULTS)} checks passed")
sys.exit(0 if all(RESULTS) else 1)
