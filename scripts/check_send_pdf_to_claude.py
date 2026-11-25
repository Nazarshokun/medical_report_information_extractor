"""Headless check of "Send the PDF itself to Claude".

Runs app.py with Streamlit's AppTest and a stand-in for the Anthropic client that records every
request and answers with a fixed JSON. No network, no API key, no model, no OCR, and nothing is
written to ocr_cache/. It checks what is sent (the PDF as a document block, then the question),
the fall-back to text when the model rejects a file, the page limit, and that nothing changes
with the option off.

    .venv-surya/bin/python -B scripts/check_send_pdf_to_claude.py [a.pdf]

With a PDF given, that file is used as the born-digital document instead of a generated one.
"""
import base64
import json
import os
import sys
import time
from types import SimpleNamespace

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(APP_DIR)
sys.path.insert(0, APP_DIR)

import anthropic
import fitz
import streamlit as st
from streamlit.testing.v1 import AppTest

# What the stand-in model answers: valid against config/schema_meta_analysis.json.
ANSWER = json.dumps({
    "article_type": "systematic_review_or_meta_analysis",
    "study_label": "Example 2026",
    "first_author": "Example",
    "year": 2026,
    "title": "A made-up review",
    "journal": "Journal of Examples",
    "doi": None,
    "registration": None,
    "country": None,
    "design": None,
    "population": None,
    "n_total": None,
    "age": None,
    "male_percent": None,
    "intervention": None,
    "comparator": None,
    "follow_up": None,
    "recruitment_period": None,
    "funding": None,
    "characteristics": [],
    "results": [],
    "not_extractable": None,
    "quality_notes": None,
    "extraction_confidence": "high",
    "extraction_confidence_reason": "made-up answer of the stand-in model"
})

CALLS: list[dict] = []
MODE = {"reject_pdf": False}


def has_pdf(kwargs) -> bool:
    content = kwargs["messages"][0]["content"]
    return isinstance(content, list) and any(block.get("type") == "document" for block in content)


def user_text(kwargs) -> str:
    """The text of a request's user message (the app sends it as cached blocks or as one string)."""
    content = kwargs["messages"][0]["content"]
    if isinstance(content, str):
        return content
    return "".join(block.get("text", "") for block in content if block.get("type") == "text")


def system_text(kwargs) -> str:
    system = kwargs.get("system", "")
    return system if isinstance(system, str) else "".join(block.get("text", "") for block in system)


class FakeStream:
    def __init__(self, message):
        self.message = message

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self.message


class FakeMessages:
    """client.messages and client.beta.messages: the app streams every Claude request."""

    def stream(self, **kwargs):
        CALLS.append(kwargs)
        if MODE["reject_pdf"] and has_pdf(kwargs):
            raise RuntimeError("simulated 400 invalid_request_error: the PDF does not fit the context window")
        text = "pathology" if "fast document classifier" in system_text(kwargs) else ANSWER
        return FakeStream(SimpleNamespace(stop_reason="end_turn", usage=None, content=[SimpleNamespace(type="text", text=text)]))


class FakeAnthropic:
    def __init__(self, api_key=None, base_url=None, **_):
        self.messages = FakeMessages()
        self.beta = SimpleNamespace(messages=self.messages)


anthropic.Anthropic = FakeAnthropic


def make_pdf(pages: int, text: str | None, password: str | None = None) -> bytes:
    doc = fitz.open()
    for number in range(pages):
        page = doc.new_page()
        if text:
            page.insert_text((72, 100), f"{text} Page {number + 1}.", fontsize=11)
        else:
            page.draw_rect(fitz.Rect(72, 100, 300, 300), fill=(0.6, 0.6, 0.6))   # a "scan": drawing, no text layer
    if password:
        data = doc.tobytes(encryption=fitz.PDF_ENCRYPT_AES_256, user_pw=password, owner_pw=password)
    else:
        data = doc.tobytes()
    doc.close()
    return data


if len(sys.argv) > 1:
    PAPER = open(sys.argv[1], "rb").read()
else:
    PAPER = make_pdf(3, "Interim PET was read with the Deauville score. Hazard ratio 3.05 (95% CI 2.63 to 3.54).")
PAPER_TEXT = "\n".join(page.get_text("text") for page in fitz.open(stream=PAPER, filetype="pdf"))
MARKER = next(word for word in PAPER_TEXT.split() if len(word) > 7)      # a word only the document's text holds
SCAN = make_pdf(2, None)
LONG = make_pdf(601, "Immunohistochemistry: CD20 positive, CD3 negative, Ki-67 80%.")   # one page over the limit
LOCKED = make_pdf(1, "Secret report.", password="pw")

checks: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    checks.append((name, bool(ok), detail))
    print(("ok    " if ok else "FAIL  ") + name + (f"   [{detail}]" if detail and not ok else ""))


def fresh() -> AppTest:
    at = AppTest.from_file("app.py", default_timeout=300)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def to_claude(at: AppTest, option: bool = True) -> AppTest:
    at.selectbox(key="provider").set_value("Anthropic (Claude)").run()
    at.text_input(key="api_key").set_value("test-key")
    at.checkbox(key="allow_phi_egress").check()
    at.checkbox(key="save_ocr_reusable").uncheck()        # the test must not write into ocr_cache/
    at.selectbox(key="schema_preset").set_value("schema_meta_analysis.json")
    at.selectbox(key="instructions_preset").set_value("meta_analysis")
    if option:
        at.checkbox(key="send_pdf_file").check()
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def extract(at: AppTest, files: list[tuple[str, bytes]]) -> list:
    uploader = next(u for u in at.file_uploader if u.label.startswith("Upload PDF report files"))
    uploader.set_value([(name, data, "application/pdf") for name, data in files])
    CALLS.clear()
    st.cache_data.clear()            # the app caches outcomes; every scenario must reach the model
    next(b for b in at.button if b.label == "Extract structured information").click()
    started = time.time()
    at.run()
    assert not at.exception, [str(e.value)[:400] for e in at.exception]
    print(f"      run took {time.time() - started:.1f} s, {len(CALLS)} request(s)")
    return at.session_state["last_run"]["results"]


# ---- 1. the control ---------------------------------------------------------------------------------
at = fresh()
box = at.checkbox(key="send_pdf_file")
check("default provider (LM Studio): the box is there, off and disabled", box.value is False and box.disabled is True)
at = to_claude(fresh(), option=False)
box = at.checkbox(key="send_pdf_file")
check("Anthropic provider: the box is enabled and off by default", box.value is False and box.disabled is False)
check("the consent text names the PDF files", any("the PDF files" in w.value for w in at.sidebar.warning))
check(
    "the meta-analysis preset selects its instructions and the options for papers",
    at.selectbox(key="instructions_preset").value == "meta_analysis"
    and not any(at.checkbox(key=key).value for key in ("prescreen_skip", "split_multi_report_files", "long_doc_mode", "reason_first"))
    and at.selectbox(key="pdf_input_mode").value == "native",
)

# ---- 2. option on, with splitting, long documents, the pre-screen and the default PDF mode on ---------
at = to_claude(fresh())
for key in ("prescreen_skip", "split_multi_report_files", "long_doc_mode"):
    at.checkbox(key=key).check()
# The app's default PDF mode (the option labels are what AppTest lists).
surya_offered = any("Force Surya" in label for label in at.selectbox(key="pdf_input_mode").options)
at.selectbox(key="pdf_input_mode").set_value("force_surya" if surya_offered else "auto_ocr_fallback").run()
print("      PDF text preparation setting:", at.selectbox(key="pdf_input_mode").value)
results = extract(at, [("paper.pdf", PAPER), ("scan.pdf", SCAN)])
by_name = {r.report_name: r for r in results}
paper, scan = by_name["paper.pdf"], by_name["scan.pdf"]
check("two results, both succeeded", len(results) == 2 and all(r.success for r in results), str([(r.report_name, r.status_label, r.error_message) for r in results]))
check("both marked as sent as a file", paper.text_extraction_method == "pdf-file" and scan.text_extraction_method == "pdf-file")
check("status valid against the schema", paper.status_label == "valid" and scan.status_label == "valid", f"{paper.status_label}/{scan.status_label} {paper.validation_errors[:2]}")
check("the paper keeps its native text for the record", "[Page 1]" in paper.prepared_text and MARKER in paper.prepared_text)
check("the scan has no text and is still extracted", scan.prepared_text.strip() == "" and scan.success)
check("no warnings on either", paper.preparation_warnings == [] and scan.preparation_warnings == [])
pdf_calls = [c for c in CALLS if has_pdf(c)]
triage = [c for c in CALLS if "fast document classifier" in system_text(c)]
check("three requests: pre-screen of the paper's text, then one file request per PDF", len(CALLS) == 3 and len(pdf_calls) == 2 and len(triage) == 1, str(len(CALLS)))
call = next(c for c in pdf_calls if "paper.pdf" in c["messages"][0]["content"][1]["text"])
blocks = call["messages"][0]["content"]
check("request: document block first, then one text block", [b["type"] for b in blocks] == ["document", "text"])
source = blocks[0]["source"]
check("request: base64 application/pdf that decodes to the uploaded file", source["type"] == "base64" and source["media_type"] == "application/pdf" and base64.standard_b64decode(source["data"]) == PAPER)
question = blocks[1]["text"]
check("request: the question carries the schema and the file name, not the paper's text", '"article_type"' in question and "paper.pdf" in question and "attached PDF" in question and MARKER not in question and len(question) < 30000, str(len(question)))
instructions = open("config/instructions/meta_analysis.txt", encoding="utf-8").read()
check("request: the instructions are the system prompt", system_text(call) == instructions)
check(
    "request: only the documented arguments, with the server-side refusal fallback",
    set(call) == {"model", "max_tokens", "system", "messages", "betas", "extra_body"}
    and call["betas"] == ["server-side-fallback-2026-07-01"] and call["extra_body"] == {"fallbacks": "default"},
    str(sorted(call)),
)
sidebar_model = at.text_input(key="model_text").value
sidebar_cap = at.number_input(key="max_tokens_anthropic").value
check("request: model and output cap from the sidebar", call["model"] == sidebar_model and call["max_tokens"] == sidebar_cap, f"{call['model']} {call['max_tokens']}")
size_mb = len(json.dumps(call["messages"])) / 1048576
check("request size well under 32 MB", size_mb < 32, f"{size_mb:.1f} MB")
print(f"      request body: {size_mb:.1f} MB")

# ---- 3. the model rejects the file: the text goes instead ---------------------------------------------------
MODE["reject_pdf"] = True
at = to_claude(fresh())
results = extract(at, [("paper.pdf", PAPER), ("scan.pdf", SCAN)])
by_name = {r.report_name: r for r in results}
paper, scan = by_name["paper.pdf"], by_name["scan.pdf"]
check("rejected file: the paper is extracted from its text", paper.success and paper.text_extraction_method == "pdf-native")
check("rejected file: the result says so", any("could not be processed by the model" in w and "simulated 400" in w for w in paper.preparation_warnings), str(paper.preparation_warnings))
text_calls = [c for c in CALLS if not has_pdf(c) and "fast document classifier" not in system_text(c)]
check("rejected file: the text request quotes the paper", len(text_calls) == 1 and "Published paper text:" in user_text(text_calls[0]) and MARKER in user_text(text_calls[0]))
check("rejected file: a scan has no text to fall back on and fails with the model's message", (not scan.success) and scan.status_label == "failed" and "simulated 400" in (scan.error_message or ""), str(scan.error_message))
MODE["reject_pdf"] = False

# ---- 4. a file over the page limit goes as text, with a note -----------------------------------------------------
at = to_claude(fresh())
at.selectbox(key="pdf_input_mode").set_value("native").run()      # so that the text path does not start OCR here
results = extract(at, [("long.pdf", LONG), ("paper.pdf", PAPER)])
by_name = {r.report_name: r for r in results}
long_doc, paper = by_name["long.pdf"], by_name["paper.pdf"]
check("601 pages: sent as text", long_doc.success and long_doc.text_extraction_method == "pdf-native" and not any(has_pdf(c) and "long.pdf" in c["messages"][0]["content"][1]["text"] for c in CALLS))
check("601 pages: the note gives the reason", any("Not sent to Claude as a PDF file: it has 601 pages, above the limit of 600" in w for w in long_doc.preparation_warnings), str(long_doc.preparation_warnings))
check("the other file of the same run still goes as a file", paper.text_extraction_method == "pdf-file" and paper.success)

# ---- 5. option off: nothing changes ----------------------------------------------------------------------------------
at = to_claude(fresh(), option=False)
at.selectbox(key="pdf_input_mode").set_value("native").run()
for key in ("long_doc_mode", "prescreen_skip", "split_multi_report_files"):
    at.checkbox(key=key).uncheck()
at.run()
results = extract(at, [("paper.pdf", PAPER)])
check("option off: the paper goes as text in one request, as before", len(CALLS) == 1 and not has_pdf(CALLS[0]) and results[0].text_extraction_method == "pdf-native" and results[0].success)
check("option off: the text request is the app's usual prompt, naming a published paper", user_text(CALLS[0]).startswith("Extract structured information from this published paper.") and user_text(CALLS[0]).rstrip().endswith(results[0].prepared_text.rstrip()[-200:]))

failed = [name for name, ok, _ in checks if not ok]
print(f"\n{len(checks) - len(failed)} of {len(checks)} checks passed" + (": FAILED " + "; ".join(failed) if failed else ""))
sys.exit(1 if failed else 0)
