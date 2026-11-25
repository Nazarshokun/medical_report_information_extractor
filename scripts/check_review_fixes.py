"""Unit checks of the 2026-11-25 review fixes, on made-up data with fake clients.

No model, no network, no OCR, and the real ocr_cache/ is not touched (a temporary folder
stands in for it). It loads the definitions of app.py without starting the UI.

    .venv-surya/bin/python -B scripts/check_review_fixes.py
"""
import hashlib, json, sys, tempfile, time, types
from pathlib import Path
from types import SimpleNamespace

import httpx

APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_DIR))


def load_app_definitions():
    """Everything in app.py before st.set_page_config, as the module `appdefs`."""
    source = (APP_DIR / "app.py").read_text(encoding="utf-8")
    module = types.ModuleType("appdefs")
    module.__file__ = str(APP_DIR / "app.py")
    sys.modules["appdefs"] = module  # dataclasses look their module up here
    exec(compile(source[: source.index("st.set_page_config(")], str(APP_DIR / "app.py"), "exec"), module.__dict__)
    return module


app = load_app_definitions()
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(ok)
    print(("ok    " if ok else "FAIL  ") + name + ("" if ok or not detail else f"   [{detail}]"))


# --- 1. retry budget and the fuller partial ------------------------------------------------------
check("64,000 -> 128,000 when the model allows it", app._next_output_budget(64000, 128000) == 128000)
check("128,000 stays", app._next_output_budget(128000, 128000) == 128000)
check("local 20,000 -> 32,000", app._next_output_budget(20000, app._retry_ceiling("openai", None, "m", 20000)) == 32000)
check("local 40,000 is never cut to 32,000", app._next_output_budget(40000, app._retry_ceiling("openai", None, "m", 40000)) == 40000)
haiku = SimpleNamespace(models=SimpleNamespace(retrieve=lambda model: SimpleNamespace(max_tokens=64000)))
check("Claude's retry stops at the model's own cap (Haiku 4.5: 64,000)", app._retry_ceiling("anthropic", haiku, "claude-haiku-4-5", 64000) == 64000)
check("an unknown Claude cap does not raise the budget", app._retry_ceiling("anthropic", SimpleNamespace(), "claude-x", 64000) == 64000)
long_partial = {"study": "x", "results": [{"o": i, "hr": 1.5} for i in range(41)]}
short_partial = {"study": "x", "results": [{"o": i, "hr": 1.5} for i in range(13)]}
check("candidate size sees list entries", app._candidate_size(long_partial) > app._candidate_size(short_partial))
check("nulls and empty strings do not count", app._filled_values({"a": None, "b": "", "c": [None]}) == 0)
loop = {"id": "x", "diagnosis_text": "y", "additional_markers": [{"marker": "CD3", "value": 2}] * 121}
further = {"id": "x", "diagnosis_text": "y", "additional_markers": [{"marker": "CD3", "value": 2}], "diagnosis": "DLBCL", "conclusion": "z"}
check("a loop's repeats count once", app._filled_values(loop) == 4)
check("an answer that got further through the schema beats a longer loop", app._candidate_size(further) > app._candidate_size(loop))

schema = {"type": "object", "properties": {"study": {"type": "string"}, "results": {"type": "array"}},
          "required": ["study", "results"], "additionalProperties": False}


def truncated(n):
    body = json.dumps({"study": "Example 2026", "results": [{"outcome": f"o{i}", "hr": 1.5} for i in range(n + 1)]})
    return body[: body.rfind('{"outcome"') + 12]


class FakeCompletions:
    def __init__(self, answers):
        self.answers, self.budgets, self.requests = iter(answers), [], []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        self.budgets.append(kwargs.get("max_tokens") or kwargs.get("max_completion_tokens"))
        text, finish = next(self.answers)
        return SimpleNamespace(usage=None, choices=[SimpleNamespace(finish_reason=finish, message=SimpleNamespace(content=text, model_extra={}))])


def fake_client(answers):
    completions = FakeCompletions(answers)
    return SimpleNamespace(base_url="http://127.0.0.1:9/v1", chat=SimpleNamespace(completions=completions)), completions


client, calls = fake_client([(truncated(40), "length"), (truncated(12), "length")])
outcome = app.cached_extract_outcome(
    _client=client, backend="openai", base_url="t1", model="m", instructions="x", schema_json=json.dumps(schema),
    report_text="synthetic", source_file_name="a.txt", report_name="a.txt", json_mode="json_schema",
    temperature=0.1, max_tokens=40000, max_retries=1,
)
check("retry budget is not cut below the user's 40,000", calls.budgets == [40000, 40000], str(calls.budgets))
check("the fuller cut-off answer is kept (41 entries, not 13)", len(outcome.parsed_json["results"]) == 41, str(len(outcome.parsed_json["results"])))
check("status stays truncated", outcome.status_label == "truncated")

# Claude: a cut-off answer is retried no higher than the model's own cap.
class ClaudeStream:
    def __init__(self, message): self.message = message
    def __enter__(self): return self
    def __exit__(self, *exc): return False
    def get_final_message(self): return self.message


class ClaudeMessages:
    def __init__(self): self.budgets = []
    def stream(self, **kwargs):
        self.budgets.append(kwargs["max_tokens"])
        return ClaudeStream(SimpleNamespace(stop_reason="max_tokens", usage=None, content=[SimpleNamespace(type="text", text=truncated(5))]))


claude_messages = ClaudeMessages()
claude = SimpleNamespace(messages=claude_messages, beta=SimpleNamespace(messages=claude_messages),
                         models=SimpleNamespace(retrieve=lambda model: SimpleNamespace(max_tokens=64000)))
app.cached_extract_outcome(
    _client=claude, backend="anthropic", base_url="", model="claude-haiku-4-5", instructions="x", schema_json=json.dumps(schema),
    report_text="synthetic", source_file_name="h.txt", report_name="h.txt", json_mode="off",
    temperature=0.0, max_tokens=64000, max_retries=1,
)
check("Haiku 4.5: the retry stays at 64,000 instead of a refused 128,000", claude_messages.budgets == [64000, 64000], str(claude_messages.budgets))

# --- 2. dates -------------------------------------------------------------------------------------
us = "Biopsy 03/25/2024. Surgery 04/05/2024. Next visit March 5, 2024 and Mar 7th 2024; 12/25/2024."
check("US order is read from the text", app.numeric_date_order(us) == "mdy")
check("US dates", app.dates_in_order(us) == ["2024-03-25", "2024-04-05", "2024-03-05", "2024-03-07", "2024-12-25"], str(app.dates_in_order(us)))
eu = "Біопсія 25.03.2024, операція 04.05.2024, огляд 5 березня 2024; 5th March 2024"
check("day-first order is read from the text", app.numeric_date_order(eu) == "dmy")
check("day-first dates unchanged", app.dates_in_order(eu) == ["2024-03-25", "2024-05-04", "2024-03-05", "2024-03-05"], str(app.dates_in_order(eu)))
check("an ambiguous date alone stays day first", app.dates_in_order("on 03/05/2024") == ["2024-05-03"])
check("12/25/2024 is read even in a day-first text", "2024-12-25" in app.dates_in_order("25.03.2024 and 12/25/2024"))
check("no false month names", app.dates_in_order("Decision 5, 2024; Marker 12 2024; Mayo 3 2024") == [])
ukr = "Дата забору: 05.03.2024. Дата видачі: 11.03.2024. Printed 11/14/2024"
check("one US-style date does not turn a Ukrainian report's dotted dates", app.dates_in_order(ukr) == ["2024-03-05", "2024-03-11", "2024-11-14"], str(app.dates_in_order(ukr)))
check("a part of a US record is read in the record's order", app.dates_in_order("seen 04/05/2024", "mdy") == ["2024-04-05"])
part_events = [{"date": "2024-04-05", "date_as_written": "04/05/2024"}]
app.check_event_dates(part_events, "Visit 04/05/2024.", "mdy")
check("timeline part: the document's order is used, not the part's", part_events[0]["date"] == "2024-04-05" and part_events[0].get("date_verified") is None, str(part_events))
events = [{"date": "2024-04-05", "date_as_written": "04/05/2024"}, {"date": "2024-05-04", "date_as_written": "04/05/2024"}]
app.check_event_dates(events, us)
check("timeline: a US date kept, a day/month swap corrected", events[0].get("date_verified") is None and events[1]["date"] == "2024-04-05", str(events))

# --- 3. splitter ------------------------------------------------------------------------------------
lines = ["[Page 1]", "PATHOLOGY REPORT", "Patient: A", "Diagnosis: one", "Final diagnosis: x", "[Page 2]",
         "continued", "PATHOLOGY REPORT", "Patient: B", "Diagnosis: two"]
text = "\n".join(lines)
report = app.PreparedReport(report_name="f.txt", source_file_name="f.txt", report_text=text, source_kind="plain-text",
                            text_extraction_method="uploaded-text", preparation_warnings=[])
check("the cue gate lets this file through", app.should_attempt_multi_report_split(text))
client, calls = fake_client([('{"report_starts": [1, 8]}', "stop")])
parts = app.split_prepared_report(backend="openai", client=client, base_url="s1", model="m", prepared_report=report, json_mode="json_schema", temperature=0.1)
check("two segments", len(parts) == 2, str(len(parts)))
check("segment 1 is the file's lines 1-7 exactly", parts[0].report_text == "\n".join(lines[:7]))
check("segment 2 starts with its page's marker, then lines 8-10 exactly", parts[1].report_text == "\n".join(["[Page 2]", *lines[7:]]), repr(parts[1].report_text))
request = calls.requests[0]
check("the splitter asks for line numbers with a small budget and a schema", request["max_tokens"] == 512 and request["response_format"]["type"] == "json_schema" and "8| PATHOLOGY REPORT" in request["messages"][1]["content"])
again = app.split_prepared_report(backend="openai", client=client, base_url="s1", model="m", prepared_report=report, json_mode="json_schema", temperature=0.1)
check("a rerun comes from the cache (no second call)", len(calls.requests) == 1 and [p.report_text for p in again] == [p.report_text for p in parts])
client, calls = fake_client([('{"report_starts": [1]}', "stop")])
one = app.split_prepared_report(backend="openai", client=client, base_url="s2", model="m", prepared_report=report, json_mode="json_schema", temperature=0.1)
check("one report: the file is left as it is", one == [report])
client, calls = fake_client([('{"reports": []}', "stop")])
bad = app.split_prepared_report(backend="openai", client=client, base_url="s3", model="m", prepared_report=report, json_mode="json_schema", temperature=0.1)
check("a bad answer keeps the file whole, with a note", len(bad) == 1 and bad[0].report_text == text and "failed" in bad[0].preparation_warnings[-1])
client, calls = fake_client([('{"report_starts": [3, 8, 999]}', "stop")])
odd = app.split_prepared_report(backend="openai", client=client, base_url="s4", model="m", prepared_report=report, json_mode="json_schema", temperature=0.1)
check("lines before the first start join the first report; numbers past the end are dropped", len(odd) == 2 and odd[0].report_text.startswith("[Page 1]"))

client, calls = fake_client([('{"report_starts": [1, 45, 9', "length"), ('{"report_starts": [1]}', "stop")])
cut = app.split_prepared_report(backend="openai", client=client, base_url="s5", model="m", prepared_report=report, json_mode="json_schema", temperature=0.1)
check("a cut-off splitter answer keeps the file whole, with a note", len(cut) == 1 and cut[0].report_text == text and "cut off" in cut[0].preparation_warnings[-1], str(cut[0].preparation_warnings))
app.split_prepared_report(backend="openai", client=client, base_url="s5", model="m", prepared_report=report, json_mode="json_schema", temperature=0.1)
check("...and it is not cached: the next run asks again", len(calls.requests) == 2)
check("the splitter's list has a length limit", app.SPLIT_SCHEMA["properties"]["report_starts"].get("maxItems") == 100)

# --- 4. pre-screen cache --------------------------------------------------------------------------
client, calls = fake_client([("not_report", "stop")])
labels = [app.cached_triage_label(_client=client, backend="openai", base_url="t", model="m", report_text="a cover letter", temperature=0.1) for _ in range(2)]
check("pre-screen answer cached", labels == ["not_report", "not_report"] and len(calls.requests) == 1)
check("local pre-screen keeps its 8-token budget", calls.requests[0]["max_tokens"] == 8)

# --- 5. saved OCR reuse -----------------------------------------------------------------------------
with tempfile.TemporaryDirectory() as tmp:
    app.OCR_CACHE_DIR = Path(tmp)  # never the real ocr_cache/
    pdf = b"%PDF-1.4 synthetic"
    sha = hashlib.sha256(pdf).hexdigest()
    settings = {"engine": "surya", "version": "0.23.0", "dpi": 192, "max_pages": 150}
    prepared = app.PreparedReport(report_name="scan.pdf", source_file_name="scan.pdf", report_text="[Page 1]\nCD20 positive",
                                  source_kind="pdf", text_extraction_method="pdf-surya", preparation_warnings=["Surya OCR was used."])
    first = app.save_ocr_json(prepared, pdf, settings)
    found = app.find_saved_ocr(report_name="scan.pdf", pdf_bytes=pdf, method="pdf-surya", settings=settings)
    check("saved OCR found again with the same settings", found is not None and found.report_text == prepared.report_text and "reused" in found.preparation_warnings[-1])
    check("other settings are not reused", app.find_saved_ocr(report_name="scan.pdf", pdf_bytes=pdf, method="pdf-surya", settings={**settings, "dpi": 150}) is None)
    check("another PDF is not matched", app.find_saved_ocr(report_name="scan.pdf", pdf_bytes=b"other", method="pdf-surya", settings=settings) is None)
    second = app.save_ocr_json(app.replace(prepared, report_name="Copy of scan.pdf"), pdf, settings)
    check("the same PDF under another name overwrites its record", second == first and len(list(Path(tmp).glob("*.json"))) == 1, str(list(Path(tmp).iterdir())))
    tesseract = app.replace(prepared, text_extraction_method="pdf-ocr-auto")
    third = app.save_ocr_json(tesseract, pdf, {"engine": "ocrmypdf", "languages": "eng"})
    check("another engine's record is kept beside it", third != first and len(list(Path(tmp).glob("*.json"))) == 2, str(sorted(p.name for p in Path(tmp).iterdir())))
    # A version-1 record (no settings): reused only if written after the installed Surya.
    old = {"schema_version": 1, "sha256": sha, "engine": "pdf-surya", "text": "old text", "ts": 1.0, "warnings": []}
    (Path(tmp) / f"old__{sha[:8]}.json").write_text(json.dumps(old), encoding="utf-8")
    first.unlink()
    check("an old Surya 2 record is not reused", app.find_saved_ocr(report_name="s", pdf_bytes=pdf, method="pdf-surya", settings=settings) is None)
    old["ts"] = time.time()
    (Path(tmp) / f"old__{sha[:8]}.json").write_text(json.dumps(old), encoding="utf-8")
    installed = app._surya_installed_at()
    reused = app.find_saved_ocr(report_name="s", pdf_bytes=pdf, method="pdf-surya", settings=settings)
    check("a record written after the installed Surya is reused", (installed is None and reused is None) or (reused is not None and reused.report_text == "old text"))

# --- 6. Claude fallback request -------------------------------------------------------------------
class FakeStream:
    def __init__(self, message): self.message = message
    def __enter__(self): return self
    def __exit__(self, *exc): return False
    def get_final_message(self): return self.message


class Recorder:
    def __init__(self, fail_with=None): self.calls, self.fail_with = [], fail_with
    def stream(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail_with: raise self.fail_with
        return FakeStream(SimpleNamespace(stop_reason="end_turn", usage=None, content=[SimpleNamespace(type="text", text="{}")]))


rejection = app.AnthropicBadRequestError("fallbacks is not supported for this model", response=httpx.Response(400, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")), body=None)
plain, beta = Recorder(), Recorder(fail_with=rejection)
claude = SimpleNamespace(messages=plain, beta=SimpleNamespace(messages=beta))
app.claude_final_message(claude, model="claude-opus-5-5", max_tokens=10, messages=[])
check("Opus 5.5 asks for the server-side fallback first", beta.calls[0]["betas"] == ["server-side-fallback-2026-07-01"] and beta.calls[0]["extra_body"] == {"fallbacks": "default"})
check("a rejected fallback option is retried without it", len(plain.calls) == 1 and "betas" not in plain.calls[0])
app.claude_final_message(claude, model="claude-opus-5-5", max_tokens=10, messages=[])
check("...and not asked again for that model", len(beta.calls) == 1 and len(plain.calls) == 2)
plain2, beta2 = Recorder(), Recorder()
app.claude_final_message(SimpleNamespace(messages=plain2, beta=SimpleNamespace(messages=beta2)), model="claude-opus-4-8", max_tokens=10, messages=[])
check("Opus 4.8 goes the plain way", len(plain2.calls) == 1 and not beta2.calls)

# --- 7. prompt wording ----------------------------------------------------------------------------
prompt = app.extraction_prompt({"type": "object"}, "p.pdf", "p.pdf", "TEXT", "published paper")
check("a paper is called a paper", prompt.startswith("Extract structured information from this published paper.") and "Published paper text:\nTEXT" in prompt)
check("the pathology presets keep their wording", app.extraction_prompt({"type": "object"}, "a", "a", "T").startswith("Extract structured information from this pathology report.") and "Pathology report text:\nT" in app.extraction_prompt({"type": "object"}, "a", "a", "T"))
check("presets.document_kind", app.document_kind("schema_meta_analysis.json") == "published paper" and app.document_kind("schema.json") == "pathology report" and app.document_kind("my_own.json") == "pathology report")

print(f"\n{sum(RESULTS)} of {len(RESULTS)} checks passed")
sys.exit(0 if all(RESULTS) else 1)
