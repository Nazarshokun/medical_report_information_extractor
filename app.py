from __future__ import annotations

import base64
import csv
import hashlib
import io
import ipaddress
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, replace
from html import unescape as html_unescape
from pathlib import Path
from urllib.parse import urlparse

import fitz
import streamlit as st
from jsonschema import Draft202012Validator
from openai import BadRequestError, OpenAI, UnprocessableEntityError

# ExtractionOutcome lives in its own module so @st.cache_data can pickle it reliably
# (a class defined in the re-executed main script fails under the multipage app).
from extraction_types import ExtractionOutcome
from page_state import keep_widget_state
from presets import (
    DEFAULT_DOCUMENT,
    DEFAULT_INSTRUCTIONS,
    DEFAULT_PDF_MODE,
    PRESETS,
    SETTING_LABELS,
    SETTING_VALUE_LABELS,
    document_kind,
)

try:
    # Optional: only needed for the Anthropic (Claude) backend. The app still
    # runs for OpenAI-compatible and local providers when this is missing.
    from anthropic import Anthropic
    from anthropic import BadRequestError as AnthropicBadRequestError

    ANTHROPIC_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on local environment
    Anthropic = None
    ANTHROPIC_AVAILABLE = False

    class AnthropicBadRequestError(Exception):
        """Stands in for anthropic.BadRequestError when the SDK is missing."""

try:
    # Optional: Apple Vision on-device OCR (macOS only). Pulls Pillow + pyobjc.
    from ocrmac import ocrmac as ocrmac_engine

    OCRMAC_AVAILABLE = True
except Exception:  # pragma: no cover - macOS-only, optional
    ocrmac_engine = None
    OCRMAC_AVAILABLE = False

APP_TITLE = "Medical Report Information Extractor"
CONFIG_DIR = Path(__file__).resolve().parent / "config"

# On-device Surya OCR (datalab-to/surya, Apache-2.0), in-process: Surya 2.5
# (surya-ocr >= 0.23), a 689M vision-language model served by llama.cpp/Metal from
# the full-precision GGUF (~1.4 GB download), loaded once and kept warm across
# reruns/files via @st.cache_resource. Needs the `llama-server` binary (brew install
# llama.cpp); surya imports torch for its small text-detection model.
#
# Settings (Surya reads them when it is imported, so they're set before the import;
# an exported value wins):
# - The llama.cpp backend, which the app checks for (LLAMA_SERVER below). Left to
#   itself Surya picks vllm in Docker whenever it sees an NVIDIA GPU.
# - 8 parallel llama.cpp slots; surya_ocr_many keeps a page in each of them. Surya
#   2.5 no longer sets this itself, so it is pinned here for the app and the server
#   to agree. Export SURYA_INFERENCE_PARALLEL=<n> to trade slots for memory.
# - Room for a whole page in every slot. llama-server gives each slot a fixed
#   context for the page image AND the generated text. Surya's own sizing: a page at
#   192 DPI is ~4.4k image tokens, the largest image it sends ~8.0k, and a page may
#   generate up to 12,288 tokens, ~20.4k in the worst case, which its 12,288 default
#   does not cover. 20,480 does.
# - That context stored at 8-bit (-ctk/-ctv q8_0), and llama-server's RAM prompt
#   cache off (--cache-ram 0; it defaults to 8 GB, and OCR prompts, each a different
#   page image, are never reused). Measured on 6 dense pages: identical OCR text to
#   full precision, and the server used 3.4 GB instead of 10.4 GB.
os.environ.setdefault("SURYA_INFERENCE_BACKEND", "llamacpp")
os.environ.setdefault("SURYA_INFERENCE_PARALLEL", "8")
os.environ.setdefault("SURYA_INFERENCE_CTX_PER_SLOT", "20480")
os.environ.setdefault("LLAMA_CPP_EXTRA_ARGS", "--cache-ram 0 -ctk q8_0 -ctv q8_0")
try:
    from surya.inference import SuryaInferenceManager
    from surya.recognition import RecognitionPredictor

    SURYA_IMPORTED = True
except Exception:  # pragma: no cover - optional dependency
    SuryaInferenceManager = RecognitionPredictor = None
    SURYA_IMPORTED = False


def _find_llama_server() -> str | None:
    found = shutil.which("llama-server")
    if found:
        return found
    for candidate in ("/opt/homebrew/bin/llama-server", "/usr/local/bin/llama-server"):
        if Path(candidate).exists():
            return candidate
    return None


LLAMA_SERVER = _find_llama_server()
SURYA_AVAILABLE = SURYA_IMPORTED and LLAMA_SERVER is not None
MULTI_REPORT_CUE_PATTERNS = (
    r"(?im)^\s*(?:pathology report|surgical pathology report|anatomic pathology report)\b",
    r"(?im)^\s*(?:informe(?:\s+de)?\s+anatom[ií]a\s+patol[oó]gica|informe\s+de\s+biopsia)\b",
    r"(?im)^\s*(?:final diagnosis|diagnosis|diagn[oó]stico)\b",
    r"(?im)^\s*(?:patient name|patient|paciente|nombre)\b",
)

# Provider presets. The `openai` backend covers OpenAI cloud, local servers
# (Ollama, LM Studio, vLLM, llama.cpp), and any OpenAI-compatible endpoint.
# The `anthropic` backend uses the native Claude API.
# Local by default: report text stays on this machine unless the user picks a
# cloud provider (which then asks for PHI consent).
DEFAULT_PROVIDER = "Local — LM Studio"
PROVIDER_PRESETS: dict[str, dict] = {
    "OpenAI (ChatGPT)": {
        "backend": "openai",
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-5.4",
        "needs_key": True,
    },
    "Anthropic (Claude)": {
        "backend": "anthropic",
        "base_url": "",
        # Thinks before answering (it cannot be turned off on this model); see claude_final_message.
        "default_model": "claude-opus-5-5",
        "needs_key": True,
    },
    "Local — Ollama": {
        "backend": "openai",
        "base_url": "http://localhost:11434/v1",
        "default_model": "llama3.1",
        "needs_key": False,
    },
    "Local — LM Studio": {
        "backend": "openai",
        "base_url": "http://localhost:1234/v1",
        # Best agreement/speed trade-off in a 5-report comparison of the local models.
        "default_model": "qwen3-30b-a3b-instruct-2507-mlx",
        "needs_key": False,
    },
    # Inco's Splash engine for Apple silicon: a few models, each with a trained draft
    # model, about 4x LM Studio's speed for Qwen3.8 27B. Started from the sidebar.
    "Local — Splash": {
        "backend": "openai",
        "base_url": "http://127.0.0.1:8000/v1",
        "default_model": "splash/qwen3.8-27b",
        "needs_key": False,
    },
    "Custom (OpenAI-compatible)": {
        "backend": "openai",
        "base_url": "",
        "default_model": "",
        "needs_key": False,
    },
}


@dataclass
class PreparedReport:
    report_name: str
    source_file_name: str
    report_text: str
    source_kind: str
    text_extraction_method: str
    preparation_warnings: list[str]
    # The PDF file itself, set only when it goes to Claude as a document ("Send the
    # PDF itself to Claude"). `report_text` is then its native text, kept for the
    # record and for the checks that compare the answer with the source.
    pdf_bytes: bytes | None = None


@dataclass
class ExtractionResult:
    report_name: str
    source_file_name: str
    success: bool
    status_label: str
    raw_response: str
    parsed_json: dict | list | None
    validation_errors: list[str]
    source_kind: str
    text_extraction_method: str
    preparation_warnings: list[str]
    prepared_text: str
    error_message: str | None = None


def load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load_json(path: Path) -> dict:
    return json.loads(load_text(path))


def file_signature(label: str, path: Path | None) -> str:
    """`label` plus the file's modification time and size, which change on every save."""
    try:
        stat = path.stat()
    except (AttributeError, OSError):
        return label
    return f"{label}|{stat.st_mtime_ns}|{stat.st_size}"


def strip_code_fences(text: str) -> str:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think>", re.IGNORECASE | re.DOTALL)
_MAX_JSON_ATTEMPTS = 50


def _strip_reasoning(text: str) -> str:
    """Drop <think>…</think> blocks. When the chat template opened <think> in the
    prompt, only the closing tag is generated — so drop everything before it too,
    or a draft JSON inside the reasoning would be taken for the answer."""
    text = _THINK_BLOCK_RE.sub("", text)
    close = text.lower().rfind("</think>")
    return text[close + len("</think>"):] if close != -1 else text


def _closing_index(text: str, start: int) -> int | None:
    """Index of the bracket that closes the one at `start`, or None if it never closes."""
    depth = 0
    in_string = escaped = False
    for index in range(start, len(text)):
        ch = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                return index
    return None


def _locate_json(text: str) -> tuple[dict | list | None, int | None]:
    """Find the model's JSON in surrounding text.

    Returns (value, None) for the first complete top-level object (or, if there is
    no "{", array), or (None, start) when the JSON starting at `start` never
    closes, i.e. it was truncated. Reasoning/"thinking" models (and runners that
    ignore JSON mode) often wrap the JSON in prose, add a note after it (which may
    itself contain braces), or emit the object twice; `raw_decode` parses one
    value and ignores whatever follows. A bracket that doesn't parse is skipped as
    a whole (a stray "{…}" in the prose), so an object nested inside a truncated
    one is never mistaken for the answer.
    """
    decoder = json.JSONDecoder(strict=False)
    opener = "{" if "{" in text else "["
    start = text.find(opener)
    for _ in range(_MAX_JSON_ATTEMPTS):
        if start == -1:
            break
        try:
            return decoder.raw_decode(text, start)[0], None
        except json.JSONDecodeError:
            close = _closing_index(text, start)
            if close is None:
                return None, start
            start = text.find(opener, close + 1)
    return None, None


def _scan_json(text: str) -> tuple[bool, bool, list[str], list[tuple[int, str]]]:
    """Walk (possibly truncated) JSON, tracking string/escape state and open brackets.

    Returns (in_string, escaped, closers, cuts): `closers` are the brackets still
    open at the end; `cuts` are places the text can be cut back to — just before a
    comma, or just after a "[" — each with the closers that then complete it. Cuts
    inside an object that is an array element are left out, so salvage drops a
    half-written element (e.g. an additional_markers entry without its value)
    rather than keeping it.
    """
    stack: list[str] = []
    cuts: list[tuple[int, str]] = []
    in_string = False
    escaped = False
    for index, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            stack.append("}")
        elif ch == "[":
            stack.append("]")
            cuts.append((index + 1, "".join(reversed(stack))))
        elif ch in "}]" and stack:
            stack.pop()
        elif ch == "," and stack[-2:] != ["]", "}"]:
            cuts.append((index, "".join(reversed(stack))))
    return in_string, escaped, stack, cuts


def _repair_truncated_json(text: str) -> str:
    """Best-effort completion of JSON that was truncated mid-generation.

    When a model loops inside a string value and then hits the output-token cap,
    it leaves an unterminated string and unclosed objects/arrays (the classic
    "Unterminated string" decode error). We find what is still open, drop a
    dangling escape, close an open string, strip a trailing comma or dangling key
    colon, and append the missing closers. This lets the fields generated before
    the runaway one (e.g. all the markers) still be parsed instead of losing the
    whole extraction.
    """
    in_string, escaped, stack, _cuts = _scan_json(text)
    repaired = text
    if in_string:
        if escaped:
            # Cut off right after a lone backslash; drop it so we don't emit a
            # dangling escape when we add the closing quote.
            repaired = repaired[:-1]
        repaired += '"'
    repaired = re.sub(r"[\s,]+$", "", repaired)
    if repaired.endswith(":"):
        # Truncated right after a key, e.g. `"ki67_percent":` -> give it a value.
        repaired += " null"
    repaired += "".join(reversed(stack))
    return repaired


def _salvage_truncated_json(text: str) -> dict | list | None:
    """Parse JSON cut off mid-generation, keeping what was completed before the cut.

    Only for text that really ends inside an open string or bracket: complete but
    malformed JSON (a comment, Python's None) is left to fail, so the caller
    retries instead of silently keeping a cut-down object. Closing what is open
    works when the cut lands inside a string value or a number. When it lands
    inside a key or a literal (`"EBV_L`, `nu`), no closing makes valid JSON, so cut
    back to the last complete member — dropping a half-written array element whole.
    """
    in_string, _escaped, stack, cuts = _scan_json(text)
    if not in_string and not stack:
        return None
    try:
        return json.loads(_repair_truncated_json(text), strict=False)
    except json.JSONDecodeError:
        pass
    for index, closers in reversed(cuts[-_MAX_JSON_ATTEMPTS:]):
        try:
            return json.loads(text[:index].rstrip() + closers, strict=False)
        except json.JSONDecodeError:
            continue
    return None


def parse_json_response(text: str) -> dict | list:
    cleaned = strip_code_fences(text)
    # 1) Plain parse. strict=False accepts raw newlines/tabs inside strings, which
    # models emit when not grammar-constrained; the content itself is intact.
    try:
        return json.loads(cleaned, strict=False)
    except json.JSONDecodeError:
        pass
    # 2) The JSON inside a thinking/prose wrapper, ignoring anything after it.
    body = _strip_reasoning(cleaned)
    value, truncated_at = _locate_json(body)
    if value is not None:
        return value
    # 3) Last resort: the model likely looped inside a value and was cut off by
    # the token cap, leaving truncated JSON. Salvage what was generated before it.
    if truncated_at is not None:
        salvaged = _salvage_truncated_json(body[truncated_at:])
        if salvaged is not None:
            return salvaged
    # Nothing recovered; re-raise the original decode error for the caller to
    # record this report as failed.
    return json.loads(cleaned, strict=False)


def validate_schema(schema: dict) -> None:
    Draft202012Validator.check_schema(schema)


def validate_instance(instance: dict | list, schema: dict) -> list[str]:
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(instance), key=lambda err: list(err.path))
    messages: list[str] = []
    for error in errors:
        path = ".".join(str(part) for part in error.absolute_path)
        prefix = f"{path}: " if path else ""
        messages.append(f"{prefix}{error.message}")
    return messages


def scalar_to_csv_cell(value) -> str:
    if value is None:
        return ""
    # Numbers/bools are safe as-is (and must not be apostrophe-prefixed).
    if isinstance(value, bool) or isinstance(value, (int, float)):
        return str(value)
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    # Neutralize spreadsheet formula injection (CWE-1236): a cell starting with
    # = + - @ (or a leading tab/CR) can execute as a formula in Excel/Sheets, and
    # LLM-derived free text (diagnosis, names, extra__* markers) flows in here.
    # The raw values stay intact in the JSON/ZIP outputs.
    if text[:1] in ("=", "+", "-", "@", "\t", "\r"):
        text = "'" + text
    return text


EXTRA_MARKER_PREFIX = "extra__"
# Pipeline status per row (valid / schema-warning / truncated / needs-review, or
# not_report / flow_citometry for pre-screened documents whose fields are blank).
# Not "status", so it can't collide with a schema field of that name.
STATUS_COLUMN = "extraction_status"


def collect_additional_marker_names(results: list[ExtractionResult]) -> list[str]:
    """Union of marker names found in `additional_markers` across all results.

    Returned sorted so the dynamic columns are stable for a given batch.
    """
    names: set[str] = set()
    for result in results:
        if not result.success or not isinstance(result.parsed_json, dict):
            continue
        extras = result.parsed_json.get("additional_markers")
        if not isinstance(extras, list):
            continue
        for entry in extras:
            if isinstance(entry, dict):
                name = entry.get("marker")
                if isinstance(name, str) and name.strip():
                    names.add(name.strip())
    return sorted(names)


def build_results_csv(results: list[ExtractionResult], schema: dict) -> bytes:
    # The `additional_markers` array is expanded into one `extra__<marker>`
    # column per unique marker found in the batch, instead of being dumped as a
    # single JSON cell. Every other schema field maps to its own column as before.
    base_fields = [
        field
        for field in schema.get("properties", {}).keys()
        if field != "additional_markers"
    ]
    extra_names = collect_additional_marker_names(results)
    fieldnames = [
        "source_file_name",
        STATUS_COLUMN,
        *base_fields,
        *[EXTRA_MARKER_PREFIX + name for name in extra_names],
    ]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()

    for result in results:
        if not result.success or not isinstance(result.parsed_json, dict):
            continue
        row = {"source_file_name": result.source_file_name, STATUS_COLUMN: result.status_label}
        row.update(
            {
                field: scalar_to_csv_cell(result.parsed_json.get(field))
                for field in base_fields
            }
        )
        extras = result.parsed_json.get("additional_markers")
        if isinstance(extras, list):
            for entry in extras:
                if not isinstance(entry, dict):
                    continue
                name = entry.get("marker")
                if isinstance(name, str) and name.strip():
                    column = EXTRA_MARKER_PREFIX + name.strip()
                    value = entry.get("value")
                    if value is None and row.get(column):
                        continue  # a later entry without a result mustn't blank an earlier one
                    row[column] = scalar_to_csv_cell(value)
        writer.writerow(row)

    return buffer.getvalue().encode("utf-8")


# A schema may carry a top-level "x-redcap" object saying how its fields map to a
# REDCap project (see scripts/build_lupia_schema.py). It is the app's own
# annotation: the model never sees it.
REDCAP_KEY = "x-redcap"


def schema_for_model(schema: dict) -> dict:
    """`schema` without the app's own `x-` annotations."""
    return {key: value for key, value in schema.items() if not key.startswith("x-")}


def _redcap_cell(value) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, (int, float)):
        return str(value)
    # One line, and nothing a spreadsheet would run as a formula when the file is
    # opened for review (REDCap would import an apostrophe guard as data).
    return " ".join(str(value).split()).lstrip("=+-@ ")


def build_redcap_import(
    results: list[ExtractionResult], schema: dict, first_record: int = 1, include_low: bool = False
) -> tuple[bytes, int, list[str], dict[str, str]]:
    """CSV for REDCap's Data Import Tool, its number of records, what was left out,
    and what became of each document (its record, or why it was left out).

    One row per record ID, with the REDCap variable names as headers and raw codes
    as values. Only what is safe to import unseen goes in: rows that passed schema
    validation with better than low confidence (or any confidence, with
    `include_low`) and carry a record ID of the project's form, full dates, and —
    when several documents of one record disagree on a field — neither value. A multiple-choice field becomes one
    `field___code` column per choice, set to 1 for the choices found and left blank
    otherwise, so an import never unticks a box. Empty cells leave the existing
    REDCap value alone.

    Fields of a repeating instrument go on rows of their own, one per entry. A form
    whose fields are flat in the schema has one entry per document, told apart by
    the instrument's key field (e.g. the date of a follow-up visit), with
    `redcap_repeat_instance` set as the schema says — "new" makes REDCap append the
    entry instead of overwriting an existing one. A form given as an "array" of
    objects (e.g. the comparisons a paper reports) has one entry per object,
    numbered 1, 2, ... within the record.

    With "record_ids": "numbered", every document becomes a new record, numbered
    from `first_record` in the order of the results (a published paper carries no
    record ID); otherwise the record ID is read from "record_id_source".

    "rename" maps a schema key to the REDCap variable that holds it, where the two
    differ (e.g. the model's extraction_confidence goes into ai_conf).
    """
    config = schema.get(REDCAP_KEY) or {}
    record_field = config.get("record_id_field", "record_id")
    numbered = config.get("record_ids") == "numbered"
    record_source = config.get("record_id_source", record_field)
    skipped = {record_field, record_source, *config.get("exclude", [])}
    date_fields = set(config.get("date_fields", []))
    record_pattern = config.get("record_id_pattern")
    repeating = config.get("repeating") or {}
    rename = config.get("rename") or {}
    array_form = {spec["array"]: form for form, spec in repeating.items() if spec.get("array")}
    form_of = {field: form for form, spec in repeating.items() for field in spec.get("fields", [])}
    properties = {
        name: prop
        for name, prop in schema.get("properties", {}).items()
        if name not in skipped and name not in array_form
    }
    item_properties = {
        array: {
            name: prop
            for name, prop in schema["properties"].get(array, {}).get("items", {}).get("properties", {}).items()
            if name not in skipped
        }
        for array in array_form
    }

    def columns_of(props: dict) -> list[str]:
        out = []
        for name, prop in props.items():
            if prop.get("type") == "array":
                out += [f"{rename.get(name, name)}___{code}" for code in prop.get("items", {}).get("enum", [])]
            else:
                out.append(rename.get(name, name))
        return out

    columns = [record_field, *(["redcap_repeat_instrument", "redcap_repeat_instance"] if repeating else [])]
    for props in [properties, *item_properties.values()]:
        columns += [column for column in columns_of(props) if column not in columns]

    # One row per (record, repeating form or "", entry key or "").
    rows: dict[tuple[str, str, str], dict[str, str]] = {}
    origin: dict[tuple[tuple[str, str, str], str], str] = {}
    conflicts: dict[tuple[tuple[str, str, str], str], list[str]] = {}
    notes: list[str] = []
    outcome: dict[str, str] = {}
    placed: dict[str, str] = {}  # document -> its record

    def leave_out(source: str, why: str) -> None:
        outcome[source] = f"Left out: {why}"
        notes.append(f"{source}: left out, {why}.")

    def cells_for(name: str, prop: dict, value, source: str) -> dict[str, str] | None:
        """The cells a value fills, or None when it fills none."""
        column = rename.get(name, name)
        if prop.get("type") == "array":
            allowed = prop.get("items", {}).get("enum", [])
            return {f"{column}___{code}": "1" for code in value or [] if code in allowed}
        if value is None or value == "":
            return None
        if name in date_fields and not _is_iso_date(str(value)):
            notes.append(f"{source}: {name} = {value!r} is not a complete, valid date, left blank.")
            return None
        return {column: _redcap_cell(value)}

    def put(row_key: tuple[str, str, str], cells: dict[str, str], source: str) -> None:
        row = rows.setdefault(row_key, {})
        for column, cell in cells.items():
            key = (row_key, column)
            if column in row and row[column] != cell:
                conflicts.setdefault(key, [f"{row[column]!r} ({origin[key]})"]).append(f"{cell!r} ({source})")
            elif column not in row:
                row[column] = cell
                origin[key] = source

    next_record = first_record
    for result in results:
        parsed = result.parsed_json
        if not result.success or not isinstance(parsed, dict):
            continue
        source = result.report_name
        if result.status_label != "valid":
            leave_out(source, f"status is {result.status_label}")
            continue
        if parsed.get("not_report"):
            leave_out(source, "not a report")
            continue
        low = parsed.get("extraction_confidence") == "low"
        if low and not include_low:
            leave_out(source, "extraction confidence is low")
            continue
        if numbered:
            record = str(next_record)
            next_record += 1
        else:
            record = str(parsed.get(record_source) or "").strip()
            if not record:
                leave_out(source, "no record ID")
                continue
            if record_pattern and not re.fullmatch(record_pattern, record):
                leave_out(source, f"{record!r} is not a record ID of this project")
                continue
        outcome[source] = f"Record {record}" + (" (low confidence)" if low else "")
        placed[source] = record

        # Which entry of each flat repeating form this document describes.
        entry_key: dict[str, str | None] = {}
        for form, spec in repeating.items():
            if spec.get("array"):
                continue
            key_value = str(parsed.get(spec.get("key")) or "").strip()
            has_data = any(parsed.get(field) not in (None, "", []) for field in spec.get("fields", []))
            if spec.get("key") in date_fields and key_value and not _is_iso_date(key_value):
                key_value = ""
            if has_data and not key_value:
                notes.append(f"{source}: {form} left out, it has no valid {spec.get('key')}.")
            entry_key[form] = key_value or None

        for name, prop in properties.items():
            form = form_of.get(name, "")
            if form and entry_key[form] is None:
                continue
            cells = cells_for(name, prop, parsed.get(name), source)
            if cells is not None:
                put((record, form, entry_key[form] if form else ""), cells, source)
        for array, form in array_form.items():
            entries = parsed.get(array)
            for number, entry in enumerate(entries if isinstance(entries, list) else [], start=1):
                if not isinstance(entry, dict):
                    continue
                for name, prop in item_properties[array].items():
                    cells = cells_for(name, prop, entry.get(name), source)
                    if cells is not None:
                        put((record, form, str(number)), cells, source)

    array_forms = set(array_form.values())
    for (row_key, column), seen in conflicts.items():
        rows[row_key].pop(column, None)
        entry = f" {row_key[2]}" if row_key[1] in array_forms else f" of {row_key[2]}"
        where = f"Record {row_key[0]}" + (f", {row_key[1]}{entry}" if row_key[1] else "")
        notes.append(f"{where}: {column} differs between documents, left blank: " + " vs ".join(seen) + ".")
    # An entry that holds nothing but its own date says nothing.
    for row_key in [
        key for key, row in rows.items()
        if key[1] and key[1] not in array_forms and set(row) <= {repeating[key[1]].get("key")}
    ]:
        del rows[row_key]
        notes.append(f"Record {row_key[0]}: {row_key[1]} of {row_key[2]} left out, it has no value besides its date.")

    def entry_order(key: tuple[str, str, str]) -> tuple:
        return (key[1], int(key[2])) if key[1] in array_forms else (key[1], key[2])

    records = list(dict.fromkeys(record for (record, _form, _entry), row in rows.items() if row))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, restval="")
    writer.writeheader()
    for record in records:
        # The record's own row first, then its repeating entries in order.
        for row_key in sorted((key for key in rows if key[0] == record and rows[key]), key=entry_order):
            line = {record_field: record, **rows[row_key]}
            if row_key[1]:
                line["redcap_repeat_instrument"] = row_key[1]
                line["redcap_repeat_instance"] = (
                    row_key[2] if row_key[1] in array_forms
                    else str(repeating[row_key[1]].get("instance", "new"))
                )
            writer.writerow(line)
    for source, record in placed.items():
        if record not in records:
            outcome[source] = "Left out: nothing to import"
    return buffer.getvalue().encode("utf-8"), len(records), notes, outcome


def _is_iso_date(text: str) -> bool:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return False
    try:
        time.strptime(text, "%Y-%m-%d")
    except ValueError:
        return False
    return True


def _unique_stems(stems: list[str]) -> list[str]:
    """Distinct archive names for `stems`, in order.

    The first file with a stem keeps it; later duplicates get `__2`, `__3`, …,
    skipping names another file uses as its own stem (so a real `report__2.txt`
    keeps its name). Without this, `report.pdf` + `report.txt` both wrote
    `report.json` and the archive silently kept only one of them on extraction.
    """
    reserved = set(stems)
    used: set[str] = set()
    names: list[str] = []
    for stem in stems:
        name, number = stem, 2
        while name in used or (name != stem and name in reserved):
            name = f"{stem}__{number}"
            number += 1
        used.add(name)
        names.append(name)
    return names


def build_results_zip(
    results: list[ExtractionResult],
    results_csv: bytes | None = None,
) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        summary = []
        stems = _unique_stems(
            [(Path(result.report_name).stem or "report").replace("/", "_") for result in results]
        )
        for result, safe_stem in zip(results, stems, strict=True):
            summary.append(
                {
                    "report_name": result.report_name,
                    "source_file_name": result.source_file_name,
                    "output_stem": safe_stem,
                    "success": result.success,
                    "status": result.status_label,
                    "source_kind": result.source_kind,
                    "text_extraction_method": result.text_extraction_method,
                    "preparation_warnings": result.preparation_warnings,
                    "validation_errors": result.validation_errors,
                    "error_message": result.error_message,
                }
            )

            zf.writestr(f"{safe_stem}.source.txt", result.prepared_text)
            if result.parsed_json is not None:
                zf.writestr(
                    f"{safe_stem}.json",
                    json.dumps(result.parsed_json, indent=2, ensure_ascii=False),
                )
            if result.error_message:
                zf.writestr(f"{safe_stem}.error.txt", result.error_message)

        if results_csv is not None:
            zf.writestr("results.csv", results_csv)
        zf.writestr("summary.json", json.dumps(summary, indent=2, ensure_ascii=False))
    return buffer.getvalue()


# --- Saved OCR text (Option B): OCR a PDF once, reuse the text forever --------------
# OCR is the slow, GPU-heavy step, and its output never changes with the schema. We can
# save Surya's text (as self-describing JSON) so a later run skips OCR entirely and sends
# the saved text straight to the LLM. The JSON keeps metadata (source file, content hash,
# engine, page/char counts) so a reloaded file proves which PDF it came from.
OCR_CACHE_DIR = Path(__file__).resolve().parent / "ocr_cache"
# Version 2 records also hold the OCR settings that made the text ("ocr_settings"), so
# a run reuses a saved text by itself only when the PDF and the settings match.
OCR_RECORD_VERSION = 2


def _package_version(name: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:  # noqa: BLE001 - not installed
        return None


def ocr_settings_for(method: str, ocr_languages: str) -> dict | None:
    """What decides the text an OCR method makes of a PDF; None for a method whose text is not reused.

    A saved text is reused only for the same PDF read with the same settings, so a new
    Surya version, another DPI or other OCR languages read the file again.
    """
    if method == "pdf-surya":
        return {"engine": "surya", "version": _package_version("surya-ocr"), "dpi": _surya_render_dpi(), "max_pages": SURYA_MAX_PAGES}
    if method == "pdf-applevision":
        return {"engine": "applevision", "languages": (ocr_languages or "").strip(), "dpi": VISION_RENDER_DPI, "max_pages": APPLEVISION_MAX_PAGES}
    if method in ("pdf-ocr-forced", "pdf-ocr-auto"):
        return {"engine": "ocrmypdf", "languages": (ocr_languages or "").strip()}
    return None


# The OCR method each PDF text preparation mode runs when it OCRs a file. Native text is
# fast and a vision model's text depends on the model, so neither is reused.
OCR_METHOD_OF_MODE = {
    "force_surya": "pdf-surya",
    "auto_surya_fallback": "pdf-surya",
    "force_applevision": "pdf-applevision",
    "auto_applevision_fallback": "pdf-applevision",
    "force_ocr": "pdf-ocr-forced",
    "auto_ocr_fallback": "pdf-ocr-auto",
}


def _surya_installed_at() -> float | None:
    """When the installed surya-ocr was installed (the time of its RECORD file), or None."""
    try:
        from importlib.metadata import distribution

        record = next(path for path in distribution("surya-ocr").files or [] if path.name == "RECORD")
        return Path(record.locate()).stat().st_mtime
    except Exception:  # noqa: BLE001 - not installed
        return None


def _saved_ocr_records(sha256: str):
    """(path, record) for every saved OCR record of the PDF with this SHA-256."""
    if not OCR_CACHE_DIR.is_dir():
        return
    for path in sorted(OCR_CACHE_DIR.glob(f"*__{sha256[:8]}*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - unreadable: skipped
            continue
        if isinstance(payload, dict) and payload.get("sha256") == sha256:
            yield path, payload


def _record_matches(payload: dict, method: str, settings: dict) -> bool:
    if payload.get("engine") != method or not str(payload.get("text") or "").strip():
        return False
    if "ocr_settings" in payload:
        return payload["ocr_settings"] == settings
    # A record saved before the settings were written down: only Surya text saved after
    # the installed Surya was installed is taken (older ones may be Surya 2).
    installed = _surya_installed_at() if method == "pdf-surya" else None
    return installed is not None and float(payload.get("ts") or 0) >= installed


def find_saved_ocr(*, report_name: str, pdf_bytes: bytes, method: str, settings: dict) -> PreparedReport | None:
    """This PDF's text from ocr_cache/, as an earlier run OCR'd it with the same settings, or None."""
    for path, payload in _saved_ocr_records(hashlib.sha256(pdf_bytes).hexdigest()):
        if _record_matches(payload, method, settings):
            # How the text was made, without notes about the run that saved it (records
            # saved before 2026-11-25 may carry that run's note on sending PDFs to Claude).
            warnings = [
                warning for warning in payload.get("warnings") or []
                if isinstance(warning, str) and not warning.startswith("Not sent to Claude as a PDF file")
            ]
            return PreparedReport(
                report_name=report_name,
                source_file_name=report_name,
                report_text=str(payload["text"]),
                source_kind="pdf",
                text_extraction_method=method,
                preparation_warnings=[
                    *warnings,
                    f"The OCR text saved in ocr_cache/{path.name} was reused; the file was not OCR'd again.",
                ],
            )
    return None


def build_ocr_json(prepared: "PreparedReport", pdf_bytes: bytes, ocr_settings: dict | None = None) -> dict:
    """Self-describing OCR record: metadata + the text that goes to the model."""
    record = {
        "schema_version": OCR_RECORD_VERSION,
        "source_file": prepared.source_file_name,
        "report_name": prepared.report_name,
        "sha256": hashlib.sha256(pdf_bytes).hexdigest(),
        "engine": prepared.text_extraction_method,
        "n_chars": len(prepared.report_text or ""),
        "ts": time.time(),
        "warnings": prepared.preparation_warnings,
        "text": prepared.report_text or "",
    }
    if ocr_settings is not None:
        record["ocr_settings"] = ocr_settings
    return record


def save_ocr_json(prepared: "PreparedReport", pdf_bytes: bytes, ocr_settings: dict | None = None) -> Path | None:
    """Write one reusable OCR JSON to ocr_cache/. Best-effort; never raises.

    Named <stem>__<hash8>.json, so two different PDFs with the same name don't collide.
    A record of the same PDF made the same way is written over whatever its name, so a
    PDF uploaded under several names is kept once; one made another way (another
    engine) is kept beside it.
    """
    if not (prepared.report_text or "").strip():
        return None
    try:
        OCR_CACHE_DIR.mkdir(exist_ok=True)
        record = build_ocr_json(prepared, pdf_bytes, ocr_settings)
        existing = list(_saved_ocr_records(record["sha256"]))
        path = next(
            (
                found
                for found, payload in existing
                if payload.get("engine") == record["engine"] and payload.get("ocr_settings") == ocr_settings
            ),
            None,
        )
        if path is None:
            stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(prepared.report_name).stem) or "report"
            path = OCR_CACHE_DIR / f"{stem}__{record['sha256'][:8]}.json"
            if any(found == path and payload.get("engine") != record["engine"] for found, payload in existing):
                path = path.with_name(f"{path.stem}__{record['engine'].removeprefix('pdf-')}.json")
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return path
    except Exception:  # noqa: BLE001 - saving is a convenience, not a hard requirement
        return None


def prepared_from_ocr_json(raw_bytes: bytes, fallback_name: str) -> "PreparedReport":
    """Turn an uploaded saved-OCR JSON back into a PreparedReport — no OCR, straight to LLM."""
    text, name, source = "", fallback_name, fallback_name
    warnings: list[str] = []
    try:
        payload = json.loads(raw_bytes.decode("utf-8", errors="replace"))
        if isinstance(payload, dict):
            text = str(payload.get("text") or "")
            name = str(payload.get("report_name") or fallback_name)
            source = str(payload.get("source_file") or fallback_name)
            if not text:
                warnings.append("Saved OCR JSON has no 'text' field.")
        else:
            warnings.append("Saved OCR JSON is not an object.")
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"Could not read saved OCR JSON: {exc}")
    return PreparedReport(
        report_name=name,
        source_file_name=source,
        report_text=text,
        source_kind="saved-ocr",
        text_extraction_method="saved-ocr-json",
        preparation_warnings=warnings,
    )


def build_texts_zip(reports: list["PreparedReport"]) -> bytes:
    """A ZIP of one plaintext .txt per report — the 'save all txt per report' option."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        stems = _unique_stems(
            [re.sub(r"[^A-Za-z0-9._-]+", "_", Path(r.report_name).stem) or "report" for r in reports]
        )
        for report, stem in zip(reports, stems, strict=True):
            zf.writestr(f"{stem}.txt", report.report_text or "")
    return buffer.getvalue()


def build_ocr_jsons_zip(saved: list[tuple["PreparedReport", bytes, dict | None]]) -> bytes:
    """A ZIP of reusable OCR JSONs (one per PDF) for download, mirroring ocr_cache/."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for prepared, pdf_bytes, ocr_settings in saved:
            stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(prepared.report_name).stem) or "report"
            digest = hashlib.sha256(pdf_bytes).hexdigest()[:8]
            zf.writestr(
                f"{stem}__{digest}.json",
                json.dumps(build_ocr_json(prepared, pdf_bytes, ocr_settings), ensure_ascii=False, indent=2),
            )
    return buffer.getvalue()


@st.cache_resource(show_spinner=False)
def get_openai_client(base_url: str, api_key: str, timeout_s: float | None = None) -> OpenAI:
    # Local servers often need no real key; pass a placeholder so the SDK
    # does not raise on an empty value. Blank base_url falls back to the
    # OpenAI default endpoint.
    kwargs: dict = {}
    if timeout_s:
        # A local model can take longer than the SDK's 10-minute default on a long
        # document. The SDK's own retries would then silently run the whole
        # generation again, so they are off; the app has its own retry loop.
        kwargs = {"timeout": timeout_s, "max_retries": 0}
    return OpenAI(
        base_url=(base_url or "").rstrip("/") or None,
        api_key=api_key or "not-needed",
        **kwargs,
    )


@st.cache_resource(show_spinner=False)
def get_anthropic_client(base_url: str, api_key: str):
    if Anthropic is None:
        raise RuntimeError("The `anthropic` package is not installed. Run: pip install anthropic")
    if (base_url or "").strip():
        return Anthropic(api_key=api_key, base_url=base_url.strip())
    return Anthropic(api_key=api_key)


# Ids an OpenAI account lists that are not chat models (embeddings, speech,
# images, moderation, realtime audio): left out of the model picker.
OPENAI_NON_CHAT = re.compile(
    r"embedding|whisper|tts|dall-e|davinci|babbage|moderation|audio|realtime|transcribe|image|sora",
    re.IGNORECASE,
)


def fetch_models(client, provider: str = "") -> dict[str, str]:
    """The models an endpoint offers, as {id: label} in the order to show them.

    Claude models come newest first with their display names (the listing is
    paged, so every page is read). An OpenAI account's chat models come newest
    first, without the embedding, speech, image and moderation models it also
    lists. Any other server's models are sorted by id.
    """
    models = list(client.models.list())
    if PROVIDER_PRESETS.get(provider, {}).get("backend") == "anthropic":
        return {
            m.id: f"{m.display_name} ({m.id})" if getattr(m, "display_name", None) else m.id
            for m in models
        }
    if provider == "OpenAI (ChatGPT)":
        chat = [m for m in models if not OPENAI_NON_CHAT.search(m.id)]
        chat.sort(key=lambda m: getattr(m, "created", 0) or 0, reverse=True)
        return {m.id: m.id for m in chat}
    return {model_id: model_id for model_id in sorted(m.id for m in models)}


# --- LM Studio model loading ---------------------------------------------------
# Left to itself, LM Studio loads a model on the first request with its own
# defaults: a small context window, and for GGUF models only as many layers on
# the GPU as its guardrails allow (41 of 65 for a 27B model at a 98k context on a
# 64 GB Mac, which made prompt processing about 12x slower). The app therefore
# loads the model itself through LM Studio's `lms` command, so its settings win.
LMSTUDIO_PROVIDER = "Local — LM Studio"
LMS_AUTO_CONTEXT = "auto"
LMS_CONTEXT_LADDER = (8192, 16384, 24576, 32768, 49152, 65536, 98304, 131072, 196608, 262144)
# Characters per token used to size the context, from a Ukrainian document bundle
# measured on a Qwen tokenizer (89,542 characters, 40,108 tokens): Cyrillic costs
# about twice as many tokens as Latin text. Both rates err slightly on the large side.
LMS_CHARS_PER_TOKEN_ASCII = 3.0
LMS_CHARS_PER_TOKEN_OTHER = 1.7
# Refuse a load that LM Studio estimates above this share of physical memory.
LMS_MAX_MEMORY_SHARE = 0.85


def find_lms_cli() -> str | None:
    """Path of LM Studio's `lms` command, or None when it is not installed."""
    found = shutil.which("lms")
    if found:
        return found
    candidate = Path.home() / ".lmstudio" / "bin" / ("lms.exe" if os.name == "nt" else "lms")
    return str(candidate) if candidate.is_file() else None


def run_lms(args: list[str], timeout: float = 900) -> str:
    """Run `lms` with `args` and return its output; raise RuntimeError on failure."""
    cli = find_lms_cli()
    if cli is None:
        raise RuntimeError("LM Studio's `lms` command was not found.")
    try:
        done = subprocess.run([cli, *args], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"`lms {args[0]}` did not finish within {int(timeout)} s.") from exc
    # Progress bars are drawn with carriage returns; keep only the final lines.
    output = "\n".join(
        line.strip() for line in (done.stdout + "\n" + done.stderr).replace("\r", "\n").splitlines() if line.strip()
    )
    if done.returncode != 0:
        raise RuntimeError(f"`lms {' '.join(args)}` failed: {output[-400:] or 'no output'}")
    return output


def lms_loaded_models() -> list[dict]:
    """Models currently in LM Studio's memory (`lms ps --json`)."""
    output = run_lms(["ps", "--json"], timeout=60)
    start = output.find("[")
    if start < 0:
        return []
    loaded = json.loads(output[start:])
    return [entry for entry in loaded if isinstance(entry, dict)]


def lms_model_info(base_url: str, model: str) -> dict:
    """LM Studio's record for `model` (engine type, maximum context), or {} if unavailable."""
    root = (base_url or "").rstrip("/")
    root = root[: -len("/v1")] if root.endswith("/v1") else root
    try:
        import urllib.request

        with urllib.request.urlopen(f"{root}/api/v0/models", timeout=5) as response:
            listed = json.loads(response.read().decode("utf-8")).get("data", [])
    except Exception:
        return {}
    return next((entry for entry in listed if entry.get("id") == model), {})


def estimate_tokens(text: str) -> int:
    """Rough token count of `text` for sizing the context (not exact for any one tokenizer)."""
    other = sum(1 for char in text if ord(char) > 127)
    return int((len(text) - other) / LMS_CHARS_PER_TOKEN_ASCII + other / LMS_CHARS_PER_TOKEN_OTHER)


def required_context_tokens(prompt_tokens: int, max_output_tokens: int) -> int:
    """Tokens one extraction call needs: the prompt, the output budget and a margin."""
    return int(prompt_tokens) + int(max_output_tokens) + 1024


def pick_context_length(required_tokens: int, model_max: int | None = None) -> int:
    """Smallest standard context length that holds `required_tokens`, capped at the model's maximum."""
    chosen = next((size for size in LMS_CONTEXT_LADDER if size >= required_tokens), LMS_CONTEXT_LADDER[-1])
    return min(chosen, model_max) if model_max else chosen


def physical_memory_gib() -> float | None:
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1024**3
    except (AttributeError, ValueError, OSError):
        return None  # e.g. Windows: skip the memory check


@st.cache_resource(show_spinner=False)
def _lms_app_loads() -> dict[str, tuple]:
    """What this app process loaded into LM Studio: model -> (context, gpu_max, ttl_seconds)."""
    return {}


def ensure_lmstudio_model(
    *,
    model: str,
    context_length: int,
    gpu_max: bool,
    ttl_seconds: int,
    exact_context: bool,
) -> str:
    """Make LM Studio hold `model` loaded with the app's settings; return a status line.

    An instance the app itself loaded with the same settings is reused (with
    `exact_context` False, a larger context than needed also counts). Anything
    else — a model loaded by hand or by LM Studio's just-in-time loader, whose GPU
    offload the app cannot see — is unloaded and loaded again. Other chat models
    are unloaded too, so only one sits in memory.
    """
    loaded = lms_loaded_models()
    current = next((entry for entry in loaded if entry.get("identifier") == model), None)
    record = _lms_app_loads().get(model)
    if current and record and record[1:] == (gpu_max, ttl_seconds):
        have = int(current.get("contextLength") or 0)
        if have == context_length or (not exact_context and have >= context_length):
            return f"{model} already loaded by the app ({have:,}-token context)."

    load_args = ["load", model, "--context-length", str(context_length), "--parallel", "1", "--yes"]
    if gpu_max:
        load_args += ["--gpu", "max"]
    if ttl_seconds:
        load_args += ["--ttl", str(ttl_seconds)]

    estimate = re.search(r"Estimated Total Memory:\s*([\d.]+)\s*GiB", run_lms([*load_args, "--estimate-only"], timeout=120))
    total = physical_memory_gib()
    if estimate and total and float(estimate.group(1)) > LMS_MAX_MEMORY_SHARE * total:
        raise RuntimeError(
            f"{model} with a {context_length:,}-token context needs about {float(estimate.group(1)):.0f} GiB, "
            f"and this machine has {total:.0f} GiB. Choose a smaller context length."
        )

    for entry in loaded:
        if entry.get("type") == "llm" and entry.get("identifier"):
            run_lms(["unload", entry["identifier"]], timeout=120)
    _lms_app_loads().pop(model, None)
    run_lms(load_args)

    now = next((entry for entry in lms_loaded_models() if entry.get("identifier") == model), None)
    if now is None:
        raise RuntimeError(f"LM Studio did not report {model} as loaded after `lms load`.")
    got = int(now.get("contextLength") or 0)
    _lms_app_loads()[model] = (got, gpu_max, ttl_seconds)
    memory = f", about {float(estimate.group(1)):.0f} GiB" if estimate else ""
    return f"Loaded {model} with a {got:,}-token context{memory}."


LLM_USAGE_FILE = Path(__file__).resolve().parent / ".llm_usage.json"


def _record_llm_tps(backend: str, model: str, completion, elapsed: float) -> None:
    """Best-effort: record the latest LLM generation speed to .llm_usage.json.

    LM Studio (MLX) and Ollama expose no live tokens/sec endpoint the way Surya's
    llama-server does via /slots, so the only place the number exists is each
    completed response's `usage`. The app_usage.sh monitor reads this file. Never
    raises — extraction must not fail because a metrics write did.
    """
    try:
        usage = getattr(completion, "usage", None)
        out_tokens = getattr(usage, "completion_tokens", None)
        if not out_tokens or elapsed <= 0:
            return
        LLM_USAGE_FILE.write_text(
            json.dumps(
                {
                    "backend": backend,
                    "model": model,
                    "completion_tokens": out_tokens,
                    "elapsed_s": round(elapsed, 3),
                    "tps": round(out_tokens / elapsed, 1),
                    "ts": time.time(),
                }
            ),
            encoding="utf-8",
        )
    except Exception:  # noqa: BLE001 - metrics are best-effort, never fatal
        pass


OCR_USAGE_FILE = Path(__file__).resolve().parent / ".ocr_usage.json"


def _reset_ocr_pages() -> None:
    """Zero the OCR page and file counters — called once when the Surya model loads (i.e.
    once per app process) so app_usage.sh shows work done this session, not forever."""
    try:
        OCR_USAGE_FILE.write_text(
            json.dumps({"pages_total": 0, "pages_last": 0, "files_total": 0, "ts": time.time()}),
            encoding="utf-8",
        )
    except Exception:  # noqa: BLE001
        pass


def _record_ocr_pages(n_pages: int) -> None:
    """Best-effort: add to the running count of Surya-OCR'd pages/files for app_usage.sh.

    One call == one file OCR'd (run_surya_ocr handles a single PDF), so this also bumps
    files_total by one. Read-modify-write on a file (not a module global) so the counts
    survive Streamlit's per-interaction reruns. Never raises — OCR must not fail because
    a metrics write did.
    """
    if n_pages <= 0:
        return
    try:
        prev_pages, prev_files = 0, 0
        if OCR_USAGE_FILE.exists():
            prev = json.loads(OCR_USAGE_FILE.read_text(encoding="utf-8"))
            prev_pages = prev.get("pages_total", 0)
            prev_files = prev.get("files_total", 0)
        OCR_USAGE_FILE.write_text(
            json.dumps({
                "pages_total": prev_pages + n_pages,
                "pages_last": n_pages,
                "files_total": prev_files + 1,
                "ts": time.time(),
            }),
            encoding="utf-8",
        )
    except Exception:  # noqa: BLE001
        pass


def _is_openai_cloud(client) -> bool:
    """True when an OpenAI-SDK client points at the official OpenAI API."""
    return urlparse(str(getattr(client, "base_url", "") or "")).hostname == "api.openai.com"


def _adapt_to_rejected_param(request_kwargs: dict, exc: Exception) -> bool:
    """Fix a request parameter the server rejected by name; True if anything changed.

    GPT-5-family models on the OpenAI API reject `max_tokens` ("Use
    'max_completion_tokens' instead"), and some reject a non-default
    `temperature`. Both errors name the parameter, so adapt and resend rather
    than mistaking them for an unsupported `response_format`.
    """
    message = str(exc).lower()
    if "max_tokens" in request_kwargs and "max_completion_tokens" in message:
        request_kwargs["max_completion_tokens"] = request_kwargs.pop("max_tokens")
        return True
    # The quoted parameter name, so a schema property like `body_temperature` named
    # in an unrelated error doesn't drop the sampling temperature.
    if "temperature" in request_kwargs and "'temperature'" in message and "support" in message:
        del request_kwargs["temperature"]
        return True
    # A model or server without reasoning control: ask again without it.
    if "reasoning_effort" in request_kwargs and ("reasoning" in message or "think" in message):
        del request_kwargs["reasoning_effort"]
        return True
    return False


def _message_text(message) -> str:
    """The answer text of a chat completion message.

    A reasoning model served by LM Studio's MLX engine (seen with Qwen3.8 27B)
    returns a schema-constrained answer in `reasoning_content` and leaves
    `content` empty. That JSON is the answer, so it is used; reasoning that is
    prose is not, because it is the model thinking, not answering.
    """
    content = message.content or ""
    if content.strip():
        return content
    extra = getattr(message, "model_extra", None) or {}
    reasoning = extra.get("reasoning_content") or extra.get("reasoning") or ""
    if isinstance(reasoning, str) and reasoning.lstrip()[:1] in ("{", "["):
        return reasoning
    return content


def _is_context_overflow(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(
        phrase in message
        for phrase in ("context length", "context_length", "maximum context", "context window")
    )


def _create_chat_completion(client, request_kwargs: dict):
    """`client.chat.completions.create`, adapting to parameters the model rejects.

    `request_kwargs` is updated in place, so a caller retrying with another
    `response_format` keeps the adapted parameters.
    """
    if "max_tokens" in request_kwargs and _is_openai_cloud(client):
        # The OpenAI API replaced `max_tokens`; GPT-5-family models reject it.
        request_kwargs["max_completion_tokens"] = request_kwargs.pop("max_tokens")
    while True:
        try:
            return client.chat.completions.create(**request_kwargs)
        except (BadRequestError, UnprocessableEntityError) as exc:
            # A context overflow can name max_tokens too (vLLM); renaming won't help.
            if _is_context_overflow(exc) or not _adapt_to_rejected_param(request_kwargs, exc):
                raise


# Claude prompt caching. A marked prompt prefix is kept for 5 minutes, and every
# request that reuses it renews that, so a batch keeps it warm. Writing it costs
# 1.25x the input price once; each reuse costs about 0.1x (and less on newer
# models). Prefixes below the model's minimum (512 to 4,096 tokens) are simply
# not cached. At most 4 markers per request: the system prompt plus 3 here.
CLAUDE_CACHE = {"type": "ephemeral"}
CLAUDE_MAX_CACHE_BREAKS = 3


def _claude_cached_text_blocks(user: str, cache_breaks: tuple[int, ...]) -> str | list[dict]:
    """`user` as text blocks cut at `cache_breaks`, each block before a cut marked for caching.

    Joined, the blocks are exactly `user`. Without usable cuts the plain string is
    returned, so the request is the same as before.
    """
    cuts = sorted({cut for cut in cache_breaks if 0 < cut < len(user)})[:CLAUDE_MAX_CACHE_BREAKS]
    blocks: list[dict] = []
    start = 0
    for cut in [*cuts, len(user)]:
        piece = user[start:cut]
        if not piece.strip():
            if cut == len(user) and blocks:
                blocks[-1]["text"] += piece  # trailing whitespace stays with the last block
            continue  # a whitespace-only block is rejected; it joins the next one
        block = {"type": "text", "text": piece}
        if cut != len(user):
            block["cache_control"] = CLAUDE_CACHE
        blocks.append(block)
        start = cut
    if len(blocks) <= 1:
        return user
    return blocks


# Claude models whose safety classifiers may decline a request. They are asked for the
# server-side fallback: a declined request is answered, in the same call, by a model
# the server picks for that kind of decline. A text the decline cut off is continued by
# that model, so the text blocks still join into one answer.
CLAUDE_FALLBACK_MODELS = frozenset(
    {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
)
CLAUDE_FALLBACK_BETA = "server-side-fallback-2026-07-01"


@st.cache_resource(show_spinner=False)
def _claude_models_without_fallback() -> set[str]:
    """Models whose requests the API refused with the fallback option; they are asked without it since."""
    return set()


def claude_final_message(client, **request):
    """Send one request to Claude and return its final message.

    Streamed: the SDK refuses an unstreamed request whose output cap could outlast its
    10-minute timeout, and a long answer plus the model's thinking can need more.
    """
    model = request.get("model")
    if model in CLAUDE_FALLBACK_MODELS and model not in _claude_models_without_fallback():
        try:
            with client.beta.messages.stream(
                **request, betas=[CLAUDE_FALLBACK_BETA], extra_body={"fallbacks": "default"}
            ) as stream:
                return stream.get_final_message()
        except AnthropicBadRequestError as exc:
            if "fallback" not in str(exc).lower():
                raise
            _claude_models_without_fallback().add(model)
    with client.messages.stream(**request) as stream:
        return stream.get_final_message()


# Input tokens of this app process's Claude calls: read from the cache, written to
# it, and sent uncached (each call's `usage`), to check that caching works.
CLAUDE_CACHE_TOTALS = {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 0, "input_tokens": 0}


def _record_claude_cache(usage) -> None:
    for key in CLAUDE_CACHE_TOTALS:
        CLAUDE_CACHE_TOTALS[key] += int(getattr(usage, key, 0) or 0)


def run_chat_json(
    *,
    backend: str,
    client,
    model: str,
    system: str,
    user: str,
    json_mode: str,
    schema: dict | None = None,
    temperature: float,
    max_tokens: int,
    reasoning_effort: str | None = None,
    pdf_bytes: bytes | None = None,
    cache_breaks: tuple[int, ...] = (),
) -> tuple[str, str]:
    """Send one prompt and return (raw model text, finish_reason).

    `cache_breaks` are character offsets into `user` where the prompt so far will
    be sent again by a later call (the end of the schema, the end of a document
    that a second call reads too). Claude caches the prompt up to each of them,
    and up to the end of the system prompt, so a repeat costs about a tenth and is
    read faster; the text the model reads does not change. Local servers cache
    shared prompt starts on their own and get the same text without markers.

    `reasoning_effort` is passed to OpenAI-compatible servers when given ("none"
    makes a reasoning model answer without thinking first); a server or model
    that rejects it gets the request again without it.

    `pdf_bytes` attaches the PDF file itself to the user message (Anthropic
    backend only): Claude then reads every page as text and as an image, so
    table layout and the numbers inside figures reach it. `user` carries the
    question only. Other backends ignore it.

    finish_reason is "length" when the model was cut off at the token cap
    (truncated output / likely a repetition loop), otherwise "stop". Callers use
    it to retry with a bigger budget or to flag the result as truncated.

    Both backends receive an identical (system, user) split so prompts and
    downstream JSON parsing stay uniform across providers.

    `json_mode` selects how an OpenAI-compatible server is asked to constrain
    its output:
      - "json_schema": grammar-constrain decoding to `schema` via
        `response_format={"type": "json_schema", ...}`. This is the only mode
        that actually forces the model to emit the schema's required fields, so
        it makes loosely-constrained runtimes (notably LM Studio's MLX engine)
        behave like the stricter ones (Ollama / llama.cpp GGUF). Without a
        `schema` it degrades to "json_object".
      - "json_object": only forces syntactically valid JSON (schema not
        enforced).
      - "off": no `response_format` at all.

    Servers that do not understand a given `response_format` answer with a
    400/422; we transparently step down to the next-weaker option so an older
    Ollama/llama.cpp build keeps working instead of hard-failing.
    """
    if backend == "anthropic":
        # The Anthropic Messages API takes the system prompt as a top-level
        # argument and requires max_tokens. Temperature and OpenAI-style JSON
        # mode do not apply (and temperature 400s on current Claude models).
        content: str | list[dict] = _claude_cached_text_blocks(user, cache_breaks)
        system_param: str | list[dict] = system
        if system.strip():
            # The instructions are the same for every report of a run: cached.
            system_param = [{"type": "text", "text": system, "cache_control": CLAUDE_CACHE}]
        if pdf_bytes is not None:
            # The document goes first and the question after it, as Anthropic's
            # PDF guide recommends.
            content = [
                {
                    "type": "document",
                    "source": {
                        "type": "base64",
                        "media_type": "application/pdf",
                        "data": base64.standard_b64encode(pdf_bytes).decode("ascii"),
                    },
                },
                {"type": "text", "text": user},
            ]
        message = claude_final_message(
            client,
            model=model,
            max_tokens=max_tokens,
            system=system_param,
            messages=[{"role": "user", "content": content}],
        )
        _record_claude_cache(getattr(message, "usage", None))
        stop_reason = getattr(message, "stop_reason", None)
        if stop_reason == "refusal":
            raise RuntimeError("The model declined to respond to this request (safety refusal).")
        text = "".join(
            block.text
            for block in message.content
            if getattr(block, "type", None) == "text"
        )
        return text, ("length" if stop_reason == "max_tokens" else "stop")

    request_kwargs = {
        "model": model,
        "temperature": temperature,
        # Bound the output so a runaway/repetition loop fails fast instead of
        # generating until it fills the whole context window. OpenAI-compatible
        # servers (incl. Ollama) map this to the generation limit.
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if reasoning_effort:
        request_kwargs["reasoning_effort"] = reasoning_effort

    # Fallback ladder of response_format values, strongest first. We try each in
    # order and step down only when the server rejects the request itself
    # (400/422) — which is how OpenAI-compatible servers signal an unsupported
    # `response_format`. Rejected parameters that are named in the error
    # (max_tokens, temperature) are fixed without stepping down, and a prompt too
    # long for the context raises at once. Other errors (auth, connection, 5xx)
    # propagate as-is.
    response_formats: list[dict | None] = []
    if json_mode == "json_schema" and schema is not None:
        # Strip the `$schema` meta-key on a shallow copy: some structured-output
        # backends (incl. OpenAI strict mode) reject it, which would needlessly
        # drop us to json_object. The original `schema` is left untouched because
        # it is reused for validation and CSV building.
        schema_payload = {key: value for key, value in schema.items() if key != "$schema"}
        response_formats.append(
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "extraction",
                    "schema": schema_payload,
                    "strict": True,
                },
            }
        )
    if json_mode in ("json_schema", "json_object"):
        response_formats.append({"type": "json_object"})
    response_formats.append(None)

    last_error: Exception | None = None
    for response_format in response_formats:
        if response_format is None:
            request_kwargs.pop("response_format", None)
        else:
            request_kwargs["response_format"] = response_format
        try:
            _t0 = time.monotonic()
            completion = _create_chat_completion(client, request_kwargs)
            _record_llm_tps(backend, model, completion, time.monotonic() - _t0)
            choice = completion.choices[0]
            return _message_text(choice.message), (choice.finish_reason or "stop")
        except (BadRequestError, UnprocessableEntityError) as exc:
            if _is_context_overflow(exc):
                raise  # a weaker response_format won't make the prompt fit
            last_error = exc
    # Every response_format (including the unconstrained one) was rejected.
    if last_error is not None:
        raise last_error
    raise RuntimeError("Chat completion request failed.")


TRANSCRIBE_SYSTEM = (
    "You are a precise medical-document transcriber. You receive an image of a "
    "single page of a pathology / immunohistochemistry report. Transcribe ALL "
    "text exactly as printed, in reading order. Preserve the structure of marker "
    "result tables by keeping each marker on its own line next to its result "
    "(plain text, or a simple Markdown table). Do NOT interpret, summarize, "
    "translate, correct, or invent anything — output only what is on the page. "
    "Mark anything you cannot read as [illegible]."
)


def run_vision_transcription(
    *,
    backend: str,
    client,
    model: str,
    image_png: bytes,
    temperature: float,
    max_tokens: int,
) -> str:
    """Transcribe one rendered PDF page image to text via a vision-capable model.

    An alternative to OCR for scanned/image PDFs: the page is rendered to an image
    and a VLM reads it. The transcription then flows through the normal text
    pipeline (triage + schema-constrained extraction), so this is "smarter OCR"
    rather than image->JSON — which keeps the structured-output guarantees and
    reduces hallucination versus asking the VLM to fill the schema directly.
    """
    encoded = base64.b64encode(image_png).decode("ascii")
    user_text = "Transcribe this report page."
    if backend == "anthropic":
        message = claude_final_message(
            client,
            model=model,
            max_tokens=max_tokens,
            system=TRANSCRIBE_SYSTEM,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": encoded,
                            },
                        },
                    ],
                }
            ],
        )
        return "".join(
            block.text
            for block in message.content
            if getattr(block, "type", None) == "text"
        )

    completion = _create_chat_completion(
        client,
        {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": TRANSCRIBE_SYSTEM},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{encoded}"},
                        },
                    ],
                },
            ],
        },
    )
    return completion.choices[0].message.content or ""


TRIAGE_SYSTEM = (
    "You are a fast document classifier. You receive the raw text of a document "
    "and must decide whether it is an IMMUNOHISTOCHEMISTRY pathology report, i.e. "
    "a report that actually lists immunohistochemistry marker results (markers "
    "such as CD3, CD20, CD30, CD45, Ki-67, ALK, BCL6, EMA, TdT, etc., usually "
    "reported as positive/negative/percentage). Respond with EXACTLY one of these "
    "words and nothing else:\n"
    "- pathology : it IS a report that contains immunohistochemistry marker results\n"
    "- flow_citometry : it is a flow cytometry report (marker results by flow, not IHC)\n"
    "- not_report : anything else, INCLUDING pathology or medical reports that do "
    "NOT contain immunohistochemistry marker results (e.g. gross descriptions, "
    "clinical notes, molecular-only reports, cover letters)\n"
    "Only answer pathology if you can see actual immunohistochemistry marker "
    "results in the text. If genuinely unsure, answer pathology."
)


def triage_document(
    *,
    backend: str,
    client,
    model: str,
    report_text: str,
    temperature: float,
) -> str:
    """Cheap pre-screen: classify a document before the expensive extraction.

    Returns one of "pathology", "flow_citometry", "not_report". Only a tiny
    output is requested, and only the first ~6000 characters are sent, so this
    is far cheaper than a full schema extraction. The caller skips the heavy
    extraction whenever the result is not "pathology".
    """
    user = "Document text:\n\n" + report_text[:6000] + "\n\nClassification:"
    raw, _finish = run_chat_json(
        backend=backend,
        client=client,
        model=model,
        system=TRIAGE_SYSTEM,
        user=user,
        json_mode="off",
        temperature=temperature,
        # One word is wanted. A reasoning model would spend eight tokens thinking and
        # answer nothing, so every document would pass the screen: local servers are
        # asked not to think, and Claude (whose newest models always think, which
        # counts against the cap) gets room for it.
        max_tokens=1024 if backend == "anthropic" else 8,
        reasoning_effort="none",
    )
    label = raw.strip().lower()
    if "flow" in label or "citometr" in label or "cytometr" in label:
        return "flow_citometry"
    if label.startswith("not") or "not_report" in label or "not a" in label:
        return "not_report"
    # Default to processing the document so a real report is never silently dropped.
    return "pathology"


@st.cache_data(show_spinner=False)
def cached_triage_label(
    *, _client, backend: str, base_url: str, model: str, report_text: str, temperature: float
) -> str:
    """triage_document, cached: a rerun of the same batch does not screen it again."""
    return triage_document(
        backend=backend, client=_client, model=model, report_text=report_text, temperature=temperature
    )


@st.cache_data(show_spinner=False)
def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> tuple[str, int]:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        page_texts: list[str] = []
        total_chars = 0
        for page_index in range(doc.page_count):
            page_text = (doc.load_page(page_index).get_text("text") or "").strip()
            if page_text:
                page_texts.append(f"[Page {page_index + 1}]\n{page_text}")
                total_chars += len(page_text)
        return "\n\n".join(page_texts).strip(), total_chars
    finally:
        doc.close()


VISION_RENDER_DPI = 200
VISION_MAX_PAGES = 10


def render_pdf_to_images(
    pdf_bytes: bytes, *, dpi: int = VISION_RENDER_DPI, max_pages: int = VISION_MAX_PAGES
) -> tuple[list[bytes], int]:
    """Render up to `max_pages` PDF pages to PNG bytes for a vision model or OCR.

    Reuses the already-imported PyMuPDF (fitz), so no new dependency is needed.
    Returns (images, total_page_count) so callers can warn when a long PDF was
    truncated to `max_pages`. `dpi` trades resolution (small marker-text
    legibility) against image token / OCR cost; 200 is a good default.
    """
    images: list[bytes] = []
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        total_pages = doc.page_count
        zoom = dpi / 72.0
        matrix = fitz.Matrix(zoom, zoom)
        for page_index in range(min(total_pages, max_pages)):
            pixmap = doc.load_page(page_index).get_pixmap(matrix=matrix)
            images.append(pixmap.tobytes("png"))
        return images, total_pages
    finally:
        doc.close()


def render_pdf_page(doc, page_index: int, dpi: int):
    """Render one page of an open fitz document to an RGB PIL image.

    The OCR engines render a page only when they are about to read it, so a
    150-page PDF never holds all of its page images in memory at once.
    """
    from PIL import Image  # pulled in by ocrmac / surya; imported lazily

    zoom = dpi / 72.0
    pixmap = doc.load_page(page_index).get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)


def assess_text_quality(report_text: str) -> tuple[float, list[str]]:
    lines = [
        line.strip()
        for line in (report_text or "").splitlines()
        if line.strip() and not re.fullmatch(r"\[Page \d+\]", line.strip())
    ]
    if not lines:
        return -1000.0, ["no extracted text"]

    colon_only_count = sum(1 for line in lines if re.fullmatch(r"[:;|]+", line))
    colon_prefixed_count = sum(1 for line in lines if line.startswith(":"))
    short_line_count = sum(1 for line in lines if len(line) <= 2)
    alpha_chars = sum(sum(char.isalpha() for char in line) for line in lines)
    avg_line_length = sum(len(line) for line in lines) / max(len(lines), 1)

    reasons: list[str] = []
    colon_only_ratio = colon_only_count / max(len(lines), 1)
    short_line_ratio = short_line_count / max(len(lines), 1)
    if colon_only_count >= 4 or colon_only_ratio >= 0.12:
        reasons.append("too many standalone separator lines")
    if colon_prefixed_count >= 4:
        reasons.append("too many colon-prefixed fragments")
    if short_line_ratio >= 0.22 and len(lines) >= 20:
        reasons.append("too many very short lines")
    if avg_line_length < 18 and len(lines) >= 20:
        reasons.append("line layout looks fragmented")

    score = (alpha_chars / max(len(lines), 1)) + (avg_line_length * 0.5)
    score -= colon_only_count * 18
    score -= colon_prefixed_count * 8
    score -= max(short_line_count - 2, 0) * 2
    return score, reasons


@st.cache_data(show_spinner=False)
def run_ocrmypdf_and_extract_text(
    *,
    pdf_bytes: bytes,
    ocrmypdf_path: str,
    ocr_languages: str,
    force_ocr: bool,
) -> tuple[str, list[str]]:
    with tempfile.TemporaryDirectory(prefix="mrie_pdf_") as temp_dir:
        input_path = Path(temp_dir) / "input.pdf"
        output_path = Path(temp_dir) / "output.pdf"
        sidecar_path = Path(temp_dir) / "output.txt"
        input_path.write_bytes(pdf_bytes)

        command = [
            ocrmypdf_path,
            "--output-type",
            "pdf",
            "--tagged-pdf-mode",
            "ignore",
            "--sidecar",
            str(sidecar_path),
        ]

        if ocr_languages.strip():
            command.extend(["-l", ocr_languages.strip()])

        command.extend(["--mode", "force" if force_ocr else "skip"])
        command.extend([str(input_path), str(output_path)])

        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
        )

        logs = [
            part for part in [completed.stdout.strip(), completed.stderr.strip()] if part
        ]
        if completed.returncode != 0 or not output_path.exists():
            log_text = "\n\n".join(logs) if logs else f"ocrmypdf failed with exit code {completed.returncode}"
            raise RuntimeError(log_text)

        ocr_text, _ = extract_text_from_pdf_bytes(output_path.read_bytes())
        if not ocr_text.strip() and sidecar_path.exists():
            ocr_text = sidecar_path.read_text(encoding="utf-8", errors="replace").strip()

        return ocr_text, logs


TESSERACT_TO_APPLE_LANG = {
    "eng": "en-US",
    "ukr": "uk-UA",
    "rus": "ru-RU",
    "spa": "es-ES",
    "por": "pt-PT",
    "deu": "de-DE",
    "fra": "fr-FR",
    "ita": "it-IT",
}

APPLEVISION_MAX_PAGES = 150


def _apple_vision_languages(ocr_languages: str) -> list[str] | None:
    """Map the (tesseract-style) OCR-language field to Apple Vision BCP-47 codes."""
    codes = [c.strip() for c in (ocr_languages or "").replace("+", " ").split() if c.strip()]
    mapped = [TESSERACT_TO_APPLE_LANG.get(code, code) for code in codes]
    return mapped or None


def _apple_vision_page_text(image, languages: list[str] | None) -> str:
    """OCR one page image (PIL) with Apple Vision."""
    # unit="line" returns one entry per text line (cleaner than the default
    # token granularity, which would scatter each word onto its own line).
    annotations = ocrmac_engine.OCR(
        image, language_preference=languages, unit="line"
    ).recognize()
    # Each annotation is (text, confidence, [x, y, w, h]) with NORMALIZED coords
    # and a BOTTOM-LEFT origin, so the top of the page has the LARGEST y. Sort by
    # descending y (top -> bottom), then ascending x, to recover reading order.
    ordered = sorted(annotations, key=lambda ann: (-round(ann[2][1], 2), ann[2][0]))
    return "\n".join(
        text for text, _conf, _box in ordered if text and text.strip()
    ).strip()


def run_apple_vision_ocr(
    *,
    pdf_bytes: bytes,
    ocr_languages: str,
    dpi: int = VISION_RENDER_DPI,
    max_pages: int = APPLEVISION_MAX_PAGES,
) -> tuple[str, int]:
    """OCR a PDF on-device with Apple's Vision framework (macOS).

    Returns (text, total_page_count). Renders each page with the shared fitz helper
    just before reading it, runs Apple Vision per page, and joins with the
    "[Page N]" convention. Only the first `max_pages` pages are read.
    """
    if not OCRMAC_AVAILABLE:
        raise RuntimeError(
            "Apple Vision OCR (ocrmac) is not installed. On macOS run: pip install ocrmac"
        )
    languages = _apple_vision_languages(ocr_languages)
    parts: list[str] = []
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        total_pages = doc.page_count
        for page_index in range(min(total_pages, max_pages)):
            page_text = _apple_vision_page_text(render_pdf_page(doc, page_index, dpi), languages)
            if page_text:
                parts.append(f"[Page {page_index + 1}]\n{page_text}")
    finally:
        doc.close()
    return "\n\n".join(parts).strip(), total_pages


@st.cache_resource(show_spinner="Loading the Surya OCR model (first run downloads it and starts llama-server)…")
def get_surya_recognizer():
    """Load Surya's recognizer once and keep it — and its llama.cpp server — warm.

    SuryaInferenceManager spawns the llama.cpp/Metal server on first use; caching the
    recognizer means the ~3 GB model loads a single time and is reused across reruns
    and files instead of re-spawning per PDF.
    """
    if LLAMA_SERVER:
        # Ensure `llama-server` is found even if the app was launched with a minimal PATH.
        os.environ["PATH"] = str(Path(LLAMA_SERVER).parent) + os.pathsep + os.environ.get("PATH", "")
    # Start the server now (lazy=False): surya_ocr_many calls the recognizer from
    # several threads, and two first calls racing would each spawn a server.
    recognizer = RecognitionPredictor(SuryaInferenceManager(lazy=False))
    _reset_ocr_pages()  # start this session's OCR page count at zero
    return recognizer


# LaTeX that Surya 2.5 writes inside <math> for units and lab values
# ("0.3 \times 10^9/L"), as plain characters.
_SURYA_LATEX_SYMBOLS = {
    r"\times": "×",
    r"\cdot": "·",
    r"\pm": "±",
    r"\leq": "≤",
    r"\geq": "≥",
    r"\le": "≤",
    r"\ge": "≥",
    r"\mu": "µ",
    r"\%": "%",
    r"\,": " ",
}


def _surya_math_text(match: re.Match) -> str:
    math = match.group(1)
    math = re.sub(r"\\(?:text|mathrm|mathbf|mathit)\s*\{([^{}]*)\}", r"\1", math)
    for latex, plain in _SURYA_LATEX_SYMBOLS.items():
        # A named command ends at the first non-letter (\le must not eat \left).
        tail = r"(?![A-Za-z])" if latex[-1].isalpha() else ""
        math = re.sub(re.escape(latex) + tail, plain, math)
    math = re.sub(r"\^\{([^{}]*)\}", r"^\1", math)
    math = re.sub(r"_\{([^{}]*)\}", r"_\1", math)
    return re.sub(r"\s*×\s*", " × ", math).strip()


# Letters that look the same in Latin and Cyrillic. OCR of Ukrainian documents
# sometimes reads a Latin letter in a code as its Cyrillic twin (T2N1M0 as Т2N1М0,
# with Cyrillic Т and М), which no reader sees but which breaks matching the text.
_LATIN_TO_CYRILLIC = str.maketrans("AaBCcEeHIiKMOoPpTXxYy", "АаВСсЕеНІіКМОоРрТХхУу")
_CYRILLIC_TO_LATIN = str.maketrans("АаВСсЕеНІіКМОоРрТХхУу", "AaBCcEeHIiKMOoPpTXxYy")
_LATIN_TWINS = set("AaBCcEeHIiKMOoPpTXxYy")
_CYRILLIC_TWINS = set("АаВСсЕеНІіКМОоРрТХхУу")


def _fix_mixed_script_word(match: re.Match) -> str:
    """Put a word written in both alphabets into the one its other letters use.

    Only a word that mixes the two is touched, and only when its letters without a
    twin are all of one alphabet: Т2N1М0 becomes T2N1M0 (N is Latin), лiмфа becomes
    лімфа; a word made only of twin letters, like Кі-67, is left as it is.
    """
    word = match.group(0)
    latin = [ch for ch in word if "a" <= ch.lower() <= "z"]
    cyrillic = [ch for ch in word if "Ѐ" <= ch <= "ӿ"]
    if not latin or not cyrillic:
        return word
    latin_only = any(ch not in _LATIN_TWINS for ch in latin)
    cyrillic_only = any(ch not in _CYRILLIC_TWINS for ch in cyrillic)
    if latin_only and not cyrillic_only:
        return word.translate(_CYRILLIC_TO_LATIN)
    if cyrillic_only and not latin_only:
        return word.translate(_LATIN_TO_CYRILLIC)
    return word


def _surya_page_text(prediction) -> str:
    """Assemble readable text from one Surya page prediction's layout blocks.

    Each block comes back as HTML: closed rows, paragraphs, headings and list items
    and <br> become line breaks, closed table cells become tabs, and entities such
    as &lt; are decoded. A superscript keeps a caret, so a lab unit written as
    x10<sup>9</sup>/L reads x10^9/L and not x109/L, and the LaTeX in <math> blocks
    becomes plain characters (0.3 \\times 10^9/L reads 0.3 × 10^9/L).
    """
    lines: list[str] = []
    for block in getattr(prediction, "blocks", None) or []:
        content = getattr(block, "html", None) or getattr(block, "text", None) or ""
        content = re.sub(r"<math[^>]*>(.*?)</math>", _surya_math_text, content, flags=re.IGNORECASE | re.DOTALL)
        content = re.sub(r"<sup[^>]*>\s*", "^", content, flags=re.IGNORECASE)
        content = re.sub(r"<br\s*/?>", "\n", content, flags=re.IGNORECASE)
        content = re.sub(r"</(tr|p|div|h[1-6]|li)>", "\n", content, flags=re.IGNORECASE)
        content = re.sub(r"</(td|th)>", "\t", content, flags=re.IGNORECASE)
        cleaned = html_unescape(re.sub(r"<[^>]+>", "", content))
        cleaned = re.sub(r"[^\W_]+", _fix_mixed_script_word, cleaned)
        cleaned = re.sub(r"[ \t]+\n", "\n", cleaned).strip()
        if cleaned:
            lines.append(cleaned)
    return "\n".join(lines).strip()


SURYA_MAX_PAGES = 150  # pages OCR'd per PDF; a longer PDF gets a warning


def _surya_render_dpi() -> int:
    """The DPI Surya renders pages at for recognition (its IMAGE_DPI_HIGHRES, 192).

    Small print, units and decimal points stay legible; an A4 page is ~4.5k image
    tokens, well inside a slot's context.
    """
    try:
        from surya.settings import settings as surya_settings

        return max(int(surya_settings.IMAGE_DPI_HIGHRES), 72)
    except Exception:  # noqa: BLE001
        return 192


def _surya_workers(recognizer) -> int:
    """How many pages to keep in flight: one per llama.cpp slot."""
    try:
        return max(int(recognizer.manager.capacity()), 1)
    except Exception:  # noqa: BLE001
        return 8


def _pdf_page_count(pdf_bytes: bytes) -> int:
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception:  # noqa: BLE001 - reported when the file is OCR'd
        return 0
    try:
        return doc.page_count
    finally:
        doc.close()


def surya_ocr_many(
    pdfs: list[bytes],
    on_progress: Callable[[int, int, int, int], None] | None = None,
    on_result: Callable[[int, tuple[str, int] | Exception], None] | None = None,
) -> list[tuple[str, int] | Exception]:
    """OCR PDFs in-process with the on-device Surya model, keeping every slot busy.

    Returns, per PDF, its "[Page N]" text and total page count — or the exception
    that PDF raised, so one bad file doesn't sink the rest. Only the first
    SURYA_MAX_PAGES pages of each PDF are OCR'd.

    Pages from all PDFs flow through a pool with one worker per llama.cpp slot,
    one page per Surya call. Most reports are 1–2 pages, so OCR-ing one file at a
    time left most slots idle; here a slot picks up the next page, from any file,
    the moment it is free, and a slow page ties up only its own slot. A page is
    rendered only just before a slot needs it, so a 150-page PDF never holds more
    than the few queued page images. Each file is delivered through
    `on_result(index, result)` as soon as its last page is done.
    `on_progress(files_done, files_total, pages_done, pages_total)` is also called
    about once a second while waiting, so a Streamlit stop is noticed within a
    second; pages not yet started are then cancelled and the few in flight finish
    in the background.
    """
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    recognizer = get_surya_recognizer()
    workers = _surya_workers(recognizer)
    dpi = _surya_render_dpi()
    results: list[tuple[str, int] | Exception | None] = [None] * len(pdfs)
    pages_to_read = [min(_pdf_page_count(pdf_bytes), SURYA_MAX_PAGES) for pdf_bytes in pdfs]
    page_texts: dict[int, list[str]] = {}
    pages_left: dict[int, int] = {}
    total_pages: dict[int, int] = {}
    finished = 0
    pages_done = 0
    pages_total = sum(pages_to_read)

    def deliver(index: int, result: tuple[str, int] | Exception) -> None:
        nonlocal finished, pages_total
        results[index] = result
        finished += 1
        if isinstance(result, Exception):  # its unread pages no longer count
            pages_total -= pages_left.get(index, pages_to_read[index])
        if on_result:
            on_result(index, result)

    def page_jobs():
        for index, pdf_bytes in enumerate(pdfs):
            try:
                doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            except Exception as exc:  # noqa: BLE001 - e.g. a corrupt PDF
                deliver(index, exc)
                continue
            try:
                count = min(doc.page_count, SURYA_MAX_PAGES)
                if not count:
                    deliver(index, ("", doc.page_count))
                    continue
                page_texts[index] = [""] * count
                pages_left[index] = count
                total_pages[index] = doc.page_count
                for page_index in range(count):
                    if results[index] is not None:
                        break  # a page of this file already failed
                    try:
                        image = render_pdf_page(doc, page_index, dpi)
                    except Exception as exc:  # noqa: BLE001 - fails its file
                        deliver(index, exc)
                        break
                    yield index, page_index + 1, image
            finally:
                doc.close()

    jobs = page_jobs()
    running: dict = {}  # future -> (pdf index, page number)
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="surya-ocr")
    try:
        while True:
            # Keep every slot busy, plus a short queue so a slot never waits on rendering.
            while len(running) < 2 * workers:
                job = next(jobs, None)
                if job is None:
                    break
                index, page_number, image = job
                running[pool.submit(recognizer, [image])] = (index, page_number)
            if not running:
                break
            done, _ = wait(running, timeout=1.0, return_when=FIRST_COMPLETED)
            for future in done:
                index, page_number = running.pop(future)
                if isinstance(results[index], Exception):
                    continue  # another page of this file already failed
                try:
                    prediction = future.result()[0]
                except Exception as exc:  # noqa: BLE001 - fails its file; callers fall back
                    deliver(index, exc)
                    continue
                page_texts[index][page_number - 1] = _surya_page_text(prediction)
                pages_left[index] -= 1
                pages_done += 1
                if pages_left[index] == 0:
                    parts = [
                        f"[Page {number}]\n{text}"
                        for number, text in enumerate(page_texts[index], start=1)
                        if text
                    ]
                    _record_ocr_pages(len(page_texts[index]))
                    deliver(index, ("\n\n".join(parts).strip(), total_pages[index]))
            if on_progress:
                on_progress(finished, len(pdfs), pages_done, pages_total)
    finally:
        # On a stop (or error) don't wait for queued pages.
        jobs.close()
        pool.shutdown(wait=False, cancel_futures=True)
    return results


def run_surya_ocr(pdf_bytes: bytes) -> tuple[str, int]:
    """OCR one PDF with Surya ("[Page N]" text, total page count).

    Raises on failure so the caller can fall back to native text.
    """
    result = surya_ocr_many([pdf_bytes])[0]
    if isinstance(result, Exception):
        raise result
    return result


def pdf_needs_ocr(pdf_bytes: bytes, native_text_min_chars: int) -> bool:
    """The auto modes' rule: OCR when the PDF's own text is short or looks garbled."""
    try:
        native_text, native_chars = extract_text_from_pdf_bytes(pdf_bytes)
    except Exception:  # noqa: BLE001 - an unreadable PDF is reported by prepare_pdf_report
        return False
    _score, reasons = assess_text_quality(native_text)
    return native_chars < native_text_min_chars or bool(reasons)


# "Send the PDF itself to Claude": what one request can carry. Anthropic's PDF guide
# gives 32 MB for the whole request and 600 pages for models with a 1M-token context
# window (every current one; 100 for a 200k model such as Haiku 4.5, which rejects a
# longer file: it then goes as text), and takes standard PDFs without a password.
# Base64 adds a third to the file, so 22 MB of PDF leaves room for the prompt. A long
# PDF can still be more than the context holds; the model rejects it and its text goes.
CLAUDE_PDF_MAX_PAGES = 600
CLAUDE_PDF_MAX_BYTES = 22 * 1024 * 1024


def pdf_unfit_for_claude(pdf_bytes: bytes) -> str | None:
    """Why this PDF cannot go to Claude as a file, or None when it can."""
    if len(pdf_bytes) > CLAUDE_PDF_MAX_BYTES:
        return (
            f"it is {len(pdf_bytes) / 1048576:.0f} MB, above the "
            f"{CLAUDE_PDF_MAX_BYTES // 1048576} MB that fit in one request"
        )
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:  # noqa: BLE001 - an unreadable PDF is reported by prepare_pdf_report
        return f"it could not be opened ({exc})"
    try:
        if doc.needs_pass or doc.is_encrypted or (doc.metadata or {}).get("encryption"):
            return "it is password-protected or encrypted"
        if doc.page_count == 0:
            return "it has no pages"
        if doc.page_count > CLAUDE_PDF_MAX_PAGES:
            return f"it has {doc.page_count} pages, above the limit of {CLAUDE_PDF_MAX_PAGES}"
    finally:
        doc.close()
    return None


def prepare_pdf_report(
    *,
    report_name: str,
    pdf_bytes: bytes,
    pdf_input_mode: str,
    native_text_min_chars: int,
    ocr_languages: str,
    ocrmypdf_path: str | None,
    transcribe_images: Callable[[list[bytes]], str] | None = None,
    surya_result: tuple[str, int] | Exception | None = None,
) -> PreparedReport:
    """Turn one PDF into report text using the chosen `pdf_input_mode`.

    `surya_result` is this PDF's entry from surya_ocr_many when the caller OCR'd a
    batch up front; without it, the Surya modes OCR this PDF on their own.
    """
    native_text, native_chars = extract_text_from_pdf_bytes(pdf_bytes)
    warnings: list[str] = []
    native_score, native_quality_reasons = assess_text_quality(native_text)

    if pdf_input_mode == "native":
        if not native_text.strip():
            warnings.append("No native PDF text was found.")
        elif native_quality_reasons:
            warnings.append(
                "Native PDF text may be low quality: " + "; ".join(native_quality_reasons) + "."
            )
        return PreparedReport(
            report_name=report_name,
            source_file_name=report_name,
            report_text=native_text,
            source_kind="pdf",
            text_extraction_method="pdf-native",
            preparation_warnings=warnings,
        )

    if pdf_input_mode in ("force_vision", "auto_vision_fallback"):
        run_vision = pdf_input_mode == "force_vision"
        if pdf_input_mode == "auto_vision_fallback":
            if native_chars < native_text_min_chars:
                run_vision = True
                warnings.append(
                    f"Native PDF text was short ({native_chars} chars), so a vision model was used."
                )
            if native_quality_reasons:
                run_vision = True
                warnings.append(
                    "Native PDF text looked low quality, so a vision model was used: "
                    + "; ".join(native_quality_reasons)
                    + "."
                )

        if not run_vision:
            return PreparedReport(
                report_name=report_name,
                source_file_name=report_name,
                report_text=native_text,
                source_kind="pdf",
                text_extraction_method="pdf-native",
                preparation_warnings=warnings,
            )

        if transcribe_images is None:
            raise RuntimeError(
                "Vision mode was selected, but no vision model is configured for this run."
            )

        vision_text = ""
        try:
            page_images, total_pages = render_pdf_to_images(pdf_bytes)
            if total_pages > len(page_images):
                warnings.append(
                    f"PDF has {total_pages} pages; only the first {len(page_images)} "
                    "were sent to the vision model."
                )
            if page_images:
                vision_text = transcribe_images(page_images).strip()
                warnings.append(
                    f"A vision model transcribed {len(page_images)} page image(s)."
                )
            else:
                warnings.append("No page images could be rendered from this PDF.")
        except Exception as exc:
            warnings.append(f"Vision transcription failed: {exc}")

        if vision_text:
            return PreparedReport(
                report_name=report_name,
                source_file_name=report_name,
                report_text=vision_text,
                source_kind="pdf",
                text_extraction_method="pdf-vision",
                preparation_warnings=warnings,
            )

        if native_text.strip():
            warnings.append(
                "Vision produced no usable text, so native PDF text was used instead."
            )
            return PreparedReport(
                report_name=report_name,
                source_file_name=report_name,
                report_text=native_text,
                source_kind="pdf",
                text_extraction_method="pdf-native",
                preparation_warnings=warnings,
            )

        raise RuntimeError("No text could be extracted from this PDF (vision mode).")

    if pdf_input_mode in ("force_surya", "auto_surya_fallback"):
        run_surya = pdf_input_mode == "force_surya"
        if pdf_input_mode == "auto_surya_fallback":
            if native_chars < native_text_min_chars:
                run_surya = True
                warnings.append(
                    f"Native PDF text was short ({native_chars} chars), so Surya OCR was used."
                )
            if native_quality_reasons:
                run_surya = True
                warnings.append(
                    "Native PDF text looked low quality, so Surya OCR was used: "
                    + "; ".join(native_quality_reasons)
                    + "."
                )

        if not run_surya:
            return PreparedReport(
                report_name=report_name,
                source_file_name=report_name,
                report_text=native_text,
                source_kind="pdf",
                text_extraction_method="pdf-native",
                preparation_warnings=warnings,
            )

        surya_text = ""
        try:
            if surya_result is None:
                surya_result = run_surya_ocr(pdf_bytes)
            if isinstance(surya_result, Exception):
                raise surya_result
            surya_text, total_pages = surya_result
            surya_text = surya_text.strip()
            if total_pages > SURYA_MAX_PAGES:
                warnings.append(
                    f"PDF has {total_pages} pages; only the first {SURYA_MAX_PAGES} were OCR'd."
                )
            if surya_text:
                warnings.append("Surya OCR (on-device, llama.cpp) was used for this report.")
        except Exception as exc:
            warnings.append(f"Surya OCR failed: {exc}")

        if surya_text:
            return PreparedReport(
                report_name=report_name,
                source_file_name=report_name,
                report_text=surya_text,
                source_kind="pdf",
                text_extraction_method="pdf-surya",
                preparation_warnings=warnings,
            )

        if native_text.strip():
            warnings.append(
                "Surya OCR produced no usable text, so native PDF text was used instead."
            )
            return PreparedReport(
                report_name=report_name,
                source_file_name=report_name,
                report_text=native_text,
                source_kind="pdf",
                text_extraction_method="pdf-native",
                preparation_warnings=warnings,
            )

        raise RuntimeError("No text could be extracted from this PDF (Surya OCR).")

    if pdf_input_mode in ("force_applevision", "auto_applevision_fallback"):
        run_av = pdf_input_mode == "force_applevision"
        if pdf_input_mode == "auto_applevision_fallback":
            if native_chars < native_text_min_chars:
                run_av = True
                warnings.append(
                    f"Native PDF text was short ({native_chars} chars), so Apple Vision OCR was used."
                )
            if native_quality_reasons:
                run_av = True
                warnings.append(
                    "Native PDF text looked low quality, so Apple Vision OCR was used: "
                    + "; ".join(native_quality_reasons)
                    + "."
                )

        if not run_av:
            return PreparedReport(
                report_name=report_name,
                source_file_name=report_name,
                report_text=native_text,
                source_kind="pdf",
                text_extraction_method="pdf-native",
                preparation_warnings=warnings,
            )

        av_text = ""
        try:
            av_text, total_pages = run_apple_vision_ocr(
                pdf_bytes=pdf_bytes, ocr_languages=ocr_languages
            )
            if total_pages > APPLEVISION_MAX_PAGES:
                warnings.append(
                    f"PDF has {total_pages} pages; only the first {APPLEVISION_MAX_PAGES} were OCR'd."
                )
            av_text = av_text.strip()
            if av_text:
                warnings.append("Apple Vision (on-device) OCR was used.")
        except Exception as exc:
            warnings.append(f"Apple Vision OCR failed: {exc}")

        if av_text:
            return PreparedReport(
                report_name=report_name,
                source_file_name=report_name,
                report_text=av_text,
                source_kind="pdf",
                text_extraction_method="pdf-applevision",
                preparation_warnings=warnings,
            )

        if native_text.strip():
            warnings.append(
                "Apple Vision produced no usable text, so native PDF text was used instead."
            )
            return PreparedReport(
                report_name=report_name,
                source_file_name=report_name,
                report_text=native_text,
                source_kind="pdf",
                text_extraction_method="pdf-native",
                preparation_warnings=warnings,
            )

        raise RuntimeError("No text could be extracted from this PDF (Apple Vision).")

    should_run_ocr = pdf_input_mode == "force_ocr"
    if pdf_input_mode == "auto_ocr_fallback":
        if native_chars < native_text_min_chars:
            should_run_ocr = True
            warnings.append(
                f"Native PDF text was short ({native_chars} chars), so OCR was attempted."
            )
        if native_quality_reasons:
            should_run_ocr = True
            warnings.append(
                "Native PDF text looked low quality, so OCR was attempted: "
                + "; ".join(native_quality_reasons)
                + "."
            )

    if should_run_ocr:
        if not ocrmypdf_path:
            raise RuntimeError("ocrmypdf is not available, so OCR cannot be used for this PDF.")

        force_ocr_for_attempt = pdf_input_mode == "force_ocr" or (
            pdf_input_mode == "auto_ocr_fallback" and bool(native_text.strip())
        )
        ocr_text, ocr_logs = run_ocrmypdf_and_extract_text(
            pdf_bytes=pdf_bytes,
            ocrmypdf_path=ocrmypdf_path,
            ocr_languages=ocr_languages,
            force_ocr=force_ocr_for_attempt,
        )
        ocr_score, _ = assess_text_quality(ocr_text)
        if ocr_logs:
            warnings.append("OCR (Tesseract/OCRmyPDF) text was used for this report.")

        if ocr_text.strip():
            if pdf_input_mode != "force_ocr" and native_text.strip() and ocr_score + 5 < native_score:
                warnings.append(
                    "OCR text did not look better than native PDF text, so native text was kept."
                )
                return PreparedReport(
                    report_name=report_name,
                    source_file_name=report_name,
                    report_text=native_text,
                    source_kind="pdf",
                    text_extraction_method="pdf-native",
                    preparation_warnings=warnings,
                )

            return PreparedReport(
                report_name=report_name,
                source_file_name=report_name,
                report_text=ocr_text,
                source_kind="pdf",
                text_extraction_method="pdf-ocr-forced" if pdf_input_mode == "force_ocr" else "pdf-ocr-auto",
                preparation_warnings=warnings,
            )

        if native_text.strip():
            warnings.append("OCR produced no usable text, so native PDF text was used instead.")
            return PreparedReport(
                report_name=report_name,
                source_file_name=report_name,
                report_text=native_text,
                source_kind="pdf",
                text_extraction_method="pdf-native",
                preparation_warnings=warnings,
            )

        raise RuntimeError("No text could be extracted from this PDF.")

    return PreparedReport(
        report_name=report_name,
        source_file_name=report_name,
        report_text=native_text,
        source_kind="pdf",
        text_extraction_method="pdf-native",
        preparation_warnings=warnings,
    )


def should_attempt_multi_report_split(report_text: str) -> bool:
    text = (report_text or "").strip()
    if not text:
        return False
    cue_hits = sum(len(re.findall(pattern, text)) for pattern in MULTI_REPORT_CUE_PATTERNS)
    if cue_hits >= 3:
        return True
    if len(re.findall(r"(?im)^\[Page \d+\]", text)) >= 2 and cue_hits >= 2:
        return True
    return False


def build_segment_report_name(source_file_name: str, index: int, total: int) -> str:
    if total <= 1:
        return source_file_name
    source_path = Path(source_file_name)
    stem = source_path.stem or "report"
    suffix = source_path.suffix or ".txt"
    return f"{stem}__report_{index}{suffix}"


# The splitter asks only where each report starts, as line numbers, and cuts the text
# itself. It used to ask the model to copy every report out whole: as many output
# tokens as the file has, even for a file with one report, and a copy could drop or
# change text. Measured 2026-11-25 with Qwen3 30B-A3B on a short one-report file:
# 2.8 s then, 0.5 s now; the copy took longer the longer the file.
SPLIT_SYSTEM = (
    "You find where one report ends and the next begins in a file that may hold several "
    "reports. Return JSON only."
)
SPLIT_SCHEMA = {
    "type": "object",
    # maxItems stops a model that loops in the list (schema-constrained servers honour it).
    "properties": {"report_starts": {"type": "array", "items": {"type": "integer"}, "maxItems": 100}},
    "required": ["report_starts"],
    "additionalProperties": False,
}
_PAGE_LINE = re.compile(r"\[Page \d+\]")


def split_prompt(source_file_name: str, lines: list[str]) -> str:
    numbered = "\n".join(f"{number}| {line}" for number, line in enumerate(lines, start=1))
    return f"""
This file may hold one report or several separate reports one after another, for example two pathology reports of different samples or dates. Every line of the file is shown below after its number.

Return exactly one JSON object: {{"report_starts": [...]}}, the number of the first line of every report, in order. The first report starts at line 1. A file with one report gives {{"report_starts": [1]}}.

Rules:
- A new report starts where a new, complete report begins (its own heading, patient or sample details and conclusion), not at a new section, page or table of the same report.
- Give only line numbers; do not copy any text.

Source filename:
{source_file_name}

File (line number| text):
{numbered}
""".strip()


@st.cache_data(show_spinner=False)
def cached_report_starts(
    *,
    _client,
    backend: str,
    base_url: str,
    model: str,
    report_text: str,
    source_file_name: str,
    json_mode: str,
    temperature: float,
) -> list[int]:
    """The 1-based line numbers where the reports in `report_text` start, the first being 1.

    Cached, so a rerun of the same file neither asks again nor gets other parts, which
    would also miss the extraction cache.
    """
    lines = report_text.splitlines()
    content, finish = run_chat_json(
        backend=backend,
        client=_client,
        model=model,
        system=SPLIT_SYSTEM,
        user=split_prompt(source_file_name, lines),
        json_mode=json_mode,
        schema=SPLIT_SCHEMA,
        temperature=temperature,
        # A few numbers. Claude's thinking (always on for the newest models) counts here too.
        max_tokens=8192 if backend == "anthropic" else 512,
        reasoning_effort="none",
    )
    if finish == "length":
        # A cut-off list repaired by the JSON salvage would give wrong lines ([1, 45, 9 for
        # [1, 45, 98]): the file is kept whole instead, and nothing is cached.
        raise ValueError("the answer was cut off at the token cap")
    parsed = parse_json_response(content or "{}")
    starts = parsed.get("report_starts") if isinstance(parsed, dict) else None
    if not isinstance(starts, list):
        raise ValueError("the answer has no report_starts list")
    numbers = sorted({
        int(value) for value in starts
        if isinstance(value, (int, float)) and not isinstance(value, bool) and 1 <= int(value) <= len(lines)
    })
    if not numbers:
        raise ValueError("no number in the answer is a line of the file")
    numbers[0] = 1  # lines before the first named start belong to the first report
    return numbers


def cut_at_lines(lines: list[str], starts: list[int]) -> list[str]:
    """The text cut at the given 1-based line numbers, each part exactly as in the file.

    A part that begins inside a page gets that page's "[Page N]" line first, so the
    model can still tell which page a value is on. Empty parts are dropped.
    """
    parts: list[str] = []
    bounds = [*starts, len(lines) + 1]
    for start, end in zip(bounds, bounds[1:]):
        chunk = lines[start - 1 : end - 1]
        first = next((line.strip() for line in chunk if line.strip()), "")
        if not first:
            continue
        if not _PAGE_LINE.fullmatch(first):
            page = next(
                (line.strip() for line in reversed(lines[: start - 1]) if _PAGE_LINE.fullmatch(line.strip())), None
            )
            if page:
                chunk = [page, *chunk]
        parts.append("\n".join(chunk).strip())
    return parts


def split_prepared_report(
    *,
    backend: str,
    client,
    base_url: str,
    model: str,
    prepared_report: PreparedReport,
    json_mode: str,
    temperature: float,
) -> list[PreparedReport]:
    if not should_attempt_multi_report_split(prepared_report.report_text):
        return [prepared_report]
    lines = prepared_report.report_text.splitlines()
    try:
        starts = cached_report_starts(
            _client=client,
            backend=backend,
            base_url=base_url,
            model=model,
            report_text=prepared_report.report_text,
            source_file_name=prepared_report.source_file_name,
            json_mode=json_mode,
            temperature=temperature,
        )
    except Exception as exc:
        fallback_warning = (
            "Multi-report splitting was attempted but failed, so the full file was extracted as one report. "
            f"Reason: {exc}"
        )
        return [replace(prepared_report, preparation_warnings=[*prepared_report.preparation_warnings, fallback_warning])]

    segment_texts = cut_at_lines(lines, starts)
    if len(segment_texts) < 2:
        return [prepared_report]
    split_warning = f"Auto-split this file into {len(segment_texts)} report segments."
    return [
        PreparedReport(
            report_name=build_segment_report_name(prepared_report.source_file_name, index, len(segment_texts)),
            source_file_name=prepared_report.source_file_name,
            report_text=segment_text,
            source_kind=prepared_report.source_kind,
            text_extraction_method=f"{prepared_report.text_extraction_method}+multi-report-split",
            preparation_warnings=[*prepared_report.preparation_warnings, split_warning],
        )
        for index, segment_text in enumerate(segment_texts, start=1)
    ]


# A retry after a cut-off answer doubles the output budget up to this ceiling (for
# OpenAI-compatible servers), but never gives it less than the user set.
MAX_OUTPUT_TOKENS_CEILING = 32000
# The largest output cap the sidebar offers for Claude (streamed, so no timeout limit);
# a retry goes no higher than the model's own cap (claude_output_limit).
ANTHROPIC_MAX_OUTPUT_TOKENS = 128000


def _next_output_budget(current: int, ceiling: int) -> int:
    """The output budget for the retry of a cut-off answer: doubled up to the ceiling, never less."""
    return max(current, min(current * 2, ceiling))


@st.cache_resource(show_spinner=False)
def _claude_output_limits() -> dict[str, int]:
    """The output cap each Claude model reports (Models API), asked once per model."""
    return {}


def claude_output_limit(client, model: str) -> int | None:
    """The largest max_tokens `model` accepts (128,000 for Opus 5.5, 64,000 for Haiku 4.5), or None if unknown."""
    limits = _claude_output_limits()
    if model not in limits:
        try:
            limit = int(getattr(client.models.retrieve(model), "max_tokens", 0) or 0)
        except Exception:  # noqa: BLE001 - no Models API (a proxy, an older SDK): not known
            return None
        if limit <= 0:
            return None
        limits[model] = limit
    return limits[model]


def _retry_ceiling(backend: str, client, model: str, current: int) -> int:
    """How far a retry may raise the output budget: Claude up to the model's own cap
    (unknown: no higher than now, so a retry is not refused), other servers to 32,000."""
    if backend == "anthropic":
        return min(claude_output_limit(client, model) or current, ANTHROPIC_MAX_OUTPUT_TOKENS)
    return MAX_OUTPUT_TOKENS_CEILING


def _bump_temperature(temperature: float) -> float:
    """Nudge a (possibly greedy) temperature up to break a repetition loop."""
    return round(min((temperature if temperature > 0 else 0.0) + 0.2, 1.0), 2)


def _filled_values(value) -> int:
    """The filled values in `value`, at every depth. A list counts each different element
    once, so the repeats of a model looping in a list add nothing."""
    if isinstance(value, dict):
        return sum(_filled_values(item) for item in value.values())
    if isinstance(value, list):
        distinct = {json.dumps(item, sort_keys=True, ensure_ascii=False, default=str): item for item in value}
        return sum(_filled_values(item) for item in distinct.values())
    return 0 if value is None or value == "" else 1


def _candidate_size(parsed) -> tuple[int, int]:
    """How far a parsed, cut-off answer got, to keep the best of several.

    First its top-level fields: they come in schema order, so more of them is further
    through the schema, and an answer stuck in a loop does not get there. Then its
    filled values (_filled_values): of two answers cut inside the same long list (the
    results of a paper), the one that got further down the list.
    """
    return (len(parsed) if isinstance(parsed, (dict, list)) else 0), _filled_values(parsed)


def _normalize_for_grounding(text: str) -> str:
    # Collapse non-alphanumeric runs to single spaces (do NOT glue tokens, or a
    # marker like "CD3" followed by "100%" would read as "cd3100").
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower())


def _unverified_markers(parsed: dict | list, report_text: str) -> list[str]:
    """CD-type `additional_markers` whose name is absent from the source text.

    CD antigens are language-invariant, so a real one appears verbatim in the
    text; a CD name that is NOT there was almost certainly invented — most often
    an antibody clone NUMBER mistaken for a CD number (clone 124 -> "CD124").
    Scoped to the `CD<number>` pattern to avoid false-flagging translated or
    descriptive names (e.g. "Cyclin D1", "c-Myc") that legitimately differ from
    the source text. The trailing guard stops "CD5" matching inside "CD56".
    """
    if not isinstance(parsed, dict):
        return []
    markers = parsed.get("additional_markers")
    if not isinstance(markers, list):
        return []
    text_norm = _normalize_for_grounding(report_text)
    unverified: list[str] = []
    for entry in markers:
        if not isinstance(entry, dict):
            continue
        name = entry.get("marker")
        if not isinstance(name, str) or not name.strip():
            continue
        name_norm = _normalize_for_grounding(name).strip()
        if not re.fullmatch(r"cd\d+\w*", name_norm):
            continue  # only audit language-invariant CD markers
        if not re.search(r"(?<![a-z0-9])" + re.escape(name_norm) + r"(?![0-9])", text_norm):
            unverified.append(name.strip())
    return unverified


def _sort_timeline(parsed: dict | list) -> None:
    """Stable-sort a `timeline` array by each event's `date`, undated events last.

    The instructions ask for chronological order, but a model writes events as
    it meets them in the text and leaves a few out of place. ISO dates and their
    partial forms sort correctly as strings (2024 < 2024-03 < 2024-03-05).
    """
    if not isinstance(parsed, dict):
        return
    events = parsed.get("timeline")
    if not isinstance(events, list) or not all(isinstance(event, dict) for event in events):
        return

    def sort_key(event: dict) -> tuple[int, str]:
        date = event.get("date")
        if isinstance(date, str) and re.fullmatch(r"\d{4}(-\d{2}){0,2}", date.strip()):
            return (0, date.strip())
        return (1, "")

    events.sort(key=sort_key)


def extraction_prompt_head(schema: dict, document: str = DEFAULT_DOCUMENT) -> str:
    """The start of every extraction prompt for one schema: the task and the schema.

    The same for every report of a run, so it is where the first cache break goes.
    `document` is what the preset reads ("pathology report", "published paper", ...;
    see presets.py).
    """
    return (
        f"Extract structured information from this {document}.\n\n"
        "Return exactly one JSON object that follows this JSON Schema:\n"
        f"{json.dumps(schema, indent=2, ensure_ascii=False)}"
    )


def extraction_prompt(
    schema: dict, source_file_name: str, report_name: str, report_text: str, document: str = DEFAULT_DOCUMENT
) -> str:
    """The user message that asks for the fields of one report (text, not a PDF file).

    The schema comes before the text and the text comes last, so calls about the
    same document can share everything up to the end of the text: a local server
    (LM Studio, llama.cpp) keeps what it has already read and only reads on from
    the first character that differs, and Claude reuses what is cached at the
    cache breaks (the end of extraction_prompt_head, the end of the text).
    """
    return (
        f"{extraction_prompt_head(schema, document)}\n\n"
        f"Report/source filename:\n{source_file_name}\n\n"
        f"Report segment label:\n{report_name}\n\n"
        f"{document[:1].upper()}{document[1:]} text:\n{report_text}"
    ).strip()


@st.cache_data(show_spinner=False)
def cached_extract_outcome(
    *,
    _client,
    backend: str,
    base_url: str,
    model: str,
    instructions: str,
    schema_json: str,
    report_text: str,
    source_file_name: str,
    report_name: str,
    json_mode: str,
    temperature: float,
    max_tokens: int,
    max_retries: int,
    pdf_bytes: bytes | None = None,
    document: str = DEFAULT_DOCUMENT,
) -> ExtractionOutcome:
    """Extract one report, with retries, cached so reruns skip repeats.

    The cache key is every argument except `_client` (leading underscore ->
    excluded by st.cache_data), so changing the endpoint/model/schema/
    instructions/settings or the report text re-runs; an unchanged report on a
    rerun returns instantly (batch resume). Raises on total failure so transient
    failures are NOT cached — only usable outcomes are.

    With `pdf_bytes` the PDF file itself goes to the model (Anthropic backend) and
    the prompt names it instead of quoting `report_text`, which then serves only
    the grounding guard below.
    """
    schema = json.loads(schema_json)
    cache_breaks: tuple[int, ...] = ()
    if pdf_bytes is None:
        prompt = extraction_prompt(schema, source_file_name, report_name, report_text, document)
        # Claude caches the task + schema (shared by every report of the run) and,
        # after a long document's analysis step, the document (read by both steps).
        head = len(extraction_prompt_head(schema, document))
        end_of_text = prompt.find(ANALYSIS_MARKER, head)
        cache_breaks = (head, end_of_text) if end_of_text > head else (head,)
    else:
        prompt = f"""
Extract structured information from the attached PDF document.

Return exactly one JSON object that follows this JSON Schema:
{json.dumps(schema, indent=2, ensure_ascii=False)}

Report/source filename:
{source_file_name}

Report segment label:
{report_name}

The document is the attached PDF file. Read every page of it, including the tables and the figures.
""".strip()

    attempt_temp = float(temperature)
    attempt_max_tokens = int(max_tokens)
    last_error: str | None = None
    best: tuple[str, dict | list, list[str], bool] | None = None

    for _attempt in range(max(max_retries, 0) + 1):
        try:
            content, finish_reason = run_chat_json(
                backend=backend,
                client=_client,
                model=model,
                system=instructions,
                user=prompt,
                json_mode=json_mode,
                schema=schema,
                temperature=attempt_temp,
                max_tokens=attempt_max_tokens,
                pdf_bytes=pdf_bytes,
                cache_breaks=cache_breaks,
            )
        except Exception as exc:
            last_error = f"model call failed: {exc}"
            attempt_temp = _bump_temperature(attempt_temp)
            continue

        if not content.strip():
            last_error = "the model returned an empty response"
            attempt_temp = _bump_temperature(attempt_temp)
            if finish_reason == "length":
                attempt_max_tokens = _next_output_budget(
                    attempt_max_tokens, _retry_ceiling(backend, _client, model, attempt_max_tokens)
                )
            continue

        try:
            parsed = parse_json_response(content)
        except Exception as exc:
            last_error = f"could not parse JSON from the response: {exc}"
            attempt_temp = _bump_temperature(attempt_temp)
            if finish_reason == "length":
                attempt_max_tokens = _next_output_budget(
                    attempt_max_tokens, _retry_ceiling(backend, _client, model, attempt_max_tokens)
                )
            continue

        validation_errors = validate_instance(parsed, schema)
        truncated = finish_reason == "length"
        if not truncated:
            best = (content, parsed, validation_errors, truncated)
            break
        # Parsed but cut off mid-output: keep the MOST COMPLETE partial seen so
        # far (an equal one does not replace it), then (if retries remain) retry
        # with a bigger budget + temp nudge.
        if best is None or _candidate_size(parsed) > _candidate_size(best[1]):
            best = (content, parsed, validation_errors, truncated)
        last_error = "output was truncated at the token cap"
        attempt_max_tokens = _next_output_budget(
            attempt_max_tokens, _retry_ceiling(backend, _client, model, attempt_max_tokens)
        )
        attempt_temp = _bump_temperature(attempt_temp)

    if best is None:
        raise RuntimeError(last_error or "extraction failed")

    content, parsed, validation_errors, truncated = best
    if truncated:
        status_label = "truncated"
    elif validation_errors:
        status_label = "schema-warning"
    else:
        status_label = "valid"

    # Deterministic grounding guard: a free-form marker whose name is absent from
    # the source text was likely inferred/fabricated (e.g. a clone code turned into
    # a bogus CD number). Flag for review and never let it claim high confidence.
    # (A scanned PDF sent as a file has no text to check the names against.)
    ungrounded = _unverified_markers(parsed, report_text) if report_text.strip() else []
    if ungrounded:
        if status_label in ("valid", "schema-warning"):
            status_label = "needs-review"
        if isinstance(parsed, dict):
            parsed["extraction_confidence"] = "low"
            note = (
                "auto-flagged: marker name(s) not found in the source text "
                "(possibly inferred from a clone): " + ", ".join(ungrounded)
            )
            prior = parsed.get("extraction_confidence_reason")
            parsed["extraction_confidence_reason"] = (
                f"{prior} | {note}" if isinstance(prior, str) and prior.strip() else note
            )

    _sort_timeline(parsed)

    return ExtractionOutcome(
        success=True,
        status_label=status_label,
        raw_response=content,
        parsed_json=parsed,
        validation_errors=validation_errors,
        error_message=None,
    )


def extract_reports(
    *,
    backend: str,
    client,
    base_url: str,
    model: str,
    instructions: str,
    schema: dict,
    prepared_reports: list[PreparedReport],
    json_mode: str,
    temperature: float,
    max_tokens: int,
    max_retries: int = 0,
    document: str = DEFAULT_DOCUMENT,
) -> list[ExtractionResult]:
    results: list[ExtractionResult] = []
    # Order-preserving schema string used as part of the per-report cache key.
    schema_json = json.dumps(schema, ensure_ascii=False)

    for prepared_report in prepared_reports:
        text_extraction_method = prepared_report.text_extraction_method
        preparation_warnings = prepared_report.preparation_warnings
        outcome_kwargs = {
            "_client": client,
            "backend": backend,
            "base_url": base_url,
            "model": model,
            "instructions": instructions,
            "schema_json": schema_json,
            "report_text": prepared_report.report_text,
            "source_file_name": prepared_report.source_file_name,
            "report_name": prepared_report.report_name,
            "json_mode": json_mode,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "max_retries": max_retries,
            "document": document,
        }
        try:
            try:
                outcome = cached_extract_outcome(**outcome_kwargs, pdf_bytes=prepared_report.pdf_bytes)
            except Exception as exc:
                # Claude can refuse a PDF file that the page and size check let through
                # (pages too dense for the context window, a format it does not read).
                # The document's own text is then sent instead of losing the document.
                if prepared_report.pdf_bytes is None or not prepared_report.report_text.strip():
                    raise
                outcome = cached_extract_outcome(**outcome_kwargs)
                text_extraction_method = "pdf-native"
                preparation_warnings = [
                    *preparation_warnings,
                    f"The PDF file could not be processed by the model ({exc}); "
                    "its extracted text was sent instead.",
                ]
            results.append(
                ExtractionResult(
                    report_name=prepared_report.report_name,
                    source_file_name=prepared_report.source_file_name,
                    success=outcome.success,
                    status_label=outcome.status_label,
                    raw_response=outcome.raw_response,
                    parsed_json=outcome.parsed_json,
                    validation_errors=outcome.validation_errors,
                    source_kind=prepared_report.source_kind,
                    text_extraction_method=text_extraction_method,
                    preparation_warnings=preparation_warnings,
                    prepared_text=prepared_report.report_text,
                    error_message=outcome.error_message,
                )
            )
        except Exception as exc:
            results.append(
                ExtractionResult(
                    report_name=prepared_report.report_name,
                    source_file_name=prepared_report.source_file_name,
                    success=False,
                    status_label="failed",
                    raw_response="",
                    parsed_json=None,
                    validation_errors=[],
                    source_kind=prepared_report.source_kind,
                    text_extraction_method=prepared_report.text_extraction_method,
                    preparation_warnings=prepared_report.preparation_warnings,
                    prepared_text=prepared_report.report_text,
                    error_message=str(exc),
                )
            )

    return results


# --- Splash (Inco's local engine for Apple silicon) -----------------------------
# Splash serves one model at a time, each paired with a draft model trained for it
# (DFlash 2): the draft proposes several tokens and the model checks them in one
# step, so the answer is the model's own, only faster. Measured on this Mac
# (M5 Pro, 64 GB) on 2026-11-28: Qwen3.8 27B MLX at 64-71 tokens/s, against about
# 15 for the GGUF copy in LM Studio. The app starts and stops the server itself,
# from the model files LM Studio already holds, so nothing is copied.
SPLASH_PROVIDER = "Local — Splash"
SPLASH_MODELS: dict[str, dict] = {
    "qwen3.8-27b": {
        "label": "Qwen3.8 27B",
        "lmstudio_dir": "lmstudio-community/Qwen3.8-27B-MLX-4bit",
        "hub": "mlx-community/Qwen3.8-27B-4bit",
        "draft": "incoai/Qwen3.8-27B-DFlash2",
    },
    "qwen3.6-35b-a3b": {
        "label": "Qwen3.6 35B-A3B",
        "lmstudio_dir": "lmstudio-community/Qwen3.6-35B-A3B-MLX-4bit",
        "hub": "mlx-community/Qwen3.6-35B-A3B-4bit",
        "draft": "incoai/Qwen3.6-35B-A3B-DFlash2",
    },
    "inkling-2-mini": {
        "label": "Inkling 2 Mini",
        "lmstudio_dir": "lmstudio-community/Inkling-2-Mini-MLX-4bit",
        "hub": "mlx-community/Inkling-2-Mini-4bit",
        "draft": "incoai/Inkling-2-Mini-DFlash2",
    },
}
# Thinking effort for requests that do not set one (the pre-screen sends "none"
# itself). Splash's own default for Qwen3.8 is "xhigh", which on a real pathology
# report thought through the whole 20,000-token output budget without answering.
SPLASH_THINKING_LEVELS = ("none", "low", "medium", "high", "xhigh")
# Thinking tokens per request, after which Splash closes the thinking and the
# model writes its answer: keeps a looping thought from eating the output budget.
SPLASH_THINKING_BUDGET = 4000
SPLASH_LOG = Path(tempfile.gettempdir()) / "medical-report-extractor-splash.log"
# The server, its Python front end (which outlives `splash serve` when that is
# killed) and its engine.
SPLASH_PROCESS_PATTERNS = ("splash serve", "libexec/python/bin/python3 -u -P -m server.server", "splash serve-native")


def find_splash_cli() -> str | None:
    """Path of the `splash` command, or None when Splash is not installed."""
    found = shutil.which("splash")
    if found:
        return found
    for candidate in ("/opt/homebrew/bin/splash", "/usr/local/bin/splash"):
        if Path(candidate).is_file():
            return candidate
    return None


def splash_local_model_dir(key: str) -> Path | None:
    """The MLX copy of a Splash model in LM Studio's models folder, if there is one."""
    folder = Path.home() / ".lmstudio" / "models" / SPLASH_MODELS[key]["lmstudio_dir"]
    return folder if (folder / "config.json").is_file() else None


def splash_served_model(base_url: str) -> str | None:
    """The model a Splash server at `base_url` is serving, or None when none answers."""
    url = (base_url or "").rstrip("/") + "/models"
    try:
        import urllib.request

        with urllib.request.urlopen(url, timeout=2) as response:
            data = json.loads(response.read().decode("utf-8"))
        models = data.get("data") or []
        return models[0].get("id") if models else None
    except Exception:
        return None


def _splash_pids() -> list[int]:
    pids: set[int] = set()
    for pattern in SPLASH_PROCESS_PATTERNS:
        try:
            out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True, timeout=10).stdout
        except Exception:
            continue
        pids.update(int(p) for p in out.split() if p.isdigit() and int(p) != os.getpid())
    return sorted(pids)


def stop_splash(timeout: float = 60) -> bool:
    """Stop every Splash server on this Mac. True when one was running."""
    pids = _splash_pids()
    if not pids:
        return False
    for pid in pids:
        try:
            os.kill(pid, 15)
        except OSError:
            pass
    deadline = time.time() + timeout
    while time.time() < deadline and _splash_pids():
        time.sleep(0.5)
    for pid in _splash_pids():  # an engine that did not stop in time
        try:
            os.kill(pid, 9)
        except OSError:
            pass
    return True


def start_splash(
    key: str, base_url: str, thinking: str = "medium", max_memory_gb: int = 0, timeout: float = 3600
) -> str:
    """Start Splash with model `key` (stopping any server first) and return the
    model id it serves. Uses LM Studio's MLX copy when there is one; otherwise
    Splash downloads the model. Raises RuntimeError with the log's end on failure."""
    cli = find_splash_cli()
    if cli is None:
        raise RuntimeError("Splash is not installed. Install it with `brew install incoai/tap/splash`.")
    model = SPLASH_MODELS[key]
    stop_splash()
    port = urlparse(base_url or "").port or 8000
    local_dir = splash_local_model_dir(key)
    if local_dir is not None:
        # With local files Splash does not fetch the draft itself (about 4 GB, once).
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise RuntimeError("The `huggingface_hub` package is needed to download Splash's draft model.") from exc
        draft_dir = snapshot_download(model["draft"])
        served = f"splash/{key}"
        args = ["serve", "--model", served, "--model-dir", str(local_dir), "--draft-model", draft_dir]
    else:
        served = model["hub"]
        args = ["serve", "--model", served]
    args += [
        "--port", str(port), "--language-only",
        "--default-reasoning-effort", thinking,
        "--thinking-token-budget", str(SPLASH_THINKING_BUDGET),
    ]
    if max_memory_gb:
        args += ["--max-memory", f"{int(max_memory_gb)}G"]
    log = open(SPLASH_LOG, "w", encoding="utf-8")
    process = subprocess.Popen([cli, *args], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.time() + timeout
    while time.time() < deadline:
        if splash_served_model(base_url) == served:
            return served
        if process.poll() is not None:
            break
        time.sleep(1)
    else:
        stop_splash()
    tail = SPLASH_LOG.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-5:]
    raise RuntimeError("Splash did not start. " + " ".join(tail))


# --- Long documents and reasoning -----------------------------------------------
# One call over a 50-page record loses dates: the model has to hold the whole
# course in mind while a schema-constrained answer leaves it no room to think. A
# long document is therefore read in parts into a dated timeline (each part small
# enough to read carefully), every date is checked against the text, and the fields
# are filled from that timeline in two calls: a free-text analysis, where the model
# reasons, then the schema-constrained answer.
# Raised from 12,000 (about ten pages) on 2026-11-04: a whole record up to this size
# is read in one call, so a schema's own timeline (schema_lupia.json copies CT and
# immunohistochemistry reports whole) is written over the full text. Claude Opus 4.8
# (1M-token context, 64,000 output tokens here) takes a 200,000-token document with
# room to spare. With Qwen3-30B-A3B-Instruct-2507 in LM Studio (262,144 tokens) it
# leaves about 45,000 output tokens after the LUPIAE schema and instructions, and a
# local model this small loses dates over so long a text: lower it again for local
# runs to go back to reading in parts.
LONG_DOC_TOKENS = 200000  # a document estimated above this is read in parts
LONG_DOC_CHUNK_CHARS = 7000
# What the calls over a timeline are budgeted at when sizing the context window.
LONG_DOC_PROMPT_TOKENS = 24000
TIMELINE_SCHEMA_FILE = CONFIG_DIR / "schema_timeline.json"
TIMELINE_INSTRUCTIONS_FILE = CONFIG_DIR / "instructions" / "clinical_timeline.txt"

# The analysis call and the answer call send the same system prompt and the same
# start of the user message (the extraction prompt with the text), and differ only
# after the text: the analysis call ends with ANALYSIS_INSTRUCTIONS, the answer call
# with the analysis and ANSWER_FROM_ANALYSIS. LM Studio then reads a long text once
# and reuses it for the answer (measured with Qwen3 30B-A3B MLX: ~8k tokens took
# 11.9 s to read, 0.2 s when only the end of the prompt changed, 9.6 s again when
# the system prompt changed).
ANALYSIS_INSTRUCTIONS = """
Do not fill the fields yet. First work through the text above in writing. Answer in plain text, not JSON:
1. List the main events in date order, one per line, each with its date: the diagnosis, every staging, every line of treatment with its start and end, every response assessment, every relapse or progression, the last contact.
2. Number the lines of treatment in order (first line, second line, third line and so on) with the regimen and the dates of each. The first line is the first treatment after diagnosis. The first relapse or progression is the first one after the first line, however many came later.
3. For every field of the schema that asks for a date, name the dates in the text that could be it and choose the best one: `field: chosen date - why this one (other candidates: ...)`. A date field gets a date whenever the text offers one that can stand for the event, even if no sentence names it outright; write `field: no date in the text` only when there is none.
4. For every other field you can fill, write `field: value - why`.
Use only dates that are written in the text. Where two readings are possible, choose the one the dates support and say so.
Write the analysis now.
""".strip()

# Put between the text and the analysis in the answer call; where it starts is
# where that call's prompt stops matching the analysis call's (a cache break).
ANALYSIS_MARKER = "\n\n=== ANALYSIS ===\n"

ANSWER_FROM_ANALYSIS = """
The analysis above was written in a first pass over the text before it. Now fill the schema from the text and the analysis. Where they disagree, the text is right.
""".strip()

TIMELINE_NOTE = """
The text below is a timeline of the patient's course, built from a long document that was read in parts: one event per line, oldest first, as `date | type | event | details [where it was found; the date as written]`. Treat it as the document.
""".strip()

_MONTH_PREFIXES = {
    # Ukrainian, Russian, English, Polish, Italian, Spanish, Romanian, Turkish
    1: "січ янв jan sty gen ene ian oca", 2: "лют фев feb lut şub", 3: "бер мар mar",
    4: "кві апр apr kwi abr nis", 5: "тра май мая may maj mag mai", 6: "чер июн jun cze giu iun haz",
    7: "лип июл jul lip lug iul tem", 8: "сер авг aug sie ago ağu", 9: "вер сен sep wrz set eyl",
    10: "жов окт oct paź ott eki", 11: "лис ноя nov noi kas", 12: "гру дек dec gru dic ara",
}
_MONTH_BY_PREFIX = {prefix: month for month, prefixes in _MONTH_PREFIXES.items() for prefix in prefixes.split()}
_ROMAN_MONTHS = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "X": 10, "XI": 11, "XII": 12}
# English month names, for dates written month first (March 5, 2024).
_ENGLISH_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3, "apr": 4, "april": 4,
    "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9,
    "september": 9, "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
# Day, month and year as numbers (05.03.2024, 3/25/24). A dotted date is read day first,
# as dates are written with dots in the registries' documents; a slashed or dashed one
# follows the document's own order (numeric_date_order).
_NUMERIC_DATE = re.compile(r"(?<![\d.])(\d{1,2})([./-])(\d{1,2})[./-](\d{4}|\d{2})(?![\d])")
_DATE_PATTERNS = (
    ("ymd", re.compile(r"(?<![\d.])(\d{4})-(\d{1,2})-(\d{1,2})(?![\d])")),
    ("numeric", _NUMERIC_DATE),
    ("roman", re.compile(r"(?<![\d.])(\d{1,2})[./ ]([IVX]{1,4})[./ ](\d{4}|\d{2})(?![\d])")),
    # 5 March 2024, 5th of March 2024, 5 березня 2024, 5 de marzo de 2024
    ("name", re.compile(r"(?<![\d.])(\d{1,2})(?:st|nd|rd|th)?\.?\s+(?:de\s+|of\s+)?([^\W\d_]{3,12})\.?,?\s+(?:de\s+)?(\d{4})(?![\d])")),
    # March 5, 2024 and Mar 5th 2024: the month first, as in American English
    ("name_first", re.compile(
        r"(?<![^\W\d_])(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
        r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})(?![\d])",
        re.IGNORECASE,
    )),
)


def numeric_date_order(text: str) -> str:
    """Whether `text` writes its slashed and dashed dates day first ("dmy") or month first ("mdy").

    Decided by those that can be read only one way: 25/03/2024 is day first,
    03/25/2024 month first. Dotted dates take no part: they are read day first anyway,
    so one US-style date in a Ukrainian report does not change how 05.03.2024 is read.
    Without such a date the text counts as day first, the order of the registries'
    documents, so 03/05/2024 on its own is 3 May.
    """
    day_first = month_first = 0
    for match in _NUMERIC_DATE.finditer(text or ""):
        if match.group(2) == ".":
            continue
        first, second = int(match.group(1)), int(match.group(3))
        if first > 12 >= second >= 1:
            day_first += 1
        elif second > 12 >= first >= 1:
            month_first += 1
    return "mdy" if month_first > day_first else "dmy"


def _full_year(year: int) -> int:
    """A two-digit year as a four-digit one: up to next year in this century, the rest in the last."""
    if year >= 100:
        return year
    return year + (2000 if year <= time.localtime().tm_year % 100 + 1 else 1900)


def dates_in_order(text: str, order: str | None = None) -> list[str]:
    """Every full calendar date written in `text`, as YYYY-MM-DD, in order of appearance.

    Reads ISO dates, numeric dates (05.03.2024, 5/3/24), Roman-numeral months
    (12.III.2024), a day with a month name in the languages listed above (5 March 2024,
    5 березня 2024) and an English month name first (March 5, 2024). A numeric date
    that can be read only one way (25.03.2024, 03/25/2024) is read that way. One that
    reads both ways is read day first when written with dots (05.03.2024), and with
    slashes or dashes (03/05/2024) follows `order`: give the whole document's order
    when reading a part of it; by default it is the text's own (numeric_date_order).
    """
    text = text or ""
    order = order or numeric_date_order(text)
    found: list[tuple[int, str]] = []
    for kind, pattern in _DATE_PATTERNS:
        for match in pattern.finditer(text):
            if kind == "numeric":
                first_text, separator, second_text, year_text = match.groups()
                first, second, year = int(first_text), int(second_text), _full_year(int(year_text))
                month_first = second > 12 or (separator != "." and first <= 12 and order == "mdy")
                day, month = (second, first) if month_first else (first, second)
            else:
                a, b, c = match.groups()
                if kind == "ymd":
                    year, month, day = int(a), int(b), int(c)
                elif kind == "name_first":
                    month, day, year = _ENGLISH_MONTHS.get(a.lower(), 0), int(b), int(c)
                else:
                    day, year = int(a), _full_year(int(c))
                    month = _ROMAN_MONTHS.get(b, 0) if kind == "roman" else _MONTH_BY_PREFIX.get(b[:3].lower(), 0)
            iso = f"{year:04d}-{month:02d}-{day:02d}"
            if _is_iso_date(iso):
                found.append((match.start(), iso))
    return [iso for _, iso in sorted(found)]


def split_long_text(text: str, max_chars: int = LONG_DOC_CHUNK_CHARS) -> list[tuple[str, str]]:
    """`text` cut into (label, part) pieces of about `max_chars`, at page or paragraph breaks."""
    markers = list(re.finditer(r"(?m)^\[Page (\d+)\][ \t]*$", text))
    if len(markers) >= 2:
        units = [
            (match.group(1), text[match.start(): markers[i + 1].start() if i + 1 < len(markers) else len(text)])
            for i, match in enumerate(markers)
        ]
        if text[: markers[0].start()].strip():
            units.insert(0, ("0", text[: markers[0].start()]))
        kind = "page"
    else:
        units = [(str(i), block + "\n\n") for i, block in enumerate(re.split(r"\n\s*\n", text), start=1) if block.strip()]
        kind = "part"
    groups: list[list[tuple[str, str]]] = []
    for unit in units:
        if groups and sum(len(part) for _, part in groups[-1]) + len(unit[1]) <= max_chars:
            groups[-1].append(unit)
        else:
            groups.append([unit])
    chunks = []
    for number, group in enumerate(groups, start=1):
        if kind == "page":
            label = f"page {group[0][0]}" if len(group) == 1 else f"pages {group[0][0]}-{group[-1][0]}"
        else:
            label = f"part {number} of {len(groups)}"
        chunks.append((label, "".join(part for _, part in group).strip()))
    return chunks


def check_event_dates(events: list[dict], source_text: str, order: str | None = None) -> None:
    """Check each event's dates against the text it came from, in place.

    A date that is not written in the text is replaced by the one read from the
    event's own `date_as_written` when that is unambiguous; otherwise the event is
    marked `date_verified: False`. Partial dates (a month or a year) are left alone.
    `order` is the whole document's date order (numeric_date_order) when
    `source_text` is a part of it; by default the part's own.
    """
    # The text and the quoted dates are read in the order the document writes its dates.
    order = order or numeric_date_order(source_text)
    written = set(dates_in_order(source_text, order))
    if not written:
        return  # no date format this parser reads: nothing to check against
    for event in events:
        quoted = dates_in_order(str(event.get("date_as_written") or ""), order)
        for key, position in (("date", 0), ("date_end", -1)):
            value = event.get(key)
            if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value) or value in written:
                continue
            wanted = len(quoted) >= 1 if key == "date" else len(quoted) >= 2
            if wanted and quoted[position] in written:
                event[key] = quoted[position]
            else:
                event["date_verified"] = False


def _title_key(event: dict) -> str:
    return " ".join(re.sub(r"\([^)]*\)", " ", str(event.get("title") or "").lower()).split())


def merge_repeated_events(events: list[dict]) -> list[dict]:
    """Fold an event that is retold in several places into one entry.

    Every discharge summary of a record repeats the history before it, so the same
    biopsy or scan comes back from many pages. Two dated events are taken as one
    when they share the date and the type and their titles nearly match; the
    fullest account is kept and the places it was found are combined.
    """
    from difflib import SequenceMatcher

    merged: list[dict] = []
    for event in events:
        twin = None
        if event.get("date"):
            twin = next(
                (
                    kept
                    for kept in merged
                    if kept.get("date") == event.get("date")
                    and kept.get("event_type") == event.get("event_type")
                    and SequenceMatcher(None, _title_key(kept), _title_key(event)).ratio() >= 0.8
                ),
                None,
            )
        if twin is None:
            merged.append(dict(event))
            continue
        places = [place for place in (twin.get("pages"), event.get("pages")) if place]
        fuller = event if len(str(event.get("findings") or "")) > len(str(twin.get("findings") or "")) else twin
        verified = twin.get("date_verified") is not False or event.get("date_verified") is not False
        end = twin.get("date_end") or event.get("date_end")
        twin.update({key: value for key, value in fuller.items() if key not in ("pages", "date_verified")})
        twin["date_end"] = end
        twin["pages"] = ", ".join(dict.fromkeys(", ".join(places).split(", ")))
        if verified:
            twin.pop("date_verified", None)
    return merged


def render_timeline(events: list[dict]) -> str:
    lines = []
    for event in events:
        when = event.get("date") or "undated"
        if event.get("date_end"):
            when += f" to {event['date_end']}"
        where = [str(event["pages"])] if event.get("pages") else []
        if event.get("date_as_written"):
            where.append(f"written: {event['date_as_written']}")
        if event.get("date_verified") is False:
            where.append("DATE NOT FOUND IN THE TEXT")
        details = " ".join(str(event.get("findings") or "").split())
        lines.append(f"{when} | {event.get('event_type')} | {event.get('title')} | {details} [{'; '.join(where)}]")
    return "\n".join(lines)


def build_timeline(
    *,
    backend: str,
    client,
    base_url: str,
    model: str,
    prepared_report: PreparedReport,
    json_mode: str,
    temperature: float,
    max_tokens: int,
    max_retries: int,
    on_progress: Callable[[int, int], None] | None = None,
) -> tuple[list[dict], list[str]]:
    """Read a long document part by part into one list of dated events, oldest first.

    A part that fails is reported and skipped, so one bad page does not lose the
    rest. The parts are read one after the other: sending two at once to an MLX
    model in LM Studio was measured and took just as long (229 s against 225 s).
    """
    schema = schema_for_model(load_json(TIMELINE_SCHEMA_FILE))
    instructions = load_text(TIMELINE_INSTRUCTIONS_FILE)
    chunks = split_long_text(prepared_report.report_text)
    # Decided once for the whole document: a part with only ambiguous dates would
    # otherwise read them day first even in a US record.
    date_order = numeric_date_order(prepared_report.report_text)
    events: list[dict] = []
    notes: list[str] = []
    for number, (label, chunk) in enumerate(chunks, start=1):
        if on_progress:
            on_progress(number, len(chunks))
        try:
            outcome = cached_extract_outcome(
                _client=client,
                backend=backend,
                base_url=base_url,
                model=model,
                instructions=instructions,
                schema_json=json.dumps(schema, ensure_ascii=False),
                report_text=chunk,
                source_file_name=prepared_report.source_file_name,
                report_name=f"{prepared_report.report_name} ({label})",
                json_mode=json_mode,
                temperature=temperature,
                max_tokens=max_tokens,
                max_retries=max_retries,
                document=document_kind(TIMELINE_SCHEMA_FILE.name),
            )
        except Exception as exc:
            notes.append(f"Timeline: {label} could not be read ({exc}).")
            continue
        found = [
            {**event, "pages": label}
            for event in (outcome.parsed_json or {}).get("timeline") or []
            if isinstance(event, dict)
        ]
        check_event_dates(found, chunk, date_order)
        if outcome.status_label == "truncated":
            notes.append(f"Timeline: the answer for {label} was cut off; events may be missing.")
        events.extend(found)
    unique = merge_repeated_events(events)
    wrapper = {"timeline": unique}
    _sort_timeline(wrapper)
    unverified = sum(event.get("date_verified") is False for event in unique)
    notes.insert(
        0,
        f"Long document: read in {len(chunks)} parts; {len(unique)} events after folding "
        f"{len(events) - len(unique)} repeats.",
    )
    if unverified:
        notes.append(f"Timeline: {unverified} event date(s) are not written in the text and are marked in the timeline.")
    return wrapper["timeline"], notes


@st.cache_data(show_spinner=False)
def cached_analysis(
    *,
    _client,
    backend: str,
    base_url: str,
    model: str,
    instructions: str,
    schema_json: str,
    text: str,
    source_file_name: str,
    report_name: str,
    temperature: float,
    max_tokens: int,
    document: str = DEFAULT_DOCUMENT,
) -> str:
    """The model's written analysis of `text`, made before the fields are filled.

    Free text on purpose: a reasoning model thinks first here, and a model that
    does not reason writes its reasoning out, so both get to work the problem.
    The prompt is the answer call's prompt up to the end of the text, with the
    analysis task after it, so a local server reads the text once for both calls.
    """
    schema = json.loads(schema_json)
    prompt = extraction_prompt(schema, source_file_name, report_name, text, document)
    content, _finish = run_chat_json(
        backend=backend,
        client=_client,
        model=model,
        system=instructions,
        user=f"{prompt}\n\n{ANALYSIS_INSTRUCTIONS}",
        json_mode="off",
        temperature=temperature,
        max_tokens=max_tokens,
        # Claude caches up to the end of the text; the answer call reads it from there.
        cache_breaks=(len(extraction_prompt_head(schema, document)), len(prompt)),
    )
    analysis = _strip_reasoning(content).strip()
    if not analysis:
        raise RuntimeError("the model returned no analysis")
    return analysis


def _iso_date_fields(parsed: dict) -> list[tuple[str, str]]:
    """(field, value) for every top-level field holding a full YYYY-MM-DD date."""
    return [
        (name, value)
        for name, value in parsed.items()
        if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value)
    ]


def extract_with_reasoning(
    *,
    backend: str,
    client,
    base_url: str,
    model: str,
    instructions: str,
    schema: dict,
    prepared_report: PreparedReport,
    json_mode: str,
    temperature: float,
    max_tokens: int,
    max_retries: int,
    timeline_first: bool,
    on_status: Callable[[str], None] | None = None,
    document: str = DEFAULT_DOCUMENT,
) -> ExtractionResult:
    """Extract one report with the careful path: timeline first (long documents), then analysis, then the fields.

    The result's prepared text is what the fields were filled from (the timeline
    and the analysis), so a reviewer can follow every value back.
    """
    say = on_status or (lambda _text: None)
    common = {"backend": backend, "client": client, "base_url": base_url, "model": model}
    source_text = prepared_report.report_text
    notes: list[str] = []
    method = prepared_report.text_extraction_method
    working_text = source_text
    events: list[dict] | None = None
    if timeline_first:
        events, notes = build_timeline(
            **common,
            prepared_report=prepared_report,
            json_mode=json_mode,
            temperature=temperature,
            max_tokens=max_tokens,
            max_retries=max_retries,
            on_progress=lambda done, total: say(f"building the timeline, part {done} of {total}"),
        )
        if events:
            working_text = render_timeline(events)
            method += "+timeline"
        else:
            notes.append("No dated event was found, so the document was extracted in one call.")
            events = None

    properties = schema.get("properties", {})
    keeps_timeline = events is not None and "timeline" in properties
    answer_schema = schema
    answer_instructions = instructions
    if events is not None:
        answer_instructions = f"{answer_instructions}\n\n{TIMELINE_NOTE}"
    if keeps_timeline:
        # The timeline is already built; only the fields around it are still asked for.
        answer_schema = {
            **schema,
            "properties": {name: prop for name, prop in properties.items() if name != "timeline"},
            "required": [name for name in schema.get("required", []) if name != "timeline"],
        }
    else:
        say("analysing")
        try:
            analysis = cached_analysis(
                _client=client,
                backend=backend,
                base_url=base_url,
                model=model,
                instructions=answer_instructions,
                schema_json=json.dumps(schema, ensure_ascii=False),
                text=working_text,
                source_file_name=prepared_report.source_file_name,
                report_name=prepared_report.report_name,
                temperature=temperature,
                max_tokens=max_tokens,
                document=document,
            )
        except Exception as exc:
            notes.append(f"The analysis step failed ({exc}); the fields were filled without it.")
        else:
            # Appended after the text, so the answer call starts exactly like the
            # analysis call did and the server reuses what it read (see ANALYSIS_INSTRUCTIONS).
            working_text = f"{working_text.rstrip()}{ANALYSIS_MARKER}{analysis}\n\n{ANSWER_FROM_ANALYSIS}"
            method += "+analysis"

    say("filling the fields")
    result = extract_reports(
        **common,
        instructions=answer_instructions,
        schema=answer_schema,
        prepared_reports=[
            PreparedReport(
                report_name=prepared_report.report_name,
                source_file_name=prepared_report.source_file_name,
                report_text=working_text,
                source_kind=prepared_report.source_kind,
                text_extraction_method=method,
                preparation_warnings=[*prepared_report.preparation_warnings, *notes],
            )
        ],
        json_mode=json_mode,
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=max_retries,
        document=document,
    )[0]
    parsed = result.parsed_json
    if not result.success or not isinstance(parsed, dict):
        return result

    # A date field whose date is nowhere in the document is taken out: an empty
    # field gets filled in by a person, a wrong date may never be noticed.
    written = set(dates_in_order(source_text))
    if written:
        for name, value in _iso_date_fields(parsed):
            if value not in written:
                parsed[name] = None
                result.preparation_warnings.append(
                    f"Removed {name} = {value}: this date is not written in the document."
                )
    if keeps_timeline:
        item_keys = list(properties["timeline"].get("items", {}).get("properties", {})) or None
        timeline = [
            {key: event.get(key) for key in item_keys} if item_keys else dict(event) for event in events
        ]
        result.parsed_json = {
            name: (timeline if name == "timeline" else parsed.get(name)) for name in properties
        }
    return result


def is_local_endpoint(backend: str, base_url: str) -> bool:
    """True only when requests stay on this machine (loopback OpenAI-compatible).

    Anthropic and the blank/default OpenAI base URL are always remote. So is any
    other host on the network — including `*.local` (mDNS) names, which are other
    machines — so sending PHI there needs the consent checkbox.
    """
    if backend != "openai":
        return False
    url = (base_url or "").strip()
    if not url:
        return False  # blank -> OpenAI cloud default
    host = (urlparse(url if "://" in url else "http://" + url).hostname or "").lower()
    if host in {"localhost", "0.0.0.0"}:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback  # 127.0.0.0/8, ::1
    except ValueError:
        return False


RESULTS_PAGE_SIZE = 25  # reports whose details are drawn at once


@st.fragment
def render_results(results: list[ExtractionResult], schema: dict) -> None:
    # A fragment so the "show only problems" toggle and the CSV/ZIP download
    # buttons rerun only this panel, not the whole script.
    st.subheader("Results")

    succeeded = sum(1 for r in results if r.success)
    warnings_n = sum(
        1 for r in results if r.status_label in ("schema-warning", "truncated", "needs-review")
    )
    failed = sum(1 for r in results if not r.success)
    metric_cols = st.columns(4)
    metric_cols[0].metric("Reports", len(results), border=True)
    metric_cols[1].metric("Succeeded", succeeded, border=True)  # Succeeded + Failed == Reports
    metric_cols[2].metric("Warnings", warnings_n, border=True)
    metric_cols[3].metric("Failed", failed, border=True)
    st.caption("Showing the most recent extraction run.")

    # Filled in once the REDCap import below has said what becomes of each report.
    table_slot = st.empty()

    successful_csv_results = [
        result for result in results if result.success and isinstance(result.parsed_json, dict)
    ]

    # The files are built when a button is clicked, not on every rerun of this panel
    # (the ZIP holds every report's text), and a download does not rerun the app.
    def results_csv() -> bytes:
        return build_results_csv(successful_csv_results, schema)

    download_cols = st.columns(3)
    if successful_csv_results:
        download_cols[0].download_button(
            "Download results (.csv)",
            data=results_csv,
            file_name="results.csv",
            mime="text/csv",
            key="download_results_csv",
            on_click="ignore",
        )
        # Same rows with a UTF-8 byte-order mark: without it Excel decodes the file
        # as a legacy code page and garbles accented / Cyrillic text. Kept separate
        # so R / pandas pipelines reading results.csv see an unchanged header.
        download_cols[1].download_button(
            "Download for Excel (.csv)",
            data=lambda: b"\xef\xbb\xbf" + results_csv(),
            file_name="results_excel.csv",
            mime="text/csv",
            key="download_results_csv_excel",
            on_click="ignore",
        )
    else:
        download_cols[0].warning("No CSV rows available.")
    download_cols[2].download_button(
        "Download results (.zip)",
        data=lambda: build_results_zip(results, results_csv=results_csv()),
        file_name="medical_report_information_extractor_results.zip",
        mime="application/zip",
        key="download_results_zip",
        on_click="ignore",
    )

    redcap = schema.get(REDCAP_KEY)
    redcap_outcome: dict[str, str] = {}
    if isinstance(redcap, dict):
        first_record = 1
        if redcap.get("record_ids") == "numbered":
            first_record = int(
                st.number_input(
                    "First record ID of the REDCap import",
                    min_value=1,
                    value=1,
                    step=1,
                    key="redcap_first_record",
                    help=(
                        "Each document becomes a new record, numbered from here in the order of "
                        "the results. Give the next free record number of the project: REDCap's "
                        "import preview should then mark every record as new."
                    ),
                )
            )
        confidence_column = (
            (redcap.get("rename") or {}).get("extraction_confidence", "extraction_confidence")
            if "extraction_confidence" in schema.get("properties", {})
            and "extraction_confidence" not in redcap.get("exclude", [])
            else None
        )
        include_low = st.checkbox(
            "Include extractions with low confidence in the REDCap import",
            key="redcap_include_low",
            help=(
                "Left out by default. Ticked, they are imported like the others. "
                + (
                    f"Every imported record carries its confidence and the model's reason "
                    f"({confidence_column}), so the low ones can be found and checked first in REDCap."
                    if confidence_column
                    else "This schema does not carry the confidence into REDCap: note which "
                    "records they are from the REDCap import column of the table."
                )
            ),
        )
        redcap_csv, redcap_records, redcap_notes, redcap_outcome = build_redcap_import(
            successful_csv_results, schema, first_record, include_low
        )
        if redcap_records:
            st.download_button(
                f"Download REDCap import (.csv) — {redcap_records} record(s)",
                data=redcap_csv,
                file_name="redcap_import.csv",
                mime="text/csv",
                key="download_redcap_import",
                help=(
                    "For REDCap's Data Import Tool: records in rows, dates as YYYY-MM-DD, "
                    "blank values ignored. REDCap shows every change for you to confirm "
                    "before it saves."
                ),
                on_click="ignore",
            )
        else:
            st.warning("No record qualifies for the REDCap import file.")
        if redcap_notes:
            with st.expander(f"Left out of the REDCap import ({len(redcap_notes)})"):
                for note in redcap_notes:
                    st.write(f"- {note}")

    summary_rows = []
    for result in results:
        parsed = result.parsed_json if isinstance(result.parsed_json, dict) else {}
        row = {
            "report": result.report_name,
            "source_file": result.source_file_name,
            "source": result.source_kind,
            "text_mode": result.text_extraction_method,
            "status": result.status_label,
            "confidence": parsed.get("extraction_confidence"),
        }
        if isinstance(redcap, dict):
            # A failed extraction never reaches the import, so it has no entry there.
            row["redcap"] = redcap_outcome.get(result.report_name, "Left out: extraction failed")
        row["validation_errors"] = len(result.validation_errors)
        row["confidence_reason"] = parsed.get("extraction_confidence_reason")
        summary_rows.append(row)
    table_slot.dataframe(
        summary_rows,
        width="stretch",
        hide_index=True,
        column_config={
            "report": st.column_config.TextColumn("Report", pinned=True),
            "source_file": st.column_config.TextColumn("Source file"),
            "source": st.column_config.TextColumn("Source"),
            "text_mode": st.column_config.TextColumn("Text mode"),
            "status": st.column_config.TextColumn("Status"),
            "confidence": st.column_config.TextColumn("Confidence"),
            "redcap": st.column_config.TextColumn(
                "REDCap import",
                help="The record this report becomes in the REDCap import file, or why it is left out.",
            ),
            "validation_errors": st.column_config.NumberColumn("Schema errors", format="%d"),
            "confidence_reason": st.column_config.TextColumn(
                "Confidence reason", help="The model's reason for its confidence.", width="large"
            ),
        },
    )

    only_problems = st.checkbox(
        "Show only problems (failed / warnings / truncated / needs-review / low confidence)",
        key="results_only_problems",
    )

    def is_problem(result: ExtractionResult) -> bool:
        parsed_dict = result.parsed_json if isinstance(result.parsed_json, dict) else {}
        return (
            (not result.success)
            or result.status_label in ("schema-warning", "truncated", "needs-review")
            or parsed_dict.get("extraction_confidence") == "low"
        )

    shown = [result for result in results if is_problem(result) or not only_problems]
    # Every report's texts are sent to the browser, so a big batch is shown a page at a time.
    if len(shown) > RESULTS_PAGE_SIZE:
        pages = [
            f"{start + 1}–{min(start + RESULTS_PAGE_SIZE, len(shown))}"
            for start in range(0, len(shown), RESULTS_PAGE_SIZE)
        ]
        if st.session_state.get("results_page") not in pages:
            st.session_state["results_page"] = pages[0]
        page = st.selectbox(f"Reports shown below (of {len(shown)})", pages, key="results_page")
        start = pages.index(page) * RESULTS_PAGE_SIZE
        shown = shown[start : start + RESULTS_PAGE_SIZE]

    for result in shown:
        parsed_dict = result.parsed_json if isinstance(result.parsed_json, dict) else {}
        with st.expander(result.report_name, expanded=is_problem(result)):
            st.write(f"Source filename: `{result.source_file_name}`")
            st.write(f"Source kind: `{result.source_kind}`")
            st.write(f"Text extraction method: `{result.text_extraction_method}`")
            if result.preparation_warnings:
                st.warning("\n".join(result.preparation_warnings))
            if result.status_label == "truncated":
                st.warning(
                    "The model hit the output-token cap (possible repetition loop), so "
                    "this result may be truncated. Try raising Max output tokens or Max "
                    "retries, or nudging temperature up."
                )
            if result.status_label == "needs-review" or parsed_dict.get("extraction_confidence") == "low":
                _reason = parsed_dict.get("extraction_confidence_reason")
                st.warning(
                    "⚠️ Low confidence / needs review — verify the marker names against the "
                    "source text before trusting them. " + (_reason or "")
                )
            if result.error_message:
                st.error(result.error_message)
                continue
            if result.validation_errors:
                st.warning("Output parsed, but it does not fully match the schema.")
                st.code("\n".join(result.validation_errors), language="text")
            input_tab, json_tab, raw_tab = st.tabs(["Prepared text", "JSON", "Raw response"])
            with input_tab:
                st.code(result.prepared_text or "No prepared text captured.", language="text")
            with json_tab:
                st.json(result.parsed_json)
            with raw_tab:
                st.code(result.raw_response or "No raw response captured.", language="json")


st.set_page_config(page_title=APP_TITLE, page_icon=":material/biotech:", layout="wide")
keep_widget_state()  # settings survive visits to the other pages
st.title(APP_TITLE)
st.write(
    "A separate Streamlit project that mirrors the paper's approach: report text "
    "or PDFs in, a selectable model endpoint (OpenAI, a local LLM, or Anthropic "
    "Claude), external instructions and JSON Schema, structured JSON out."
)
st.caption(
    "This app accepts plaintext reports or PDFs. Word-generated PDFs can use native "
    "text extraction, while scanned PDFs can use OCR. De-identification is still outside this project."
)

default_schema = load_json(CONFIG_DIR / "schema.json")

st.session_state.setdefault("provider", DEFAULT_PROVIDER)
st.session_state.setdefault("available_models", [])
st.session_state.setdefault("model_labels", {})
if "base_url" not in st.session_state:
    st.session_state["base_url"] = PROVIDER_PRESETS[st.session_state["provider"]]["base_url"]
if "model_text" not in st.session_state:
    st.session_state["model_text"] = PROVIDER_PRESETS[st.session_state["provider"]]["default_model"]
# Widget defaults live in session state rather than `value=` / `index=`: the widgets
# are keyed so page_state.keep_widget_state() can carry them across pages, and a
# keyed widget should take its value from one place only.
for _key, _default in {
    "json_mode": "json_schema",
    "temperature": 0.1,
    "max_tokens_openai": 20000,
    "max_tokens_anthropic": 64000,
    "max_retries": 1,
    "splash_model": "qwen3.8-27b",
    "splash_thinking": "medium",
    "splash_max_memory_gb": 0,
    "split_multi_report_files": True,
    "prescreen_skip": True,
    "ocr_languages": "eng",
    "native_text_min_chars": 80,
    "save_ocr_reusable": True,
    "request_timeout_min": 60,
    "long_doc_mode": True,
    "reason_first": False,
    "send_pdf_file": False,
    "lms_manage": True,
    "lms_context": LMS_AUTO_CONTEXT,
    "lms_gpu_max": True,
    "lms_ttl_min": 30,
    "reuse_saved_ocr": True,
}.items():
    st.session_state.setdefault(_key, _default)


def _on_provider_change() -> None:
    chosen = PROVIDER_PRESETS[st.session_state["provider"]]
    st.session_state["base_url"] = chosen["base_url"]
    st.session_state["model_text"] = chosen["default_model"]
    st.session_state["available_models"] = []
    st.session_state["model_labels"] = {}


with st.sidebar:
    st.header("Model Endpoint")
    provider_name = st.selectbox(
        "Provider",
        list(PROVIDER_PRESETS.keys()),
        key="provider",
        on_change=_on_provider_change,
        help=(
            "OpenAI and local servers (Ollama, LM Studio, Splash, vLLM) use the OpenAI-compatible "
            "API. Anthropic uses the native Claude API."
        ),
    )
    preset = PROVIDER_PRESETS[provider_name]
    backend = preset["backend"]

    base_url = st.text_input(
        "Base URL",
        key="base_url",
        help="OpenAI-compatible base URL. Leave blank to use the Anthropic default.",
    )
    api_key = st.text_input(
        "API key",
        type="password",
        key="api_key",
        help="Required for OpenAI and Anthropic. Usually optional for local servers.",
    )

    if backend == "anthropic" and not ANTHROPIC_AVAILABLE:
        st.warning("Install the Anthropic SDK to use Claude: `pip install anthropic`")

    remote_endpoint = not is_local_endpoint(backend, base_url)
    allow_phi_egress = True
    if remote_endpoint:
        # Bind consent to this specific endpoint: if the provider/base URL changes,
        # reset consent so PHI can't reach a new endpoint on a stale checkbox.
        endpoint_id = f"{provider_name}|{base_url.strip()}"
        if st.session_state.get("_phi_consent_endpoint") != endpoint_id:
            st.session_state["_phi_consent_endpoint"] = endpoint_id
            st.session_state["allow_phi_egress"] = False
        st.warning(
            "⚠️ This endpoint is **remote** — report text (and, in vision modes, page "
            "images; with \"Send the PDF itself to Claude\", the PDF files) containing "
            "identifiable PHI will be sent off-device. This app does no de-identification."
        )
        allow_phi_egress = st.checkbox(
            "I understand and consent to sending PHI to this remote endpoint",
            key="allow_phi_egress",
        )

    if st.button(
        "Fetch models",
        help="List the models this endpoint offers and pick one from the list.",
    ):
        if preset["needs_key"] and not api_key.strip():
            st.error("API key is required to fetch models for this provider.")
        elif backend == "anthropic" and not ANTHROPIC_AVAILABLE:
            st.error("The `anthropic` package is not installed.")
        else:
            try:
                if backend == "anthropic":
                    fetch_client = get_anthropic_client(base_url, api_key)
                else:
                    fetch_client = get_openai_client(base_url, api_key)
                found = fetch_models(fetch_client, provider_name)
                st.session_state["available_models"] = list(found)
                st.session_state["model_labels"] = found
                # Keep the model already chosen when the endpoint offers it.
                if st.session_state.get("model_text") in found:
                    st.session_state["model_select"] = st.session_state["model_text"]
                st.success(f"Loaded {len(found)} model(s).")
            except Exception as exc:
                st.error(f"Could not fetch models: {exc}")

    available_models: list[str] = st.session_state["available_models"]
    if available_models:
        model_filter = st.text_input(
            "Filter models",
            key="model_filter",
            placeholder="e.g. e4b — substring; blank shows all",
            help=(
                "Show only fetched models whose id contains this text. Handy when a "
                "local server (LM Studio / Ollama) lists models you don't use."
            ),
        )
        # `or available_models` avoids an empty dropdown when the filter matches
        # nothing. The choice is keyed so it survives page switches; when the filter
        # (or a re-fetch) drops it from the options, fall back to the first one.
        labels: dict[str, str] = st.session_state["model_labels"]
        options = [m for m in available_models if model_filter.lower() in labels.get(m, m).lower()]
        options = options or available_models
        if st.session_state.get("model_select") not in options:
            st.session_state["model_select"] = options[0]
        model = st.selectbox(
            "Model", options, key="model_select", format_func=lambda m: labels.get(m, m)
        )
    else:
        model = st.text_input("Model", key="model_text")

    if backend == "anthropic":
        anthropic_max_tokens = st.number_input(
            "Max output tokens",
            min_value=256,
            max_value=ANTHROPIC_MAX_OUTPUT_TOKENS,
            step=256,
            key="max_tokens_anthropic",
            help=(
                "Anthropic requires an output token cap. It counts the model's thinking as "
                "well as the answer; a published paper with many comparisons can need "
                "30,000 or more. The current models allow up to 128,000 (Haiku 4.5: "
                "64,000). Tokens are billed as generated, not up to the cap."
            ),
        )
        json_mode = "off"
        temperature = 0.0
        st.caption(
            "Temperature and JSON mode do not apply to the Anthropic backend. The newest "
            "Claude models think before they answer; that cannot be turned off and is "
            "billed as output."
        )
    else:
        json_mode = st.selectbox(
            "JSON output mode",
            ["json_schema", "json_object", "off"],
            key="json_mode",
            format_func=lambda mode: {
                "json_schema": "Schema-constrained (forces every required field)",
                "json_object": "JSON object (valid JSON only, schema not enforced)",
                "off": "Off (no constraint)",
            }[mode],
            help=(
                "Schema-constrained sends your JSON Schema as "
                "`response_format=json_schema`, so the server grammar-constrains the "
                "model to emit every required field. This is what makes a local MLX "
                "model (e.g. in LM Studio) match the GGUF/Ollama result instead of "
                "dropping fields. It falls back to `json_object` automatically if the "
                "server does not support it. Use `json_object` or `off` for older servers."
            ),
        )
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            step=0.1,
            key="temperature",
            help=(
                "0.0 is greedy decoding — most reproducible, but under schema-constrained "
                "output some local models fall into a repetition loop and run to the token "
                "cap. If a model loops, raise this to 0.1–0.2 to break the loop with minimal "
                "loss of determinism."
            ),
        )
        anthropic_max_tokens = st.number_input(
            "Max output tokens",
            min_value=256,
            max_value=64000,
            step=256,
            key="max_tokens_openai",
            help=(
                "Hard cap on generated tokens so a runaway/repetition loop fails fast "
                "instead of filling the context window. Truncated output is repaired "
                "best-effort, so fields generated before the cut are still recovered. "
                "Raise it for very long reports."
            ),
        )

    max_retries = st.number_input(
        "Max retries on failure / truncation",
        min_value=0,
        max_value=3,
        step=1,
        key="max_retries",
        help=(
            "If extraction fails, returns empty, or is cut off at the token cap, retry "
            "this many times with a nudged temperature and a doubled token budget. Helps "
            "with loop-prone local models."
        ),
    )

    lms_manage = False
    request_timeout_min = None
    if backend == "openai" and not remote_endpoint:
        request_timeout_min = st.number_input(
            "Request timeout (minutes)",
            min_value=5,
            max_value=600,
            step=5,
            key="request_timeout_min",
            help=(
                "How long to wait for one answer from the local model. A long document "
                "on a large model can take more than the usual 10 minutes."
            ),
        )
    if provider_name == LMSTUDIO_PROVIDER and not remote_endpoint:
        with st.expander("LM Studio model loading"):
            if find_lms_cli() is None:
                st.caption(
                    "LM Studio's `lms` command was not found, so the app cannot load the "
                    "model itself and LM Studio's own settings apply."
                )
            else:
                lms_manage = st.checkbox(
                    "Load the model with these settings",
                    key="lms_manage",
                    help=(
                        "Before a run the app unloads other chat models and loads this "
                        "one itself, so these settings replace whatever is set in LM "
                        "Studio. Turn off to use the model exactly as LM Studio loaded it."
                    ),
                )
                st.selectbox(
                    "Context length (tokens)",
                    [LMS_AUTO_CONTEXT, *LMS_CONTEXT_LADDER],
                    key="lms_context",
                    format_func=lambda size: (
                        "Auto — fit the longest document" if size == LMS_AUTO_CONTEXT else f"{size:,}"
                    ),
                    disabled=not lms_manage,
                    help=(
                        "Auto sizes the window to the longest document in the run plus "
                        "the output budget, and reloads the model only when a run needs "
                        "more than is loaded. A larger window uses more memory."
                    ),
                )
                st.checkbox(
                    "Whole model on the GPU",
                    key="lms_gpu_max",
                    disabled=not lms_manage,
                    help=(
                        "For GGUF models, puts every layer on the GPU instead of the "
                        "share LM Studio picks. MLX models always run entirely on the "
                        "GPU. Neither kind uses the Apple Neural Engine."
                    ),
                )
                st.number_input(
                    "Unload after idle (minutes)",
                    min_value=0,
                    max_value=1440,
                    step=5,
                    key="lms_ttl_min",
                    disabled=not lms_manage,
                    help="Frees the memory when the model has not been used for this long. 0 keeps it loaded.",
                )
                if st.button("Unload model now"):
                    try:
                        unloaded = [
                            entry["identifier"]
                            for entry in lms_loaded_models()
                            if entry.get("type") == "llm" and entry.get("identifier")
                        ]
                        for identifier in unloaded:
                            run_lms(["unload", identifier], timeout=120)
                        _lms_app_loads().clear()
                        st.success(f"Unloaded {', '.join(unloaded)}." if unloaded else "No model was loaded.")
                    except Exception as exc:
                        st.error(f"Could not unload: {exc}")

    if provider_name == SPLASH_PROVIDER and not remote_endpoint:
        with st.expander("Splash model", expanded=True):
            if find_splash_cli() is None:
                st.caption(
                    "Splash is not installed. Install it with `brew install incoai/tap/splash` "
                    "(Apple silicon M3 or newer, macOS 26.4 or later)."
                )
            else:
                running = splash_served_model(base_url)
                st.caption(f"Running: `{running}`" if running else "Splash is not running.")
                st.selectbox(
                    "Splash model",
                    list(SPLASH_MODELS),
                    key="splash_model",
                    format_func=lambda key: SPLASH_MODELS[key]["label"]
                    + ("" if splash_local_model_dir(key) else " (downloads first)"),
                    help=(
                        "Splash runs only these models. Models already in LM Studio's folder "
                        "are used from there; the others are downloaded on first start."
                    ),
                )
                st.selectbox(
                    "Thinking",
                    SPLASH_THINKING_LEVELS,
                    key="splash_thinking",
                    help=(
                        "How much the model thinks before answering. `medium` suits pathology "
                        "reports; `xhigh` (Splash's own default for Qwen3.8) can spend the whole "
                        f"output budget thinking. Thinking stops after {SPLASH_THINKING_BUDGET:,} "
                        "tokens in any case. Applies from the next start."
                    ),
                )
                st.number_input(
                    "Memory cap (GB, 0 = automatic)",
                    min_value=0,
                    max_value=256,
                    step=4,
                    key="splash_max_memory_gb",
                    help=(
                        "Limit Splash's memory to leave room for LM Studio, OCR and other "
                        "apps. Automatic uses most of the Mac's memory."
                    ),
                )

                def _start_splash() -> None:
                    try:
                        with st.spinner("Starting Splash (the first start of a model takes a few minutes)…"):
                            served = start_splash(
                                st.session_state["splash_model"],
                                st.session_state["base_url"],
                                thinking=st.session_state["splash_thinking"],
                                max_memory_gb=int(st.session_state["splash_max_memory_gb"]),
                            )
                        st.session_state["model_text"] = served
                        st.session_state["available_models"] = []
                        st.session_state["splash_message"] = ("success", f"Splash is serving `{served}`.")
                    except Exception as exc:
                        st.session_state["splash_message"] = ("error", f"Could not start Splash: {exc}")

                def _stop_splash() -> None:
                    stopped = stop_splash()
                    st.session_state["splash_message"] = (
                        "success", "Splash stopped." if stopped else "Splash was not running."
                    )

                start_col, stop_col = st.columns(2)
                start_col.button("Start", on_click=_start_splash, help="Start Splash with this model, stopping any running one.")
                stop_col.button("Stop", on_click=_stop_splash, help="Stop Splash and free its memory.")
                message = st.session_state.pop("splash_message", None)
                if message:
                    (st.success if message[0] == "success" else st.error)(message[1])

    split_multi_report_files = st.checkbox(
        "Split files with multiple reports",
        key="split_multi_report_files",
        help="If one uploaded file contains several pathology reports, try to split it into separate extractions.",
    )
    long_doc_mode = st.checkbox(
        "Read long documents in parts",
        key="long_doc_mode",
        help=(
            f"A document longer than about {LONG_DOC_TOKENS:,} tokens (roughly 150 pages) "
            "is first read a few pages at a time into a dated timeline, every date is "
            "checked against the text, and the fields are then filled from that "
            "timeline. Anything shorter is read whole in one call."
        ),
    )
    reason_first = st.checkbox(
        "Analyse before filling the fields",
        key="reason_first",
        help=(
            "Two calls per document instead of one: the model first writes out its "
            "reading of the document (a reasoning model thinks here), then fills the "
            "fields from it. Always on for documents read in parts."
        ),
    )
    prescreen_skip = st.checkbox(
        "Pre-screen and skip non-pathology documents",
        key="prescreen_skip",
        help=(
            "Run a fast one-word classification on each document first. Documents "
            "that are not pathology/immunohistochemistry reports are marked "
            "not_report (or flow_citometry) and the slow full extraction is "
            "skipped, saving time. If the screen is unsure it still runs the full "
            "extraction, so real reports are never dropped."
        ),
    )
    st.header("PDF Input")
    send_pdf_file = st.checkbox(
        "Send the PDF itself to Claude",
        key="send_pdf_file",
        disabled=backend != "anthropic",
        help=(
            "Anthropic provider only. Each uploaded PDF goes to Claude as a file, so "
            "the model reads the pages themselves: tables as they are laid out, and "
            "the numbers and labels inside figures, which extracted text loses. The "
            "text preparation below is not run for these files (their native text is "
            "kept for the record), and each is sent whole: splitting, reading in parts "
            "and the analysis step do not apply to it. A PDF of more than "
            f"{CLAUDE_PDF_MAX_PAGES} pages or {CLAUDE_PDF_MAX_BYTES // 1048576} MB, or "
            "one with a password, goes as text instead, with a note. Uses more tokens: "
            "every page is billed as text and as an image."
        ),
    )
    # The box keeps its tick when another provider is chosen; it acts only for Claude.
    send_pdf_file = bool(send_pdf_file) and backend == "anthropic"
    pdf_mode_labels = {
        "auto_ocr_fallback": "Auto: native text, OCR if short or low quality",
        "native": "Native text only",
        "force_ocr": "Force OCR on all PDFs",
        "auto_vision_fallback": "Auto: native text, vision model if short or low quality",
        "force_vision": "Force vision model on all PDFs",
    }
    pdf_mode_options = [
        "auto_ocr_fallback",
        "native",
        "force_ocr",
        "auto_vision_fallback",
        "force_vision",
    ]
    if OCRMAC_AVAILABLE:
        pdf_mode_labels["auto_applevision_fallback"] = (
            "Auto: native text, Apple Vision OCR if short or low quality"
        )
        pdf_mode_labels["force_applevision"] = "Force Apple Vision OCR (on-device, macOS)"
        # On-device Apple Vision sits right after the Tesseract OCR options.
        pdf_mode_options[3:3] = ["auto_applevision_fallback", "force_applevision"]
    if SURYA_AVAILABLE:
        pdf_mode_labels["auto_surya_fallback"] = (
            "Auto: native text, Surya OCR if short or low quality"
        )
        pdf_mode_labels["force_surya"] = (
            "Force Surya OCR (on-device, llama.cpp, ~3 GB) — recommended"
        )
        pdf_mode_options.extend(["auto_surya_fallback", "force_surya"])
    # Default to on-device Surya OCR when it's available (best quality here); fall
    # back to the plain native/OCR auto mode when Surya isn't installed.
    default_pdf_mode = "force_surya" if "force_surya" in pdf_mode_options else "auto_ocr_fallback"
    if st.session_state.get("pdf_input_mode") not in pdf_mode_options:
        st.session_state["pdf_input_mode"] = default_pdf_mode
    pdf_input_mode = st.selectbox(
        "PDF text preparation",
        pdf_mode_options,
        key="pdf_input_mode",
        format_func=lambda value: pdf_mode_labels[value],
        help=(
            "OCR options use Tesseract/OCRmyPDF. Apple Vision (if available) is on-device "
            "macOS OCR. The vision options render each page to an image and ask a vision "
            "model (set below) to transcribe it. Either way the resulting text runs "
            "through the normal schema-constrained extraction."
        ),
    )
    ocr_languages = st.text_input(
        "OCR language(s)",
        key="ocr_languages",
        help=(
            "Tesseract codes joined with `+` (e.g. `eng+spa+por`). For Apple Vision these "
            "map to BCP-47 (eng→en-US, ukr→uk-UA, spa→es-ES, por→pt-PT)."
        ),
    )
    native_text_min_chars = st.number_input(
        "Min native PDF chars before OCR / vision",
        min_value=0,
        max_value=10000,
        step=20,
        key="native_text_min_chars",
        help="In an auto mode, PDFs below this native-text threshold or with poor native layout are sent through OCR or the vision model.",
    )
    vision_model = st.text_input(
        "Vision model (for the vision PDF modes)",
        key="vision_model",
        help=(
            "Model used by the vision PDF modes above. Leave blank to reuse the main "
            "model. Point it at a vision-capable model served by your endpoint (e.g. a "
            "Qwen2.5-VL / Llama-Vision model in LM Studio or Ollama, or a Claude / "
            "GPT-4o model). The model must accept image input."
        ),
    )

def _instructions_path(name: str) -> Path:
    """The file of an instructions preset ("(default)" is config/instructions.txt)."""
    if name == DEFAULT_INSTRUCTIONS:
        return CONFIG_DIR / "instructions.txt"
    return CONFIG_DIR / "instructions" / f"{name}.txt"


def _on_schema_preset_change() -> None:
    """Select the instructions and set the options that belong to the chosen preset (presets.py).

    Runs before the rerun, so it may set other widgets. Instructions the user has edited
    are kept rather than replaced.
    """
    preset = PRESETS.get(st.session_state.get("schema_preset"))
    if preset is None:
        return
    notes: list[str] = []
    current = st.session_state.get("instructions_preset", DEFAULT_INSTRUCTIONS)
    if preset.instructions != current and _instructions_path(preset.instructions).is_file():
        try:
            unedited = st.session_state.get("instructions_text") == load_text(_instructions_path(current))
        except OSError:
            unedited = True
        if unedited:
            st.session_state["instructions_preset"] = preset.instructions
            notes.append(f"instructions preset {preset.instructions}")
        else:
            notes.append(f"your edited instructions were kept (this preset's own are '{preset.instructions}')")
    for key, value in preset.settings.items():
        if key == "pdf_input_mode" and value == DEFAULT_PDF_MODE:
            value = "force_surya" if SURYA_AVAILABLE else "auto_ocr_fallback"  # as the sidebar's default
        if st.session_state.get(key) != value:
            st.session_state[key] = value
            shown = "on" if value is True else "off" if value is False else SETTING_VALUE_LABELS.get(value, value)
            notes.append(f"{SETTING_LABELS.get(key, key)}: {shown}")
    st.session_state["_preset_note"] = notes


config_col, report_col = st.columns([1, 1])

with config_col:
    st.subheader("Configuration")

    # Instructions presets live in config/instructions/*.txt (created on the
    # "Instructions manager" page); "(default)" is config/instructions.txt. Mirrors
    # the schema-preset dropdown below.
    instr_dir = CONFIG_DIR / "instructions"
    instr_choices = (
        {path.stem: path for path in sorted(instr_dir.glob("*.txt"))}
        if instr_dir.is_dir()
        else {}
    )
    instr_names = ["(default)", *instr_choices.keys()]
    # Keyed so the choice survives page switches; a preset deleted on the
    # Instructions manager page falls back to the default.
    if st.session_state.get("instructions_preset") not in instr_names:
        st.session_state["instructions_preset"] = "(default)"
    selected_instr = st.selectbox(
        "Instructions preset",
        instr_names,
        key="instructions_preset",
        help=(
            "Presets from config/instructions/ (build them on the Instructions manager "
            "page). Editing the text below or uploading a file overrides the preset."
        ),
    )
    # Reload when the selection changes or the preset file is saved over (on the
    # Instructions manager page) — the signature includes the file's mtime.
    instr_path = instr_choices.get(selected_instr, CONFIG_DIR / "instructions.txt")
    instr_signature = file_signature(selected_instr, instr_path)
    if (
        st.session_state.get("_instr_preset_loaded") != instr_signature
        or "instructions_text" not in st.session_state
    ):
        st.session_state["instructions_text"] = load_text(instr_path)
        st.session_state["_instr_preset_loaded"] = instr_signature

    instructions_file = st.file_uploader(
        "Instructions file (.txt) — overrides the preset", type=["txt"]
    )
    if instructions_file is not None:
        instr_upload_id = f"{instructions_file.name}:{instructions_file.size}"
        if st.session_state.get("_instr_upload_loaded") != instr_upload_id:
            st.session_state["instructions_text"] = instructions_file.getvalue().decode(
                "utf-8", errors="replace"
            )
            st.session_state["_instr_upload_loaded"] = instr_upload_id

    instructions_text = st.text_area(
        "Task instructions",
        key="instructions_text",
        height=220,
    )

    schema_choices = {path.name: path for path in sorted(CONFIG_DIR.glob("*.json"))}
    schema_labels = {name: f"{preset.label} ({name})" for name, preset in PRESETS.items()}
    schema_names = list(schema_choices.keys()) or ["schema.json"]
    # Keyed so the choice survives page switches; a preset deleted on the Schema
    # builder page falls back to the default.
    if st.session_state.get("schema_preset") not in schema_names:
        st.session_state["schema_preset"] = (
            "schema.json" if "schema.json" in schema_names else schema_names[0]
        )
    selected_schema_name = st.selectbox(
        "Schema preset",
        schema_names,
        key="schema_preset",
        format_func=lambda name: schema_labels.get(name, name),
        on_change=_on_schema_preset_change,
        help=(
            "Pick a schema from the config folder. Editing the text below or uploading a file "
            "overrides it. A built-in preset also selects its instructions and the options it "
            "needs (listed in presets.py); you can change them afterwards."
        ),
    )
    preset_note = st.session_state.pop("_preset_note", None)
    if preset_note:
        st.caption("Set for this preset: " + "; ".join(preset_note) + ".")
    # Load the chosen preset into the editable area whenever the selection changes
    # or the file is saved over (on the Schema builder page).
    schema_path = schema_choices.get(selected_schema_name)
    schema_signature = file_signature(selected_schema_name, schema_path)
    if (
        st.session_state.get("_schema_preset_loaded") != schema_signature
        or "schema_text" not in st.session_state
    ):
        st.session_state["schema_text"] = json.dumps(
            load_json(schema_path) if schema_path else default_schema,
            indent=2,
            ensure_ascii=False,
        )
        st.session_state["_schema_preset_loaded"] = schema_signature

    schema_file = st.file_uploader(
        "JSON Schema file (.json) — overrides the preset", type=["json"]
    )
    if schema_file is not None:
        # Only load the uploaded file when it actually changes (mirroring the
        # preset path); otherwise it would overwrite the user's manual edits on
        # every rerun, since the uploader keeps returning the same object.
        upload_id = f"{schema_file.name}:{schema_file.size}"
        if st.session_state.get("_schema_upload_loaded") != upload_id:
            st.session_state["schema_text"] = schema_file.getvalue().decode(
                "utf-8", errors="replace"
            )
            st.session_state["_schema_upload_loaded"] = upload_id

    schema_text = st.text_area(
        "JSON Schema",
        key="schema_text",
        height=320,
    )

with report_col:
    st.subheader("Reports")
    pymupdf_available = True
    ocrmypdf_path = shutil.which("ocrmypdf")
    tesseract_path = shutil.which("tesseract")

    dep_cols = st.columns(4)
    dep_cols[0].metric("PyMuPDF", "Found" if pymupdf_available else "Missing")
    dep_cols[1].metric("ocrmypdf", "Found" if ocrmypdf_path else "Missing")
    dep_cols[2].metric("tesseract", "Found" if tesseract_path else "Missing")
    dep_cols[3].metric("Apple Vision", "Found" if OCRMAC_AVAILABLE else "Missing")

    pasted_report = st.text_area(
        "Paste one plaintext pathology report",
        key="pasted_report",
        height=220,
    )
    uploaded_reports = st.file_uploader(
        "Upload plaintext report files (.txt/.md)",
        type=["txt", "md"],
        accept_multiple_files=True,
    )
    uploaded_pdf_reports = st.file_uploader(
        "Upload PDF report files (.pdf)",
        type=["pdf"],
        accept_multiple_files=True,
    )
    save_ocr_reusable = st.checkbox(
        "Save OCR text as reusable JSON",
        key="save_ocr_reusable",
        help=(
            "After a PDF is OCR'd (or transcribed by a vision model), save its text to the "
            "ocr_cache/ folder as a JSON file (and offer a ZIP download). A PDF read from its "
            "own text is not saved. A later run reuses the OCR text by itself (next option), or "
            "upload a saved file below to skip OCR entirely — OCR is the slow step, and its text "
            "never changes with the schema."
        ),
    )
    reuse_saved_ocr = st.checkbox(
        "Reuse saved OCR text automatically",
        key="reuse_saved_ocr",
        help=(
            "Before a PDF is OCR'd, look in ocr_cache/ for its text from an earlier run with "
            "the same OCR settings (the same file, read by the same Surya version at the same "
            "DPI, or with the same OCR languages) and use that instead. Texts saved before "
            "this check existed are reused only if the installed Surya made them. Turn off to "
            "OCR every file again."
        ),
    )
    uploaded_ocr_json = st.file_uploader(
        "Reuse saved OCR (.json) — skips OCR, sends the saved text straight to the model",
        type=["json"],
        accept_multiple_files=True,
        help=(
            "Upload JSON files previously saved by 'Save OCR text as reusable JSON'. "
            "Surya does not run for these — only the fast LLM extraction does."
        ),
    )

    st.info(
        "Replicated from the paper's architecture: the model receives extracted plaintext "
        "plus external instructions and a JSON Schema. PDFs from Word usually work through "
        "native text extraction, while scanned PDFs can go through OCR."
    )

run_extraction = st.button("Extract structured information", type="primary")

if run_extraction:
    if preset["needs_key"] and not api_key.strip():
        st.error("API key is required for this provider.")
        st.stop()
    if not model.strip():
        st.error("Model is required.")
        st.stop()
    if not instructions_text.strip():
        st.error("Task instructions are required.")
        st.stop()
    if backend == "anthropic" and not ANTHROPIC_AVAILABLE:
        st.error("The `anthropic` package is not installed. Run `pip install anthropic`.")
        st.stop()

    if remote_endpoint and not allow_phi_egress:
        st.error(
            "This endpoint is remote and PHI egress isn't confirmed. Tick the consent "
            "checkbox in the sidebar, or switch to a local endpoint."
        )
        st.stop()

    try:
        schema_obj = json.loads(schema_text)
        validate_schema(schema_obj)
    except Exception as exc:
        st.error(f"Invalid JSON Schema: {exc}")
        st.stop()
    model_schema = schema_for_model(schema_obj)

    try:
        if backend == "anthropic":
            llm_client = get_anthropic_client(base_url, api_key)
        else:
            llm_client = get_openai_client(
                base_url, api_key, float(request_timeout_min) * 60 if request_timeout_min else None
            )
    except Exception as exc:
        st.error(f"Could not initialize the model client: {exc}")
        st.stop()

    def load_lmstudio_model(target_model: str, longest_prompt_tokens: int) -> None:
        """Load `target_model` in LM Studio with the sidebar settings (no-op when unmanaged)."""
        if not lms_manage:
            return
        info = lms_model_info(base_url, target_model)
        chosen = st.session_state["lms_context"]
        auto = chosen == LMS_AUTO_CONTEXT
        needed = required_context_tokens(longest_prompt_tokens, int(anthropic_max_tokens))
        context_length = (
            pick_context_length(needed, info.get("max_context_length")) if auto else int(chosen)
        )
        if needed > context_length:
            st.warning(
                f"The longest document needs about {needed:,} tokens with the output budget, "
                f"more than the {context_length:,}-token context. It may fail or be cut short."
            )
        try:
            with st.spinner(f"Loading {target_model} in LM Studio…"):
                message = ensure_lmstudio_model(
                    model=target_model,
                    context_length=context_length,
                    # MLX models run wholly on the GPU; the offload flag is for GGUF.
                    gpu_max=bool(st.session_state["lms_gpu_max"]) and info.get("compatibility_type") != "mlx",
                    ttl_seconds=int(st.session_state["lms_ttl_min"]) * 60,
                    exact_context=not auto,
                )
        except Exception as exc:
            st.error(f"Could not load the model in LM Studio: {exc}")
            st.stop()
        st.caption(message)

    prepared_reports: list[PreparedReport] = []
    if pasted_report.strip():
        prepared_reports.append(
            PreparedReport(
                report_name="pasted_report.txt",
                source_file_name="pasted_report.txt",
                report_text=pasted_report.strip(),
                source_kind="plain-text",
                text_extraction_method="direct-text",
                preparation_warnings=[],
            )
        )
    for uploaded_file in uploaded_reports or []:
        prepared_reports.append(
            PreparedReport(
                report_name=uploaded_file.name,
                source_file_name=uploaded_file.name,
                report_text=uploaded_file.getvalue().decode("utf-8", errors="replace"),
                source_kind="plain-text",
                text_extraction_method="uploaded-text",
                preparation_warnings=[],
            )
        )
    # Reused saved OCR: no Surya, straight to the LLM with the previously-saved text.
    for uploaded_json in uploaded_ocr_json or []:
        prepared_reports.append(
            prepared_from_ocr_json(uploaded_json.getvalue(), uploaded_json.name)
        )
    def transcribe_pdf_images(page_images: list[bytes]) -> str:
        # Transcribe page by page so per-call image tokens stay bounded and the
        # output keeps the "[Page N]" convention used elsewhere in the pipeline.
        transcribed: list[str] = []
        for page_number, page_image in enumerate(page_images, start=1):
            page_text = run_vision_transcription(
                backend=backend,
                client=llm_client,
                model=(vision_model.strip() or model),
                image_png=page_image,
                temperature=float(temperature),
                max_tokens=int(anthropic_max_tokens),
            ).strip()
            if page_text:
                transcribed.append(f"[Page {page_number}]\n{page_text}")
        return "\n\n".join(transcribed).strip()

    pdf_uploads = list(uploaded_pdf_reports or [])
    # "Send the PDF itself to Claude": the uploads that go to the model as files. A PDF
    # that does not fit one request is prepared as text like any other, with a note.
    pdfs_as_files: set[int] = set()
    pdf_file_notes: dict[int, str] = {}
    if send_pdf_file:
        for index, uploaded_pdf in enumerate(pdf_uploads):
            unfit = pdf_unfit_for_claude(uploaded_pdf.getvalue())
            if unfit is None:
                pdfs_as_files.add(index)
            else:
                pdf_file_notes[index] = (
                    f"Not sent to Claude as a PDF file: {unfit}. Its text was sent instead."
                )
    if pdf_uploads and pdf_input_mode in ("force_vision", "auto_vision_fallback"):
        # The vision modes call the model while preparing the PDFs, before the
        # document lengths are known, so load it for a page-sized prompt first.
        load_lmstudio_model(vision_model.strip() or model, 0)
    prepared_pdfs: dict[int, PreparedReport] = {}
    ocr_saveable: list[tuple[PreparedReport, bytes, dict | None]] = []

    # Saved OCR first: a PDF whose text an earlier run made with the same OCR settings is
    # not OCR'd again (see find_saved_ocr).
    ocr_method = OCR_METHOD_OF_MODE.get(pdf_input_mode)
    reusable_settings = ocr_settings_for(ocr_method, ocr_languages) if ocr_method and reuse_saved_ocr else None
    if reusable_settings is not None:
        for index, uploaded_pdf in enumerate(pdf_uploads):
            if index in pdfs_as_files:
                continue
            pdf_bytes = uploaded_pdf.getvalue()
            if pdf_input_mode.startswith("auto_") and not pdf_needs_ocr(pdf_bytes, int(native_text_min_chars)):
                continue  # its own text is used; nothing would be OCR'd
            saved = find_saved_ocr(
                report_name=uploaded_pdf.name, pdf_bytes=pdf_bytes, method=ocr_method, settings=reusable_settings
            )
            if saved is not None:
                prepared_pdfs[index] = saved

    def prepare_upload(index: int, surya_result=None) -> None:
        uploaded_pdf = pdf_uploads[index]
        pdf_bytes = uploaded_pdf.getvalue()
        as_file = index in pdfs_as_files
        try:
            prepared_pdf = prepare_pdf_report(
                report_name=uploaded_pdf.name,
                pdf_bytes=pdf_bytes,
                # A PDF that goes to Claude as a file needs its text only for the
                # record, so it gets the fast native text and never OCR.
                pdf_input_mode="native" if as_file else pdf_input_mode,
                native_text_min_chars=int(native_text_min_chars),
                ocr_languages=ocr_languages,
                ocrmypdf_path=ocrmypdf_path,
                transcribe_images=transcribe_pdf_images,
                surya_result=surya_result,
            )
        except Exception as exc:
            prepared_pdfs[index] = PreparedReport(
                report_name=uploaded_pdf.name,
                source_file_name=uploaded_pdf.name,
                report_text="",
                source_kind="pdf",
                text_extraction_method="pdf-preparation-failed",
                preparation_warnings=[str(exc)],
            )
            return
        if as_file:
            # The warnings about missing or poor native text do not apply to a file
            # the model reads itself.
            prepared_pdf = replace(
                prepared_pdf,
                text_extraction_method="pdf-file",
                preparation_warnings=[],
                pdf_bytes=pdf_bytes,
            )
        prepared_pdfs[index] = prepared_pdf
        # Save the OCR text so a future run can skip Surya (Option B) — right away,
        # so an interrupted batch keeps the OCR it already did. A PDF read from its own
        # text was not OCR'd: nothing to save (and no patient text kept for nothing).
        if (
            save_ocr_reusable
            and not as_file
            and prepared_pdf.report_text.strip()
            and prepared_pdf.text_extraction_method != "pdf-native"
        ):
            settings = ocr_settings_for(prepared_pdf.text_extraction_method, ocr_languages)
            ocr_saveable.append((prepared_pdf, pdf_bytes, settings))
            save_ocr_json(prepared_pdf, pdf_bytes, settings)

    # Surya modes: OCR every PDF that needs it up front, pooling pages across files
    # so all of llama.cpp's parallel slots stay busy (see surya_ocr_many). Each PDF
    # is prepared and saved as soon as its batch of pages finishes.
    if pdf_input_mode in ("force_surya", "auto_surya_fallback") and pdf_uploads:
        to_ocr = [
            index
            for index, uploaded_pdf in enumerate(pdf_uploads)
            if index not in pdfs_as_files
            and index not in prepared_pdfs  # its saved OCR text is reused
            and (
                pdf_input_mode == "force_surya"
                or pdf_needs_ocr(uploaded_pdf.getvalue(), int(native_text_min_chars))
            )
        ]
        if to_ocr:
            ocr_status = st.empty()
            ocr_status.write(f"Surya OCR: 0/{len(to_ocr)} PDFs")
            try:
                surya_ocr_many(
                    [pdf_uploads[index].getvalue() for index in to_ocr],
                    on_progress=lambda done, total, pages_done, pages_total: ocr_status.write(
                        f"Surya OCR: {done}/{total} PDFs · {pages_done}/{pages_total} pages"
                    ),
                    on_result=lambda position, result: prepare_upload(to_ocr[position], result),
                )
            except Exception as exc:  # noqa: BLE001 - e.g. Surya's llama-server did not start
                # Each file not done yet fails as a file would: it falls back to its own
                # text or is reported, instead of the whole run stopping.
                for index in to_ocr:
                    if index not in prepared_pdfs:
                        prepare_upload(index, exc)
            ocr_status.empty()
    for index in range(len(pdf_uploads)):
        if index not in prepared_pdfs:
            prepare_upload(index)
    def with_run_notes(index: int) -> PreparedReport:
        """The prepared PDF with this run's note on why it did not go to Claude as a file.

        Added here, not before saving, so a saved OCR record never carries a note of the
        run that made it.
        """
        report = prepared_pdfs[index]
        if index in pdf_file_notes and report.report_text.strip():
            report = replace(report, preparation_warnings=[*report.preparation_warnings, pdf_file_notes[index]])
        return report

    prepared_reports.extend(with_run_notes(index) for index in range(len(pdf_uploads)))
    # Persist the saved-OCR artifacts so their download buttons survive the reruns that
    # download clicks trigger (mirrors how results are stored in session_state below).
    if save_ocr_reusable and ocr_saveable:
        st.session_state["last_ocr_saved"] = {
            "count": len(ocr_saveable),
            "json_zip": build_ocr_jsons_zip(ocr_saveable),
            "text_zip": build_texts_zip([prepared for prepared, _pdf, _settings in ocr_saveable]),
        }
    else:
        st.session_state.pop("last_ocr_saved", None)

    if not prepared_reports:
        st.error("Provide at least one plaintext report or PDF.")
        st.stop()

    def is_long_document(report: PreparedReport) -> bool:
        if report.pdf_bytes is not None:
            return False  # a PDF sent to Claude as a file is read whole, whatever its length
        return bool(long_doc_mode) and estimate_tokens(report.report_text) > LONG_DOC_TOKENS

    load_lmstudio_model(
        model,
        estimate_tokens(instructions_text)
        + estimate_tokens(json.dumps(model_schema, indent=2, ensure_ascii=False))
        + max(
            # A long document reaches the model as parts and then as a timeline.
            LONG_DOC_PROMPT_TOKENS if is_long_document(report) else estimate_tokens(report.report_text)
            for report in prepared_reports
        ),
    )

    progress = st.progress(0.0)
    status = st.empty()
    expanded_reports: list[PreparedReport] = []
    claude_cache_before = dict(CLAUDE_CACHE_TOTALS)

    for index, prepared_report in enumerate(prepared_reports, start=1):
        status.write(f"Preparing {prepared_report.report_name} ({index}/{len(prepared_reports)})")
        # A long document is read in parts instead, and a PDF sent as a file stays whole.
        if (
            split_multi_report_files
            and prepared_report.report_text.strip()
            and not is_long_document(prepared_report)
            and prepared_report.pdf_bytes is None
        ):
            expanded_reports.extend(
                split_prepared_report(
                    backend=backend,
                    client=llm_client,
                    base_url=base_url,
                    model=model,
                    prepared_report=prepared_report,
                    json_mode=json_mode,
                    temperature=float(temperature),
                )
            )
        else:
            expanded_reports.append(prepared_report)
        progress.progress(index / max(len(prepared_reports), 1))

    # One slot per report, in the order of the files, filled as each one is done.
    outcomes: list[ExtractionResult | None] = [None] * len(expanded_reports)

    def publish_results(complete: bool) -> None:
        """Put the finished results where the Results panel reads them.

        Called after every report, so a stopped run still shows what it finished; the
        panel is drawn below, outside this block, from session_state, so the reruns of
        downloads and widgets keep it.
        """
        st.session_state["last_run"] = {
            "results": [result for result in outcomes if result is not None],
            "schema": schema_obj,
            "expected": len(expanded_reports),
            "complete": complete,
            # This run's Claude input tokens: read from the prompt cache, written to it, uncached.
            "claude_cache": {key: CLAUDE_CACHE_TOTALS[key] - claude_cache_before[key] for key in CLAUDE_CACHE_TOTALS},
        }

    def skipped_result(report: PreparedReport, *, failed: bool, label: str) -> ExtractionResult:
        return ExtractionResult(
            report_name=report.report_name,
            source_file_name=report.source_file_name,
            success=not failed,
            status_label=label,
            raw_response="" if failed else "(pre-screened; full extraction skipped)",
            parsed_json=None if failed else {"not_report": label},
            validation_errors=[],
            source_kind=report.source_kind,
            text_extraction_method=report.text_extraction_method,
            preparation_warnings=report.preparation_warnings,
            prepared_text=report.report_text,
            error_message=(
                (report.preparation_warnings[0] if report.preparation_warnings else "No text could be prepared for this report.")
                if failed
                else None
            ),
        )

    for position, prepared_report in enumerate(expanded_reports):
        if not prepared_report.report_text.strip() and prepared_report.pdf_bytes is None:
            outcomes[position] = skipped_result(prepared_report, failed=True, label="failed")

    # The pre-screen runs over every document before the first extraction, so the
    # extractions follow one another. A server that keeps only the last prompt it read
    # (llama.cpp with one slot) then reads the instructions and the schema once; LM
    # Studio's MLX engine keeps them anyway (measured 2026-11-25: an extraction right
    # after a screen read them in 0.4 s, against 3.9 s the first time).
    if prescreen_skip:
        to_screen = [
            position for position, report in enumerate(expanded_reports)
            if outcomes[position] is None and report.report_text.strip()
        ]
        for count, position in enumerate(to_screen, start=1):
            prepared_report = expanded_reports[position]
            status.write(f"Screening {prepared_report.report_name} ({count}/{len(to_screen)})")
            try:
                # Always run the cheap LLM triage. The old keyword backstop saved
                # a call but could silently drop real reports whose marker names it
                # didn't recognise; correctness wins over one tiny classification.
                triage_label = cached_triage_label(
                    _client=llm_client,
                    backend=backend,
                    base_url=base_url,
                    model=model,
                    report_text=prepared_report.report_text,
                    temperature=float(temperature),
                )
            except Exception:
                # If the screen fails, fall through to a full extraction rather
                # than risk dropping a real report.
                triage_label = "pathology"
            if triage_label != "pathology":
                outcomes[position] = skipped_result(prepared_report, failed=False, label=triage_label)
            progress.progress(count / len(to_screen))
    publish_results(complete=False)

    extraction_kwargs = {
        "backend": backend,
        "client": llm_client,
        "base_url": base_url,
        "model": model,
        "instructions": instructions_text,
        "schema": model_schema,
        "json_mode": json_mode,
        "temperature": float(temperature),
        "max_tokens": int(anthropic_max_tokens),
        "max_retries": int(max_retries),
        # What the prompt calls the text; the pathology presets keep "pathology report".
        "document": document_kind(selected_schema_name),
    }
    to_extract = [position for position, outcome in enumerate(outcomes) if outcome is None]
    for count, position in enumerate(to_extract, start=1):
        prepared_report = expanded_reports[position]
        status.write(f"Extracting {prepared_report.report_name} ({count}/{len(to_extract)})")
        timeline_first = is_long_document(prepared_report)
        # The timeline and the analysis step work on text; a PDF sent as a file goes
        # to the model in the one call below.
        if (timeline_first or reason_first) and prepared_report.pdf_bytes is None:
            outcomes[position] = extract_with_reasoning(
                **extraction_kwargs,
                prepared_report=prepared_report,
                timeline_first=timeline_first,
                on_status=lambda text, _name=prepared_report.report_name, _count=count: status.write(
                    f"Extracting {_name} ({_count}/{len(to_extract)}): {text}"
                ),
            )
        else:
            outcomes[position] = extract_reports(**extraction_kwargs, prepared_reports=[prepared_report])[0]
        publish_results(complete=False)
        progress.progress(count / len(to_extract))

    progress.empty()
    status.empty()
    publish_results(complete=True)


if st.session_state.get("last_ocr_saved"):
    _saved = st.session_state["last_ocr_saved"]
    st.caption(
        f"Saved {_saved['count']} OCR record(s) to `ocr_cache/`. A later run with the same OCR settings "
        "reuses the Surya, Apple Vision and Tesseract texts by itself (\"Reuse saved OCR text "
        "automatically\"); any of them can also be re-uploaded in 'Reuse saved OCR (.json)'."
    )
    _cols = st.columns(2)
    # "ignore": a download does not rerun the app.
    _cols[0].download_button(
        f"Download saved OCR JSON ({_saved['count']} file(s), reusable)",
        data=_saved["json_zip"],
        file_name="ocr_saved_json.zip",
        mime="application/zip",
        on_click="ignore",
    )
    _cols[1].download_button(
        "Download OCR text as .txt per report",
        data=_saved["text_zip"],
        file_name="ocr_saved_text.zip",
        mime="application/zip",
        on_click="ignore",
    )

if st.session_state.get("last_run"):
    _last_run = st.session_state["last_run"]
    if not _last_run.get("complete", True):
        st.warning(
            f"The last run did not finish: {len(_last_run['results'])} of {_last_run.get('expected', '?')} "
            "reports were done, and those are shown below. Run it again to do the rest: while the app "
            "keeps running, a report whose text comes out the same is not sent to the model again. "
            "The PDFs are prepared again, though: OCR runs again unless its text was saved, and the "
            "vision modes transcribe every page again."
        )
    _cache = _last_run.get("claude_cache") or {}
    _cache_total = sum(_cache.values())
    if _cache_total:
        st.caption(
            f"Claude prompt cache: {_cache['cache_read_input_tokens']:,} of {_cache_total:,} input tokens "
            f"were read from the cache (billed at about a tenth), {_cache['cache_creation_input_tokens']:,} "
            "were written to it for the next calls."
        )
    render_results(_last_run["results"], _last_run["schema"])
