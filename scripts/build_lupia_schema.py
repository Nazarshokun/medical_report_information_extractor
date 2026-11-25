#!/usr/bin/env python3
"""Build config/schema_lupia.json from the LUPIAE REDCap data dictionary.

    python scripts/build_lupia_schema.py DICTIONARY [--out config/schema_lupia.json]

DICTIONARY is the project's metadata as JSON (the REDCap API `metadata` export, a list
of field records or an object with a `fields` list) or the data-dictionary CSV that
REDCap's Designer offers for download.

The schema uses the REDCap variable names as keys and the raw choice codes as values,
so the app's "REDCap import" download can be loaded with REDCap's Data Import Tool
without editing. Rerun this whenever the dictionary changes; the script stops, naming
the fields, when the dictionary no longer matches the lists below.

It is made for a patient's whole record (OCR text of up to about 150 pages, in no
particular order, with discharge summaries that retell the same history and pages
that are copies of others). Around the REDCap fields the model writes, in this order:
    documents       the index of the record: one entry per document, with the pages
                    that are copies of an earlier one;
    timeline        every event of the course once, oldest first, with all the pages
                    that mention it (CT, PET-CT and immunohistochemistry copied whole,
                    once per report);
    <REDCap fields>
    field_sources   for each filled field, the pages and the words it was read from.
None of them is imported into REDCap. The rules are in config/instructions/lupia.txt.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# The tag that tells the model which time point a field belongs to (the relapse form
# of the staging repeats the baseline labels). The tags are explained once in
# config/instructions/lupia.txt; keep the two in step.
FORMS = {
    "registration": "Patient",
    "initial_diagnosis": "Diagnosis",
    "prognostic_scores": "Diagnosis (prognostic score)",
    "laboratory": "Laboratory at diagnosis",
    "staging_restaging": "Staging at diagnosis",
    "firstline_therapy": "First line",
    "relapse": "Relapse",
    "staging_restaging_relapse": "Staging at relapse",
    "laboratory_relapse": "Laboratory at relapse",
    "secondline_therapy": "Second line",
    "follow_up": "Follow-up",
}

_STAGING = ("stgsdateassess", "stgsannarborstage", "stgslymphinv", "stgssitesinv", "stgsbmbiopsy",
            "stgsbulkyyn", "stgssplinv", "stgsliverinv", "stgspetscan", "stgspetscandate")
_LAB = ("labldate", "lablhemoglobinval", "lablhemoglobingdl", "lablhemoglobinmmol", "lablwbc", "lablplateles",
        "lablldh", "lablldhratio")
# The fields that are extracted: the diagnosis with sex, FLIPI and the blood values at
# diagnosis, the staging at both time points, the treatment with the response to it,
# the relapse with its blood values, and the follow-up — what the study's endpoints
# rest on (second POD24, response, second PFS, overall survival) and the core
# prognostic factors of the missing-data audit (CORE in audit_lupia.py, without the
# registration answers a medical record does not hold: eligibility, consent, date of
# birth) — with every date those forms hold. The rest of the dictionary (other
# laboratory values, comorbidities, doses and sites of radiotherapy, transplant
# details) is left to the data managers.
FIELDS = [
    "gender",
    "indidiagnbiopsydate", "indihistology", "indihistgrade", "indiecogps", "indisymtopsb",
    "prspflipiz",
    *_LAB,
    *_STAGING,
    "fltfcither", "fltftypether", "fltftypetherspec", "fltfstartd", "fltfendd", "fltfmainten",
    "fltfradiot", "fltfradiotstrt", "fltfradiotend",
    "fltfclinrespass", "fltfclinresp",
    "rlprrefevent", "rlprprevious", "rlprdate", "rlprbiopsydate", "rlprhistology", "rlprecogps", "rlprsymtopsb",
    *(field + "_relapse" for field in _STAGING),
    *(field + "_relapse" for field in _LAB),
    "sltschemoperfomed", "sltschemotype", "sltschemotypesp", "sltschemostartdate", "sltschemoenddate",
    "sltsresponse", "sltsresponsevalue", "sltsmantperfomed",
    "sltsradioterperfomed", "sltsradiostartdate", "sltsradioenddate",
    "sltsconsperfomed", "sltsconsstartdatehdt", "sltsconsenddatehdt", "sltsconstranspl", "sltsconstranspldate",
    "fupfdatevisitcontact", "fupfsurvivalstatus", "fupfdatedeath", "fupfcausedeath", "fupfrelapsprogr", "fupfdate",
    "fupfsalvagetherapy", "fupfsalvagedatestart", "fupfsalvagedateend", "fupfevidencesecond", "fupfdatediagnosis",
]

# Laboratory values are free text in REDCap; here they are numbers, which a text field takes as they are.
NUMERIC = {field + suffix
           for field in ("lablhemoglobingdl", "lablhemoglobinmmol", "lablwbc", "lablplateles", "lablldh", "lablldhratio")
           for suffix in ("", "_relapse")}

# follow_up is a repeating instrument: each entry is imported as a new instance, so an
# import never overwrites a follow-up that is already in REDCap. An entry is identified
# by its date of contact.
REPEATING = {"follow_up": {"key": "fupfdatevisitcontact", "instance": "new"}}

# Every record of the project is numbered this way; anything else is not imported.
RECORD_ID_PATTERN = r"\d{3}LUPIAE"

_BOTH = ("", "_relapse")
# Extra guidance per field, added after the label and the codes. (Also read by
# build_page_check_core_schema.py for the core fields.)
HINTS = {
    "gender": "As the document states it, or as the words used for the patient show it (хворий / больной / поступив = male; хвора / больная / поступила = female).",
    "indidiagnbiopsydate": "Date of the biopsy that established the first diagnosis of follicular lymphoma.",
    "indihistgrade": "Grade as written: 1, 2 or 1-2 is code 1; 3A is code 2.",
    "indiecogps": "The code is the ECOG value plus one (ECOG 0 is code 1, ECOG 1 is code 2).",
    "prspflipiz": "The FLIPI score (0-5) as written. A risk group without the score (low, intermediate, high) is not a score: use null. 6 (NA) only when the document says the FLIPI could not be determined.",
    "labldate": "Date of the laboratory examination the values of this form come from: the last one before first-line therapy started, at the diagnosis of follicular lymphoma.",
    "labldate_relapse": "Date of the laboratory examination the values of this form come from: the last one before second-line therapy started, at the relapse.",
    **{"lablhemoglobinval" + s: "1 when hemoglobin is given in g/dl or g/L, 2 when in mmol/L." for s in _BOTH},
    **{"lablhemoglobingdl" + s: "Hemoglobin in g/dl. A value in g/L is divided by 10 (125 g/L is 12.5), the only conversion allowed." for s in _BOTH},
    **{"lablhemoglobinmmol" + s: "Hemoglobin in mmol/L." for s in _BOTH},
    **{"lablwbc" + s: "Leukocytes in 10^3/mm3, the same number as 10^9/L (6.2 x 10^9/L is 6.2)." for s in _BOTH},
    **{"lablplateles" + s: "Platelets in 10^3/mm3, the same number as 10^9/L." for s in _BOTH},
    **{"lablldh" + s: "LDH in U/L, from the same examination when it was measured then; otherwise the LDH closest before the start of therapy in the same period." for s in _BOTH},
    **{"lablldhratio" + s: "Upper limit of normal of LDH in U/L, from the reference range printed with the LDH value ('135-225' gives 225, 'до 250' gives 250). null when no range is printed." for s in _BOTH},
    "rlprecogps": "The code is the ECOG value plus one (ECOG 0 is code 1, ECOG 1 is code 2).",
    **{"stgspetscan" + s: "1 when a PET scan was part of this staging." for s in _BOTH},
    **{"stgsannarborstage" + s: "Roman numeral stage; ignore the letters A, B, E, S and X." for s in _BOTH},
    **{"stgsbulkyyn" + s: "1 when a node or mass larger than 7 cm is reported or the document says bulky; 0 when the largest lesion is given and is 7 cm or smaller." for s in _BOTH},
    "fltftypether": "The regimen as named. Use 5 for any regimen not listed and name it in fltftypetherspec.",
    "fltfstartd": "The first day of the first cycle of first-line therapy.",
    "fltfendd": "The last day of the last cycle of first-line induction. Maintenance and radiotherapy have their own fields and do not move this date. null while induction is still being given.",
    "fltfmainten": "1 when anti-CD20 maintenance (rituximab or obinutuzumab every two or three months, підтримуюча терапія) followed first-line induction.",
    "fltfclinrespass": "1 when the document reports a response to first-line therapy.",
    "fltfclinresp": "Response at the end of first-line therapy, as stated in the document.",
    "rlprrefevent": "As the document names the event (рецидив = relapse, прогресування = progression); when it does not name it, 1 after a complete response, 2 after a partial response or stable disease or during therapy.",
    "rlprprevious": "1 when the event was found while first-line induction was still being given; 2 during first-line maintenance; 3 after first-line therapy had ended.",
    "rlprdate": "Date the first relapse or progression after first-line therapy was found.",
    "rlprbiopsydate": "Only when a biopsy was taken at relapse.",
    "rlprhistology": "Only when a biopsy was taken at relapse.",
    "sltschemotype": "The regimen as named. Use 10 for any regimen not listed and name it in sltschemotypesp.",
    "sltschemostartdate": "The first day of the first cycle of second-line therapy.",
    "sltschemoenddate": "The last day of the last cycle of second-line induction. Maintenance, radiotherapy and consolidation have their own fields and do not move this date. null while induction is still being given.",
    "sltsresponse": "1 when the document reports a response to second-line therapy.",
    "sltsresponsevalue": "Response to second-line therapy, as stated in the document.",
    "sltsmantperfomed": "1 when anti-CD20 maintenance followed second-line induction.",
    "sltsconsperfomed": "Consolidation means high-dose therapy with or without stem cell transplantation after second-line therapy.",
    "fupfdatevisitcontact": "The latest date in the whole record on which the patient was seen, treated, examined or contacted (a visit, a discharge, a scan, a blood test).",
    "fupfsurvivalstatus": "Status on that date. A patient who was seen or discharged alive is 1.",
    "fupfrelapsprogr": "A relapse or progression after second-line therapy started. 1 when the document reports one; 2 only when it says the disease has not relapsed or progressed.",
    "fupfdate": "Date that relapse or progression was found.",
    "fupfsalvagetherapy": "Treatment given for the relapse or progression recorded in fupfrelapsprogr, that is, a third or later line of therapy.",
    "fupfevidencesecond": "A cancer other than lymphoma diagnosed after the lymphoma. 1 when the document reports one; 2 only when it says there is none.",
    "fupfdatediagnosis": "Date the second cancer was diagnosed.",
}

_PARTIAL_DATE = "YYYY-MM-DD; YYYY-MM or YYYY when only the month or the year is written"

# The index of the record, written first: one entry per document in page order, which
# makes the model go through all of it and says which pages repeat others.
DOCUMENTS = {
    "type": "array",
    "maxItems": 250,
    "description": "Write this first, after reading the whole record: its index, one entry per document in page order. A document is a discharge summary, consultation, report, laboratory sheet or other paper with its own heading or date; it may run over several pages, and one page may hold several. Use an empty array when the text is a timeline built from a long record read in parts (it says so at its start).",
    "items": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "pages": {
                "type": "string",
                "description": "The pages of the document, from the [Page N] markers, for example 'page 7' or 'pages 7-9'.",
            },
            "document_type": {
                "type": "string",
                "enum": ["discharge_summary", "consultation", "mdt_decision", "ct", "pet_ct", "other_imaging", "pathology",
                         "immunohistochemistry", "bone_marrow", "laboratory", "treatment_record", "other"],
                "description": "discharge_summary = discharge summary or epicrisis (виписка, епікриз); consultation = outpatient visit or specialist consultation; mdt_decision = tumour board or consilium decision (консиліум); ct; pet_ct; other_imaging = ultrasound, MRI, X-ray, endoscopy; pathology = histology or cytology without immunohistochemistry; immunohistochemistry = a pathology report with immunohistochemistry; bone_marrow = trephine biopsy or myelogram; laboratory = blood or other laboratory results; treatment_record = chemotherapy protocol, prescription or administration sheet; other = anything else (referral, certificate, form).",
            },
            "date": {
                "type": ["string", "null"],
                "description": f"Date of the document: the day of the examination or report, or the first day of the stay or period it covers. {_PARTIAL_DATE}. null when it has none.",
            },
            "date_end": {
                "type": ["string", "null"],
                "description": "Last day of the stay or period a discharge summary or treatment record covers, same format. Otherwise null.",
            },
            "summary": {
                "type": "string",
                "maxLength": 200,
                "description": "What the document is about in a few English words, for example 'Admission for R-CHOP cycle 3', 'CT neck, chest, abdomen: progression', 'Lymph node biopsy: FL grade 1-2'. No names.",
            },
            "copy_of": {
                "type": ["string", "null"],
                "description": "When this is the same document as one listed before it (a second copy, a page scanned twice), the pages of that first one, for example 'pages 4-5'. A document that only repeats the history, such as the discharge summary of a later cycle, is not a copy. Otherwise null.",
            },
        },
        "required": ["pages", "document_type", "date", "date_end", "summary", "copy_of"],
    },
}

# The patient's course in date order, written before any REDCap field: the model
# first sorts every dated event, once, and says which part of the course it belongs
# to, then fills the fields from that list. CT, PET-CT and immunohistochemistry
# reports are copied whole, once per report, in the document's language, for the data
# manager to select from. The item keys and event types are those of
# config/schema_timeline.json (plus "immunohistochemistry", "course_part" and "pages"),
# so the timeline that app.py builds part by part for a long document drops into this
# field. Not imported into REDCap.
TIMELINE = {
    "type": "array",
    "maxItems": 300,
    "description": "Write this after `documents`, before the REDCap fields. Every event of the patient's course, each one once, sorted by date, oldest first; events without a date go last, in page order. An event retold in several documents (a biopsy repeated in every later history, a scan in each discharge summary) is one entry, and its `pages` lists every place. One entry per biopsy or pathology report, immunohistochemistry, CT, PET-CT or other imaging, bone marrow examination, cycle of treatment (with the admission it was given in: no separate hospitalization entry for it), course of maintenance (one entry from the first to the last dose), radiotherapy, high-dose therapy or transplant, response assessment, relapse or progression, other hospital stay, visit or contact, death and second cancer. Laboratory entries only for the examinations used for the laboratory fields. The REDCap fields are then filled from this list. Use an empty array if there are no events.",
    "items": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "date_as_written": {
                "type": ["string", "null"],
                "description": "The date or period of this event copied exactly as the original source writes it (for example '12.02.2024', 'з 03.06.2024 по 11.06.2024', 'березень 2021'). Use null if no date is given.",
            },
            "date": {
                "type": ["string", "null"],
                "description": "Date the event took place (biopsy taken, scan performed, report issued, treatment started), YYYY-MM-DD. When the document gives only a month and year write YYYY-MM, and only a year write YYYY. For a period, the start date. Use null if no date is given.",
            },
            "date_end": {
                "type": ["string", "null"],
                "description": "End date when the event is a period (a hospital stay, a cycle, a course of maintenance or radiotherapy), same format as `date`. Otherwise null.",
            },
            "event_type": {
                "type": "string",
                "enum": ["hospitalization", "laboratory", "ct", "pet_ct", "immunohistochemistry", "pathology",
                         "other_imaging", "procedure", "treatment", "other"],
                "description": "hospitalization = inpatient stay without treatment of the lymphoma; laboratory = blood, urine, biochemistry, serology, virology; ct = CT scan; pet_ct = PET-CT; immunohistochemistry = a pathology report that includes immunohistochemistry (markers such as CD20, CD10, BCL2, BCL6, Ki-67); pathology = histology, cytology, bone marrow, flow cytometry, FISH or PCR without immunohistochemistry; other_imaging = ultrasound, MRI, X-ray, endoscopy; procedure = biopsy, surgery, puncture; treatment = chemotherapy, immunotherapy, maintenance, radiotherapy, high-dose therapy, transplant; other = visit, contact, relapse or progression found clinically, death, second cancer or anything else.",
            },
            "course_part": {
                "type": ["string", "null"],
                "enum": ["diagnosis", "first_line", "relapse", "second_line", "follow_up", None],
                "description": "The part of the course the event belongs to, as the instructions define it under 'Time points': diagnosis = the first diagnosis of follicular lymphoma and the staging before first-line therapy; first_line = first-line therapy with its maintenance, radiotherapy and response; relapse = the first relapse or progression after first-line therapy, with its biopsy and staging; second_line = the treatment given for it, with its maintenance, radiotherapy, consolidation and response; follow_up = everything after second-line therapy started (later relapses, third or later lines, visits, death, second cancer). Null when it cannot be told.",
            },
            "title": {
                "type": "string",
                "description": "Short English label for the event, for example 'CT neck, chest, abdomen and pelvis', 'Excisional biopsy of left cervical lymph node', 'R-bendamustine cycle 1'.",
            },
            "pages": {
                "type": ["string", "null"],
                "description": "Every page on which this event is described, read from the [Page N] markers, the page of the original report or record first, for example 'page 14' or 'pages 14, 3, 27'. Take the details from all of them. Null if the text has no page markers.",
            },
            "findings": {
                "type": ["string", "null"],
                "maxLength": 8000,
                "description": "For a ct, pet_ct or immunohistochemistry event: the whole text of that report copied word for word from its original report (from the fullest retelling only when the record has no original), in the language of the document, from the region or specimen through the full description (every lesion with its size, every marker with its result, Ki-67) to the conclusion; not translated, shortened or summarized. Each report is copied once: a retelling of it adds only its page to `pages`. Only names, dates of birth, addresses, phone numbers and ID, case or report numbers are replaced by [removed]. For any other event: one or two lines of English with what the record reports for it that matters for the study (regimen and cycle number, stage, response, biopsy result, status). Null if only the event itself is mentioned.",
            },
        },
        "required": ["date_as_written", "date", "date_end", "event_type", "course_part", "title", "pages", "findings"],
    },
}

# Where each filled REDCap field was read, for the data manager who checks it in a
# record of a hundred pages or more.
FIELD_SOURCES = {
    "type": "array",
    "maxItems": len(FIELDS),
    "description": "Write this after the REDCap fields: one entry for every REDCap field you filled (not null), in the order of the schema, saying where its value comes from so that a data manager can check it in the record.",
    "items": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "field": {"type": "string", "enum": FIELDS, "description": "The REDCap field (its key above)."},
            "pages": {
                "type": "string",
                "description": "The page or pages the value was read from, the original source first, for example 'page 14' or 'pages 14, 31'.",
            },
            "as_written": {
                "type": "string",
                "maxLength": 200,
                "description": "The value as the record writes it, in its language and format, for example '12.03.2024', 'R-CHOP №6', 'FLIPI - 3 бали', 'Hb 118 г/л'. Never a name or a date of birth.",
            },
            "note": {
                "type": ["string", "null"],
                "maxLength": 300,
                "description": "Only when it helps the check: copies or documents that disagree and which reading was taken (for example 'page 30 reads 18.03.2024, OCR; pages 14 and 22 read 13.03.2024'), a date taken from a tied event, a value converted from g/L. Otherwise null.",
            },
        },
        "required": ["field", "pages", "as_written", "note"],
    },
}

HELPERS_FIRST = {
    "record_id_from_source_name": {
        "type": ["string", "null"],
        "description": "The study record ID found in the source filename: three digits followed by LUPIAE, for example 050LUPIAE. Use null if the filename has none.",
    },
    "not_report": {
        "type": ["string", "null"],
        "enum": ["not_report", None],
        "description": "Set to 'not_report' only if the document is not a medical document at all (for example a letter or an invoice). For any clinical document use null, even when it has little to extract.",
    },
    "documents": DOCUMENTS,
    "timeline": TIMELINE,
}
HELPERS_LAST = {
    "field_sources": FIELD_SOURCES,
    "extraction_confidence": {
        "type": ["string", "null"],
        "enum": ["high", "medium", "low", None],
        "description": "Overall confidence that the coded fields are correct: 'high' = text clear and values explicit; 'medium' = some ambiguity (a date chosen between candidates, copies that disagree, a value inferred from context); 'low' = text garbled or cut off so that it cannot be relied on. A long or complicated course is not a reason for 'low'.",
    },
    "extraction_confidence_reason": {
        "type": ["string", "null"],
        "description": "One short sentence on what made the fields easy or hard to determine, naming the uncertain fields.",
    },
}

CSV_COLUMNS = {0: "field_name", 1: "form_name", 3: "field_type", 4: "field_label", 5: "select_choices_or_calculations",
               7: "text_validation_type_or_show_slider_number", 11: "branching_logic", 12: "required_field"}


def load_dictionary(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".csv":
        rows = list(csv.reader(text.splitlines()))
        return [{name: row[index].strip() for index, name in CSV_COLUMNS.items() if index < len(row)} for row in rows[1:] if row]
    data = json.loads(text)
    if isinstance(data, dict) and isinstance(data.get("result"), str):
        data = json.loads(data["result"])
    return data["fields"] if isinstance(data, dict) else data


def clean_label(label: str) -> str:
    label = re.sub(r"<sup>(.*?)</sup>", r"^\1", label or "")
    label = html.unescape(re.sub(r"<[^>]+>", " ", label))
    return re.sub(r"\s+", " ", label).strip(" ?:") or ""


def parse_choices(field: dict) -> list[tuple[int, str]]:
    choices = []
    for part in (field.get("select_choices_or_calculations") or "").split("|"):
        code, _, label = part.partition(",")
        if not label.strip() or not re.fullmatch(r"-?\d+", code.strip()):
            raise SystemExit(f"{field['field_name']}: cannot read the choice {part.strip()!r}; drop the field from FIELDS or fix the dictionary.")
        choices.append((int(code), re.sub(r"\s+", " ", label).strip()))
    return choices


def describe(field: dict, context: str, coding: str = "") -> str:
    parts = [f"{context}: {clean_label(field.get('field_label', ''))}."]
    if coding:
        parts.append(coding)
    if field["field_name"] in HINTS:
        parts.append(HINTS[field["field_name"]])
    if field.get("branching_logic"):
        parts.append(f"Fill only when {field['branching_logic'].strip()}.")
    return " ".join(parts)


def build(fields: list[dict]) -> dict:
    by_name = {field["field_name"]: field for field in fields}
    if len(FIELDS) != len(set(FIELDS)):
        raise SystemExit("FIELDS names a field twice.")
    unknown = sorted((set(FIELDS) | set(HINTS)) - set(by_name))
    if unknown:
        raise SystemExit("These fields are named in this script but are not in the dictionary: " + ", ".join(unknown))
    unused = sorted((set(HINTS) | NUMERIC) - set(FIELDS))
    if unused:
        raise SystemExit("HINTS or NUMERIC name fields that are not in FIELDS: " + ", ".join(unused))

    properties: dict[str, dict] = dict(HELPERS_FIRST)
    date_fields: list[str] = []
    repeating = {form: {**spec, "fields": []} for form, spec in REPEATING.items()}
    for name in FIELDS:
        field = by_name[name]
        kind, form = field["field_type"], field["form_name"]
        if form not in FORMS:
            raise SystemExit(f"{name}: its form {form!r} has no tag in FORMS.")
        validation = field.get("text_validation_type_or_show_slider_number") or ""
        if kind in ("radio", "dropdown"):
            choices = parse_choices(field)
            coding = "Codes: " + "; ".join(f"{code} = {label}" for code, label in choices) + "."
            prop = {"type": ["integer", "null"], "enum": [code for code, _ in choices] + [None]}
        elif kind == "yesno":
            coding = "1 = yes, 0 = no."
            prop = {"type": ["integer", "null"], "enum": [0, 1, None]}
        elif kind == "checkbox":
            choices = parse_choices(field)
            coding = "List every code that applies: " + "; ".join(f"{code} = {label}" for code, label in choices) + "."
            prop = {"type": "array", "maxItems": len(choices), "items": {"type": "integer", "enum": [code for code, _ in choices]}}
        elif kind == "text" and validation.startswith("date"):
            coding = "Full date, YYYY-MM-DD."
            prop = {"type": ["string", "null"]}
            date_fields.append(name)
        elif kind == "text" and (validation == "number" or name in NUMERIC):
            coding = "Number, without the unit; a decimal comma is a decimal point."
            prop = {"type": ["number", "null"]}
        elif kind == "text":
            coding = "Short English text."
            prop = {"type": ["string", "null"], "maxLength": 200}
        else:
            raise SystemExit(f"{name}: field type {kind!r} is not handled.")
        prop["description"] = describe(field, FORMS[form], coding)
        properties[name] = prop
        if form in repeating:
            repeating[form]["fields"].append(name)
    clash = sorted((set(HELPERS_FIRST) | set(HELPERS_LAST)) & set(FIELDS))
    if clash:
        raise SystemExit("A helper key has the name of a REDCap field: " + ", ".join(clash))
    properties.update(HELPERS_LAST)

    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        # Read by the app's "REDCap import" download; not sent to the model.
        "x-redcap": {
            "record_id_field": "record_id",
            "record_id_source": "record_id_from_source_name",
            "record_id_pattern": RECORD_ID_PATTERN,
            "exclude": [*HELPERS_FIRST, *HELPERS_LAST],
            "date_fields": date_fields,
            "repeating": repeating,
        },
        "properties": properties,
        "required": list(properties),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dictionary", type=Path)
    parser.add_argument("--out", type=Path, default=REPO / "config" / "schema_lupia.json")
    args = parser.parse_args()
    schema = build(load_dictionary(args.dictionary))
    args.out.write_text(json.dumps(schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{args.out}: {len(FIELDS)} REDCap variables, {len(schema['x-redcap']['date_fields'])} of them dates", file=sys.stderr)


if __name__ == "__main__":
    main()
