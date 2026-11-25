#!/usr/bin/env python3
"""Build config/schema_page_check_core.json: the LUPIAE core fields of a document, each with the page it is on.

    python scripts/build_page_check_core_schema.py DICTIONARY [--out config/schema_page_check_core.json]

DICTIONARY is the LUPIAE data dictionary, as for build_lupia_schema.py (the REDCap API
`metadata` export as JSON, or the data-dictionary CSV from REDCap's Designer).

The core fields are those of the missing-data audit (CORE in
~/.claude/redcap_agent/audit/audit_lupia.py): the fields the study endpoints rest on
(second POD24, OS, second PFS, CR30) and the main prognostic factors, without
date_of_birth: no patient name or date of birth goes into this output. Keep the list
below in step with the audit; the script stops when a field is not in the dictionary.

Every core variable becomes two keys, so results.csv has two columns per core field:
    <variable>            its value in the document, coded as REDCap stores it (the codes of
                          the dictionary, dates YYYY-MM-DD, laboratory values as numbers), as in
                          schema_lupia.json, so it can be compared with the REDCap value;
    <variable>__page      the page the value was taken from (N of the "[Page N]" line), so it
                          can be looked up there.
Every value may also be NI, REDCap's missing-data code "No information" (the project's only
one): the information cannot be retrieved at all. The model gives NI only when the document
itself says so (unknown, not available, never measured); a field the document simply does not
mention stays null, because another document of the patient may still give it.
The text and the quote behind each value, with their page, go in `found_values`, for checking.
The fields are described in config/instructions/page_check_core.txt.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_lupia_schema import HINTS as LUPIA_HINTS  # noqa: E402
from build_lupia_schema import clean_label, load_dictionary, parse_choices  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


# Laboratory and staging are recorded at diagnosis and again, with the suffix _relapse, at relapse.
LAB = ["labldate", "lablhemoglobinval", "lablhemoglobingdl", "lablhemoglobinmmol", "lablwbc", "lablplateles",
       "lablldh", "lablldhratio"]
STAGING = ["stgsdateassess", "stgslymphinv", "stgssitesinv", "stgsbmbiopsy", "stgsbulkyyn", "stgssplinv",
           "stgsliverinv", "stgsannarborstage"]

# The audit's CORE set, in the order of the REDCap project, without date_of_birth (identifying).
EXCLUDED = {"date_of_birth"}
CORE = [
    "rgssrelreffl", "rgssage", "gender", "rgssicsigdate",
    "indidiagnbiopsydate", "indihistology", "indihistgrade", "indiecogps", "indisymtopsb",
    "prspflipiz",
    *LAB,
    *STAGING,
    "fltfcither", "fltftypether", "fltftypetherspec", "fltfstartd", "fltfendd", "fltfmainten", "fltfradiot",
    "fltfclinrespass", "fltfclinresp",
    "rlprrefevent", "rlprprevious", "rlprdate", "rlprhistology", "rlprecogps", "rlprsymtopsb",
    *(f + "_relapse" for f in STAGING),
    *(f + "_relapse" for f in LAB),
    "sltschemoperfomed", "sltschemostartdate", "sltschemoenddate", "sltschemotype", "sltschemotypesp",
    "sltsresponse", "sltsresponsevalue", "sltsmantperfomed", "sltsradioterperfomed", "sltsconsperfomed", "sltsconstranspl",
    "fupfdatevisitcontact", "fupfsurvivalstatus", "fupfdatedeath", "fupfcausedeath", "fupfrelapsprogr", "fupfdate",
]

# Which part of the patient's course a field belongs to; explained in the instructions.
TAGS = {
    "registration": "Registration",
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

# What counts, where the label alone does not say it.
HINTS = {
    "rgssicsigdate": "Only the date the LUPIAE informed consent was signed; other consents do not count.",
    "indisymtopsb": "Also when the document says there are no B symptoms (then the code for No).",
    "rlprsymtopsb": "Also when the document says there are no B symptoms (then the code for No).",
    **{f + s: "null when hemoglobin is given only in mmol/L."
       for f in ("lablhemoglobingdl",) for s in ("", "_relapse")},
    **{f + s: "null when hemoglobin is given in g/dl or g/L."
       for f in ("lablhemoglobinmmol",) for s in ("", "_relapse")},
    **{f + s: "null when LDH itself is not given."
       for f in ("lablldhratio",) for s in ("", "_relapse")},
    **{f + s: "Also when the document says a structure is not involved (then the code for No)." for f in
       ("stgslymphinv", "stgssitesinv", "stgsbmbiopsy", "stgssplinv", "stgsliverinv") for s in ("", "_relapse")},
    "fltfclinresp": "The response to first-line therapy (CR, PR, SD, PD or words for them).",
    "sltsresponsevalue": "The response to second-line therapy (CR, PR, SD, PD or words for them).",
    "fupfsurvivalstatus": "Alive (seen, treated or discharged), dead, or lost to follow-up.",
}

# When a field applies; otherwise it stays null. REDCap's branching logic plus the
# audit's ONLY_IF conditions, in words.
APPLIES_ONLY_WHEN = {
    "fltftypether": "first-line (chemo-)immunotherapy was given",
    "fltfstartd": "first-line (chemo-)immunotherapy was given",
    "fltfendd": "first-line (chemo-)immunotherapy was given and has ended",
    "fltfmainten": "first-line (chemo-)immunotherapy was given",
    "fltfclinresp": "the response to first-line therapy was assessed",
    "sltschemostartdate": "second-line (chemo-)immunotherapy was given",
    "sltschemoenddate": "second-line (chemo-)immunotherapy was given and has ended",
    "sltschemotype": "second-line (chemo-)immunotherapy was given",
    "sltsmantperfomed": "second-line (chemo-)immunotherapy was given",
    "sltsconsperfomed": "second-line (chemo-)immunotherapy was given",
    "sltsresponse": "second-line chemo-immunotherapy or radiotherapy was given",
    "sltsresponsevalue": "the response to second-line therapy was assessed",
    "sltsconstranspl": "consolidation was performed",
    "fupfdatedeath": "the patient died",
    "fupfcausedeath": "the patient died",
    "fupfdate": "a relapse or progression after second-line therapy occurred",
}

# Laboratory results are free text in REDCap; here they are numbers. The two "specify" fields stay text.
NUMERIC = {f + s for f in ("lablhemoglobingdl", "lablhemoglobinmmol", "lablwbc", "lablplateles", "lablldh", "lablldhratio")
           for s in ("", "_relapse")}

# How to code a value, on top of the dictionary's codes: the hints of schema_lupia.json for the core
# fields, with these page-specific ones added or put in their place.
VALUE_HINTS = {
    **{k: v for k, v in LUPIA_HINTS.items() if k in CORE},
    "rgssrelreffl": "1 when the document states a follicular lymphoma that relapsed, progressed, was refractory or transformed.",
    "rgssage": "1 when the age written is 18 or more, the document says the patient is an adult, or a date of birth shows it; 2 when under 18.",
    "prspflipiz": "The FLIPI score (0-5). A risk group without the score is not a score: leave the value null, give the page of the risk group, and name the field in extraction_confidence_reason.",
    **{f + s: "1 for g/dl or g/L, 2 for mmol/L. NI when the document says hemoglobin was not measured; the two hemoglobin values then stay null."
       for f in ("lablhemoglobinval",) for s in ("", "_relapse")},
    **{f + s: "Hemoglobin in g/dl. A value in g/L is divided by 10 (125 g/L is 12.5)." for f in ("lablhemoglobingdl",) for s in ("", "_relapse")},
    **{f + s: "Hemoglobin in mmol/L." for f in ("lablhemoglobinmmol",) for s in ("", "_relapse")},
    **{f + s: "Leukocytes in 10^3/mm3, the same number as 10^9/L." for f in ("lablwbc",) for s in ("", "_relapse")},
    **{f + s: "Platelets in 10^3/mm3, the same number as 10^9/L." for f in ("lablplateles",) for s in ("", "_relapse")},
    **{f + s: "LDH in U/L." for f in ("lablldh",) for s in ("", "_relapse")},
    **{f + s: "Upper limit of normal of LDH in U/L, from the reference range printed with the value ('135-225' gives 225)."
       for f in ("lablldhratio",) for s in ("", "_relapse")},
    "fltftypetherspec": "The name of the first-line regimen, when fltftypether is 5 (other).",
    "sltschemotypesp": "The name of the second-line regimen, when sltschemotype is 10 (other).",
    "fupfdatevisitcontact": "Date of the latest visit, admission or discharge in the document.",
    "fupfsurvivalstatus": "Status on that date. 1 when the document shows the patient alive then (seen, treated or discharged).",
}

# NI is REDCap's missing-data code "No information" in LUPIAE (project setting missing_data_codes:
# "NI, No information"): the data manager enters it when the information cannot be retrieved at all,
# and the audit counts it as an answer. REDCap takes NI in a field of any type, so every value key
# allows it besides its own type. The model gives it only when the document says so (see the instructions).
NI_VALUE = {"type": "string", "enum": ["NI"]}
DATE_OR_NI = r"^(NI|\d{4}(-\d{2}(-\d{2})?)?)$"
NI_RULE = "NI when the document says this information is unknown or was never obtained."
# Fields whose own codes cover "not done": the code, not NI.
OWN_CODE_FOR_NOT_DONE = {
    **{f + s: "A biopsy that was not done is 3, not NI." for f in ("stgsbmbiopsy",) for s in ("", "_relapse")},
    "fltfclinrespass": "A response that was not assessed is 2, not NI.",
    "sltsresponse": "A response that was not assessed is 2, not NI.",
}

HELPERS_FIRST = {
    "record_id_from_source_name": {
        "type": ["string", "null"],
        "description": "The study record ID in the source filename: three digits followed by LUPIAE, for example 050LUPIAE. null if the filename has none.",
    },
    "pages_in_document": {
        "type": ["integer", "null"],
        "description": "Highest page number in the document (the last '[Page N]' line, or the page count of the PDF).",
    },
}


def build(fields: list[dict]) -> dict:
    by_name = {field["field_name"]: field for field in fields}
    assert len(CORE) == len(set(CORE)) == 74 and not EXCLUDED & set(CORE), len(CORE)
    unknown = sorted((set(CORE) | set(HINTS) | set(APPLIES_ONLY_WHEN)) - set(by_name))
    if unknown:
        raise SystemExit("Named in this script but not in the dictionary: " + ", ".join(unknown))
    stray = sorted((set(HINTS) | set(APPLIES_ONLY_WHEN) | set(VALUE_HINTS) | set(OWN_CODE_FOR_NOT_DONE) | NUMERIC) - set(CORE))
    if stray:
        raise SystemExit("HINTS, VALUE_HINTS, NUMERIC or APPLIES_ONLY_WHEN name fields that are not core: " + ", ".join(stray))

    properties: dict[str, dict] = dict(HELPERS_FIRST)
    for name in CORE:
        field = by_name[name]
        form = field["form_name"]
        if form not in TAGS:
            raise SystemExit(f"{name}: its form {form!r} has no tag in TAGS.")
        what = f"{TAGS[form]}: {clean_label(field.get('field_label', ''))}."

        # the value, coded as REDCap stores it; NI (No information) is allowed in every field
        kind = field["field_type"]
        validation = field.get("text_validation_type_or_show_slider_number") or ""
        if kind in ("radio", "dropdown"):
            choices = parse_choices(field)
            value = {"anyOf": [{"type": "integer", "enum": [code for code, _ in choices]}, NI_VALUE, {"type": "null"}]}
            coding = "Codes: " + "; ".join(f"{code} = {label}" for code, label in choices) + "."
        elif kind == "yesno":
            value = {"anyOf": [{"type": "integer", "enum": [0, 1]}, NI_VALUE, {"type": "null"}]}
            coding = "1 = yes, 0 = no."
        elif kind == "text" and validation.startswith("date"):
            value = {"type": ["string", "null"], "pattern": DATE_OR_NI}
            coding = "Date as YYYY-MM-DD; YYYY-MM or YYYY when the document gives only the month and year, or only the year."
        elif name in NUMERIC:
            value = {"anyOf": [{"type": "number"}, NI_VALUE, {"type": "null"}]}
            coding = "Number, without the unit."
        elif kind == "text":
            value = {"type": ["string", "null"], "maxLength": 200}
            coding = "Short text, as named in the document."
        else:
            raise SystemExit(f"{name}: field type {kind!r} is not handled.")
        parts = [what, "Its value in the document.", coding]
        if name in VALUE_HINTS:
            parts.append(VALUE_HINTS[name])
        if name in HINTS:
            parts.append(HINTS[name])
        if name in APPLIES_ONLY_WHEN:
            parts.append(f"null unless {APPLIES_ONLY_WHEN[name]}.")
        if name in OWN_CODE_FOR_NOT_DONE:
            parts.append(OWN_CODE_FOR_NOT_DONE[name])
        parts.append(NI_RULE)
        parts.append("null when the document does not mention it, or its value cannot be read.")
        properties[name] = {**value, "description": " ".join(parts)}

        # where to find it
        properties[name + "__page"] = {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": (
                f"The page {name} was taken from: N of its '[Page N]' line (1 = first page of the file). "
                f"null when {name} is null, unless the document shows it but its value cannot be read: "
                "then the page where it is."
            ),
        }

    properties["found_values"] = {
        "type": "array",
        "maxItems": len(CORE),
        "description": "The evidence: one entry for every core field that has a page, in the order of the schema.",
        "items": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "field": {"type": "string", "enum": CORE, "description": "The core field (its value key above)."},
                "page": {"type": "integer", "minimum": 1, "description": "The page it is on, the same as <field>__page."},
                "value_as_written": {"type": "string", "maxLength": 300,
                                     "description": "The value exactly as written on that page, original language and format; for NI, the words that say the information is not known or was not obtained. Never the patient's name, initials or date of birth: write [NAME] or [DATE OF BIRTH] in their place."},
                "quote": {"type": "string", "maxLength": 300,
                          "description": "The line(s) of that page that hold the value, copied character for character, except that the patient's name, initials and date of birth are replaced by [NAME] and [DATE OF BIRTH]."},
            },
            "required": ["field", "page", "value_as_written", "quote"],
        },
    }
    properties["extraction_confidence"] = {
        "type": ["string", "null"],
        "enum": ["high", "medium", "low", None],
        "description": "high = document text clear and every answer unambiguous; medium = some answers needed judgement (often: diagnosis or relapse?, or pages that disagree); low = text garbled, very short or hard to read.",
    }
    properties["extraction_confidence_reason"] = {
        "type": ["string", "null"],
        "description": "One short sentence on why the confidence is what it is, naming the fields that are uncertain.",
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "properties": properties,
        "required": list(properties),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dictionary", type=Path)
    parser.add_argument("--out", type=Path, default=REPO / "config" / "schema_page_check_core.json")
    args = parser.parse_args()
    schema = build(load_dictionary(args.dictionary))
    args.out.write_text(json.dumps(schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{args.out}: {len(CORE)} core fields, each with its value (or NI) and __page", file=sys.stderr)


if __name__ == "__main__":
    main()
