#!/usr/bin/env python3
"""Build config/schema_pet_meta_analysis.json from the 'Meta analysis pet' REDCap data dictionary.

    python scripts/build_pet_meta_schema.py DICTIONARY [--out config/schema_pet_meta_analysis.json]

DICTIONARY is the registry's data-dictionary CSV (meta_analysis_pet_data_dictionary.csv, written by the
registry's build_dictionary.py) or its metadata as JSON from the REDCap API.

The registry collects, per published paper, the comparison of PET-negative with PET-positive patients
at the interim and the end-of-treatment scan in mature T- and NK-cell lymphomas. The schema keys are
the REDCap variable names and the values REDCap's raw codes, so a result maps onto the registry
field for field. The repeating form scan_comparison becomes the array `scan_comparison`, one object
per comparison. Calculated fields are left to REDCap, and so are the reviewers' own decisions
(inclusion, overlap, risk-of-bias ratings, extraction log). Rerun this whenever the dictionary
changes; the instructions are config/instructions/pet_meta_analysis.txt.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_lupia_schema import clean_label, load_dictionary as load_json_dictionary, parse_choices  # noqa: E402

REPO = Path(__file__).resolve().parent.parent

# The tag that tells the model which part of the paper a field describes.
FORMS = {
    "study_identification": "Publication",
    "study_characteristics": "Study",
    "imaging_methods": "Imaging",
    "scan_comparison": "Comparison",
    "risk_of_bias": "Risk-of-bias facts",
}

TOP_FIELDS = [
    "first_author", "pub_year", "title", "journal", "doi", "pmid", "pub_type", "histo_group",
    "el_pop", "el_pet", "el_dich", "el_out",
    "design", "design_oth", "trial_name", "centres", "n_centres", "countries", "region", "enrol_start", "enrol_end",
    "n_total", "n_ipet", "n_eot", "age_med", "male_pct", "stage34_pct", "ipi_pct",
    "who_class", "h_nos", "h_aitl", "h_alcl_pos", "h_alcl_neg", "h_alcl_unk", "h_enktl", "h_eatl", "h_hstcl",
    "h_atll", "h_oth", "h_oth_spec",
    "tx", "tx_oth", "rt_pct", "asct", "asct_pct", "fu_med", "fu_min", "fu_max", "fu_rng", "pfs_def",
    "scan_bl", "scan_int", "scan_eot", "scanner", "reader", "blinded", "criteria", "pet_guided", "pet_guided_d",
]
REPEATING_FORM = "scan_comparison"  # every entered field of this form goes into each comparison
RISK_FIELDS = ["q1_sup", "q2_sup", "q3_sup", "q4_sup", "q5_sup", "q6_sup"]

# Codes the model may use; the others are for the reviewers.
ALLOWED = {"c_pfs_src": [1], "c_os_src": [1]}

PRINTED_PCT = "Only a percentage printed in the paper; never calculate it."
HISTO = ("Printed number of patients with this subtype. AITL and the other nodal T-follicular helper cell "
         "lymphomas go to h_aitl, ALCL without ALK status to h_alcl_unk, subtypes without a field of their own "
         "to h_oth.")


def outcome_hints(o: str, name: str) -> dict[str, str]:
    x = f"c_{o}"
    return {
        f"{x}_dir": f"Which group the paper's {name} hazard ratios compare with which: 1 when the PET-positive group "
                    "is compared with the PET-negative reference, 2 when the other way round. Copy the HRs as "
                    "printed; never invert them.",
        f"{x}_hr": f"Unadjusted (univariable) hazard ratio of {name} for this comparison, as printed. An HR whose "
                   "adjustment the paper does not state goes here, with a note in c_notes.",
        f"{x}_lo": f"Lower limit of the 95% CI of the unadjusted {name} HR, as printed.",
        f"{x}_hi": f"Upper limit of the 95% CI of the unadjusted {name} HR, as printed.",
        f"{x}_p": f"P value of the unadjusted {name} HR as printed, e.g. '0.003' or '<0.001'.",
        f"{x}_src": f"1 when the unadjusted {name} HR is printed in the paper; null otherwise.",
        f"{x}_ahr": f"Hazard ratio of {name} for this scan result from a multivariable model, as printed.",
        f"{x}_alo": f"Lower limit of the 95% CI of the adjusted {name} HR, as printed.",
        f"{x}_ahi": f"Upper limit of the 95% CI of the adjusted {name} HR, as printed.",
        f"{x}_ap": f"P value of the adjusted {name} HR as printed.",
        f"{x}_acov": "The other variables in the multivariable model, as the paper names them, e.g. 'PIT score'.",
        f"{x}_ev_neg": f"Printed number of PET-negative patients with a {name} event. Numbers at risk under a curve "
                       "are not events.",
        f"{x}_ev_pos": f"Printed number of PET-positive patients with a {name} event.",
        f"{x}_tp": f"Time point of the {name} rates the paper prints for the two groups.",
        f"{x}_r_neg": f"{name} of PET-negative patients at that time point, as printed. " + PRINTED_PCT
                      + " Never read it off a curve.",
        f"{x}_r_pos": f"{name} of PET-positive patients at that time point, as printed. " + PRINTED_PCT
                      + " Never read it off a curve.",
        f"{x}_lrp": f"P value of the log-rank test comparing {name} of the two groups, as printed.",
        f"{x}_km": f"Whether the paper shows a Kaplan-Meier curve of {name} by the result of this scan.",
        f"{x}_kmfig": "Figure number and panel, e.g. 'Fig. 2B'.",
    }


HINTS = {
    "first_author": "Surname only, as printed.",
    "pub_year": "The print or issue year when an online and a print year differ.",
    "doi": "Without the https://doi.org/ prefix. Null if the document prints none.",
    "pmid": "Only if printed in the document.",
    "histo_group": "Judge from the histologies of the patients analysed.",
    "el_pop": "Judged from this paper only.",
    "el_pet": "Judged from this paper only.",
    "el_dich": "Judged from this paper only.",
    "el_out": "Judged from this paper only.",
    "design": "Code 1 only when the trial protocol planned the PET analysis; an analysis of trial patients that "
              "the protocol did not plan is code 2.",
    "region": "From the countries where patients were treated.",
    "enrol_start": "Year the first patient was diagnosed, treated or enrolled.",
    "enrol_end": "Year the last patient was diagnosed, treated or enrolled.",
    "n_total": "Patients included in the study's analysis, not the number screened.",
    "n_ipet": "Printed number of patients with an evaluable interim scan.",
    "n_eot": "Printed number of patients with an evaluable end-of-treatment scan.",
    "male_pct": PRINTED_PCT, "stage34_pct": PRINTED_PCT, "ipi_pct": PRINTED_PCT,
    "rt_pct": PRINTED_PCT, "asct_pct": PRINTED_PCT,
    **{name: HISTO for name in ("h_nos", "h_aitl", "h_alcl_pos", "h_alcl_neg", "h_alcl_unk", "h_enktl", "h_eatl",
                                "h_hstcl", "h_atll", "h_oth")},
    "tx": "Every first-line regimen given to any patient in the study.",
    "fu_med": "Median follow-up in months. If the paper prints it in years, multiply by 12 and copy the printed "
              "text into fu_rng.",
    "fu_min": "Shortest follow-up in months, usually the lower end of the printed range; null when only an IQR is "
              "printed. Convert years to months as for fu_med.",
    "fu_max": "Longest follow-up in months, usually the upper end of the printed range; null when only an IQR is "
              "printed. Convert years to months as for fu_med.",
    "fu_rng": "Follow-up as printed, e.g. 'median 3.2 years (range 0.5-9.1)'.",
    "pfs_def": "Copy the definition, e.g. 'from diagnosis to progression, relapse or death from any cause'.",
    "scan_bl": "9 when the paper does not say.",
    "criteria": "Every criterion the paper uses to read any interim or end-of-treatment scan.",
    "pet_guided": "Whether treatment was changed because of an interim or end-of-treatment scan result, by the "
                  "protocol or by the treating physicians.",
    "c_scan": "1 = a scan during first-line treatment. 2 = a scan after it: called end-of-treatment, post-therapy, "
              "post-treatment, final or end-of-induction PET; a scan after induction and before ASCT is code 2 with "
              "c_timing_e 3.",
    "c_label": "Short English label of the population and the definition of positive, e.g. 'Whole cohort, "
               "Deauville 4-5' or 'ALCL subgroup, Deauville 4-5'.",
    "c_primary": "1 for exactly one comparison per scan: the whole cohort, Deauville 4-5 positive if the paper "
                 "reports it, otherwise the paper's main definition. 0 for every other comparison of that scan.",
    "c_timing_i": "Only for an interim scan (c_scan 1); null otherwise.",
    "c_timing_e": "Only for an end-of-treatment scan (c_scan 2); null otherwise.",
    "c_timing_wk": "Weeks as printed. If the paper gives days or a range, leave null and write it in c_notes.",
    "c_crit_d": "Copy the paper's definition of a positive scan.",
    "c_cut_data": "1 when the paper says the threshold was derived from its own patients: an ROC curve, an "
                  "'optimal' cut-off, the median or a value chosen to best separate outcomes. 0 for a standard "
                  "scale (Deauville, IHP) or a cut-off taken from earlier studies or set in the protocol. 9 when "
                  "the paper does not say where the cut-off came from.",
    "c_adapted": "Whether the result of this scan changed treatment for the patients of this comparison.",
    "c_n": "Printed number of patients with an evaluable scan in this comparison.",
    "c_n_neg": "Printed number of PET-negative patients.",
    "c_n_pos": "Printed number of PET-positive patients.",
    "c_pfs_type": "The progression outcome the paper reports by the result of this scan. 0 when none.",
    "c_os_rep": "1 when overall survival is reported by the result of this scan (HR, rates, curve or P value).",
    **outcome_hints("pfs", "PFS"),
    **outcome_hints("os", "OS"),
    "c_tt_rep": "1 when the paper prints the four counts, or prints counts from which they follow by adding or "
                "subtracting (for example events and group sizes: true positive = events among PET-positive, "
                "false positive = PET-positive minus those events). 2 when it prints only sensitivity, "
                "specificity, PPV or NPV. Say in c_notes how the counts were obtained.",
    "c_tt_ev": "The event the counts refer to, e.g. 'progression, relapse or death'.",
    "c_tt_win": "The period in which the events of the 2x2 table were counted: a stated landmark (e.g. 'within "
                "2 years'), or 0 when the counts cover the whole follow-up, as when they are the events of the "
                "survival analysis.",
    "c_sens_r": PRINTED_PCT, "c_spec_r": PRINTED_PCT, "c_ppv_r": PRINTED_PCT, "c_npv_r": PRINTED_PCT,
    "c_source": "Table, figure or section with the page, e.g. 'Table 3, page 6'.",
    "c_notes": "Anything a reviewer must know: an HR whose adjustment is not stated, numbers that disagree "
               "between places, counts derived by adding or subtracting, direction unclear.",
    "q1_sup": "Facts the paper states on study participation: source population, consecutive or selected patients, "
              "inclusion and exclusion criteria, how many treated patients had no evaluable scan. No judgement.",
    "q2_sup": "Facts on attrition: patients with a scan who were lost to follow-up or left out of the analysis, "
              "with numbers and reasons. No judgement.",
    "q3_sup": "Facts on how the scans were done and read: timing, criteria and thresholds, whether they were set "
              "before the analysis or chosen from the data (e.g. ROC-derived cut-off), blinding, central or double "
              "reading. No judgement.",
    "q4_sup": "Facts on the outcomes: definitions of PFS and OS, length and completeness of follow-up, whether "
              "progression was confirmed by biopsy or imaging. No judgement.",
    "q5_sup": "Facts on confounding: which prognostic factors (IPI, PIT, histology, stage, treatment, ASCT) were "
              "measured and adjusted for, and whether scan results changed treatment. No judgement.",
    "q6_sup": "Facts on the analysis and reporting: statistical methods, number of events, whether all scans, "
              "outcomes and subgroups studied are reported. No judgement.",
}

HELPERS_LAST = {
    "related_publications": {
        "type": ["string", "null"],
        "description": "Earlier, companion or later publications on the same patients that the paper mentions "
                       "(for example the main report of the same trial or an update of the same cohort), with "
                       "their reference number, so that a reviewer can check for overlapping cohorts. Null if none.",
    },
    "not_extractable": {
        "type": ["string", "null"],
        "description": "Interim or end-of-treatment results the paper studied but that could not be entered, and "
                       "why: shown only as a curve, given only as 'not significant', combined patterns of the two "
                       "scans (e.g. interim-positive and end-of-treatment-negative), a Deauville score not split "
                       "into negative and positive, a table that could not be read. Null if none.",
    },
    "extraction_confidence": {
        "type": ["string", "null"],
        "enum": ["high", "medium", "low", None],
        "description": "Confidence that the comparisons are correct and complete: 'high' = every number comes "
                       "from a clearly labelled table or sentence; 'medium' = a table row had to be rebuilt or "
                       "the adjustment or timing of an HR is unclear; 'low' = text garbled, a table could not be "
                       "rebuilt, or the direction of an HR is unclear.",
    },
    "extraction_confidence_reason": {
        "type": ["string", "null"],
        "description": "One or two sentences for the reviewer who checks this paper against the registry: "
                       "what made the extraction hard and where (the table, comparison or hazard ratio to "
                       "check first, and why), or what made it easy.",
    },
}
# Helpers the registry keeps, under its own variable names (Extraction log, "Automatic extraction").
CONFIDENCE_FIELDS = {"extraction_confidence": "ai_conf", "extraction_confidence_reason": "ai_conf_reason"}
COMPARISON_HELPERS = {
    "c_quote": {
        "type": ["string", "null"],
        "description": "The words and numbers of the paper that hold this comparison's HRs, counts and rates, "
                       "copied exactly: the sentences, or the table rows with their labels (cells separated by "
                       "spaces), joined by ' | '.",
    },
}


# The columns of REDCap's data-dictionary CSV, in order, by their API names.
CSV_KEYS = ["field_name", "form_name", "section_header", "field_type", "field_label",
            "select_choices_or_calculations", "field_note", "text_validation_type_or_show_slider_number",
            "text_validation_min", "text_validation_max", "identifier", "branching_logic", "required_field"]


def load_dictionary(path: Path) -> list[dict]:
    """The dictionary as a list of fields, from REDCap's CSV (with field notes) or the API JSON."""
    if path.suffix.lower() != ".csv":
        return load_json_dictionary(path)
    rows = list(csv.reader(path.read_text(encoding="utf-8-sig").splitlines()))
    return [dict(zip(CSV_KEYS, (cell.strip() for cell in row))) for row in rows[1:] if row]


def prop_for(field: dict, context: str) -> dict:
    name, kind = field["field_name"], field["field_type"]
    validation = field.get("text_validation_type_or_show_slider_number") or ""
    if kind in ("radio", "dropdown"):
        choices = [c for c in parse_choices(field) if name not in ALLOWED or c[0] in ALLOWED[name]]
        coding = "Codes: " + "; ".join(f"{code} = {label}" for code, label in choices) + "."
        prop = {"type": ["integer", "null"], "enum": [code for code, _ in choices] + [None]}
    elif kind == "yesno":
        coding = "1 = yes, 0 = no."
        prop = {"type": ["integer", "null"], "enum": [0, 1, None]}
    elif kind == "checkbox":
        choices = parse_choices(field)
        coding = "List every code that applies: " + "; ".join(f"{code} = {label}" for code, label in choices) + "."
        prop = {"type": "array", "maxItems": len(choices), "items": {"type": "integer", "enum": [c for c, _ in choices]}}
    elif kind == "text" and validation == "integer":
        coding = "Whole number."
        prop = {"type": ["integer", "null"]}
    elif kind == "text" and validation == "number":
        coding = "Number."
        prop = {"type": ["number", "null"]}
    elif kind == "text":
        coding = "Short English text."
        prop = {"type": ["string", "null"], "maxLength": 300}
    elif kind == "notes":
        coding = "English text."
        prop = {"type": ["string", "null"]}
    else:
        raise SystemExit(f"{name}: field type {kind!r} is not handled.")
    parts = [f"{context}: {clean_label(field.get('field_label', ''))}."]
    if field.get("field_note"):
        parts.append(f"({clean_label(field['field_note'])})")
    parts.append(coding)
    if name in HINTS:
        parts.append(HINTS[name])
    if field.get("branching_logic"):
        parts.append(f"Fill only when {field['branching_logic'].strip()}; null otherwise.")
    prop["description"] = " ".join(parts)
    return prop


def build(fields: list[dict]) -> dict:
    by_name = {field["field_name"]: field for field in fields}
    comparison = [f["field_name"] for f in fields
                  if f.get("form_name") == REPEATING_FORM and f["field_type"] not in ("calc", "descriptive")]
    if not comparison:
        raise SystemExit(f"The dictionary has no form {REPEATING_FORM!r}.")
    unknown = sorted((set(TOP_FIELDS) | set(RISK_FIELDS) | set(HINTS) | set(ALLOWED)) - set(by_name))
    if unknown:
        raise SystemExit("These fields are named in this script but are not in the dictionary: " + ", ".join(unknown))

    def props(names: list[str]) -> dict:
        out = {}
        for name in names:
            form = by_name[name]["form_name"]
            if form not in FORMS:
                raise SystemExit(f"{name}: its form {form!r} has no tag in FORMS.")
            out[name] = prop_for(by_name[name], FORMS[form])
        return out

    item_props = {**props(comparison), **COMPARISON_HELPERS}
    properties = {
        **props(TOP_FIELDS),
        REPEATING_FORM: {
            "type": "array",
            "description": "One entry per comparison of PET-negative with PET-positive patients that the paper "
                           "reports: per scan (interim or end of treatment), per population (whole cohort or a "
                           "subgroup) and per definition of a positive scan. The unadjusted and the adjusted HR, and "
                           "PFS and OS, of the same comparison go into the same entry. Empty when the paper reports "
                           "no such comparison.",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": item_props,
                "required": list(item_props),
            },
        },
        **props(RISK_FIELDS),
        **HELPERS_LAST,
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        # Read by the app's "REDCap import" download; not sent to the model. Each paper becomes a new
        # record, numbered from the first record ID given in the app, and each comparison an instance
        # of the repeating form. The confidence and its reason go into the Extraction log.
        "x-redcap": {
            "record_id_field": "record_id",
            "record_ids": "numbered",
            "exclude": [name for name in [*HELPERS_LAST, *COMPARISON_HELPERS] if name not in CONFIDENCE_FIELDS],
            "rename": CONFIDENCE_FIELDS,
            "date_fields": [],
            "repeating": {REPEATING_FORM: {"array": REPEATING_FORM}},
        },
        "properties": properties,
        "required": list(properties),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dictionary", type=Path)
    parser.add_argument("--out", type=Path, default=REPO / "config" / "schema_pet_meta_analysis.json")
    args = parser.parse_args()
    schema = build(load_dictionary(args.dictionary))
    args.out.write_text(json.dumps(schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    n_item = len(schema["properties"][REPEATING_FORM]["items"]["properties"])
    print(f"{args.out}: {len(schema['properties']) - 1} fields per paper and {n_item} per comparison", file=sys.stderr)


if __name__ == "__main__":
    main()
