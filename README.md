# medical_report_information_extractor

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23024522.svg)](https://doi.org/10.5281/zenodo.23024522)

Separate Streamlit project that replicates the core application approach described in:

`Leveraging large language models for structured information extraction from pathology reports`

This project does not modify `copression_pdf` or the earlier pathology app.

## What it replicates

- plaintext pathology reports as input
- PDF reports as input
- OpenAI-compatible API endpoint configuration
- model discovery through the `models` endpoint
- task behavior controlled by external configuration files
- JSON Schema-driven structured extraction

## Model providers

Pick a provider in the sidebar:

- **OpenAI (ChatGPT)** — the official OpenAI API (`https://api.openai.com/v1`).
- **Anthropic (Claude)** — the native Claude API via the `anthropic` SDK. Defaults
  to `claude-opus-5-5`, which always thinks before it answers (billed as output).
  Requires an output token cap (set in the sidebar, up to 128,000); the
  `temperature` and `Use JSON mode` controls do not apply to this backend. For the
  newest models (Opus 5.5, Opus 5, Sonnet 5.5, Fable) the app asks for Anthropic's
  server-side fallback: a request their safety classifiers decline is answered by
  another Claude model in the same call.
- **Local — Ollama** — a local [Ollama](https://ollama.com) server
  (`http://localhost:11434/v1`). No API key needed.
- **Local — LM Studio** — a local LM Studio server (`http://localhost:1234/v1`).
  The app loads the model itself before a run (context length sized to the
  documents, whole model on the GPU, unload after idle), so the sidebar
  settings override LM Studio's own; see `DEPLOYMENT.md`.
- **Custom (OpenAI-compatible)** — any other OpenAI-compatible server, e.g.
  vLLM or llama.cpp. Fill in the base URL.

Local and custom OpenAI-compatible servers use the same code path as OpenAI;
only the base URL changes. Switching providers pre-fills a sensible base URL and
default model, both of which remain editable.

## Patient data: local processing only

For registry work and any real patient documents, use only the local providers
(**Ollama**, **LM Studio**, or a self-hosted OpenAI-compatible server such as vLLM
or llama.cpp) together with on-device OCR. In this setup, report text, OCR and
model inference all stay on the hospital computer; nothing is sent to a
third-party or cloud service. The OpenAI and Anthropic options are intended only
for synthetic or already public test documents.

## PDF handling

- Word-generated or other born-digital PDFs can be processed with native PDF text extraction.
- Scanned PDFs can be processed through OCR fallback using `ocrmypdf` and `tesseract`.
- You can choose among:
  - native text only
  - auto mode: native text first, OCR fallback when little or no text is found
  - force OCR on all PDFs
- With the Anthropic provider, **Send the PDF itself to Claude** (sidebar, "PDF
  Input") sends each uploaded PDF to the model as a file instead of as extracted
  text. Claude then reads every page as text and as an image, so the layout of
  tables and the numbers and labels inside figures reach it; a scan needs no OCR.
  The text preparation is not run for these files (their native text is kept for
  the Results panel and the `*.source.txt` in the ZIP, and the "Text mode" column
  shows `pdf-file`). Each file is sent whole, in one call: "Split files with
  multiple reports", "Read long documents in parts" and "Analyse before filling
  the fields" do not apply to it. A PDF of more than 600 pages or 22 MB, or one
  with a password, goes as text instead, and so does a file the model rejects
  (a 200k-context model such as Haiku 4.5 takes at most 100 pages);
  the result carries a note in both cases. It uses more tokens than text: every
  page is billed as text and as an image. Like every cloud option, it is meant
  for public documents such as published papers, not for patient documents.
- **Save OCR text as reusable JSON** writes the text of every PDF that was OCR'd
  or transcribed by a vision model to `ocr_cache/` (a PDF read from its own text
  is not saved). With **Reuse saved OCR text automatically** (on by default) a
  later run takes a PDF's Surya, Apple Vision or Tesseract text from there instead
  of OCR'ing it again, when it is the same file read with the same OCR settings
  (the same Surya version and DPI, or the same OCR languages). Texts saved before
  these settings were recorded are reused only if the installed Surya made them. A
  vision model's transcription is reused only when you upload it in "Reuse saved
  OCR (.json)".

## What it does not replicate

- the paper's original OCR + layout reconstruction pipeline
- de-identification pipeline
- gold-standard evaluation workflow from the paper

This app assumes you already have de-identified reports, whether as plaintext files or PDFs.

## Roadmap

- **Local de-identification** of reports before extraction, running on-premises
  like the rest of the pipeline, with a target recall of ≥99% for personal
  identifiers.
- **Discharge summaries to pre-fill registry registration forms** for data-manager
  verification. A first schema and instructions preset are included
  (`config/schema_discharge.json`, `config/instructions/discharge_summary.txt`);
  the fields follow the lymphoma registry REDCap variable names.
- **Better accuracy on scanned documents**, where extraction from poor scans is
  currently the main source of error.
- **Multicenter validation** against manual double abstraction in lymphoma
  registries in Ukraine, Moldova, Kazakhstan and Romania.

## Project files

- `app.py`: Streamlit UI
- `presets.py`: the built-in schema presets: their labels, instructions, the
  kind of document each reads, and the options it needs
- `config/instructions.txt`: sample zero-shot extraction instructions
- `config/schema.json`: sample extraction schema
- `config/schema_discharge.json` and `config/instructions/discharge_summary.txt`:
  discharge-summary preset mapped to lymphoma registry REDCap fields
- `config/schema_timeline.json` and `config/instructions/clinical_timeline.txt`:
  clinical-timeline preset for Ukrainian discharge summaries, laboratory, CT,
  PET-CT and pathology reports. Each dated event becomes one free-text entry
  and the app sorts the entries by date. Choosing it turns off "Pre-screen and
  skip non-pathology documents", which would skip everything except
  immunohistochemistry reports.
- `config/schema_lupia.json` and `config/instructions/lupia.txt`: preset for the
  LUPIAE study, made for a patient's whole record (OCR text of up to about 150
  pages, out of date order, with discharge summaries that retell the same
  history and pages that are copies of others). It covers sex, diagnosis with
  FLIPI, blood values and staging at diagnosis and at relapse, treatment with
  response, and follow-up, with every date those forms hold (88 variables).
  Before the fields the model writes `documents` (an index of the record that
  marks copies) and `timeline` (each event once, with every page that mentions
  it); after them `field_sources` (the pages and the words each value was read
  from). None of these three is imported. A whole record stays whole: choosing
  the preset turns off "Split files with multiple reports" and "Pre-screen and
  skip non-pathology documents" and turns on "Analyse before filling the
  fields". The schema keys
  are the study's REDCap variables and the values are REDCap's raw codes, so
  after a run the app offers **Download REDCap import (.csv)** for REDCap's
  Data Import Tool: one row per record ID, plus one row per follow-up entry,
  which REDCap adds as a new instance of the repeating Follow Up form. Rows
  with low confidence or a failed schema check, incomplete dates, and fields on
  which two documents of one record disagree are left out and listed. The
  schema is generated from the project's data dictionary with
  `scripts/build_lupia_schema.py`; rerun it when the dictionary changes.
- `config/schema_meta_analysis.json` and `config/instructions/meta_analysis.txt`:
  preset for reading published papers for a systematic review and
  meta-analysis. Per paper it returns the citation and the description of the
  study, the study characteristics the review asks for, and one entry per
  numerical result: group sizes, events, means and standard deviations, the
  effect estimate with its confidence interval and P value, where in the paper
  the numbers are, and a quote. The instructions start with six `REVIEW
  PROTOCOL` lines (question, participants, the two groups, outcomes,
  characteristics): edit them for your review and save the text as a new
  preset on the Instructions manager page. Left as they are, the main
  comparison and the primary outcome of each paper are extracted. A paper is
  not a patient document, so choosing the preset turns off "Split files with
  multiple reports", "Read long documents in parts", "Analyse before filling the
  fields" and "Pre-screen and skip non-pathology documents", and sets "Native
  text only" (choose an OCR mode for a scanned paper). With the Anthropic
  provider keep "Max output tokens" at 32000 or more (up to 128000; Claude is called with streaming,
  so long answers do not time out), and tick "Send the PDF itself to Claude" so that tables and
  figures are read as printed. `results` is a list, so `results.csv` holds it as one JSON
  cell per paper; `meta_extract_flexible.py` of the meta-analysis toolkit
  reads the results ZIP, checks every number against the text of the paper
  and builds the table to pool.
- `config/schema_pet_meta_analysis.json` and
  `config/instructions/pet_meta_analysis.txt`: preset for the meta-analysis of
  interim and end-of-treatment PET in mature T- and NK-cell lymphomas. Per
  paper it returns the study description and one entry per comparison of
  PET-negative with PET-positive patients (scan, population, criterion, PFS
  and OS hazard ratios, events, rates, 2x2 counts, source and quote). The keys
  are the variables of the review's REDCap registry ("Meta analysis pet") and
  the values its raw codes, so after a run the app offers **Download REDCap
  import (.csv)**: each paper becomes a new record, numbered from the "First
  record ID" given above the button, and each comparison an instance of the
  repeating Scan Comparison form. The model's confidence and its reason go
  into the record's Extraction log (`ai_conf`, `ai_conf_reason`). The schema
  is generated from the registry's data dictionary with
  `scripts/build_pet_meta_schema.py`. Choosing it sets the same options as the
  meta-analysis preset.
- Choosing a built-in schema preset also selects its instructions and sets five
  options (pre-screen, splitting, long documents, the analysis step and the PDF
  mode) to what it needs, whichever preset was chosen before: the two paper
  presets set "Native text only", every other one the default PDF mode. The list
  is in `presets.py`, and a note under the dropdown says what was changed.
  Instructions you have edited are kept. The extraction
  prompt names the kind of document each preset reads (a published paper, a
  patient record, ...); the pathology presets keep "pathology report".
- The **REDCap import** column of the results table says which record each
  document becomes, or why it is left out of the import file. Documents with
  low confidence are left out unless "Include extractions with low confidence
  in the REDCap import" is ticked.
- Long documents: with **Read long documents in parts** on (the default), a
  document longer than about 200,000 tokens (roughly 150 pages) is not sent to
  the model whole. It is
  read a few pages at a time into a dated timeline, each date is checked
  against the text, repeats of the same event are folded together, and the
  fields are then filled from that timeline in two calls: a written analysis,
  where the model reasons, and the schema-constrained answer. The timeline and
  the analysis are shown with the result and saved in the results ZIP as
  `<file>.source.txt`. **Analyse before filling the fields** applies the same
  two calls to short documents.
- `scripts/check_*.py`: headless checks of the app with fake model clients (no
  model, network or OCR, and `ocr_cache/` untouched); run one with
  `.venv-surya/bin/python -B scripts/<name>.py`
- `CITATION.cff` and `.zenodo.json`: citation metadata

## Run

> **Deploying on a laptop (macOS or Windows)?** See **[DEPLOYMENT.md](DEPLOYMENT.md)** for
> the complete setup (Python 3.12 `.venv-surya`, on-device Surya OCR, LM Studio / Ollama).
> Once set up, launch with **`./run.sh`** (macOS) or **`.\run.ps1`** (Windows) — these use
> the project venv, which a bare `streamlit run` can miss.

```bash
cd medical_report_information_extractor
streamlit run app.py
```

If `streamlit` is not on your shell `PATH`, use the Python interpreter from your existing virtualenv:

```bash
/path/to/your/venv/bin/python -m streamlit run app.py
```

## Usage

1. Enter an OpenAI-compatible API base URL and API key.
2. Fetch models or type a model name manually.
3. Keep the sample instructions/schema or replace them with your own files.
4. Paste a plaintext report or upload one or more `.txt` and/or `.pdf` files.
5. Run extraction and download the CSV file and ZIP bundle of outputs.

## Notes

- The app validates the model output against the supplied JSON Schema and reports mismatches.
- Some OpenAI-compatible servers do not support JSON mode. Disable `Use JSON mode` if needed.
- PDF OCR support requires the local `ocrmypdf` and `tesseract` commands.
- CSV export includes `source_file_name`, `extraction_status`, and the schema keys as column headers, one row per successfully extracted report. `extraction_status` is `valid`, `schema-warning`, `truncated`, or `needs-review` — or `not_report` / `flow_citometry` for documents the pre-screen skipped, whose fields are left blank.
- "Download for Excel" gives the same CSV with a UTF-8 byte-order mark so Excel shows accented and Cyrillic text correctly; the plain `results.csv` stays BOM-free for R / pandas.
- **Split files with multiple reports** asks the model only for the line where each report starts and cuts the file there, so every part is the file's own text, and a file with one report costs a few output tokens instead of a copy of the whole file.
- With **Pre-screen** on, every document is screened before the first extraction, and the extractions then follow one another. LM Studio keeps the instructions and the schema it has read either way; a server that keeps only its last prompt (llama.cpp with one slot) reads them once instead of once per document.
- A run that is stopped keeps the reports it finished. Run it again to do the rest: while the app keeps running, a report whose text comes out the same is not sent to the model again, but the PDFs are prepared again (OCR runs again unless its text was saved, and the vision modes transcribe every page again). The Results panel shows the details of 25 reports at a time, and its files are built when you click a download button.
- The **Evaluation** page compares results with hand-labelled JSONs. Besides accuracy it gives, per field, the gold values found (recall), the model's values that are right (precision), and the counts of wrong, missed and invented values: a field that is empty in both files counts as correct for accuracy, so on mostly empty schemas accuracy alone looks better than the extraction is.
- The ZIP output includes the prepared plaintext source used for each report as `*.source.txt`.

## Citation

If you use this software, please cite it using the metadata in
[`CITATION.cff`](CITATION.cff) (GitHub shows it under "Cite this repository").
Released versions are archived on Zenodo: [doi.org/10.5281/zenodo.23024522](https://doi.org/10.5281/zenodo.23024522)
(this DOI always resolves to the latest version).

## License

MIT — see [LICENSE](LICENSE).
