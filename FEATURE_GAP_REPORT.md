# DataNex industry intelligence and OCR status

Updated: 2026-12-05. This records implemented scope and measured local checks; it is not a production-readiness claim.

## Implemented in this pass

- Added a shared Retail, Healthcare, and Manufacturing concept catalog with conservative field-name matching and editable per-dataset mappings. Ambiguous matches are excluded from calculations until a user confirms them.
- Reworked Business Mode model setup and predictions for owners: plain input labels, optional outcome units instead of guessed currency, a comparison with the file's middle value for numeric estimates, an understandable summary of past-check misses, and category match rates with plain-language explanations of wrong and missed labels. Algorithm and raw evaluation details remain in Technical Mode.
- Replaced the landing-page orbital glyphs and icon cards with plain-language copy, a more colorful hero, and distinct product/industry cards.
- Added **Upload related files**: group 2–6 CSV/Excel tables, choose explicit join fields, preview match coverage/row counts, opt in to repeated matches, preserve source files, and save a combined active dataset for ML and Predictions. Existing databases receive an additive collection-ID migration.
- Added measured operational KPIs for supported inputs: retail revenue, gross profit/margin and limited stock cover; healthcare dated visit volume, waiting distributions, bed occupancy, attendance and administrative payment status; manufacturing output vs target, reject/defect share, downtime, and energy intensity. Missing inputs are called out; no future values are fabricated.
- Added a Document Intelligence page for supported receipts, supplier invoices, administrative healthcare forms, manufacturing inspection sheets, and work orders. The workflow validates size/type, previews the source, extracts text with OCR confidence and page positions, allows field correction, checks required values and duplicates, then imports only after user review as a new dataset version.
- Added PDF page rendering, OCR progress, retry for failed extractions, encrypted Windows DPAPI storage for OCR source documents and extracted text, lightweight document-history queries, and additive SQLite tables. Uploaded source datasets remain unchanged during document import.
- Added synthetic industry/OCR tests and a repeatable clean-image OCR fixture benchmark.

## Measured checks on this workspace

- `python -m unittest discover -s tests -v`: 25 tests passed, including join cardinality/type/row-cap checks, legacy database migration, business explanations, OCR parsing/PDF, and document encryption.
- `python smoke_check.py`: landing page copy/color classes, grouped navigation including related-file entry, business insight, ML evaluation/prediction explanations, password reset, and Document Intelligence navigation passed.
- Local microbenchmark on Windows 11 / Python 3.12.13: a 100,000-row, four-column profile used 4.43 MiB; profile 0.0199s, column profile 0.0445s, quality 0.0261s, issue scan 0.0459s. A generated 100,000-row one-to-one join completed in 0.0368s and the combined frame used 2.29 MiB. This does not measure full Streamlit latency or concurrent use.
- Generated 9-line clean receipt OCR fixture: 9/9 exact expected lines (1.00 fixture line-match rate), 2.239s end-to-end, 0.670s reported OCR engine time, one page. This synthetic result is not representative of real documents.

## Remaining limits

- Time-series forecasting with chronological holdout, uncertainty intervals, and forecast diagnostics is not implemented. Prediction readiness must not be described as forecasting.
- OCR has only been measured on a clean synthetic receipt. Real scans, mixed layouts, handwriting, and field-level accuracy require a representative test set before relying on extraction.
- OCR files and extracted metadata use Windows DPAPI tied to the local Windows user. There is no cross-device key recovery or non-Windows encryption backend in this build. Do not upload clinical notes, diagnoses, treatment details, or patient identifiers; the Healthcare OCR schemas are administrative only.
- Dataset uploads continue to use the existing local storage behavior; this pass does not encrypt all dataset files or SQLite content.
- OCR runs in the Streamlit request with page progress and a 20-page limit; it does not have a background job queue or cancellation control.
- Startup latency, end-to-end page-navigation latency, model training duration, database latency under load, peak memory during OCR, concurrent-user behavior, and representative real-world OCR accuracy have not been benchmarked.

## Validation constraints

- KPIs are computed only from mapped fields; numbers are not converted to financial benefits without matching inputs and units.
- Healthcare reporting stays operational/administrative and does not make clinical recommendations.
- Manufacturing associations do not prove equipment failure or causation.
- Original dataset files and stored documents are retained. Document imports create a child dataset version when a same-industry dataset is active, or a new root dataset otherwise.
