# DataNex

DataNex is a local-first data intelligence workspace for retail, healthcare operations, and manufacturing. The repository contains a React frontend and FastAPI backend, plus a legacy Streamlit application for workflows that have not yet been migrated. User accounts, datasets, and chat conversations use a local SQLite database; keep that data private and out of Git.

## Run React + FastAPI locally

Requires Python 3.10 or newer and Node.js. In one terminal, install and start the API from the repository root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:DATANEX_DATA_DIR = (Join-Path (Get-Location) "data")
uvicorn datanex.api:app --host 127.0.0.1 --port 8002
```

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. The Vite development server proxies `/api` calls to FastAPI on port 8002. The legacy Streamlit application (`streamlit run app.py`) remains available for features not yet migrated to React.

### GitHub hosting

This repository is hosted on GitHub. GitHub Pages serves the React frontend; the FastAPI API and user database run separately. A Render Blueprint is provided in `render.yaml`; it uses a paid web service and a persistent disk so account data survives restarts. Review Render charges before creating the service. After deployment, set the GitHub Actions repository variable `VITE_API_BASE_URL` to the API URL ending in `/api`, then rerun **Deploy React frontend to GitHub Pages**. The API CORS origin is restricted to `https://balaji08953.github.io`.

### React + FastAPI workspace

The React application supports account registration and sign in through FastAPI, CSV/Excel upload, dataset listing/profile, Python-backed data quality and feature signals, a document workflow with live camera capture/OCR review/derived dataset import, and an industry-aware Chat Assistant. The assistant saves account-scoped conversations locally and uses deterministic Python calculations for supported data questions; no external LLM provider is configured. Account creation, sign in, and workspace features require a running API. The Streamlit app remains available for account recovery, related-file joins, EDA, cleaning, industry insights, ML Workspace, Predictions, reports and other modules while they are migrated and verified.

Start the API in a second terminal from the project root after activating `.venv`:

```powershell
$env:DATANEX_DATA_DIR = (Join-Path (Get-Location) "data")
$env:DATANEX_FRONTEND_ORIGINS = "http://127.0.0.1:5173,http://localhost:5173"
uvicorn datanex.api:app --host 127.0.0.1 --port 8002
```

Start the React app in another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. Vite proxies `/api` to FastAPI at `http://127.0.0.1:8002`; this keeps browser API calls same-origin. The API health route is `http://127.0.0.1:8002/api/health` and its interactive endpoint reference is at `http://127.0.0.1:8002/docs`. Both applications must use the same `DATANEX_DATA_DIR` to share local accounts and datasets. The API uses the existing SQLite database and adds API/chat tables without rebuilding existing account or dataset tables. The frontend API URL can be set in `frontend/.env.local` for deployments where a Vite development proxy is not used.

The React migration is not complete: account creation and password recovery still use Streamlit, several analytical workflows remain there, and SQLite remains the local database. Keep both services bound to loopback for local use; this is not a production deployment configuration.

DataNex stores accounts and dataset metadata in `data/datanex.sqlite3`, and original/cleaned files in `data/uploads/`. Keep `data/` private and back it up. Existing account records are retained; startup adds missing password-reset tables without recreating users. Upload limits default to 50 MB and 500,000 rows; configure with `DATANEX_MAX_FILE_MB` and `DATANEX_MAX_ROWS`.

Set `DATANEX_DATA_DIR` to choose another private local storage directory. A first account can be created from the Create Account screen. Copy `.env.example` values into your shell environment; the app does not automatically load `.env` files.

### Password recovery

Preferred provider is Resend. Set `RESEND_API_KEY`, `EMAIL_FROM`, and `APP_BASE_URL`. The sender/domain must be verified with Resend. SMTP is available with `SMTP_HOST`, `SMTP_PORT`, `SMTP_USERNAME`, `SMTP_PASSWORD`, `SMTP_FROM_EMAIL`, and `SMTP_USE_TLS`. Reset tokens are hashed in SQLite, expire in 30 minutes, and are rate-limited to three requests per address per hour. Production mode (`DATANEX_ENV=production`) requires an HTTPS `APP_BASE_URL` and an email provider and never displays reset tokens in the UI. Local development binds Streamlit to `127.0.0.1`; when mail is unavailable, the one-time reset link is displayed in the app. Set `DATANEX_SHOW_DEV_RESET_LINK=false` to disable this local fallback.

PowerShell local setup example (use your own Resend values; do not commit them):

```powershell
$env:RESEND_API_KEY = "re_your_key"
$env:EMAIL_FROM = "DataNex <no-reply@your-verified-domain.example>"
$env:APP_BASE_URL = "http://127.0.0.1:8501"
streamlit run app.py
```

For offline local testing, leave the provider unset; the one-time link is shown automatically when the app is bound to localhost. To exercise the email path, configure a verified Resend sender or working SMTP server and submit a reset request for a test inbox you control. The repository does not contain provider credentials, so live delivery has not been verified here.

Run `python scripts/benchmark.py` to record repeatable profiling and quality timings for generated 1k, 10k, and 100k-row datasets on the current machine. These are local microbenchmarks, not production capacity claims.

### Industry intelligence and documents

Business Insights and Industry Analytics calculate only supported Retail, Healthcare operations, and Manufacturing values. Suggested field meanings can be corrected under **Industry Analytics → Review or correct detected field meanings**. Ambiguous fields stay out of calculations until you confirm them. Results are historical descriptions; time-series forecasting and uncertainty intervals are not implemented.

For nontechnical users, the Business Mode prediction flow uses plain field labels, compares a numeric estimate with the dataset's middle recorded value, and explains how far off estimates were on a separate check. Classification shows how often the label matched checked examples and describes the risk of wrong or missed labels. Outcome units can be entered by the user; DataNex does not guess currencies.

To use multiple related tables, choose **Upload related files** from the workspace menu. Add 2–6 CSV/Excel files (up to 100 MB total), mark the main file, and select the matching field in each related file. DataNex previews match coverage and row counts before saving. Every source stays as its own original; the generated combined table becomes the active dataset for ML Workspace and Predictions. Repeated matches are off by default because they can multiply rows.

Document Intelligence supports receipt/invoice, administrative healthcare billing/resource, and manufacturing inspection/work-order scans. In React, choose **Document Intelligence** from the workspace menu, open the camera or upload an image/PDF, select its type, extract, then review and correct every value before approving and importing. Imports create a derived dataset version and retain provenance; the source file is preserved. Camera access requires browser permission and HTTPS or localhost; on mobile, **Upload from device** may open the device camera as a fallback. Only the captured still image is sent for OCR. Files are limited to 20 MB and PDFs to 20 pages. RapidOCR uses ONNX Runtime; first model initialization may download model files. See the [RapidOCR quickstart](https://github.com/RapidAI/RapidOCRDocs/blob/main/docs/quickstart.en.md) and [PyMuPDF page rendering guide](https://pymupdf.readthedocs.io/en/latest/recipes-images.html).

On Windows, OCR source documents and extracted fields are protected at rest with Windows DPAPI for the current local user. This does not encrypt ordinary dataset files or the whole SQLite database, and OCR documents cannot be decrypted under another Windows profile. Healthcare document processing is limited to administrative information. Do not upload clinical notes, diagnoses, treatment details, or patient identifiers.

Run `python scripts/benchmark_ocr.py` to measure a repeatable generated clean-receipt fixture. Its line-match rate is only for that synthetic image and is not a real-world OCR accuracy estimate. OCR runs synchronously in the Streamlit session with progress reporting; background processing and cancellation are not available.

## Current scope

Implemented analyses use actual uploaded data. Time-series forecasting, email verification, team administration, cloud storage, and production deployment integrations are not represented as completed functionality. Password reset email and account recovery are implemented when a provider is configured. Data quality scores are transparent heuristics, not calibrated probabilities. Cleaning and reviewed document imports create new versions and do not overwrite uploaded sources. See `FEATURE_GAP_REPORT.md` for measured checks and outstanding validation.
