# MacroOps AI

**A synthetic-data prototype for fulfillment and last-mile operations intelligence**

MacroOps AI is an academic research prototype that combines operational analytics, exception workflows, SOP retrieval, and Gemini-generated explanations in a React dashboard backed by a FastAPI service. It is designed to help operations roles explore a fixed synthetic snapshot and review evidence-grounded guidance.

The application is a prototype, not a live operational system. It does not use real customer, employee, rider, store, or production operations data.

<p align="center">
  <img src="docs/images/overview-1.png" alt="MacroOps AI Overview Dashboard, showcase image 1" width="49%">
  <img src="docs/images/overview-2.png" alt="MacroOps AI Overview Dashboard, showcase image 2" width="49%">
</p>
<p align="center"><sub>Overview Dashboard application showcase.</sub></p>

## Project status

The repository contains an implemented dashboard and backend prototype. Its current frontend includes the nine pages listed below, with API support for the corresponding analytics and workflows.

| Status | Scope |
|---|---|
| Implemented prototype | Overview, SLA Monitoring, SLA Risk Intelligence, Exceptions, Store Performance, Regional Intelligence, Operational Copilot, Frontline Assistant, and SOP AI Assistant |
| Future enhancements | Multilingual support, voice interaction, computer vision, and advanced multi-agent capabilities |

UAT completion and production readiness are not claimed here. The project period recorded in the existing project materials ended on November 30, 2026; the final academic status should be confirmed by the project team.

## Implemented application

### Frontend pages

1. **Overview** — operational KPI and summary dashboard.
2. **SLA Monitoring** — SLA and order monitoring views.
3. **SLA Risk Intelligence** — scored risk details and contributing evidence.
4. **Exceptions** — exception list and workflow actions, including assignment, approval, and resolution.
5. **Store Performance** — store-level operational comparisons and detail views.
6. **Regional Intelligence** — cross-store operational analysis.
7. **Operational Copilot** — scope-based operational evidence analysis and AI explanation.
8. **Frontline Assistant** — role- and context-based question submission.
9. **SOP AI Assistant** — question answering with SOP source references.

The UI is a single-page React application; navigation switches the active page in the application rather than using URL-based page routes. The page navigation is defined in [`frontend/src/App.jsx`](frontend/src/App.jsx).

### Backend API

The FastAPI application is implemented in [`src/backend/app/main.py`](src/backend/app/main.py). Its routes include:

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Service welcome response |
| `GET` | `/api/health` | Health check |
| `GET` | `/api/kpis` | Dashboard KPIs |
| `GET` | `/api/stores` | Store records |
| `GET` | `/api/sla/summary` | SLA summary |
| `GET` | `/api/sla/orders` | SLA-filterable order records |
| `GET` | `/api/sla/predictions` | Deterministic SLA risk scoring and evidence |
| `GET` | `/api/regional/cross-store` | Cross-store analysis |
| `POST` | `/api/copilot/analyze` | Deterministic Copilot evidence |
| `POST` | `/api/copilot/explain` | Copilot explanation using approved SOP retrieval |
| `POST` | `/api/frontline/ask` | Contextual Frontline Assistant response |
| `GET` | `/api/exceptions` | Filterable exception records |
| `GET` | `/api/exceptions/{exception_id}` | Exception details |
| `PATCH` | `/api/exceptions/{exception_id}/assign` | Assign an exception |
| `POST` | `/api/exceptions/{exception_id}/approval` | Record an approval decision |
| `POST` | `/api/exceptions/{exception_id}/resolve` | Resolve an exception |
| `GET` | `/api/sop/search` | Keyword-based search over approved SOP rows |
| `POST` | `/api/sop/ask` | Legacy Chroma-backed SOP retrieval and Gemini answer |

FastAPI’s interactive API documentation is available at `/docs` when the backend is running, for example [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## Architecture

```text
React + Vite browser application
              |
              | HTTP/JSON through Axios
              v
FastAPI application
   |          |               |
   |          |               +--> Gemini API for generated explanations/answers
   |          |
   |          +--> SQLite exception workflow state
   |
   +--> Tracked CSV snapshot and SOP retrieval resources
           |                         |
           |                         +--> Copilot/Frontline approved-SOP artifact
           +--> Legacy Chroma SOP index
```

- **Frontend:** React and Vite. Axios calls the API; Recharts renders charts; Lucide React provides icons; React Markdown renders assistant content.
- **Backend:** FastAPI and Uvicorn, with Pydantic request validation and pandas/NumPy-based data processing.
- **Operational data:** The backend loads the required CSV files from [`data/raw/`](data/raw). These are a fixed synthetic dataset, not a live event stream.
- **Exception workflow:** SQLite stores mutable exception assignment, approval, and resolution state. The local database is generated under the ignored `data/operational/` directory and seeded from the exception CSV at startup.
- **Language model:** Gemini is called through Google’s GenAI Python SDK. The application uses a configurable `GEMINI_MODEL`, defaulting to `gemini-3.5-flash-lite`.
- **Embeddings:** Both SOP retrieval systems use the Sentence Transformers model `sentence-transformers/all-MiniLM-L6-v2`; the Copilot path pins a specific model revision.

### Two distinct SOP retrieval paths

These retrieval systems are separate and should not be confused:

1. **Legacy SOP Assistant (`POST /api/sop/ask`)**
   - Builds and queries a persistent Chroma collection using [`src/backend/app/rag_engine.py`](src/backend/app/rag_engine.py).
   - Embeds approved SOP sections and user queries with Sentence Transformers, then uses Gemini to compose a cited answer.
   - The index is built by [`src/backend/build_sop_index.py`](src/backend/build_sop_index.py). Its default persistence directory is `data/operational/chroma_db`; `SOP_CHROMA_DIR` can override it.
   - The separate `GET /api/sop/search` endpoint is keyword/overlap scoring over the SOP CSV; it is not vector retrieval.

2. **Operational Copilot and Frontline Assistant explanation retrieval**
   - Uses the checked-in [`data/artifacts/approved_sop_index_v1.npz`](data/artifacts/approved_sop_index_v1.npz) vectors and [`data/artifacts/approved_sop_index_v1.json`](data/artifacts/approved_sop_index_v1.json) manifest. The loader validates them against the source SOP data.
   - Embeds the query with the pinned Sentence Transformers revision in [`src/backend/app/copilot_sop_retrieval.py`](src/backend/app/copilot_sop_retrieval.py). This path sets `local_files_only=True`, so that model revision must already be in the local Hugging Face cache.
   - Gemini returns structured explanation data that is checked against source evidence. The response contract retains a human-review requirement; generated guidance is not an executed operational action.

The checked-in Copilot index is a release artifact; it is not the legacy Chroma database. Rebuilding the legacy Chroma collection is a separate operation.

### SLA Risk Intelligence

SLA Risk Intelligence is **deterministic scoring, not a trained machine-learning prediction model**. The backend combines configured contributions from operational stages and exception evidence, clamps the score to a defined range, and assigns a risk band. Its thresholds and dataset are prototype assumptions and should not be represented as validated business rules.

## Data and limitations

All operational data is synthetic and intended for development, demonstration, and evaluation. See [`data/README.md`](data/README.md) and the [synthetic data specification and data dictionary](docs/data/MacroOps_AI_Synthetic_Data_Specification_Data_Dictionary.docx) for schemas, generation assumptions, relationships, and open business questions.

Important limitations:

- The application analyses a fixed snapshot of generated CSV data; it is not connected to a live operational system.
- SLA thresholds, exception rules, and risk contributions are prototype assumptions, not validated service policies.
- Inventory is a snapshot rather than a transaction history, and the synthetic rider availability data is hourly and store-level.
- SQLite exception changes are local runtime state. On Render Free, filesystem changes are ephemeral; do not rely on exception workflow updates surviving service restarts, sleep, or redeploy.
- Copilot/Frontline explanations require Gemini configuration and the pinned model revision in the Hugging Face cache. The legacy SOP Assistant additionally requires a populated Chroma index.
- Multilingual responses are not implemented in the current Frontline request/response flow.
- Authentication, UAT completion, and production operational readiness are not claimed.

## Technology stack

| Area | Technologies |
|---|---|
| Frontend | React, Vite, Axios, Recharts, Lucide React, React Markdown |
| Backend/API | Python 3.11.11, FastAPI, Uvicorn, Pydantic |
| Data and analytics | pandas, NumPy, CSV, SQLite |
| Retrieval and AI | ChromaDB, Sentence Transformers, Google GenAI SDK / Gemini |
| Testing | pytest, FastAPI TestClient, HTTPX; ESLint for frontend linting |

Dependency manifests are [`src/backend/requirements.txt`](src/backend/requirements.txt) and [`frontend/package.json`](frontend/package.json). Backend requirements are not version-pinned; the frontend has a `package-lock.json`.

## Repository structure

```text
MacroOps-AI/
├── .python-version
├── render.yaml
├── README.md
├── data/
│   ├── raw/                 # Tracked synthetic CSV inputs
│   ├── artifacts/           # Trusted Copilot SOP vector artifact + manifest
│   ├── generator/           # Synthetic data generation and validation code
│   └── validation/          # Dataset validation report and checksums
├── docs/
│   ├── analytics/
│   ├── data/
│   ├── images/              # Application screenshots
│   ├── presentations/
│   ├── product/
│   └── project_management/
├── frontend/
│   ├── src/App.jsx          # Main pages and shared application shell
│   ├── src/components/      # Copilot, Frontline, Regional, SLA Risk pages
│   ├── src/api.js           # Axios API client
│   └── package.json
├── src/backend/
│   ├── app/                 # FastAPI routes and application services
│   ├── build_sop_index.py   # Legacy Chroma index builder
│   ├── build_copilot_sop_artifact.py
│   └── requirements.txt
└── tests/backend/           # Backend pytest suite
```

`data/operational/` is generated local state and is Git-ignored; it is not included in the tracked structure above.

## Local setup (Windows PowerShell)

### Prerequisites

- Python 3.11 (the repository pins 3.11.11 for Render).
- Node.js and npm for the Vite frontend.
- A Gemini API key for Gemini-backed features.

### Backend

Run these commands from the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r src\backend\requirements.txt

# Supply your own key in this PowerShell session; do not commit it.
$env:GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"

# Optional model override; the application default is gemini-3.5-flash-lite.
# $env:GEMINI_MODEL = "YOUR_SUPPORTED_GEMINI_MODEL"

python -m uvicorn src.backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

If PowerShell blocks virtual-environment activation, use `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process` in that terminal, then activate the environment.

The local CORS defaults permit `http://localhost:5173` and `http://127.0.0.1:5173`. For another frontend origin, set `ALLOWED_ORIGINS` to a comma-separated list of explicit origins; wildcard origins are rejected.

#### Optional model-cache preparation

The Copilot/Frontline retrieval path requires the pinned model revision to be present locally. The legacy loader uses the model’s default revision. To cache both revisions in the active environment:

```powershell
python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2'); S('sentence-transformers/all-MiniLM-L6-v2', revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41')"
```

The Hugging Face library uses its normal cache unless `HF_HOME` is set.

#### Optional legacy Chroma index

`POST /api/sop/ask` requires a populated legacy Chroma index. To build an isolated local index without targeting the default `data\operational\chroma_db` directory, set a separate path before running the builder:

```powershell
$env:SOP_CHROMA_DIR = Join-Path $PWD "data\operational\chroma_db_dev"
python -m src.backend.build_sop_index
```

The builder creates or replaces records in the configured collection. Choose the path deliberately; do not point it at a database you need to preserve.

### Frontend

Open a second PowerShell terminal at the repository root:

```powershell
Set-Location .\frontend
npm ci
npm run dev
```

Vite runs at `http://localhost:5173` by default. The API client defaults to `http://127.0.0.1:8000`; set `VITE_API_BASE_URL` before starting/building the frontend only if the backend is at a different URL.

## Testing and quality checks

The backend pytest suite is under `tests/backend/`. The previously verified result for the full backend suite is **266 passed** with:

```powershell
python -m pytest tests\backend -q
```

That result is from an earlier test run; tests were not run as part of this README update. To run one backend test module:

```powershell
python -m pytest tests\backend\test_frontline_assistant_api.py -q
```

Frontend checks, run from `frontend\`, are:

```powershell
npm run lint
npm run build
```

There is no frontend test script or frontend automated test suite currently defined. `src/backend/test_gemini.py` and `src/backend/test_rag.py` are standalone integration scripts that can call external services and, for RAG, access local Chroma state; they are not part of the recommended `tests\backend` suite.

## Environment variables

Use names and placeholder values only in documentation. Keep real credentials out of Git.

| Variable | Required? | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | Required for Gemini-backed responses | Gemini API credential. Configure locally in the shell or a private local environment file; configure as a secret in Render. |
| `GEMINI_MODEL` | Optional | Gemini model override; application default is `gemini-3.5-flash-lite`. |
| `COPILOT_GEMINI_TIMEOUT_MS` | Optional | Positive timeout in milliseconds for Copilot/Frontline Gemini requests; default 15000, maximum 30000. |
| `ALLOWED_ORIGINS` | Optional locally; required for a non-local browser frontend | Comma-separated explicit browser origins. Localhost origins are built in; wildcard origins are rejected. |
| `SOP_CHROMA_DIR` | Optional | Legacy Chroma persistence path. Unset locally, the application uses `data/operational/chroma_db`. |
| `HF_HOME` | Optional locally; configured by Render | Hugging Face cache root used for the Sentence Transformers models. |
| `VITE_API_BASE_URL` | Optional locally; set for a deployed frontend | Backend base URL embedded by Vite. Local fallback: `http://127.0.0.1:8000`. |
| `PORT` | Supplied by Render | Port used by the Render web service start command. |

The root `.env` file is Git-ignored and is not included in the repository. No secret values belong in this README.

## Deployment status

The repository includes [`render.yaml`](render.yaml), a deployment configuration file containing service settings for one Python Free Web Service, and [`.python-version`](.python-version), which pins Python. The configuration specifies the build and start commands, Hugging Face model cache, deployment-specific Chroma index path, and Gemini secret environment variable. It is intended for Render's normal Web Service workflow.

An attempted Render Free deployment **failed because the backend exceeded the instance's 512 MiB memory limit**. Render Free is not a successfully working deployment for this application. No public backend or frontend URL is documented.

Before attempting another deployment:

1. Set `GEMINI_API_KEY` as a secret environment variable in Render.
2. Configure `ALLOWED_ORIGINS` with the eventual frontend origin; the current backend defaults are localhost-only.
3. Set `VITE_API_BASE_URL` in the frontend hosting environment to the Render API URL.
4. Accept that the Free web service filesystem is ephemeral and exception workflow changes do not provide durable persistence.

The Render Free filesystem may lose runtime state on restart, sleep, or redeploy, and the attempted deployment's memory failure remains unresolved. The current repository does not configure a persistent database for exception workflow state.

## Existing project documentation

- [Product Requirements Document](docs/product/MacroOps_AI_PRD.docx)
- [Synthetic Data Specification and Data Dictionary](docs/data/MacroOps_AI_Synthetic_Data_Specification_Data_Dictionary.docx)
- [Dataset guide and assumptions](data/README.md)
- [Dataset validation report](data/validation/validation_report.txt)
- [Dataset checksums](data/validation/checksums_sha256.txt)
- [KPI/EDA baseline report](docs/analytics/MacroOps_AI_Synthetic_Data_KPI_EDA_Baseline_Report.docx)
- [KPI/EDA baseline workbook](docs/analytics/MacroOps_AI_KPI_EDA_Baseline.xlsx)
- [Full KPI/EDA analysis workbook](docs/analytics/MacroOps_AI_Synthetic_Data_KPI_EDA_Full_Analysis.xlsx)
- [Product backlog](docs/project_management/MacroOps_AI_Product_Backlog.xlsx)
- [RACI matrix](docs/project_management/MacroOps_AI_RACI_Matrix.xlsx)
- [Risk and dependency register](docs/project_management/MacroOps_AI_Risk_Dependency_Register.xlsx)
- [Timeline and sprint plan](docs/project_management/MacroOps_AI_Timeline_Sprint_Plan.xlsx)
- [15-day milestone presentation](docs/presentations/MacroOps_AI_15Day_Milestone.pptx)
- [Milestone 2 review presentation](docs/presentations/MacroOps_AI_Milestone2_Review_Final.pptx)

## Application Screenshots

The following screenshots show the implemented application pages.

### Overview Dashboard

See the Overview Dashboard showcase near the top of this README.

### SLA Monitoring

<p align="center">
  <img src="docs/images/sla-monitoring-1.png" alt="SLA Monitoring page, screenshot 1" width="760">
</p>
<p align="center"><sub>SLA Monitoring - view 1.</sub></p>

<p align="center">
  <img src="docs/images/sla-monitoring-2.png" alt="SLA Monitoring page, screenshot 2" width="760">
</p>
<p align="center"><sub>SLA Monitoring - view 2.</sub></p>

### SLA Risk Intelligence

<p align="center">
  <img src="docs/images/sla-risk-intelligence.png" alt="SLA Risk Intelligence page" width="760">
</p>
<p align="center"><sub>SLA Risk Intelligence page.</sub></p>

### Exceptions Management

<p align="center">
  <img src="docs/images/exception-management.png" alt="Exceptions Management page" width="760">
</p>
<p align="center"><sub>Exceptions Management page.</sub></p>

### Store Performance

<p align="center">
  <img src="docs/images/store-performance.png" alt="Store Performance page" width="760">
</p>
<p align="center"><sub>Store Performance page.</sub></p>

### Regional Intelligence

<p align="center">
  <img src="docs/images/regional-intelligence-1.png" alt="Regional Intelligence page, screenshot 1" width="760">
</p>
<p align="center"><sub>Regional Intelligence - view 1.</sub></p>

<p align="center">
  <img src="docs/images/regional-intelligence-2.png" alt="Regional Intelligence page, screenshot 2" width="760">
</p>
<p align="center"><sub>Regional Intelligence - view 2.</sub></p>

### Operational Copilot

<p align="center">
  <img src="docs/images/operational-copilot-1.png" alt="Operational Copilot page" width="760">
</p>
<p align="center"><sub>Operational Copilot page.</sub></p>

### Frontline Assistant

<p align="center">
  <img src="docs/images/frontline-asst-1.png" alt="Frontline Assistant page, screenshot 1" width="760">
</p>
<p align="center"><sub>Frontline Assistant - view 1.</sub></p>

<p align="center">
  <img src="docs/images/frontline-asst-2.png" alt="Frontline Assistant page, screenshot 2" width="760">
</p>
<p align="center"><sub>Frontline Assistant - view 2.</sub></p>

### SOP AI Assistant

<p align="center">
  <img src="docs/images/sop-ai-asst-1.png" alt="SOP AI Assistant page, screenshot 1" width="760">
</p>
<p align="center"><sub>SOP AI Assistant - view 1.</sub></p>

<p align="center">
  <img src="docs/images/sop-ai-asst-2.png" alt="SOP AI Assistant page, screenshot 2" width="760">
</p>
<p align="center"><sub>SOP AI Assistant - view 2.</sub></p>

<p align="center">
  <img src="docs/images/sop-ai-asst-3.png" alt="SOP AI Assistant page, screenshot 3" width="760">
</p>
<p align="center"><sub>SOP AI Assistant - view 3.</sub></p>
