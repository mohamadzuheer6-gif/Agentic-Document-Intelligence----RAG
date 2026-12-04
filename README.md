# Agentic Document Intelligence

<p>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white">
  <img alt="LangGraph" src="https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C">
  <img alt="FastAPI" src="https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white">
  <img alt="Next.js" src="https://img.shields.io/badge/UI-Next.js%2014-000000?logo=nextdotjs&logoColor=white">
</p>

An agentic RAG application for exploring and acting on information in uploaded documents. A FastAPI backend combines LangGraph workflows with hybrid search, while a Next.js console provides document, chat, approval, and evaluation views.

## Highlights

- **Agentic workflows:** LangGraph coordinates retrieval, planning, and bounded execution; intent routing selects operations such as ask, summarize, compare, action items, or drafting an external action.
- **Advanced RAG:** asynchronous ingestion for PDF, DOCX, TXT, and XLSX; chunking and embeddings; PostgreSQL pgvector and full-text retrieval; Reciprocal Rank Fusion (RRF); evidence building; and Cohere reranking when configured.
- **Persistent conversations:** PostgreSQL-backed chat threads and messages, with conversation history supplied to later turns.
- **Human approval before dispatch:** external-action drafts are saved for review. Dispatch requires approval and uses idempotency keys and an audit trail; external dispatch is disabled by default.
- **Cost-aware operation:** Redis-backed exact-match retrieval caching, cost logging, and configurable budget guards.
- **Evaluation and observability:** benchmark runs, sampled online-evaluation records, review/judge endpoints, diagnostics, and optional LangSmith tracing.
- **Full-stack developer experience:** FastAPI REST API, Next.js/React validation console, Docker Compose infrastructure, and a focused backend test suite.

## Architecture

```mermaid
flowchart LR
    U[Next.js console] --> API[FastAPI REST API]
    API --> ING[Async ingestion]
    ING --> PARSE[PDF / DOCX / TXT / XLSX parsing]
    PARSE --> CHUNK[Chunking and embeddings]
    CHUNK --> DB[(PostgreSQL + pgvector + full-text)]
    API --> GRAPH[LangGraph workflow]
    GRAPH --> ROUTE[Intent and operation routing]
    ROUTE --> RET[Hybrid retrieval]
    RET --> FUSE[ RRF fusion and reranking ]
    FUSE --> GEN[Generation with evidence]
    RET --> DB
    RET --> CACHE[(Redis cache)]
    GRAPH --> APPROVAL[Human approval gate]
    APPROVAL --> DISPATCH[Idempotent action dispatch]
    API --> EVAL[Evaluation and diagnostics]
```

### Request workflow

1. **Ingest:** upload a supported file. The API accepts it and schedules background parsing, chunking, and indexing. PDF pages with weak native text can use the optional Tesseract OCR fallback.
2. **Retrieve:** `/query` and `/chat` use dense pgvector search and PostgreSQL full-text search, fuse candidate rankings with RRF, then rerank with Cohere when available. Retrieval returns evidence and citations; if Cohere reranking is unavailable, the configured score-based fallback is used.
3. **Orchestrate:** chat classifies the request, then the LangGraph workflow retrieves context, plans, and executes a bounded sequence of internal steps.
4. **Review and act:** requests for external actions create approval drafts. An approved draft can be dispatched through the configured integration; unapproved dispatch is blocked.
5. **Observe:** APIs expose diagnostics and evaluation data. Cost and run information can be inspected in the console, and LangSmith tracing is optional.

## Tech stack

| Area | Technologies |
| --- | --- |
| Agent orchestration | LangGraph, intent routing, bounded plan/execute loop |
| API and processing | Python 3.12+, FastAPI, async SQLAlchemy, background ingestion |
| Retrieval | PostgreSQL, pgvector, PostgreSQL full-text search, RRF, Cohere reranking |
| Models and tracing | OpenAI-compatible generation and embeddings, optional LangSmith |
| Cache and state | Redis, PostgreSQL-backed documents, chat, approvals, and evaluation records |
| Web console | Next.js 14, React 18, TypeScript |
| Local infrastructure | Docker Compose, PostgreSQL 16 with pgvector, Redis 7 |
| Quality | pytest, async API tests, retrieval/orchestration/approval/evaluation test coverage |

## Getting started

### Prerequisites

- Python 3.12 or newer
- Docker with Docker Compose
- Node.js and npm to run the web console
- API credentials for the model providers you want to use; Cohere reranking and LangSmith tracing are optional
- Tesseract OCR installed locally only if you want OCR fallback for PDFs

### 1. Configure and start services

From the repository root, copy the environment template and start PostgreSQL and Redis:

**Windows PowerShell**

```powershell
Copy-Item .env.example .env
docker compose up -d
```

**macOS / Linux**

```bash
cp .env.example .env
docker compose up -d
```

Set the provider keys and other desired settings in `.env`. The template's PostgreSQL settings match the Compose host port (`5433`); external dispatch is disabled by default. Keep real credentials out of source control.

### 2. Install and run the backend

From the repository root:

```bash
python -m pip install -e "./backend[dev]"
```

Then start the API from `backend/`:

```bash
cd backend
python -m uvicorn app.main:app --reload
```

On Windows, the included PowerShell helper can also start the backend from the repository root:

```powershell
.\backend\scripts\dev.ps1
```

### 3. Run the web console

In another terminal:

**Windows PowerShell**

```powershell
cd frontend
$env:NEXT_PUBLIC_API_BASE = "http://127.0.0.1:8000"
npm.cmd install
npm.cmd run dev
```

**macOS / Linux**

```bash
cd frontend
export NEXT_PUBLIC_API_BASE=http://127.0.0.1:8000
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). The console includes document upload and status, persistent chat, approval review, dispatch, diagnostics, and evaluation views.

## API reference

The backend runs at `http://127.0.0.1:8000`. Interactive API documentation is available at [`/docs`](http://127.0.0.1:8000/docs) (Swagger UI) and [`/redoc`](http://127.0.0.1:8000/redoc).

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Health check |
| `POST /documents` | Upload a PDF, DOCX, TXT, or XLSX file for ingestion |
| `GET /documents` and `GET /documents/{document_id}` | List documents and check ingestion status |
| `POST /query` | Run a document query or operation |
| `POST /chat` | Run an agentic chat turn |
| `/chat/threads` | Create/list persisted threads and load thread messages |
| `/approvals` | Create and list approval requests |
| `/approvals/{approval_id}/approve` | Approve a draft action |
| `/approvals/{approval_id}/reject` | Reject a draft action |
| `/approvals/{approval_id}/dispatch` | Dispatch an approved action with an idempotency key |
| `/diagnostics` | Inspect diagnostics |
| `/evaluation` | Access benchmark, online-sample, and scoring operations |

See the OpenAPI docs for request schemas and the complete route list. External integrations and dispatch behavior depend on configuration and provider credentials.

## Testing

Run the backend tests with pytest:

```bash
cd backend
python -m pytest -q
```

On Windows, the repository also provides:

```powershell
.\backend\scripts\test.ps1
```

The suite covers ingestion, hybrid retrieval, orchestration and routing, persistent chat, approval/dispatch, caching and budget guards, and evaluation.

## Docker images

Docker Compose starts **PostgreSQL and Redis** for local development. The backend and frontend images can also be built separately:

```bash
docker build -f backend/Dockerfile .
docker build -t dia-frontend ./frontend
```

The backend reads configuration from the root `.env` file. Review provider credentials and dispatch settings before enabling any external action.
