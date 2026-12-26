"""FastAPI Backend for Autonomous Learning Agent.

Serves:
  - REST API connected to the real LangGraph workflows in `deep_research_from_scratch`
  - Auto-generated OpenAPI docs at /docs
  - Responsive Blue & White web application at /
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

# Ensure src/ is importable even if launched directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.llm_service import _sanitize_error, get_status_summary, save_settings, test_connections
from app.workflow_engine import (
    advance_checkpoint,
    delete_session,
    evaluate_feynman_explanation,
    generate_final_assessment,
    generate_learning_report,
    get_session,
    list_saved_reports,
    list_sessions,
    read_saved_report,
    run_quick_scope_check,
    start_learning_session,
    submit_checkpoint_answers,
    submit_final_assessment,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Autonomous Learning Agent API",
    description=(
        "Batch-13: Designing an Autonomous Learning Agent with Checkpoint Verification "
        "and Feynman Pedagogy — powered by the existing LangGraph & LangChain implementation."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static assets
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ============================================================
# Request Models
# ============================================================

class SettingsPayload(BaseModel):
    provider: Optional[str] = None
    model: Optional[str] = None
    groq_api_key: Optional[str] = None
    tavily_api_key: Optional[str] = None
    google_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None


class StartLearningPayload(BaseModel):
    topic: str = Field(..., min_length=2, max_length=200)
    depth: str = Field(default="Comprehensive")


class FromReportPayload(BaseModel):
    filename: str
    depth: str = Field(default="Comprehensive")


class QuickScopePayload(BaseModel):
    topic: str = Field(..., min_length=2, max_length=200)


class CheckpointSubmitPayload(BaseModel):
    answers: list[str]


class FeynmanEvaluatePayload(BaseModel):
    concept: str = Field(..., min_length=2, max_length=200)
    explanation: str = Field(..., min_length=5, max_length=4000)


class AssessmentGeneratePayload(BaseModel):
    regenerate: bool = False


class AssessmentSubmitPayload(BaseModel):
    mcq_answers: dict[str, int] = Field(default_factory=dict)
    short_answers: dict[str, str] = Field(default_factory=dict)
    practical_answer: str = Field(default="")


# ============================================================
# Error Helper
# ============================================================

def _handle_error(exc: Exception) -> HTTPException:
    msg = _sanitize_error(str(exc))
    if isinstance(exc, FileNotFoundError):
        return HTTPException(status_code=404, detail=msg)
    if isinstance(exc, (ValueError, IndexError)):
        return HTTPException(status_code=400, detail=msg)
    if isinstance(exc, RuntimeError):
        return HTTPException(status_code=400, detail=msg)
    if "401" in msg or "invalid_api_key" in msg.lower() or "api key" in msg.lower():
        return HTTPException(status_code=401, detail=f"Authentication error: {msg}")
    if "429" in msg or "rate_limit" in msg.lower() or "rate limit" in msg.lower():
        return HTTPException(status_code=429, detail=f"Rate limit hit from LLM provider: {msg}")
    return HTTPException(status_code=500, detail=msg)


# ============================================================
# Routes
# ============================================================

@app.get("/", include_in_schema=False)
def serve_index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return PlainTextResponse("Frontend not found. Please check app/static/index.html.", status_code=404)
    return FileResponse(str(index_file))


@app.get("/api/health")
def health_check():
    status = get_status_summary()
    return {
        "status": "ok",
        "app": "Autonomous Learning Agent",
        "python": sys.version.split()[0],
        "llm_configured": status["llm_configured"],
        "tavily_configured": status["tavily_configured"],
        "active_provider": status["active_provider"],
        "active_model": status["active_model"],
        "research_mode": status["research_mode"],
        "saved_reports_count": len(list_saved_reports()),
        "sessions_count": len(list_sessions()),
        "original_graphs": [
            "scope_research",
            "research_agent",
            "research_agent_mcp",
            "supervisor_agent",
            "research_agent_supervisor",
            "research_agent_full",
            "deep_researcher",
            "learning_agent",
        ],
    }


@app.get("/api/settings")
def api_get_settings():
    return get_status_summary()


@app.post("/api/settings")
def api_save_settings(payload: SettingsPayload):
    try:
        return save_settings(
            provider=payload.provider,
            model=payload.model,
            groq_api_key=payload.groq_api_key,
            tavily_api_key=payload.tavily_api_key,
            google_api_key=payload.google_api_key,
            openai_api_key=payload.openai_api_key,
        )
    except Exception as exc:
        raise _handle_error(exc)


@app.post("/api/settings/test")
def api_test_settings():
    try:
        return test_connections()
    except Exception as exc:
        raise _handle_error(exc)


@app.get("/api/reports")
def api_list_reports():
    return {"reports": list_saved_reports()}


@app.get("/api/reports/{filename}")
def api_read_report(filename: str):
    try:
        return read_saved_report(filename)
    except Exception as exc:
        raise _handle_error(exc)


@app.get("/api/sessions")
def api_list_sessions():
    return {"sessions": list_sessions()}


@app.get("/api/sessions/{session_id}")
def api_get_session(session_id: str):
    try:
        return get_session(session_id)
    except Exception as exc:
        raise _handle_error(exc)


@app.delete("/api/sessions/{session_id}")
def api_delete_session(session_id: str):
    removed = delete_session(session_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"deleted": True, "session_id": session_id}


@app.post("/api/research/quick")
def api_quick_scope(payload: QuickScopePayload):
    try:
        return run_quick_scope_check(payload.topic)
    except Exception as exc:
        raise _handle_error(exc)


@app.post("/api/learning/start")
def api_start_learning(payload: StartLearningPayload):
    try:
        return start_learning_session(topic=payload.topic, depth=payload.depth)
    except Exception as exc:
        raise _handle_error(exc)


@app.post("/api/learning/from-report")
def api_start_from_report(payload: FromReportPayload):
    try:
        rep = read_saved_report(payload.filename)
        return start_learning_session(
            topic=rep["title"],
            depth=payload.depth,
            existing_report_filename=payload.filename,
        )
    except Exception as exc:
        raise _handle_error(exc)


@app.post("/api/learning/{session_id}/checkpoint/{idx}/submit")
def api_submit_checkpoint(session_id: str, idx: int, payload: CheckpointSubmitPayload):
    try:
        return submit_checkpoint_answers(session_id, idx, payload.answers)
    except Exception as exc:
        raise _handle_error(exc)


@app.post("/api/learning/{session_id}/checkpoint/{idx}/advance")
def api_advance_checkpoint(session_id: str, idx: int):
    try:
        return advance_checkpoint(session_id, idx)
    except Exception as exc:
        raise _handle_error(exc)


@app.post("/api/learning/{session_id}/feynman/evaluate")
def api_feynman_evaluate(session_id: str, payload: FeynmanEvaluatePayload):
    try:
        return evaluate_feynman_explanation(session_id, payload.concept, payload.explanation)
    except Exception as exc:
        raise _handle_error(exc)


@app.post("/api/learning/{session_id}/assessment/generate")
def api_assessment_generate(session_id: str, payload: AssessmentGeneratePayload):
    try:
        return generate_final_assessment(session_id, regenerate=payload.regenerate)
    except Exception as exc:
        raise _handle_error(exc)


@app.post("/api/learning/{session_id}/assessment/submit")
def api_assessment_submit(session_id: str, payload: AssessmentSubmitPayload):
    try:
        return submit_final_assessment(
            session_id=session_id,
            mcq_answers=payload.mcq_answers,
            short_answers=payload.short_answers,
            practical_answer=payload.practical_answer,
        )
    except Exception as exc:
        raise _handle_error(exc)


@app.post("/api/learning/{session_id}/report/generate")
def api_report_generate(session_id: str):
    try:
        return generate_learning_report(session_id)
    except Exception as exc:
        raise _handle_error(exc)


@app.get("/api/learning/{session_id}/report/download")
def api_report_download(session_id: str):
    try:
        session = get_session(session_id)
        report = session.get("final_report_data")
        if not report:
            raise ValueError("Report has not been generated yet.")
        slug = "".join(ch.lower() if ch.isalnum() else "_" for ch in session["topic"]).strip("_")[:40]
        return PlainTextResponse(
            content=report["markdown"],
            media_type="text/markdown",
            headers={"Content-Disposition": f'attachment; filename="learning_report_{slug}.md"'},
        )
    except Exception as exc:
        raise _handle_error(exc)

