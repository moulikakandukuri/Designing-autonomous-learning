"""Autonomous Learning Agent Workflow Engine.

Integrates the original `deep_research_from_scratch` LangGraph components
(prompts, Pydantic schemas, retry utilities, saved research reports,
research pipeline, and checkpoint learning graph with Feynman remediation)
and clearly separates newly added extensions:
  - Structured Topic Understanding
  - Comprehensive Learning Material
  - Interactive Feynman Teach-Back (multi-attempt)
  - Final Assessment (MCQ + Short Answer + Practical)
  - Final Learning Performance Report
"""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Literal, Optional

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

# Reuse original repository prompts, schemas, and retry helper directly
from deep_research_from_scratch.prompts import (
    clarify_with_user_instructions,
    final_report_generation_prompt,
    transform_messages_into_research_topic_prompt,
)
from deep_research_from_scratch.retry_utils import invoke_with_retry
from deep_research_from_scratch.state_scope import ClarifyWithUser, ResearchQuestion

from app.llm_service import (
    PROJECT_ROOT,
    get_active_model_name,
    get_active_provider,
    get_valid_env,
    init_llm,
    is_llm_configured,
    is_tavily_configured,
    reload_env,
)

REPORTS_DIR = PROJECT_ROOT / "src" / "deep_research_from_scratch" / "files"
SESSIONS_DIR = Path(__file__).resolve().parent / "sessions"
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _today_str() -> str:
    try:
        return datetime.now().strftime("%a %b %#d, %Y")
    except ValueError:
        return datetime.now().strftime("%a %b %-d, %Y")


def _safe_filename(name: str) -> str:
    """Validate filename to prevent path traversal."""
    if "/" in name or "\\" in name or ".." in name or not name.endswith(".md"):
        raise ValueError("Invalid report filename.")
    return name


def _extract_json(text: str) -> dict:
    """Robustly parse JSON object from LLM text output."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


def _invoke_structured(schema_cls, prompt: str, temperature: float = 0.2):
    """Invoke LLM with structured output, falling back to JSON parsing if needed."""
    llm = init_llm("structured", temperature=temperature)
    try:
        structured = llm.with_structured_output(schema_cls)
        return invoke_with_retry(structured, prompt)
    except Exception:
        # Fallback for providers/models with strict tool-call quirks
        json_schema = json.dumps(schema_cls.model_json_schema(), indent=2)
        fallback_prompt = (
            f"{prompt}\n\n"
            f"Respond ONLY with a valid JSON object strictly matching this schema:\n"
            f"```json\n{json_schema}\n```"
        )
        raw = invoke_with_retry(llm, [HumanMessage(content=fallback_prompt)])
        data = _extract_json(str(getattr(raw, "content", raw)))
        return schema_cls.model_validate(data)


# ============================================================
# Pydantic Schemas (Original Repo + Clearly Marked Extensions)
# ============================================================

# --- Original `learning_agent.py` schemas ---
class CheckpointItem(BaseModel):
    name: str = Field(description="Name of the checkpoint")
    objective: str = Field(description="Objective of the checkpoint")


class CheckpointResponse(BaseModel):
    checkpoints: List[CheckpointItem]


class CheckpointContent(BaseModel):
    study_material: str = Field(description="Clear, concise study material (120-160 words)")
    quiz_questions: List[str] = Field(description="Exactly 3 assessment questions")


class EvaluationResult(BaseModel):
    score: int = Field(description="Score out of 100")
    feedback: str = Field(description="Constructive feedback identifying correct points and gaps")
    passed: bool = Field(description="True if score >= 70, False if failed")


class SimplifiedContent(BaseModel):
    simplified_material: str = Field(
        description="Simple explanation using Feynman Technique (plain language, analogies, zero jargon)"
    )


# --- Newly Added Extension Schemas ---
class TopicUnderstanding(BaseModel):
    topic_title: str = Field(description="Clean, standardized title of the learning topic")
    summary: str = Field(description="2-3 sentence overview of what the topic is and why it matters")
    difficulty: Literal["Beginner", "Intermediate", "Advanced"] = Field(description="Recommended starting level")
    estimated_minutes: int = Field(description="Estimated study time in minutes (15-90)")
    learning_objectives: List[str] = Field(description="4-5 clear, measurable learning objectives")
    key_concepts: List[str] = Field(description="5-8 core concepts to master")
    recommended_sections: List[str] = Field(description="Ordered list of 4-6 study sections")


class StructuredMaterial(BaseModel):
    introduction: str = Field(description="Engaging introduction to the topic (2-3 paragraphs)")
    simple_definition: str = Field(description="One crystal-clear, beginner-friendly definition (2-3 sentences)")
    detailed_explanation: str = Field(description="Deep, clear explanation covering how it works and core components (markdown supported)")
    important_concepts: List[dict] = Field(description="List of 5-6 items each with keys 'term' and 'explanation'")
    real_world_examples: List[str] = Field(description="4-5 concrete real-world examples")
    practical_applications: List[str] = Field(description="4-5 practical industry or everyday applications")
    advantages: List[str] = Field(description="3-5 key advantages / strengths")
    limitations: List[str] = Field(description="3-5 key limitations / challenges")
    summary: str = Field(description="Concise takeaway summary (3-5 bullet points or short paragraph)")


class FeynmanEvaluation(BaseModel):
    clarity_score: int = Field(description="Clarity & simplicity score (0-100)")
    accuracy_score: int = Field(description="Conceptual accuracy score (0-100)")
    overall_score: int = Field(description="Weighted overall score (0-100)")
    passed: bool = Field(description="True if overall_score >= 75")
    jargon_detected: List[str] = Field(description="Technical terms or jargon the learner used without explaining")
    misconceptions_or_gaps: List[str] = Field(description="Missing concepts or incorrect statements")
    strengths: List[str] = Field(description="What the learner explained well")
    simpler_explanation: str = Field(description="A crystal-clear Feynman-style explanation suitable for a 12-year-old")
    relatable_analogy: str = Field(description="A vivid everyday analogy explaining the core concept")
    feedback_summary: str = Field(description="Encouraging, actionable feedback message")
    retry_prompt: str = Field(description="Prompt guiding the learner to explain the concept again more simply")


class MCQQuestion(BaseModel):
    id: int = Field(description="Question number starting at 1")
    question: str = Field(description="Clear multiple-choice question")
    options: List[str] = Field(description="Exactly 4 answer options")
    correct_index: int = Field(description="0-based index of the correct option (0-3)")
    explanation: str = Field(description="Why the correct answer is right")
    concept: str = Field(description="Which concept this tests")


class ShortAnswerQuestion(BaseModel):
    id: int = Field(description="Question number")
    question: str = Field(description="Short-answer question")
    sample_answer: str = Field(description="Ideal reference answer")
    concept: str = Field(description="Which concept this tests")


class PracticalQuestion(BaseModel):
    id: int = Field(description="Question number")
    scenario: str = Field(description="Real-world mini-scenario or problem")
    question: str = Field(description="Task asking the learner to apply the concept")
    evaluation_criteria: str = Field(description="What a strong practical answer includes")
    sample_answer: str = Field(description="Strong example solution")


class FinalAssessment(BaseModel):
    mcqs: List[MCQQuestion] = Field(description="Exactly 5 multiple-choice questions")
    short_answers: List[ShortAnswerQuestion] = Field(description="Exactly 2 short-answer questions")
    practical_question: PracticalQuestion = Field(description="1 practical application question")


class OpenQuestionGrade(BaseModel):
    score: int = Field(description="Score from 0 to 100")
    feedback: str = Field(description="Specific constructive feedback comparing learner answer with reference")
    is_correct: bool = Field(description="True if score >= 60")


class LearningReportNarrative(BaseModel):
    overall_grade: str = Field(description="Performance band e.g. Excellent, Proficient, Developing, Needs Review")
    executive_summary: str = Field(description="3-4 sentence personalized summary of learner mastery")
    strengths: List[str] = Field(description="Key concepts the learner mastered well")
    weak_areas: List[str] = Field(description="Specific areas needing review based on actual scores")
    study_recommendations: List[str] = Field(description="3-4 actionable recommendations")
    next_topics: List[str] = Field(description="4-5 logical next topics to learn after this one")


# ============================================================
# Original LangGraph Checkpoint Graph Wrapper (MemorySaver)
# ============================================================

class CheckpointState(TypedDict):
    id: str
    name: str
    objective: str
    study_material: str
    quiz_questions: list[str]
    user_answers: list[str]
    score: int
    passed: bool
    attempted: bool
    attempts: int
    feedback: str
    simplified_material: str


class LearningGraphState(TypedDict):
    report: str
    user_request: str
    checkpoints: list[CheckpointState]
    current_checkpoint_index: int


def _build_checkpoint_eval_graph():
    """Builds a real LangGraph checkpoint evaluation & Feynman remediation subgraph.

    Mirrors the original `src/deep_research_from_scratch/learning_agent.py`
    (administer_quiz -> evaluate_submission -> simplified_teaching loop),
    compiled with MemorySaver() and fixing the original `passed=False` init bug
    by checking `attempted` before triggering remediation.
    """

    def administer_quiz_node(state: LearningGraphState):
        idx = state.get("current_checkpoint_index", 0)
        checkpoints = state["checkpoints"]
        if idx >= len(checkpoints):
            return {}
        cp = checkpoints[idx]
        material = cp["simplified_material"] if cp.get("simplified_material") else cp["study_material"]
        user_answers = interrupt({
            "checkpoint_index": idx,
            "title": cp["name"],
            "material": material,
            "questions": cp["quiz_questions"],
        })
        cp["user_answers"] = user_answers
        cp["attempted"] = True
        cp["attempts"] = cp.get("attempts", 0) + 1
        checkpoints[idx] = cp
        return {"checkpoints": checkpoints}

    def evaluate_submission_node(state: LearningGraphState):
        idx = state["current_checkpoint_index"]
        checkpoints = state["checkpoints"]
        cp = checkpoints[idx]
        qa_pairs = "\n".join(
            f"Q{i+1}: {q}\nLearner Answer {i+1}: {a}"
            for i, (q, a) in enumerate(zip(cp["quiz_questions"], cp["user_answers"]))
        )
        prompt = f"""You are evaluating a learner's checkpoint quiz answers.
Topic: {cp['name']}
Objective: {cp['objective']}
Reference Study Material:
{cp['study_material']}

Questions and Learner Answers:
{qa_pairs}

Rubric:
- Pass mark is 70 out of 100.
- Grade fairly based on conceptual understanding (accept simple English, minor phrasing differences).
- Identify any incorrect, vague, or missing points clearly.
- If the learner wrote empty or irrelevant answers, score below 40.
"""
        result = _invoke_structured(EvaluationResult, prompt, temperature=0.1)
        score = max(0, min(100, int(result.score)))
        passed = score >= 70
        cp["score"] = score
        cp["passed"] = passed
        cp["attempted"] = True
        cp["feedback"] = result.feedback
        checkpoints[idx] = cp
        next_idx = idx + 1 if passed else idx
        return {"checkpoints": checkpoints, "current_checkpoint_index": next_idx}

    def simplified_teaching_node(state: LearningGraphState):
        idx = state["current_checkpoint_index"]
        checkpoints = state["checkpoints"]
        cp = checkpoints[idx]
        qa_text = "\n".join(
            f"{i+1}. Q: {q}\n   Learner: {a}"
            for i, (q, a) in enumerate(zip(cp["quiz_questions"], cp["user_answers"]))
        )
        prompt = f"""The student struggled with this checkpoint. Use the FEYNMAN TECHNIQUE to create a MUCH SIMPLER explanation.

Topic: {cp['name']}
Original Explanation: {cp['study_material']}

Quiz Review:
{qa_text}

Feedback on Their Answers: {cp['feedback']}

FEYNMAN TECHNIQUE RULES:
1. Use ONLY simple, everyday language - avoid unexplained jargon.
2. Explain as if teaching a bright 12-year-old.
3. Include a concrete relatable analogy or real-world example.
4. Break complex ideas into 2-4 short, crystal-clear parts.
5. Directly address the exact concepts the learner missed.
"""
        result = _invoke_structured(SimplifiedContent, prompt, temperature=0.3)
        cp["simplified_material"] = result.simplified_material
        checkpoints[idx] = cp
        return {"checkpoints": checkpoints}

    def decide_next(state: LearningGraphState) -> Literal["administer_quiz", "simplified_teaching", "__end__"]:
        idx = state["current_checkpoint_index"]
        checkpoints = state["checkpoints"]
        if idx >= len(checkpoints):
            return END
        cp = checkpoints[idx]
        # Fix latent bug from original repo: only remediate if ACTUALLY attempted & failed
        if cp.get("attempted") and not cp.get("passed"):
            return "simplified_teaching"
        return "administer_quiz"

    builder = StateGraph(LearningGraphState)
    builder.add_node("administer_quiz", administer_quiz_node)
    builder.add_node("evaluate_submission", evaluate_submission_node)
    builder.add_node("simplified_teaching", simplified_teaching_node)

    builder.add_edge(START, "administer_quiz")
    builder.add_edge("administer_quiz", "evaluate_submission")
    builder.add_edge("simplified_teaching", "administer_quiz")
    builder.add_conditional_edges(
        "evaluate_submission",
        decide_next,
        {
            "administer_quiz": "administer_quiz",
            "simplified_teaching": "simplified_teaching",
            END: END,
        },
    )
    return builder.compile(checkpointer=MemorySaver())


# ============================================================
# Saved Reports Library (Original Repo Output Files)
# ============================================================

def list_saved_reports() -> list[dict]:
    """List markdown research reports from src/deep_research_from_scratch/files/."""
    if not REPORTS_DIR.exists():
        return []
    items = []
    for f in sorted(REPORTS_DIR.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
            first_heading = f.stem.replace("_", " ").title()
            for line in text.splitlines():
                stripped = line.strip()
                if stripped.startswith("#"):
                    first_heading = stripped.lstrip("#").strip()
                    break
            preview = " ".join(
                ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")
            )[:200]
            items.append({
                "filename": f.name,
                "title": first_heading,
                "preview": preview,
                "size_bytes": f.stat().st_size,
                "modified_at": datetime.fromtimestamp(f.stat().st_mtime, timezone.utc).isoformat(),
            })
        except Exception:
            continue
    return items


def read_saved_report(filename: str) -> dict:
    """Read a specific saved markdown report safely."""
    safe = _safe_filename(filename)
    path = REPORTS_DIR / safe
    if not path.exists():
        raise FileNotFoundError(f"Report not found: {safe}")
    content = path.read_text(encoding="utf-8", errors="replace")
    title = safe
    for line in content.splitlines():
        if line.strip().startswith("#"):
            title = line.strip().lstrip("#").strip()
            break
    return {
        "filename": safe,
        "title": title,
        "content": content,
        "size_bytes": path.stat().st_size,
        "modified_at": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
    }


def _save_report_md(content: str) -> str:
    """Save generated research report to original repository files/ directory."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"report_{uuid.uuid4()}.md"
    filepath = REPORTS_DIR / filename
    filepath.write_text(content, encoding="utf-8")
    return filename


# ============================================================
# Session Persistence
# ============================================================

_SESSIONS_CACHE: dict[str, dict] = {}


def _save_session(session: dict) -> None:
    session["updated_at"] = _now_iso()
    _SESSIONS_CACHE[session["session_id"]] = session
    path = SESSIONS_DIR / f"{session['session_id']}.json"
    path.write_text(json.dumps(session, indent=2, ensure_ascii=False), encoding="utf-8")


def get_session(session_id: str) -> dict:
    if session_id in _SESSIONS_CACHE:
        return _SESSIONS_CACHE[session_id]
    path = SESSIONS_DIR / f"{session_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"Session not found: {session_id}")
    data = json.loads(path.read_text(encoding="utf-8"))
    _SESSIONS_CACHE[session_id] = data
    return data


def list_sessions() -> list[dict]:
    items = []
    for p in sorted(SESSIONS_DIR.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True):
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
            cps = s.get("checkpoints", [])
            passed = sum(1 for c in cps if c.get("passed"))
            items.append({
                "session_id": s["session_id"],
                "topic": s.get("topic", "Untitled"),
                "research_mode": s.get("research_mode", ""),
                "provider": s.get("provider", ""),
                "model": s.get("model", ""),
                "checkpoints_total": len(cps),
                "checkpoints_passed": passed,
                "feynman_attempts": len(s.get("feynman_attempts", [])),
                "assessment_completed": bool(s.get("assessment_result")),
                "report_generated": bool(s.get("final_report_data")),
                "created_at": s.get("created_at", ""),
                "updated_at": s.get("updated_at", ""),
            })
        except Exception:
            continue
    return items


def delete_session(session_id: str) -> bool:
    _SESSIONS_CACHE.pop(session_id, None)
    path = SESSIONS_DIR / f"{session_id}.json"
    if path.exists():
        path.unlink()
        return True
    return False


# ============================================================
# Core Pipeline Functions (Real AI + Original LangGraph)
# ============================================================

def run_quick_scope_check(topic: str) -> dict:
    """Runs the original repository's `clarify_with_user` and `write_research_brief` prompts."""
    reload_env()
    if not is_llm_configured():
        raise RuntimeError("No LLM API key configured. Open Settings to add your GROQ_API_KEY.")

    clarify_res = _invoke_structured(
        ClarifyWithUser,
        clarify_with_user_instructions.format(messages=f"Human: I want to learn about {topic}", date=_today_str()),
        temperature=0.1,
    )
    brief_res = _invoke_structured(
        ResearchQuestion,
        transform_messages_into_research_topic_prompt.format(
            messages=f"Human: I want to learn thoroughly about {topic} from fundamentals to practical applications.",
            date=_today_str(),
        ),
        temperature=0.2,
    )
    return {
        "topic": topic,
        "need_clarification": clarify_res.need_clarification,
        "question": clarify_res.question,
        "verification": clarify_res.verification,
        "research_brief": brief_res.research_brief,
    }


def _run_tavily_research(topic: str, subtopics: list[str]) -> tuple[str, list[dict]]:
    """Run live web research using TavilyClient (same tool as original `research_agent.py`)."""
    from tavily import TavilyClient

    api_key = get_valid_env("TAVILY_API_KEY")
    client = TavilyClient(api_key=api_key)

    queries = [f"{topic} complete guide explained"]
    for st in subtopics[:3]:
        queries.append(f"{topic} {st}")

    unique_sources: dict[str, dict] = {}
    for q in queries:
        try:
            res = client.search(q, max_results=2, topic="general", include_raw_content=False)
            for item in res.get("results", []):
                url = item.get("url", "")
                if url and url not in unique_sources:
                    unique_sources[url] = {
                        "title": item.get("title", url),
                        "url": url,
                        "snippet": (item.get("content") or "")[:600],
                        "query": q,
                    }
        except Exception:
            continue

    sources = list(unique_sources.values())
    findings_text = "\n\n".join(
        f"Source [{i+1}]: {s['title']} ({s['url']})\n{s['snippet']}"
        for i, s in enumerate(sources)
    )
    return findings_text, sources


def _generate_checkpoints_from_report(topic: str, report_md: str, sections: list[str]) -> list[dict]:
    """Generate 4-5 structured checkpoints reusing original `learning_agent.py` schemas."""
    report_excerpt = report_md[:5000]
    section_hint = ", ".join(sections[:5]) if sections else topic
    prompt = (
        f"Extract 4 distinct, progressive learning checkpoints from this research report "
        f"on '{topic}'. Suggested progression: {section_hint}.\n"
        f"Each checkpoint should build from foundational concepts to deeper understanding and applications.\n\n"
        f"Report:\n{report_excerpt}"
    )
    struct_res = _invoke_structured(CheckpointResponse, prompt, temperature=0.2)
    items = struct_res.checkpoints[:5]
    if not items:
        raise RuntimeError("LLM returned no learning checkpoints.")

    checkpoints: list[dict] = []
    for item in items:
        cp_prompt = f"""You are creating educational content for a learning checkpoint (original learning_agent node).

Topic: {topic}
Checkpoint Name: {item.name}
Checkpoint Objective: {item.objective}

Research Report Context:
{report_excerpt}

REQUIREMENTS:
1. Write clear, accurate study material (120-160 words) explaining the key concepts directly from the topic context.
2. Create EXACTLY 3 focused assessment questions that test real understanding of the study material.
3. Do NOT include answers in the questions.
"""
        content_res = _invoke_structured(CheckpointContent, cp_prompt, temperature=0.25)
        questions = [q.strip() for q in content_res.quiz_questions if q.strip()][:3]
        checkpoints.append({
            "id": str(uuid.uuid4()),
            "name": item.name,
            "objective": item.objective,
            "study_material": content_res.study_material,
            "quiz_questions": questions,
            "user_answers": [],
            "score": 0,
            "passed": False,
            "attempted": False,
            "skipped": False,
            "attempts": 0,
            "feedback": "",
            "simplified_material": "",
            "history": [],
        })
    return checkpoints


def start_learning_session(topic: str, depth: str = "Comprehensive", existing_report_filename: Optional[str] = None) -> dict:
    """Execute the full Autonomous Learning Agent pipeline for any topic."""
    reload_env()
    if not is_llm_configured():
        raise RuntimeError(
            "No LLM API key configured. Please open API Setup & Settings to add your "
            "GROQ_API_KEY (free at https://console.groq.com/keys) or choose Gemini/OpenAI."
        )

    clean_topic = topic.strip()
    if not clean_topic:
        raise ValueError("Please enter a valid learning topic.")

    session_id = str(uuid.uuid4())
    workflow_trace: list[dict] = []
    sources: list[dict] = []
    provider = get_active_provider()
    model_name = get_active_model_name(provider, "chat")

    def log_step(node: str, label: str, source_tag: str, detail: str):
        workflow_trace.append({
            "node": node,
            "label": label,
            "origin": source_tag,  # "Original Repo" or "New Extension"
            "status": "completed",
            "detail": detail,
            "timestamp": _now_iso(),
        })

    # 1. Scoping & Research Brief (Original Repo prompts & schemas)
    brief_prompt = transform_messages_into_research_topic_prompt.format(
        messages=f"Human: I want to learn '{clean_topic}' at a {depth.lower()} level, including core concepts, working principles, examples, and applications.",
        date=_today_str(),
    )
    brief_res = _invoke_structured(ResearchQuestion, brief_prompt, temperature=0.2)
    research_brief = brief_res.research_brief
    log_step(
        "write_research_brief",
        "Scope & Research Brief",
        "Original Repo",
        f"Generated structured research brief using original `ResearchQuestion` schema ({len(research_brief)} chars).",
    )

    # 2. Topic Understanding (New Extension)
    understand_prompt = f"""Analyze this learning topic for a structured autonomous learning course.

Topic: {clean_topic}
Target Depth: {depth}
Research Brief: {research_brief}

Identify the clean title, concise overview, difficulty level, estimated minutes, 4-5 measurable learning objectives, 5-8 important concepts (for Generative AI include LLMs, Transformers, Encoder & Decoder, Embeddings, Attention, Diffusion if relevant), and 4-6 logical study sections.
"""
    understanding = _invoke_structured(TopicUnderstanding, understand_prompt, temperature=0.2)
    log_step(
        "topic_understanding",
        "Topic Understanding",
        "New Extension",
        f"Identified {len(understanding.key_concepts)} core concepts and {len(understanding.learning_objectives)} learning objectives.",
    )

    # 3. Autonomous Research (Original Tavily search if available, OR existing report, OR LLM synthesis)
    if existing_report_filename:
        rep_data = read_saved_report(existing_report_filename)
        research_report = rep_data["content"]
        report_filename = rep_data["filename"]
        research_mode = "saved_repo_report"
        log_step(
            "load_report",
            "Load Saved Research Report",
            "Original Repo",
            f"Loaded existing repository report: {report_filename} ({len(research_report)} chars).",
        )
    elif is_tavily_configured():
        findings_text, sources = _run_tavily_research(understanding.topic_title, understanding.recommended_sections)
        research_mode = "tavily_web_research"
        log_step(
            "researcher_agent",
            "Autonomous Web Research (Tavily)",
            "Original Repo",
            f"Collected {len(sources)} unique web sources using Tavily Search API.",
        )

        # Synthesize final report using original repository `final_report_generation_prompt`
        synth_prompt = final_report_generation_prompt.format(
            research_brief=research_brief,
            findings=findings_text if findings_text else f"Topic overview: {understanding.summary}",
            date=_today_str(),
        )
        llm = init_llm("chat", temperature=0.25)
        rep_msg = invoke_with_retry(llm, [HumanMessage(content=synth_prompt)])
        research_report = str(getattr(rep_msg, "content", rep_msg))
        report_filename = _save_report_md(research_report)
        log_step(
            "final_report_generation",
            "Research Report Synthesis & Save",
            "Original Repo",
            f"Generated comprehensive markdown report and saved to files/{report_filename}.",
        )
    else:
        research_mode = "llm_synthesis_no_tavily"
        synth_prompt = final_report_generation_prompt.format(
            research_brief=research_brief,
            findings=(
                f"NOTE: Live Tavily web search key is not set; synthesize authoritative foundational "
                f"knowledge without inventing fake URLs or citations.\n"
                f"Topic: {understanding.topic_title}\n"
                f"Overview: {understanding.summary}\n"
                f"Key Concepts to cover deeply: {', '.join(understanding.key_concepts)}\n"
                f"Sections: {', '.join(understanding.recommended_sections)}\n"
                f"If the topic is Generative AI / Generative Artificial Intelligence, ensure thorough "
                f"coverage of LLMs, Transformers, Encoder & Decoder architectures, Embeddings, and real-world applications."
            ),
            date=_today_str(),
        )
        llm = init_llm("chat", temperature=0.25)
        rep_msg = invoke_with_retry(llm, [HumanMessage(content=synth_prompt)])
        research_report = str(getattr(rep_msg, "content", rep_msg))
        report_filename = _save_report_md(research_report)
        log_step(
            "llm_research_synthesis",
            "Autonomous Research (LLM Synthesis — No Tavily Key)",
            "Original Repo Prompt",
            f"Synthesized structured report using original `final_report_generation_prompt` and saved to files/{report_filename}. Add TAVILY_API_KEY in Settings for live web citations.",
        )

    # 4. Structured Learning Material (New Extension)
    material_prompt = f"""Create a crystal-clear, beginner-friendly, comprehensive learning guide from this research report.

Topic: {understanding.topic_title}
Key Concepts: {', '.join(understanding.key_concepts)}
Research Report:
{research_report[:5500]}

Make sure to thoroughly explain every key concept with accurate definitions, working principles, concrete real-world examples, practical applications, advantages, limitations, and a concise summary. Use plain English and clear structure.
"""
    learning_material = _invoke_structured(StructuredMaterial, material_prompt, temperature=0.25)
    log_step(
        "learning_material",
        "Structured Learning Material",
        "New Extension",
        "Generated introduction, definition, detailed explanation, key concepts, examples, applications, pros/cons, and summary.",
    )

    # 5. Checkpoint Generation (Original `learning_agent.py` structure + content)
    checkpoints = _generate_checkpoints_from_report(
        understanding.topic_title, research_report, understanding.recommended_sections
    )
    log_step(
        "generate_structure_and_content",
        "Checkpoint Generation & Quiz Design",
        "Original Repo",
        f"Created {len(checkpoints)} learning checkpoints with 3 verification questions each.",
    )

    session = {
        "session_id": session_id,
        "topic": understanding.topic_title,
        "raw_topic": clean_topic,
        "depth": depth,
        "provider": provider,
        "model": model_name,
        "research_mode": research_mode,
        "research_brief": research_brief,
        "report_filename": report_filename,
        "research_report": research_report,
        "sources": sources,
        "topic_understanding": understanding.model_dump(),
        "learning_material": learning_material.model_dump(),
        "checkpoints": checkpoints,
        "current_checkpoint_index": 0,
        "feynman_attempts": [],
        "assessment": None,
        "assessment_result": None,
        "final_report_data": None,
        "workflow_trace": workflow_trace,
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
    }
    _save_session(session)
    return session


def submit_checkpoint_answers(session_id: str, checkpoint_idx: int, answers: list[str]) -> dict:
    """Evaluates a checkpoint submission through the LangGraph checkpoint+Feynman state machine."""
    reload_env()
    session = get_session(session_id)
    checkpoints = session["checkpoints"]
    if checkpoint_idx < 0 or checkpoint_idx >= len(checkpoints):
        raise IndexError("Invalid checkpoint index.")

    # Run evaluation through the compiled LangGraph checkpoint graph (with MemorySaver & interrupt)
    graph = _build_checkpoint_eval_graph()
    thread_config = {"configurable": {"thread_id": f"{session_id}-cp-{checkpoint_idx}-{uuid.uuid4().hex[:6]}"}}

    initial_state: LearningGraphState = {
        "report": session.get("research_report", ""),
        "user_request": session.get("research_brief", session["topic"]),
        "checkpoints": [dict(c) for c in checkpoints],
        "current_checkpoint_index": checkpoint_idx,
    }

    # Step 1: Enter `administer_quiz` node — pauses at `interrupt()`
    graph.invoke(initial_state, config=thread_config)

    # Step 2: Resume with learner's answers -> executes `evaluate_submission`
    # and automatically triggers `simplified_teaching` (Feynman Technique) if score < 70!
    clean_answers = [str(a).strip() for a in answers]
    result_state = graph.invoke(Command(resume=clean_answers), config=thread_config)

    updated_cp = result_state["checkpoints"][checkpoint_idx]
    original_cp = checkpoints[checkpoint_idx]

    attempt_record = {
        "attempt_number": original_cp.get("attempts", 0) + 1,
        "answers": clean_answers,
        "score": updated_cp["score"],
        "passed": updated_cp["passed"],
        "feedback": updated_cp["feedback"],
        "triggered_feynman": not updated_cp["passed"],
        "timestamp": _now_iso(),
    }
    history = list(original_cp.get("history", []))
    history.append(attempt_record)

    original_cp.update({
        "user_answers": clean_answers,
        "score": updated_cp["score"],
        "passed": updated_cp["passed"],
        "attempted": True,
        "skipped": False,
        "attempts": attempt_record["attempt_number"],
        "feedback": updated_cp["feedback"],
        "simplified_material": updated_cp.get("simplified_material", ""),
        "history": history,
    })
    session["checkpoints"][checkpoint_idx] = original_cp

    # Update pointer to next incomplete checkpoint if passed
    if updated_cp["passed"]:
        next_idx = checkpoint_idx + 1
        session["current_checkpoint_index"] = min(next_idx, len(checkpoints))
        session["workflow_trace"].append({
            "node": "evaluate_submission",
            "label": f"Checkpoint {checkpoint_idx + 1} Passed ({updated_cp['score']}/100)",
            "origin": "Original Repo",
            "status": "completed",
            "detail": f"Passed '{original_cp['name']}' on attempt {original_cp['attempts']}.",
            "timestamp": _now_iso(),
        })
    else:
        session["current_checkpoint_index"] = checkpoint_idx
        session["workflow_trace"].append({
            "node": "simplified_teaching",
            "label": f"Checkpoint {checkpoint_idx + 1} Remediation (Feynman Mode)",
            "origin": "Original Repo",
            "status": "remediation",
            "detail": f"Score {updated_cp['score']}/100 (< 70). Generated Feynman simplified explanation for retry.",
            "timestamp": _now_iso(),
        })

    _save_session(session)
    return {
        "checkpoint_index": checkpoint_idx,
        "checkpoint": original_cp,
        "passed": updated_cp["passed"],
        "score": updated_cp["score"],
        "feedback": updated_cp["feedback"],
        "simplified_material": original_cp["simplified_material"],
        "next_checkpoint_index": session["current_checkpoint_index"],
        "all_completed": all(c.get("passed") or c.get("skipped") for c in session["checkpoints"]),
    }


def advance_checkpoint(session_id: str, checkpoint_idx: int) -> dict:
    """Allow learner to manually continue past a checkpoint after reviewing feedback."""
    session = get_session(session_id)
    if checkpoint_idx < 0 or checkpoint_idx >= len(session["checkpoints"]):
        raise IndexError("Invalid checkpoint index.")
    cp = session["checkpoints"][checkpoint_idx]
    if not cp.get("passed"):
        cp["skipped"] = True
    session["current_checkpoint_index"] = min(checkpoint_idx + 1, len(session["checkpoints"]))
    _save_session(session)
    return {"checkpoint": cp, "current_checkpoint_index": session["current_checkpoint_index"]}


def evaluate_feynman_explanation(session_id: str, concept: str, explanation: str) -> dict:
    """Evaluate a learner's plain-English Feynman teach-back explanation."""
    reload_env()
    session = get_session(session_id)
    clean_exp = explanation.strip()
    if len(clean_exp) < 15:
        raise ValueError("Please write a slightly longer explanation (at least a full sentence) in your own words.")

    previous_attempts = [a for a in session.get("feynman_attempts", []) if a["concept"] == concept]
    attempt_num = len(previous_attempts) + 1
    prev_context = ""
    if previous_attempts:
        last = previous_attempts[-1]
        prev_context = (
            f"\nThis is Attempt #{attempt_num}. Previous attempt scored {last['evaluation']['overall_score']}/100.\n"
            f"Previous learner explanation: \"{last['explanation']}\"\n"
            f"Notice and praise any improvement over the previous attempt!"
        )

    prompt = f"""You are a supportive Feynman Pedagogy tutor.
Topic being studied: {session['topic']}
Specific concept the learner is teaching back: {concept}
Reference context:
{session.get('research_report', '')[:3000]}
{prev_context}

Learner's simple-English explanation:
\"\"\"{clean_exp}\"\"\"

Evaluate using the Feynman Technique:
1. Clarity & simplicity: Could a curious 12-year-old understand this?
2. Accuracy: Are the core ideas factually correct?
3. Detect any unexplained jargon words.
4. Identify misconceptions or important missing pieces.
5. Highlight genuine strengths.
6. Provide a simpler Feynman-style explanation + a vivid everyday analogy.
7. Provide a clear retry prompt inviting them to explain again even more clearly.
Score overall_score 0-100; passed = True if overall_score >= 75.
"""
    eval_res = _invoke_structured(FeynmanEvaluation, prompt, temperature=0.25)
    overall = max(0, min(100, int(eval_res.overall_score)))
    eval_dict = eval_res.model_dump()
    eval_dict["overall_score"] = overall
    eval_dict["clarity_score"] = max(0, min(100, int(eval_res.clarity_score)))
    eval_dict["accuracy_score"] = max(0, min(100, int(eval_res.accuracy_score)))
    eval_dict["passed"] = overall >= 75

    record = {
        "attempt_id": str(uuid.uuid4()),
        "attempt_number": attempt_num,
        "concept": concept,
        "explanation": clean_exp,
        "evaluation": eval_dict,
        "timestamp": _now_iso(),
    }
    session.setdefault("feynman_attempts", []).append(record)
    session["workflow_trace"].append({
        "node": "feynman_teachback",
        "label": f"Feynman Evaluation — {concept} (#{attempt_num})",
        "origin": "New Extension",
        "status": "completed" if eval_dict["passed"] else "remediation",
        "detail": f"Overall {overall}/100 (Clarity {eval_dict['clarity_score']}, Accuracy {eval_dict['accuracy_score']}).",
        "timestamp": _now_iso(),
    })
    _save_session(session)
    return record


def generate_final_assessment(session_id: str, regenerate: bool = False) -> dict:
    """Generate final MCQs, short-answer questions, and a practical scenario question."""
    reload_env()
    session = get_session(session_id)
    if session.get("assessment") and not regenerate:
        return session["assessment"]

    concepts = session.get("topic_understanding", {}).get("key_concepts", [])
    prompt = f"""Create a balanced final assessment for a learner who just studied '{session['topic']}'.

Key Concepts: {', '.join(concepts)}
Learning Material Summary:
{json.dumps(session.get('learning_material', {}), indent=2)[:4000]}

Requirements:
1. Exactly 5 Multiple-Choice Questions (4 distinct, plausible options each, valid correct_index 0-3, clear explanation).
2. Exactly 2 Short-Answer Questions testing real understanding (with ideal sample_answer).
3. Exactly 1 Practical Scenario Question where the learner applies the topic to a realistic problem.
"""
    assessment = _invoke_structured(FinalAssessment, prompt, temperature=0.3)
    data = assessment.model_dump()
    # Normalize indices
    for i, mcq in enumerate(data["mcqs"], 1):
        mcq["id"] = i
        if len(mcq["options"]) > 4:
            mcq["options"] = mcq["options"][:4]
        mcq["correct_index"] = max(0, min(len(mcq["options"]) - 1, int(mcq["correct_index"])))
    for i, sa in enumerate(data["short_answers"], 1):
        sa["id"] = i
    data["practical_question"]["id"] = 1

    session["assessment"] = data
    session["assessment_result"] = None
    session["workflow_trace"].append({
        "node": "final_assessment_generate",
        "label": "Final Assessment Generated",
        "origin": "New Extension",
        "status": "completed",
        "detail": f"Created {len(data['mcqs'])} MCQs, {len(data['short_answers'])} short-answer questions, and 1 practical challenge.",
        "timestamp": _now_iso(),
    })
    _save_session(session)
    return data


def submit_final_assessment(
    session_id: str,
    mcq_answers: dict[str, int],
    short_answers: dict[str, str],
    practical_answer: str,
) -> dict:
    """Grade MCQ + Short Answer + Practical answers with AI feedback and explanations."""
    reload_env()
    session = get_session(session_id)
    assessment = session.get("assessment")
    if not assessment:
        raise ValueError("Please generate the final assessment first.")

    # Grade MCQs deterministically
    mcq_results = []
    mcq_correct = 0
    for q in assessment["mcqs"]:
        qid = str(q["id"])
        selected = mcq_answers.get(qid)
        if selected is None:
            selected = mcq_answers.get(q["id"])
        is_right = selected is not None and int(selected) == int(q["correct_index"])
        if is_right:
            mcq_correct += 1
        mcq_results.append({
            "id": q["id"],
            "question": q["question"],
            "concept": q["concept"],
            "options": q["options"],
            "selected_index": selected,
            "correct_index": q["correct_index"],
            "is_correct": is_right,
            "explanation": q["explanation"],
        })
    mcq_score = round((mcq_correct / max(1, len(assessment["mcqs"]))) * 100)

    # Grade Short Answers via LLM
    sa_results = []
    sa_scores = []
    for q in assessment["short_answers"]:
        ans = str(short_answers.get(str(q["id"]), short_answers.get(q["id"], ""))).strip()
        if not ans:
            sa_results.append({
                "id": q["id"],
                "question": q["question"],
                "concept": q["concept"],
                "user_answer": "",
                "sample_answer": q["sample_answer"],
                "score": 0,
                "is_correct": False,
                "feedback": "No answer provided. Review the sample answer to strengthen this concept.",
            })
            sa_scores.append(0)
            continue
        grade_prompt = f"""Grade this learner's short-answer response fairly (0-100).
Question: {q['question']}
Ideal Reference Answer: {q['sample_answer']}
Learner's Answer: {ans}
Provide constructive feedback explaining what was accurate and what could be added."""
        grade = _invoke_structured(OpenQuestionGrade, grade_prompt, temperature=0.1)
        sc = max(0, min(100, int(grade.score)))
        sa_scores.append(sc)
        sa_results.append({
            "id": q["id"],
            "question": q["question"],
            "concept": q["concept"],
            "user_answer": ans,
            "sample_answer": q["sample_answer"],
            "score": sc,
            "is_correct": sc >= 60,
            "feedback": grade.feedback,
        })
    sa_avg = round(sum(sa_scores) / max(1, len(sa_scores)))

    # Grade Practical Question via LLM
    pq = assessment["practical_question"]
    p_ans = practical_answer.strip()
    if not p_ans:
        practical_res = {
            "scenario": pq["scenario"],
            "question": pq["question"],
            "user_answer": "",
            "sample_answer": pq["sample_answer"],
            "score": 0,
            "is_correct": False,
            "feedback": "No practical solution provided. Compare your thinking with the sample solution.",
        }
    else:
        p_prompt = f"""Grade this learner's practical scenario response fairly (0-100).
Scenario: {pq['scenario']}
Task: {pq['question']}
Evaluation Criteria: {pq['evaluation_criteria']}
Strong Sample Answer: {pq['sample_answer']}
Learner's Answer: {p_ans}
Provide specific, encouraging feedback."""
        p_grade = _invoke_structured(OpenQuestionGrade, p_prompt, temperature=0.1)
        p_score = max(0, min(100, int(p_grade.score)))
        practical_res = {
            "scenario": pq["scenario"],
            "question": pq["question"],
            "user_answer": p_ans,
            "sample_answer": pq["sample_answer"],
            "score": p_score,
            "is_correct": p_score >= 60,
            "feedback": p_grade.feedback,
        }

    overall = round(mcq_score * 0.5 + sa_avg * 0.3 + practical_res["score"] * 0.2)
    result = {
        "mcq_correct": mcq_correct,
        "mcq_total": len(assessment["mcqs"]),
        "mcq_score": mcq_score,
        "mcq_results": mcq_results,
        "short_answer_avg": sa_avg,
        "short_answer_results": sa_results,
        "practical_result": practical_res,
        "overall_score": overall,
        "passed": overall >= 65,
        "completed_at": _now_iso(),
    }
    session["assessment_result"] = result
    session["workflow_trace"].append({
        "node": "final_assessment_grade",
        "label": f"Final Assessment Graded ({overall}/100)",
        "origin": "New Extension",
        "status": "completed",
        "detail": f"MCQ: {mcq_correct}/{len(assessment['mcqs'])} ({mcq_score}%), Short Answer Avg: {sa_avg}%, Practical: {practical_res['score']}%.",
        "timestamp": _now_iso(),
    })
    _save_session(session)
    return result


def generate_learning_report(session_id: str) -> dict:
    """Compile the complete Final Learning Performance Report using real session metrics."""
    reload_env()
    session = get_session(session_id)
    cps = session.get("checkpoints", [])
    feynman = session.get("feynman_attempts", [])
    assess = session.get("assessment_result")

    cp_summary = [
        {
            "name": c["name"],
            "objective": c["objective"],
            "score": c.get("score", 0),
            "passed": bool(c.get("passed")),
            "skipped": bool(c.get("skipped")),
            "attempted": bool(c.get("attempted")),
            "attempts": c.get("attempts", 0),
            "used_feynman_remediation": bool(c.get("simplified_material")),
        }
        for c in cps
    ]
    attempted_cps = [c for c in cp_summary if c["attempted"]]
    cp_avg = round(sum(c["score"] for c in attempted_cps) / len(attempted_cps)) if attempted_cps else 0
    cp_passed = sum(1 for c in cp_summary if c["passed"])

    feynman_avg = (
        round(sum(a["evaluation"]["overall_score"] for a in feynman) / len(feynman))
        if feynman
        else 0
    )
    quiz_score = assess["overall_score"] if assess else 0

    metrics_snapshot = {
        "topic": session["topic"],
        "checkpoints": cp_summary,
        "checkpoint_average": cp_avg,
        "checkpoints_passed": cp_passed,
        "checkpoints_total": len(cps),
        "feynman_attempts_count": len(feynman),
        "feynman_average": feynman_avg,
        "feynman_concepts": [
            {"concept": a["concept"], "attempt": a["attempt_number"], "score": a["evaluation"]["overall_score"]}
            for a in feynman
        ],
        "final_assessment_score": quiz_score if assess else None,
        "weak_mcqs": [r["concept"] for r in (assess["mcq_results"] if assess else []) if not r["is_correct"]],
    }

    prompt = f"""Generate a concise, honest, personalized Final Learning Performance Report based ONLY on these real learner results:
{json.dumps(metrics_snapshot, indent=2)}

Be transparent if any stage was not yet completed (e.g., if quiz or Feynman wasn't attempted yet, note it in study_recommendations instead of making up scores). Recommend 4-5 logical next topics to study after '{session['topic']}'.
"""
    narrative = _invoke_structured(LearningReportNarrative, prompt, temperature=0.25)

    # Calculate weighted mastery score across completed modules
    parts = []
    if attempted_cps:
        parts.append(cp_avg)
    if feynman:
        parts.append(feynman_avg)
    if assess:
        parts.append(quiz_score)
    overall_mastery = round(sum(parts) / len(parts)) if parts else 0

    report_data = {
        "generated_at": _now_iso(),
        "topic": session["topic"],
        "research_mode": session.get("research_mode", ""),
        "provider": session.get("provider", ""),
        "model": session.get("model", ""),
        "overall_mastery_score": overall_mastery,
        "metrics": metrics_snapshot,
        "narrative": narrative.model_dump(),
        "sources_count": len(session.get("sources", [])),
    }

    # Build downloadable Markdown version
    md_lines = [
        f"# Autonomous Learning Report: {session['topic']}",
        "",
        f"- **Generated:** {report_data['generated_at']}",
        f"- **Research Mode:** {report_data['research_mode']}",
        f"- **Model Used:** {report_data['provider']}:{report_data['model']}",
        f"- **Overall Mastery Score:** {overall_mastery}/100 ({narrative.overall_grade})",
        "",
        "## Executive Summary",
        narrative.executive_summary,
        "",
        "## Checkpoint Verification Results",
        "| Checkpoint | Attempts | Score | Status | Feynman Remediation |",
        "| --- | :---: | :---: | :---: | :---: |",
    ]
    for c in cp_summary:
        status = "Passed" if c["passed"] else ("Skipped" if c["skipped"] else ("Failed" if c["attempted"] else "Not Started"))
        rem = "Yes" if c["used_feynman_remediation"] else "No"
        md_lines.append(f"| {c['name']} | {c['attempts']} | {c['score']}/100 | {status} | {rem} |")

    md_lines += ["", "## Feynman Pedagogy Evaluation"]
    if feynman:
        for a in feynman:
            ev = a["evaluation"]
            md_lines.append(
                f"- **{a['concept']} (Attempt #{a['attempt_number']}):** Overall {ev['overall_score']}/100 "
                f"(Clarity {ev['clarity_score']}, Accuracy {ev['accuracy_score']})"
            )
    else:
        md_lines.append("- No Feynman teach-back exercises submitted yet.")

    md_lines += ["", "## Final Assessment Performance"]
    if assess:
        md_lines.append(f"- **Overall Quiz Score:** {assess['overall_score']}/100")
        md_lines.append(f"- **MCQs:** {assess['mcq_correct']}/{assess['mcq_total']} ({assess['mcq_score']}%)")
        md_lines.append(f"- **Short Answer Avg:** {assess['short_answer_avg']}%")
        md_lines.append(f"- **Practical Scenario:** {assess['practical_result']['score']}%")
    else:
        md_lines.append("- Final assessment not yet completed.")

    md_lines += ["", "## Strengths"]
    md_lines += [f"- {s}" for s in narrative.strengths]
    md_lines += ["", "## Weak Areas to Review"]
    md_lines += [f"- {w}" for w in narrative.weak_areas]
    md_lines += ["", "## Recommended Study Actions"]
    md_lines += [f"- {r}" for r in narrative.study_recommendations]
    md_lines += ["", "## Recommended Next Topics"]
    md_lines += [f"- {t}" for t in narrative.next_topics]

    report_data["markdown"] = "\n".join(md_lines)
    session["final_report_data"] = report_data
    session["workflow_trace"].append({
        "node": "final_learning_report",
        "label": f"Learning Report Generated ({overall_mastery}/100)",
        "origin": "New Extension",
        "status": "completed",
        "detail": f"Grade: {narrative.overall_grade}. Exportable Markdown report ready.",
        "timestamp": _now_iso(),
    })
    _save_session(session)
    return report_data

