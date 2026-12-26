/* Autonomous Learning Agent — Frontend Application */
(() => {
  "use strict";

  const state = {
    settings: null,
    health: null,
    session: null,
    activeView: "dashboard",
    materialTab: "overview",
    activeCheckpointIdx: 0,
    selectedReportFilename: null,
    selectedFeynmanConcept: "",
  };

  const VIEW_META = {
    dashboard: ["Dashboard", "Batch-13: Autonomous Learning Agent with Checkpoint Verification & Feynman Pedagogy"],
    workflow: ["Research Workflow", "Visualizing original LangGraph nodes, execution trace, and research evidence"],
    material: ["Learning Material", "AI-structured explanations, key concepts, examples, and applications"],
    checkpoints: ["Checkpoint Verification", "Adaptive LangGraph quiz loop with automatic Feynman remediation on score < 70"],
    feynman: ["Feynman Pedagogy", "Explain a concept in simple English and receive structured AI mastery feedback"],
    assessment: ["Final Assessment", "Multiple-choice, short-answer, and practical application quiz"],
    report: ["Learning Report", "Comprehensive performance report, weak areas, and next topics"],
    library: ["Saved Repo Reports", "Real research reports stored inside src/deep_research_from_scratch/files/"],
    settings: ["API Setup & Settings", "Configure Groq (original default), Tavily Search, or optional Gemini / OpenAI keys"],
  };

  // ---------- Helpers ----------
  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderMarkdown(md) {
    if (!md) return "";
    const lines = String(md).replace(/\r\n/g, "\n").split("\n");
    let html = "";
    let inList = false;
    let inTable = false;

    const inline = (txt) =>
      esc(txt)
        .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
        .replace(/\*(.+?)\*/g, "<em>$1</em>")
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');

    const closeList = () => { if (inList) { html += "</ul>"; inList = false; } };
    const closeTable = () => { if (inTable) { html += "</tbody></table>"; inTable = false; } };

    for (let i = 0; i < lines.length; i++) {
      const raw = lines[i];
      const line = raw.trim();
      if (!line) { closeList(); closeTable(); continue; }

      if (line.startsWith("|") && line.endsWith("|")) {
        closeList();
        const cells = line.slice(1, -1).split("|").map((c) => c.trim());
        if (cells.every((c) => /^[-:]+$/.test(c))) continue;
        if (!inTable) {
          html += "<table><thead><tr>" + cells.map((c) => `<th>${inline(c)}</th>`).join("") + "</tr></thead><tbody>";
          inTable = true;
        } else {
          html += "<tr>" + cells.map((c) => `<td>${inline(c)}</td>`).join("") + "</tr>";
        }
        continue;
      } else {
        closeTable();
      }

      if (line.startsWith("### ")) { closeList(); html += `<h3>${inline(line.slice(4))}</h3>`; }
      else if (line.startsWith("## ")) { closeList(); html += `<h2>${inline(line.slice(3))}</h2>`; }
      else if (line.startsWith("# ")) { closeList(); html += `<h1>${inline(line.slice(2))}</h1>`; }
      else if (/^[-*•]\s+/.test(line)) {
        if (!inList) { html += "<ul>"; inList = true; }
        html += `<li>${inline(line.replace(/^[-*•]\s+/, ""))}</li>`;
      } else if (/^\d+\.\s+/.test(line)) {
        if (!inList) { html += "<ul>"; inList = true; }
        html += `<li>${inline(line.replace(/^\d+\.\s+/, ""))}</li>`;
      } else {
        closeList();
        html += `<p>${inline(line)}</p>`;
      }
    }
    closeList();
    closeTable();
    return html;
  }

  function toast(msg, type = "info") {
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = msg;
    $("#toastContainer").appendChild(el);
    setTimeout(() => el.remove(), 4500);
  }

  function setLoading(show, title = "Processing...", message = "Please wait while the AI agent completes this step.") {
    const ov = $("#loadingOverlay");
    $("#loadingTitle").textContent = title;
    $("#loadingMessage").textContent = message;
    ov.hidden = !show;
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const text = await res.text();
    let data = {};
    try { data = text ? JSON.parse(text) : {}; } catch { data = { detail: text }; }
    if (!res.ok) {
      throw new Error(data.detail || `Request failed (${res.status})`);
    }
    return data;
  }

  function formatDate(iso) {
    if (!iso) return "";
    try { return new Date(iso).toLocaleString(); } catch { return iso; }
  }

  function friendlyMode(mode) {
    const map = {
      tavily_web_research: "Live Tavily Web Research",
      full_langgraph_tavily: "Groq + Live Tavily Web Search",
      tavily_plus_llm: "LLM + Live Tavily Web Search",
      llm_synthesis_no_tavily: "LLM Synthesis (No Tavily Key)",
      saved_repo_report: "Saved Repository Report",
      not_configured: "API Key Needed",
    };
    return map[mode] || mode || "—";
  }

  // ---------- Navigation ----------
  function switchView(viewName) {
    state.activeView = viewName;
    $$(".view").forEach((v) => v.classList.remove("active"));
    const target = $(`#view-${viewName}`);
    if (target) target.classList.add("active");

    $$(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.view === viewName));
    const [title, sub] = VIEW_META[viewName] || ["Autonomous Learning Agent", ""];
    $("#pageTitle").textContent = title;
    $("#pageSubtitle").textContent = sub;
    $("#sidebar").classList.remove("open");

    if (viewName === "library") loadSavedReports();
    if (viewName === "settings") loadSettings();
  }

  // ---------- Status & Progress ----------
  function updateProgressUI() {
    const s = state.session;
    const steps = {
      research: false,
      material: false,
      checkpoints: false,
      feynman: false,
      assessment: false,
      report: false,
    };
    if (s) {
      steps.research = Boolean(s.research_report);
      steps.material = Boolean(s.learning_material);
      const cps = s.checkpoints || [];
      steps.checkpoints = cps.length > 0 && cps.every((c) => c.passed || c.skipped);
      steps.feynman = (s.feynman_attempts || []).length > 0;
      steps.assessment = Boolean(s.assessment_result);
      steps.report = Boolean(s.final_report_data);

      $("#activeTopicChip").hidden = false;
      $("#activeTopicName").textContent = s.topic;
      const passedCount = cps.filter((c) => c.passed).length;
      $("#navCheckpointBadge").hidden = false;
      $("#navCheckpointBadge").textContent = `${passedCount}/${cps.length}`;
    } else {
      $("#activeTopicChip").hidden = true;
      $("#navCheckpointBadge").hidden = true;
    }

    let doneCount = 0;
    $$(".p-step").forEach((el) => {
      const key = el.dataset.step;
      const done = Boolean(steps[key]);
      el.classList.toggle("done", done);
      if (done) doneCount++;
    });
    $("#overallProgressFill").style.width = `${Math.round((doneCount / 6) * 100)}%`;

    // Pipeline nodes on Workflow view
    const pipeMap = {
      scope: Boolean(s?.research_brief),
      understand: Boolean(s?.topic_understanding),
      research: Boolean(s?.research_report),
      material: Boolean(s?.learning_material),
      checkpoints: steps.checkpoints,
      feynman: steps.feynman,
      assessment: steps.assessment,
      report: steps.report,
    };
    $$(".pipe-node").forEach((el) => {
      el.classList.toggle("completed", Boolean(pipeMap[el.dataset.pipe]));
    });
  }

  async function refreshHealthAndDashboard() {
    try {
      const [h, sessRes] = await Promise.all([api("/api/health"), api("/api/sessions")]);
      state.health = h;
      const pill = $("#sidebarStatusPill");
      if (h.llm_configured) {
        pill.className = "status-pill ready";
        $("#sidebarStatusText").textContent = `Ready · ${h.active_provider}`;
        $("#apiWarningBanner").hidden = true;
      } else {
        pill.className = "status-pill missing";
        $("#sidebarStatusText").textContent = "API Key Needed";
        $("#apiWarningBanner").hidden = false;
      }
      $("#dashProviderVal").textContent = h.llm_configured ? h.active_provider.toUpperCase() : "Not Set";
      $("#dashModelVal").textContent = h.llm_configured ? h.active_model : "Add key in Settings";
      $("#dashTavilyVal").textContent = h.tavily_configured ? "Connected" : "Optional";
      $("#dashResearchModeVal").textContent = friendlyMode(h.research_mode);
      $("#dashReportsCount").textContent = String(h.saved_reports_count ?? 0);
      $("#dashSessionsCount").textContent = String(h.sessions_count ?? 0);

      renderRecentSessions(sessRes.sessions || []);
    } catch (err) {
      toast(`Backend connection error: ${err.message}`, "error");
    }
  }

  function renderRecentSessions(sessions) {
    const container = $("#recentSessionsList");
    if (!sessions.length) {
      container.innerHTML = '<p class="muted">No learning sessions yet. Enter a topic above to start!</p>';
      return;
    }
    container.innerHTML = sessions
      .slice(0, 8)
      .map(
        (s) => `
        <div class="list-item" data-load-session="${esc(s.session_id)}">
          <div>
            <h4>${esc(s.topic)}</h4>
            <p>Checkpoints: ${s.checkpoints_passed}/${s.checkpoints_total} · Feynman: ${s.feynman_attempts} · ${s.assessment_completed ? "Quiz Done" : "Quiz Pending"}</p>
          </div>
          <div style="display:flex;gap:6px;align-items:center;">
            <span class="pill ${s.report_generated ? "green" : "blue"}">${s.report_generated ? "Complete" : "Open"}</span>
            <button type="button" class="btn btn-danger btn-sm" data-del-session="${esc(s.session_id)}" title="Delete session">✕</button>
          </div>
        </div>`
      )
      .join("");

    container.querySelectorAll("[data-load-session]").forEach((el) => {
      el.addEventListener("click", async (e) => {
        if (e.target.closest("[data-del-session]")) return;
        await loadSession(el.dataset.loadSession);
      });
    });
    container.querySelectorAll("[data-del-session]").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const sid = btn.dataset.delSession;
        await api(`/api/sessions/${sid}`, { method: "DELETE" });
        if (state.session?.session_id === sid) {
          state.session = null;
          renderAllSessionViews();
        }
        toast("Session deleted.", "info");
        refreshHealthAndDashboard();
      });
    });
  }

  async function loadSession(sessionId) {
    setLoading(true, "Loading Learning Session...", "Restoring your progress and materials.");
    try {
      const s = await api(`/api/sessions/${sessionId}`);
      state.session = s;
      state.activeCheckpointIdx = Math.min(s.current_checkpoint_index || 0, Math.max(0, (s.checkpoints || []).length - 1));
      renderAllSessionViews();
      switchView("material");
      toast(`Loaded session: ${s.topic}`, "success");
    } catch (err) {
      toast(err.message, "error");
    } finally {
      setLoading(false);
    }
  }

  // ---------- Start Learning ----------
  async function handleStartLearning(e) {
    e.preventDefault();
    const topic = $("#topicInput").value.trim();
    const depth = $("#depthSelect").value;
    if (!topic) return;

    if (!state.health?.llm_configured) {
      toast("Please configure your GROQ_API_KEY (or Gemini/OpenAI) first in API Setup & Settings.", "error");
      switchView("settings");
      return;
    }

    setLoading(
      true,
      `Learning "${topic}"...`,
      "Running LangGraph scope brief → Topic Analysis → Autonomous Research → Study Guide → Checkpoints. This may take 20–60 seconds."
    );
    try {
      const session = await api("/api/learning/start", {
        method: "POST",
        body: JSON.stringify({ topic, depth }),
      });
      state.session = session;
      state.activeCheckpointIdx = 0;
      state.selectedFeynmanConcept = session.topic_understanding?.key_concepts?.[0] || session.topic;
      renderAllSessionViews();
      refreshHealthAndDashboard();
      switchView("workflow");
      toast(`Ready to learn: ${session.topic}`, "success");
    } catch (err) {
      toast(err.message, "error");
    } finally {
      setLoading(false);
    }
  }

  // ---------- Render All Session Views ----------
  function renderAllSessionViews() {
    updateProgressUI();
    renderWorkflowView();
    renderMaterialView();
    renderCheckpointsView();
    renderFeynmanView();
    renderAssessmentView();
    renderReportView();
  }

  function renderWorkflowView() {
    const s = state.session;
    if (!s) return;
    const tu = s.topic_understanding || {};
    $("#researchModeBadge").textContent = friendlyMode(s.research_mode);
    $("#traceCountBadge").textContent = `${(s.workflow_trace || []).length} steps`;

    $("#workflowBriefContent").innerHTML = `
      <div class="info-highlight">
        <h4>Topic: ${esc(tu.topic_title || s.topic)} · ${esc(tu.difficulty || "")} · ~${esc(tu.estimated_minutes || 30)} min</h4>
        <p>${esc(tu.summary || "")}</p>
      </div>
      <h4>Research Brief <span class="pill blue">Original Schema</span></h4>
      <p style="font-size:13.5px;color:var(--slate-700);">${esc(s.research_brief || "")}</p>
      <h4>Learning Objectives</h4>
      <ul class="feature-list">${(tu.learning_objectives || []).map((o) => `<li>${esc(o)}</li>`).join("")}</ul>
      <h4 style="margin-top:12px;">Key Concepts Mapped</h4>
      <div style="display:flex;flex-wrap:wrap;gap:6px;">
        ${(tu.key_concepts || []).map((c) => `<span class="pill blue">${esc(c)}</span>`).join("")}
      </div>
    `;

    $("#workflowTraceLog").innerHTML = (s.workflow_trace || [])
      .map(
        (t) => `
        <div class="trace-item ${t.status === "remediation" ? "remediation" : ""}">
          <strong>${esc(t.label)} <span class="pill ${t.origin.includes("Original") ? "blue" : "slate"}" style="margin-left:6px;">${esc(t.origin)}</span></strong>
          <div>${esc(t.detail)}</div>
          <small>Node: <code>${esc(t.node)}</code> · ${esc(formatDate(t.timestamp))}</small>
        </div>`
      )
      .join("");

    const sources = s.sources || [];
    if (sources.length) {
      $("#researchSourcesList").innerHTML = sources
        .map(
          (src, idx) => `
          <div class="question-box" style="background:var(--white);">
            <strong>[${idx + 1}] <a href="${esc(src.url)}" target="_blank" rel="noopener">${esc(src.title)}</a></strong>
            <p style="margin:6px 0 0;font-size:13px;color:var(--slate-600);">${esc(src.snippet)}</p>
          </div>`
        )
        .join("");
    } else {
      $("#researchSourcesList").innerHTML = `
        <div class="info-highlight">
          <h4>Saved Research Report Artifact</h4>
          <p>Report persisted at <code>src/deep_research_from_scratch/files/${esc(s.report_filename || "")}</code>.
          Mode: <strong>${esc(friendlyMode(s.research_mode))}</strong>.
          ${s.research_mode === "llm_synthesis_no_tavily" ? "Add a free <code>TAVILY_API_KEY</code> in Settings to attach live web citations." : ""}</p>
        </div>`;
    }
  }

  function renderMaterialView() {
    const s = state.session;
    if (!s || !s.learning_material) return;
    const m = s.learning_material;
    const tu = s.topic_understanding || {};
    $("#materialTitle").textContent = s.topic;
    $("#materialMeta").textContent = `${tu.difficulty || "Comprehensive"} Level · ~${tu.estimated_minutes || 30} min · Generated by ${s.provider}:${s.model}`;

    const body = $("#materialBody");
    const tab = state.materialTab;
    if (tab === "overview") {
      body.innerHTML = `
        <div class="info-highlight">
          <h4>Simple Definition</h4>
          <p>${esc(m.simple_definition)}</p>
        </div>
        <h3>Introduction</h3>
        <div class="markdown-body">${renderMarkdown(m.introduction)}</div>
        <h3>Detailed Explanation</h3>
        <div class="markdown-body">${renderMarkdown(m.detailed_explanation)}</div>
        <div class="info-highlight" style="margin-top:16px;background:var(--slate-50);border-left-color:var(--blue-900);">
          <h4>Summary</h4>
          <div class="markdown-body">${renderMarkdown(m.summary)}</div>
        </div>
        <div style="margin-top:18px;">
          <button class="btn btn-primary" data-goto="checkpoints">Proceed to Checkpoint Verification →</button>
        </div>`;
    } else if (tab === "concepts") {
      body.innerHTML = `
        <h3>Important Concepts</h3>
        <div class="concept-grid">
          ${(m.important_concepts || [])
            .map(
              (c) => `
              <div class="concept-card">
                <h4>${esc(c.term || c.name || "Concept")}</h4>
                <p>${esc(c.explanation || c.description || "")}</p>
              </div>`
            )
            .join("")}
        </div>`;
    } else if (tab === "examples") {
      body.innerHTML = `
        <div class="two-col">
          <div>
            <h3>Real-World Examples</h3>
            <ul class="feature-list">${(m.real_world_examples || []).map((x) => `<li>${esc(x)}</li>`).join("")}</ul>
          </div>
          <div>
            <h3>Practical Applications</h3>
            <ul class="feature-list">${(m.practical_applications || []).map((x) => `<li>${esc(x)}</li>`).join("")}</ul>
          </div>
        </div>`;
    } else if (tab === "proscons") {
      body.innerHTML = `
        <div class="two-col">
          <div class="card" style="background:var(--green-50);border-color:var(--green-200);margin:0;">
            <h3 style="color:var(--green-600);margin-top:0;">Advantages & Strengths</h3>
            <ul class="feature-list">${(m.advantages || []).map((x) => `<li>${esc(x)}</li>`).join("")}</ul>
          </div>
          <div class="card" style="background:var(--amber-50);border-color:var(--amber-200);margin:0;">
            <h3 style="color:var(--amber-600);margin-top:0;">Limitations & Challenges</h3>
            <ul class="feature-list">${(m.limitations || []).map((x) => `<li>${esc(x)}</li>`).join("")}</ul>
          </div>
        </div>`;
    } else if (tab === "fullreport") {
      body.innerHTML = `<div class="markdown-body">${renderMarkdown(s.research_report)}</div>`;
    }

    body.querySelectorAll("[data-goto]").forEach((btn) =>
      btn.addEventListener("click", () => switchView(btn.dataset.goto))
    );
  }

  function renderCheckpointsView() {
    const s = state.session;
    if (!s || !(s.checkpoints || []).length) return;
    const cps = s.checkpoints;
    const passed = cps.filter((c) => c.passed).length;
    $("#checkpointProgressPill").textContent = `${passed} / ${cps.length} Passed`;
    $("#checkpointProgressPill").className = `pill ${passed === cps.length ? "green" : "blue"}`;

    $("#checkpointStepper").innerHTML = cps
      .map((cp, i) => {
        let cls = "cp-tab";
        if (i === state.activeCheckpointIdx) cls += " active";
        if (cp.passed) cls += " passed";
        else if (cp.attempted) cls += " failed";
        const icon = cp.passed ? "✓" : cp.skipped ? "→" : cp.attempted ? "!" : i + 1;
        return `<button type="button" class="${cls}" data-cp-idx="${i}"><span>${icon}</span> ${esc(cp.name)}</button>`;
      })
      .join("");

    $("#checkpointStepper").querySelectorAll("[data-cp-idx]").forEach((b) => {
      b.addEventListener("click", () => {
        state.activeCheckpointIdx = Number(b.dataset.cpIdx);
        renderCheckpointsView();
      });
    });

    const cp = cps[state.activeCheckpointIdx];
    const hasRemediation = Boolean(cp.simplified_material) && !cp.passed;
    const materialHtml = `
      <div class="info-highlight">
        <h4>Checkpoint ${state.activeCheckpointIdx + 1}: ${esc(cp.name)}</h4>
        <p><strong>Objective:</strong> ${esc(cp.objective)}</p>
      </div>
      <div class="card" style="background:var(--slate-50);margin-bottom:14px;">
        <h4 style="margin:0 0 6px;color:var(--blue-900);">Study Material</h4>
        <p style="margin:0;font-size:14.2px;">${esc(cp.study_material)}</p>
      </div>
      ${
        hasRemediation
          ? `<div class="feynman-callout">
              <h4>Feynman Remediation Mode Activated (Score was ${cp.score}/100)</h4>
              <p>${esc(cp.simplified_material)}</p>
            </div>`
          : ""
      }
    `;

    const questionsHtml = (cp.quiz_questions || [])
      .map(
        (q, qi) => `
        <div class="question-box">
          <label for="cpAns_${qi}">Q${qi + 1}. ${esc(q)}</label>
          <textarea id="cpAns_${qi}" rows="2" placeholder="Write your answer in simple English...">${esc((cp.user_answers || [])[qi] || "")}</textarea>
        </div>`
      )
      .join("");

    let evalHtml = "";
    if (cp.attempted) {
      evalHtml = `
        <div class="eval-banner ${cp.passed ? "pass" : "fail"}">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;">
            <div>
              <div class="eval-score" style="color:${cp.passed ? "var(--green-600)" : "var(--amber-600)"};">
                Score: ${cp.score}/100 — ${cp.passed ? "Checkpoint Passed!" : "Review & Retry"}
              </div>
              <div style="font-size:13px;color:var(--slate-600);">Attempt #${cp.attempts || 1} · Pass mark: 70/100</div>
            </div>
            <div class="btn-group">
              ${
                cp.passed && state.activeCheckpointIdx < cps.length - 1
                  ? `<button type="button" class="btn btn-primary" id="cpNextBtn">Next Checkpoint →</button>`
                  : cp.passed
                  ? `<button type="button" class="btn btn-primary" data-goto="feynman">Proceed to Feynman Teach-Back →</button>`
                  : `<button type="button" class="btn btn-ghost btn-sm" id="cpSkipBtn">Skip & Continue Later</button>`
              }
            </div>
          </div>
          <p style="margin:10px 0 0;font-size:14px;"><strong>AI Feedback:</strong> ${esc(cp.feedback)}</p>
        </div>`;
    }

    $("#checkpointContent").innerHTML = `
      ${materialHtml}
      <form id="checkpointForm">
        ${questionsHtml}
        <div class="btn-group" style="margin-top:12px;">
          <button type="submit" class="btn btn-primary">${cp.attempted ? "Re-submit Answers for Evaluation" : "Submit Checkpoint Answers"}</button>
        </div>
      </form>
      ${evalHtml}
    `;

    $("#checkpointForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const answers = (cp.quiz_questions || []).map((_, qi) => $(`#cpAns_${qi}`).value.trim());
      if (answers.every((a) => !a)) {
        toast("Please answer the checkpoint questions before submitting.", "error");
        return;
      }
      setLoading(true, "Evaluating Checkpoint...", "Running LangGraph evaluate_submission node (and Feynman remediation if < 70).");
      try {
        const res = await api(`/api/learning/${s.session_id}/checkpoint/${state.activeCheckpointIdx}/submit`, {
          method: "POST",
          body: JSON.stringify({ answers }),
        });
        state.session = await api(`/api/sessions/${s.session_id}`);
        renderAllSessionViews();
        toast(
          res.passed
            ? `Passed checkpoint with ${res.score}/100!`
            : `Score ${res.score}/100 — Feynman simplified explanation generated for retry.`,
          res.passed ? "success" : "info"
        );
      } catch (err) {
        toast(err.message, "error");
      } finally {
        setLoading(false);
      }
    });

    $("#cpNextBtn")?.addEventListener("click", () => {
      state.activeCheckpointIdx = Math.min(state.activeCheckpointIdx + 1, cps.length - 1);
      renderCheckpointsView();
    });
    $("#cpSkipBtn")?.addEventListener("click", async () => {
      await api(`/api/learning/${s.session_id}/checkpoint/${state.activeCheckpointIdx}/advance`, { method: "POST" });
      state.session = await api(`/api/sessions/${s.session_id}`);
      state.activeCheckpointIdx = Math.min(state.activeCheckpointIdx + 1, cps.length - 1);
      renderAllSessionViews();
    });
    $("#checkpointContent").querySelectorAll("[data-goto]").forEach((b) =>
      b.addEventListener("click", () => switchView(b.dataset.goto))
    );
  }

  function renderFeynmanView() {
    const s = state.session;
    if (!s) return;
    const concepts = [s.topic, ...((s.topic_understanding?.key_concepts) || [])];
    if (!state.selectedFeynmanConcept) state.selectedFeynmanConcept = concepts[0];
    const attempts = (s.feynman_attempts || []).slice().reverse();
    const latest = attempts[0];

    $("#feynmanWorkspace").innerHTML = `
      <form id="feynmanForm" class="settings-form">
        <div class="form-group">
          <label for="feynmanConceptSelect">Choose a Concept to Teach Back</label>
          <select id="feynmanConceptSelect">
            ${concepts.map((c) => `<option value="${esc(c)}" ${c === state.selectedFeynmanConcept ? "selected" : ""}>${esc(c)}</option>`).join("")}
          </select>
        </div>
        <div class="form-group">
          <label for="feynmanExplanation">Explain It in Simple English (pretend you're teaching a 12-year-old)</label>
          <textarea id="feynmanExplanation" rows="5" placeholder="Avoid jargon! Explain what it is, how it works, and give an everyday analogy..."></textarea>
        </div>
        <div class="btn-group">
          <button type="submit" class="btn btn-primary">Evaluate My Feynman Explanation</button>
          <button type="button" class="btn btn-secondary" data-goto="assessment">Go to Final Assessment →</button>
        </div>
      </form>
      <div id="feynmanLatestResult">
        ${latest ? renderFeynmanEvalCard(latest) : ""}
      </div>
    `;

    $("#feynmanConceptSelect").addEventListener("change", (e) => {
      state.selectedFeynmanConcept = e.target.value;
    });
    $("#feynmanWorkspace").querySelectorAll("[data-goto]").forEach((b) =>
      b.addEventListener("click", () => switchView(b.dataset.goto))
    );

    $("#feynmanForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const concept = $("#feynmanConceptSelect").value;
      const explanation = $("#feynmanExplanation").value.trim();
      if (explanation.length < 15) {
        toast("Please write at least a sentence explaining the concept in your own words.", "error");
        return;
      }
      setLoading(true, "Evaluating Your Feynman Explanation...", "Checking clarity, simplicity, jargon usage, and conceptual accuracy.");
      try {
        const record = await api(`/api/learning/${s.session_id}/feynman/evaluate`, {
          method: "POST",
          body: JSON.stringify({ concept, explanation }),
        });
        state.session = await api(`/api/sessions/${s.session_id}`);
        renderAllSessionViews();
        toast(`Feynman score: ${record.evaluation.overall_score}/100`, record.evaluation.passed ? "success" : "info");
      } catch (err) {
        toast(err.message, "error");
      } finally {
        setLoading(false);
      }
    });

    $("#feynmanHistory").innerHTML = attempts.length
      ? attempts
          .map(
            (a) => `
          <div class="question-box" style="background:var(--white);">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
              <strong>${esc(a.concept)} · Attempt #${a.attempt_number}</strong>
              <span class="pill ${a.evaluation.passed ? "green" : "amber"}">${a.evaluation.overall_score}/100</span>
            </div>
            <p style="font-size:12.5px;color:var(--slate-600);margin:6px 0 4px;">"${esc(a.explanation.slice(0, 180))}${a.explanation.length > 180 ? "..." : ""}"</p>
            <small style="color:var(--slate-500);">Clarity: ${a.evaluation.clarity_score} · Accuracy: ${a.evaluation.accuracy_score}</small>
          </div>`
          )
          .join("")
      : '<p class="muted">No Feynman teach-back attempts yet. Submit your first explanation on the left!</p>';
  }

  function renderFeynmanEvalCard(record) {
    const ev = record.evaluation;
    return `
      <div class="eval-banner ${ev.passed ? "pass" : "fail"}" style="margin-top:18px;">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
          <strong>Latest Feedback — ${esc(record.concept)} (Attempt #${record.attempt_number})</strong>
          <span class="pill ${ev.passed ? "green" : "amber"}">${ev.passed ? "Great Simple Explanation!" : "Try Simplifying Again"}</span>
        </div>
        <div class="meter-grid">
          <div class="meter-card"><div class="m-val">${ev.overall_score}</div><div class="m-lbl">Overall</div></div>
          <div class="meter-card"><div class="m-val">${ev.clarity_score}</div><div class="m-lbl">Clarity</div></div>
          <div class="meter-card"><div class="m-val">${ev.accuracy_score}</div><div class="m-lbl">Accuracy</div></div>
        </div>
        <p style="margin:6px 0 10px;font-size:14px;">${esc(ev.feedback_summary)}</p>
        ${ev.jargon_detected?.length ? `<div style="margin-bottom:8px;"><strong style="font-size:13px;">Jargon to Simplify:</strong> ${ev.jargon_detected.map((j) => `<span class="pill red" style="margin-right:4px;">${esc(j)}</span>`).join("")}</div>` : ""}
        ${ev.strengths?.length ? `<div style="margin-bottom:8px;"><strong style="font-size:13px;">Strengths:</strong><ul>${ev.strengths.map((x) => `<li>${esc(x)}</li>`).join("")}</ul></div>` : ""}
        ${ev.misconceptions_or_gaps?.length ? `<div style="margin-bottom:8px;"><strong style="font-size:13px;">Gaps / Misconceptions:</strong><ul>${ev.misconceptions_or_gaps.map((x) => `<li>${esc(x)}</li>`).join("")}</ul></div>` : ""}
        <div class="info-highlight" style="margin:10px 0;">
          <h4>Simpler Feynman Explanation</h4>
          <p>${esc(ev.simpler_explanation)}</p>
        </div>
        <div class="info-highlight" style="margin:10px 0;background:var(--white);border-left-color:var(--blue-500);">
          <h4>Relatable Analogy</h4>
          <p>${esc(ev.relatable_analogy)}</p>
        </div>
        <p style="font-size:13.5px;margin:8px 0 0;"><strong>Explain Again Challenge:</strong> ${esc(ev.retry_prompt)}</p>
      </div>`;
  }

  function renderAssessmentView() {
    const s = state.session;
    if (!s) return;
    const a = s.assessment;
    const res = s.assessment_result;
    $("#regenerateAssessmentBtn").hidden = !a;

    if (!a) {
      $("#assessmentBody").innerHTML = `
        <div class="empty-state">
          <h3>Ready to Test Your Mastery of ${esc(s.topic)}?</h3>
          <p>Click <strong>Generate Assessment</strong> above to create 5 MCQs, 2 short-answer questions, and 1 practical challenge.</p>
        </div>`;
      return;
    }

    let html = "";
    if (res) {
      html += `
        <div class="report-hero" style="margin-bottom:18px;">
          <div>
            <h2 style="margin:0 0 4px;">Assessment Score: ${res.overall_score}/100</h2>
            <p style="margin:0;color:#dbeafe;">MCQs: ${res.mcq_correct}/${res.mcq_total} (${res.mcq_score}%) · Short Answers Avg: ${res.short_answer_avg}% · Practical: ${res.practical_result.score}%</p>
          </div>
          <div class="btn-group">
            <button class="btn btn-secondary" data-goto="report">Generate Learning Report →</button>
          </div>
        </div>`;
    }

    html += `<form id="assessmentForm"><h3>Part 1: Multiple-Choice Questions</h3>`;
    (a.mcqs || []).forEach((q, idx) => {
      const r = res?.mcq_results?.find((x) => x.id === q.id);
      html += `<div class="mcq-card"><h4>${idx + 1}. ${esc(q.question)} <span class="pill slate">${esc(q.concept)}</span></h4>`;
      (q.options || []).forEach((opt, oi) => {
        let cls = "mcq-option";
        let checked = "";
        if (r) {
          if (oi === r.correct_index) cls += " correct";
          else if (oi === r.selected_index && !r.is_correct) cls += " wrong";
          if (oi === r.selected_index) checked = "checked";
        }
        html += `
          <label class="${cls}">
            <input type="radio" name="mcq_${q.id}" value="${oi}" ${checked} ${r ? "disabled" : ""} />
            <span>${esc(opt)}</span>
          </label>`;
      });
      if (r) {
        html += `<p style="font-size:13px;margin:8px 0 0;color:var(--slate-700);"><strong>${r.is_correct ? "✓ Correct!" : "✗ Incorrect."}</strong> ${esc(r.explanation)}</p>`;
      }
      html += `</div>`;
    });

    html += `<h3>Part 2: Short-Answer Questions</h3>`;
    (a.short_answers || []).forEach((q, idx) => {
      const r = res?.short_answer_results?.find((x) => x.id === q.id);
      html += `
        <div class="question-box" style="background:var(--white);">
          <label for="sa_${q.id}">${idx + 1}. ${esc(q.question)} <span class="pill slate">${esc(q.concept)}</span></label>
          <textarea id="sa_${q.id}" rows="3" placeholder="Write your short answer..." ${r ? "disabled" : ""}>${esc(r?.user_answer || "")}</textarea>
          ${r ? `<div style="margin-top:8px;font-size:13px;"><strong>Score: ${r.score}/100</strong> — ${esc(r.feedback)}<br/><span class="muted"><strong>Sample Answer:</strong> ${esc(r.sample_answer)}</span></div>` : ""}
        </div>`;
    });

    const pq = a.practical_question;
    const pr = res?.practical_result;
    html += `
      <h3>Part 3: Practical Application Challenge</h3>
      <div class="question-box" style="background:var(--blue-50);border-color:var(--blue-100);">
        <p style="margin:0 0 6px;font-size:13.5px;"><strong>Scenario:</strong> ${esc(pq.scenario)}</p>
        <label for="practicalAns">${esc(pq.question)}</label>
        <textarea id="practicalAns" rows="4" placeholder="Describe your practical solution step-by-step..." ${pr ? "disabled" : ""}>${esc(pr?.user_answer || "")}</textarea>
        ${pr ? `<div style="margin-top:8px;font-size:13px;"><strong>Score: ${pr.score}/100</strong> — ${esc(pr.feedback)}<br/><span class="muted"><strong>Sample Solution:</strong> ${esc(pr.sample_answer)}</span></div>` : ""}
      </div>
      ${!res ? `<button type="submit" class="btn btn-primary btn-lg" style="margin-top:12px;">Submit & Grade Final Assessment</button>` : ""}
    </form>`;

    $("#assessmentBody").innerHTML = html;
    $("#assessmentBody").querySelectorAll("[data-goto]").forEach((b) =>
      b.addEventListener("click", () => switchView(b.dataset.goto))
    );

    $("#assessmentForm")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      const mcq_answers = {};
      (a.mcqs || []).forEach((q) => {
        const chosen = document.querySelector(`input[name="mcq_${q.id}"]:checked`);
        if (chosen) mcq_answers[String(q.id)] = Number(chosen.value);
      });
      const short_answers = {};
      (a.short_answers || []).forEach((q) => {
        short_answers[String(q.id)] = $(`#sa_${q.id}`).value.trim();
      });
      const practical_answer = $("#practicalAns").value.trim();

      setLoading(true, "Grading Final Assessment...", "Evaluating MCQs, short-answer responses, and practical scenario.");
      try {
        await api(`/api/learning/${s.session_id}/assessment/submit`, {
          method: "POST",
          body: JSON.stringify({ mcq_answers, short_answers, practical_answer }),
        });
        state.session = await api(`/api/sessions/${s.session_id}`);
        renderAllSessionViews();
        toast("Final assessment graded!", "success");
      } catch (err) {
        toast(err.message, "error");
      } finally {
        setLoading(false);
      }
    });
  }

  function renderReportView() {
    const s = state.session;
    const r = s?.final_report_data;
    $("#downloadReportBtn").hidden = !r;
    $("#printReportBtn").hidden = !r;
    if (!r) return;

    const m = r.metrics;
    const n = r.narrative;
    $("#reportBody").innerHTML = `
      <div class="report-hero">
        <div>
          <span class="pill" style="background:rgba(255,255,255,0.2);color:#fff;margin-bottom:6px;">${esc(n.overall_grade)}</span>
          <h2 style="margin:0 0 6px;">${esc(r.topic)}</h2>
          <p style="margin:0;color:#dbeafe;max-width:680px;">${esc(n.executive_summary)}</p>
        </div>
        <div class="score-ring">
          <strong>${r.overall_mastery_score}</strong>
          <small>/ 100 Mastery</small>
        </div>
      </div>

      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">Checkpoints Passed</div>
          <div class="kpi-value">${m.checkpoints_passed}/${m.checkpoints_total}</div>
          <div class="kpi-sub">Avg Score: ${m.checkpoint_average}/100</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Feynman Teach-Back</div>
          <div class="kpi-value">${m.feynman_attempts_count ? `${m.feynman_average}/100` : "—"}</div>
          <div class="kpi-sub">${m.feynman_attempts_count} attempt(s)</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Final Assessment</div>
          <div class="kpi-value">${m.final_assessment_score !== null ? `${m.final_assessment_score}/100` : "—"}</div>
          <div class="kpi-sub">${m.final_assessment_score !== null ? "Completed" : "Not yet taken"}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Research Mode</div>
          <div class="kpi-value" style="font-size:15px;">${esc(friendlyMode(r.research_mode))}</div>
          <div class="kpi-sub">${r.sources_count} web source(s)</div>
        </div>
      </div>

      <h3>Checkpoint Results</h3>
      <table class="data-table" style="margin-bottom:18px;">
        <thead><tr><th>Checkpoint</th><th>Attempts</th><th>Score</th><th>Status</th><th>Feynman Help</th></tr></thead>
        <tbody>
          ${m.checkpoints
            .map(
              (c) => `
              <tr>
                <td><strong>${esc(c.name)}</strong><br/><small class="muted">${esc(c.objective)}</small></td>
                <td>${c.attempts}</td>
                <td>${c.score}/100</td>
                <td><span class="pill ${c.passed ? "green" : c.skipped ? "slate" : c.attempted ? "amber" : "slate"}">${c.passed ? "Passed" : c.skipped ? "Skipped" : c.attempted ? "Needs Retry" : "Pending"}</span></td>
                <td>${c.used_feynman_remediation ? "Yes" : "No"}</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>

      <div class="two-col">
        <div class="card" style="background:var(--green-50);border-color:var(--green-200);margin:0;">
          <h4 style="margin-top:0;color:var(--green-600);">Strengths</h4>
          <ul class="feature-list">${(n.strengths || []).map((x) => `<li>${esc(x)}</li>`).join("")}</ul>
        </div>
        <div class="card" style="background:var(--amber-50);border-color:var(--amber-200);margin:0;">
          <h4 style="margin-top:0;color:var(--amber-600);">Weak Areas to Review</h4>
          <ul class="feature-list">${(n.weak_areas || []).map((x) => `<li>${esc(x)}</li>`).join("")}</ul>
        </div>
      </div>

      <div class="two-col" style="margin-top:16px;">
        <div class="card" style="margin:0;">
          <h4 style="margin-top:0;">Study Recommendations</h4>
          <ul class="feature-list">${(n.study_recommendations || []).map((x) => `<li>${esc(x)}</li>`).join("")}</ul>
        </div>
        <div class="card" style="margin:0;">
          <h4 style="margin-top:0;">Recommended Next Topics</h4>
          <div style="display:flex;flex-wrap:wrap;gap:8px;">
            ${(n.next_topics || [])
              .map((t) => `<button type="button" class="btn btn-secondary btn-sm" data-next-topic="${esc(t)}">${esc(t)} →</button>`)
              .join("")}
          </div>
        </div>
      </div>
    `;

    $("#reportBody").querySelectorAll("[data-next-topic]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("#topicInput").value = btn.dataset.nextTopic;
        switchView("dashboard");
        $("#topicInput").focus();
      });
    });
  }

  // ---------- Saved Reports Library ----------
  async function loadSavedReports() {
    try {
      const data = await api("/api/reports");
      const reports = data.reports || [];
      const listEl = $("#savedReportsList");
      if (!reports.length) {
        listEl.innerHTML = '<p class="muted">No saved markdown reports found.</p>';
        return;
      }
      listEl.innerHTML = reports
        .map(
          (r) => `
          <div class="list-item ${r.filename === state.selectedReportFilename ? "selected" : ""}" data-rep-file="${esc(r.filename)}">
            <div>
              <h4>${esc(r.title)}</h4>
              <p>${esc(r.filename)} · ${Math.round(r.size_bytes / 1024 * 10) / 10} KB</p>
            </div>
            <span class="pill blue">View</span>
          </div>`
        )
        .join("");
      listEl.querySelectorAll("[data-rep-file]").forEach((el) => {
        el.addEventListener("click", () => previewReport(el.dataset.repFile));
      });
    } catch (err) {
      toast(err.message, "error");
    }
  }

  async function previewReport(filename) {
    state.selectedReportFilename = filename;
    $$("#savedReportsList .list-item").forEach((el) =>
      el.classList.toggle("selected", el.dataset.repFile === filename)
    );
    try {
      const rep = await api(`/api/reports/${encodeURIComponent(filename)}`);
      $("#previewReportTitle").textContent = rep.title;
      $("#previewReportContent").innerHTML = renderMarkdown(rep.content);
      $("#learnFromReportBtn").hidden = false;
    } catch (err) {
      toast(err.message, "error");
    }
  }

  // ---------- Settings ----------
  async function loadSettings() {
    try {
      const s = await api("/api/settings");
      state.settings = s;
      $("#providerSelect").value = s.active_provider;
      populateModels(s.active_provider, s.active_model);

      Object.entries(s.keys || {}).forEach(([k, info]) => {
        const el = $(`#status_${k}`);
        if (!el) return;
        if (info.configured) {
          el.innerHTML = `<span class="pill green">Configured (${esc(info.preview)})</span>`;
        } else {
          el.innerHTML = `<span class="pill ${info.required ? "amber" : "slate"}">${info.required ? "Required" : "Not Set"}</span>`;
        }
      });
    } catch (err) {
      toast(err.message, "error");
    }
  }

  function populateModels(provider, selectedModel) {
    const models = state.settings?.providers?.[provider]?.models || [];
    $("#modelSelect").innerHTML = models
      .map((m) => `<option value="${esc(m)}" ${m === selectedModel ? "selected" : ""}>${esc(m)}</option>`)
      .join("");
  }

  // ---------- Bind Events ----------
  function bindEvents() {
    $$(".nav-item").forEach((btn) =>
      btn.addEventListener("click", () => switchView(btn.dataset.view))
    );
    $$("[data-goto]").forEach((btn) =>
      btn.addEventListener("click", () => switchView(btn.dataset.goto))
    );
    $("#menuToggle").addEventListener("click", () => $("#sidebar").classList.toggle("open"));
    $("#quickSettingsBtn").addEventListener("click", () => switchView("settings"));
    $("#bannerOpenSettings").addEventListener("click", () => switchView("settings"));
    $("#refreshSessionsBtn").addEventListener("click", refreshHealthAndDashboard);

    $$(".topic-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        $("#topicInput").value = chip.dataset.topic;
        $("#topicInput").focus();
      });
    });

    $("#startLearningForm").addEventListener("submit", handleStartLearning);

    $$("#materialTabs .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.materialTab = btn.dataset.mtab;
        $$("#materialTabs .tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderMaterialView();
      });
    });

    const genAssess = async (regen = false) => {
      if (!state.session) { toast("Start a learning topic first.", "error"); switchView("dashboard"); return; }
      setLoading(true, "Generating Final Assessment...", "Creating 5 MCQs, 2 short-answer questions, and 1 practical challenge.");
      try {
        await api(`/api/learning/${state.session.session_id}/assessment/generate`, {
          method: "POST",
          body: JSON.stringify({ regenerate: regen }),
        });
        state.session = await api(`/api/sessions/${state.session.session_id}`);
        renderAllSessionViews();
        toast("Assessment ready!", "success");
      } catch (err) {
        toast(err.message, "error");
      } finally {
        setLoading(false);
      }
    };
    $("#generateAssessmentBtn").addEventListener("click", () => genAssess(false));
    $("#regenerateAssessmentBtn").addEventListener("click", () => genAssess(true));

    $("#generateReportBtn").addEventListener("click", async () => {
      if (!state.session) { toast("Start a learning topic first.", "error"); switchView("dashboard"); return; }
      setLoading(true, "Compiling Learning Performance Report...", "Analyzing checkpoints, Feynman evaluations, and quiz results.");
      try {
        await api(`/api/learning/${state.session.session_id}/report/generate`, { method: "POST" });
        state.session = await api(`/api/sessions/${state.session.session_id}`);
        renderAllSessionViews();
        toast("Learning report generated!", "success");
      } catch (err) {
        toast(err.message, "error");
      } finally {
        setLoading(false);
      }
    });

    $("#downloadReportBtn").addEventListener("click", () => {
      if (!state.session) return;
      window.location.href = `/api/learning/${state.session.session_id}/report/download`;
    });
    $("#printReportBtn").addEventListener("click", () => window.print());

    $("#learnFromReportBtn").addEventListener("click", async () => {
      if (!state.selectedReportFilename) return;
      if (!state.health?.llm_configured) {
        toast("Please configure your GROQ_API_KEY (or Gemini/OpenAI) first.", "error");
        switchView("settings");
        return;
      }
      setLoading(true, "Building Course From Saved Report...", "Generating study guide and adaptive checkpoints using the original learning_agent pipeline.");
      try {
        const s = await api("/api/learning/from-report", {
          method: "POST",
          body: JSON.stringify({ filename: state.selectedReportFilename }),
        });
        state.session = s;
        state.activeCheckpointIdx = 0;
        renderAllSessionViews();
        refreshHealthAndDashboard();
        switchView("material");
        toast(`Course built from ${state.selectedReportFilename}`, "success");
      } catch (err) {
        toast(err.message, "error");
      } finally {
        setLoading(false);
      }
    });

    $("#providerSelect").addEventListener("change", (e) => {
      populateModels(e.target.value, "");
    });

    $("#settingsForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const payload = {
        provider: $("#providerSelect").value,
        model: $("#modelSelect").value,
        groq_api_key: $("#groqKeyInput").value.trim() || null,
        tavily_api_key: $("#tavilyKeyInput").value.trim() || null,
        google_api_key: $("#googleKeyInput").value.trim() || null,
        openai_api_key: $("#openaiKeyInput").value.trim() || null,
      };
      try {
        await api("/api/settings", { method: "POST", body: JSON.stringify(payload) });
        ["#groqKeyInput", "#tavilyKeyInput", "#googleKeyInput", "#openaiKeyInput"].forEach((s) => ($(s).value = ""));
        await loadSettings();
        await refreshHealthAndDashboard();
        toast("Settings saved locally to .env!", "success");
      } catch (err) {
        toast(err.message, "error");
      }
    });

    $("#testConnectionBtn").addEventListener("click", async () => {
      const box = $("#connectionTestResult");
      box.hidden = false;
      box.textContent = "Testing live API connectivity...";
      try {
        const res = await api("/api/settings/test", { method: "POST" });
        const llmBadge = res.llm.ok ? "✓ LLM Connected" : "✗ LLM Failed";
        const tavBadge = res.tavily.ok ? "✓ Tavily Connected" : res.tavily.configured ? "✗ Tavily Failed" : "○ Tavily Not Configured";
        box.innerHTML = `
          <div><strong>${llmBadge}</strong>: ${esc(res.llm.message)}</div>
          <div style="margin-top:6px;"><strong>${tavBadge}</strong>: ${esc(res.tavily.message)}</div>`;
        toast(res.llm.ok ? "Live LLM connection verified!" : "LLM connection test failed.", res.llm.ok ? "success" : "error");
      } catch (err) {
        box.textContent = `Test failed: ${err.message}`;
        toast(err.message, "error");
      }
    });
  }

  // ---------- Init ----------
  bindEvents();
  refreshHealthAndDashboard();
  loadSettings();
  updateProgressUI();
})();

