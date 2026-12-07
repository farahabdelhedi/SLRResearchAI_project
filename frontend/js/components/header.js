import {
    escapeHtml,
    formatDateTime,
    getStatusLabel,
    sessionService,
} from "../services/session.service.js";

function isHumanReviewReadyToResume(slrState) {
    if (!slrState || slrState.status !== "waiting_for_human") return false;
    if (slrState.current_step === "research_questions") {
        return slrState.human_question_approval !== "pending";
    }
    if (slrState.current_step === "screening_criteria") {
        return slrState.human_criteria_approval === "approved" || slrState.human_criteria_approval === "rejected";
    }
    if (slrState.current_step === "screening") {
        return slrState.screening_result && (slrState.screening_result.human_review_queue || []).length === 0;
    }
    if (slrState.current_step === "full_text_eligibility") {
        return slrState.download_eligibility && (slrState.download_eligibility.human_review_queue || []).length === 0;
    }
    return false;
}

export function renderHeader(container, state) {
    const slr = state.slrState;

    if (state.view === "dashboard" && slr) {
        const running = Boolean(state.traceData?.is_running) || slr.status === "in_progress";
        const effectiveStatus = running ? "running" : slr.status;
        const canResume =
            (slr.status === "waiting_for_human" && isHumanReviewReadyToResume(slr)) ||
            (slr.status === "in_progress" && !state.traceData?.is_running);

        container.innerHTML = `
            <div class="topbar-left">
                <div class="topbar-title">${escapeHtml(slr.topic)}</div>
                <div class="topbar-meta">
                    <span>Session : <code class="mono">${escapeHtml(slr.session_id.slice(0, 8))}</code></span>
                    <span>Projet : <code class="mono">${escapeHtml((slr.project_id || "—").slice(0, 12))}</code></span>
                    <span>Étape courante : <strong>${escapeHtml(slr.current_step)}</strong></span>
                    <span>Mise à jour : ${escapeHtml(formatDateTime(slr.updated_at))}</span>
                </div>
            </div>
            <div class="topbar-actions">
                <span class="badge badge-${escapeHtml(effectiveStatus)}">
                    <span class="dot ${running ? "dot-pulse" : ""}"></span>
                    ${escapeHtml(getStatusLabel(effectiveStatus))}
                </span>
                <button type="button" id="refresh-session-btn" class="btn btn-secondary btn-sm">
                    Actualiser
                </button>
                ${
                    canResume
                        ? `<button type="button" id="header-resume-btn" class="btn btn-primary btn-sm" ${state.loadingAction === "resume" ? "disabled" : ""}>
                            ${state.loadingAction === "resume" ? '<span class="spinner"></span> Reprise...' : "Reprendre l'orchestration"}
                        </button>`
                        : ""
                }
            </div>
        `;

        container.querySelector("#refresh-session-btn")?.addEventListener("click", () => {
            sessionService.refreshActiveSession();
        });
        container.querySelector("#header-resume-btn")?.addEventListener("click", () => {
            sessionService.resumeActiveSession();
        });
        return;
    }

    const pageTitle =
        state.view === "sessions"
            ? "Historique et reprise des sessions SLR"
            : "Nouvelle Systematic Literature Review";
    const pageSubtitle =
        state.view === "sessions"
            ? "Consultez les revues en cours, suspendues, terminées ou en erreur."
            : "Configurez votre sujet, votre objectif scientifique et votre contexte pour lancer l'architecture Supervisor–Workers.";

    container.innerHTML = `
        <div class="topbar-left">
            <div class="topbar-title">${escapeHtml(pageTitle)}</div>
            <div class="topbar-meta"><span>${escapeHtml(pageSubtitle)}</span></div>
        </div>
        <div class="topbar-actions">
            <button type="button" id="top-new-btn" class="btn btn-primary btn-sm">+ Nouvelle SLR</button>
        </div>
    `;

    container.querySelector("#top-new-btn")?.addEventListener("click", () => {
        sessionService.showNewProjectView();
    });
}
