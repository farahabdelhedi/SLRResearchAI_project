import {
    escapeHtml,
    getStatusLabel,
    sessionService,
} from "../services/session.service.js";

export function renderSidebar(container, state) {
    const sessions = state.sessions || [];
    const apiDotClass =
        state.apiConnected === true
            ? "completed"
            : state.apiConnected === false
                ? "failed"
                : "pending";
    const apiLabel =
        state.apiConnected === true
            ? "Backend FastAPI connecté"
            : state.apiConnected === false
                ? "Backend déconnecté"
                : "Vérification API...";

    container.innerHTML = `
        <div class="sidebar-brand">
            <div class="brand-mark">SR</div>
            <div>
                <div class="brand-title">SLRResearchAI</div>
                <div class="brand-subtitle">Multi-Agent SLR Platform</div>
            </div>
        </div>

        <nav class="sidebar-nav">
            <button type="button" class="nav-btn ${state.view === "new-project" ? "active" : ""}" data-nav="new-project">
                <span>+ Nouvelle revue SLR</span>
            </button>
            <button type="button" class="nav-btn ${state.view === "sessions" ? "active" : ""}" data-nav="sessions">
                <span>Sessions enregistrées</span>
                <span class="tag" style="background: rgba(255,255,255,0.12); color: #fff; border: none;">${sessions.length}</span>
            </button>
            ${
                state.activeSessionId
                    ? `<button type="button" class="nav-btn ${state.view === "dashboard" ? "active" : ""}" data-nav="dashboard">
                        <span>Dashboard actif</span>
                    </button>`
                    : ""
            }
        </nav>

        <div class="sidebar-section-label">Études récentes</div>
        <div class="sidebar-sessions">
            ${
                sessions.length === 0
                    ? `<div style="padding: 8px 10px; font-size: 12px; color: #94a3b8;">Aucune session enregistrée.</div>`
                    : sessions
                        .slice(0, 12)
                        .map((item) => {
                            const isActive = item.session_id === state.activeSessionId && state.view === "dashboard";
                            const badgeStatus = item.is_running ? "running" : item.status;
                            return `
                                <button type="button" class="sidebar-session-item ${isActive ? "active" : ""}" data-session-id="${escapeHtml(item.session_id)}">
                                    <div class="sidebar-session-title">${escapeHtml(item.topic)}</div>
                                    <div class="sidebar-session-meta">
                                        <span>${escapeHtml(getStatusLabel(badgeStatus))}</span>
                                        <span>${escapeHtml(item.current_step)}</span>
                                    </div>
                                </button>
                            `;
                        })
                        .join("")
            }
        </div>

        <div class="sidebar-footer">
            <span class="badge badge-${apiDotClass}" style="padding: 2px 8px;">
                <span class="dot ${state.isPolling ? "dot-pulse" : ""}"></span>
                ${escapeHtml(apiLabel)}
            </span>
        </div>
    `;

    container.querySelectorAll("[data-nav]").forEach((btn) => {
        btn.addEventListener("click", () => {
            const target = btn.getAttribute("data-nav");
            if (target === "new-project") {
                sessionService.showNewProjectView();
            } else if (target === "sessions") {
                sessionService.showSessionsView();
            } else if (target === "dashboard" && state.activeSessionId) {
                sessionService.selectSession(state.activeSessionId);
            }
        });
    });

    container.querySelectorAll("[data-session-id]").forEach((btn) => {
        btn.addEventListener("click", () => {
            const id = btn.getAttribute("data-session-id");
            if (id) sessionService.selectSession(id);
        });
    });
}
