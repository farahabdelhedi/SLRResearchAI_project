import {
    escapeHtml,
    formatDateTime,
    getStatusLabel,
    sessionService,
} from "../services/session.service.js";

let statusFilter = "all";

export function renderSessionsPage(container, state) {
    const sessions = state.sessions || [];
    const filtered = sessions.filter((item) => {
        const eff = item.is_running ? "in_progress" : item.status;
        if (statusFilter === "all") return true;
        return eff === statusFilter;
    });

    const filterButtons = [
        { id: "all", label: "Toutes" },
        { id: "waiting_for_human", label: "En attente humaine" },
        { id: "in_progress", label: "En cours" },
        { id: "completed", label: "Terminées" },
        { id: "failed", label: "En erreur" },
    ]
        .map(
            (btn) => `
        <button type="button" class="filter-chip ${statusFilter === btn.id ? "active" : ""}" data-session-filter="${escapeHtml(btn.id)}">
            ${escapeHtml(btn.label)}
        </button>
    `,
        )
        .join("");

    const cardsHtml =
        filtered.length === 0
            ? `<div class="card"><div class="card-body" style="text-align: center; color: var(--text-muted);">Aucune session ne correspond à ce filtre.</div></div>`
            : `<div class="sessions-grid">
                ${filtered
                    .map((item) => {
                        const effectiveStatus = item.is_running ? "running" : item.status;
                        return `
                            <article class="card">
                                <div class="card-header">
                                    <div style="min-width: 0;">
                                        <div class="card-title" style="white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">${escapeHtml(item.topic)}</div>
                                        <div class="card-subtitle">Session <code class="mono">${escapeHtml(item.session_id.slice(0, 8))}</code></div>
                                    </div>
                                    <span class="badge badge-${escapeHtml(effectiveStatus)}">
                                        <span class="dot ${item.is_running ? "dot-pulse" : ""}"></span>
                                        ${escapeHtml(getStatusLabel(effectiveStatus))}
                                    </span>
                                </div>
                                <div class="card-body">
                                    <p style="font-size: 12.5px; color: var(--text-secondary); margin-bottom: 12px;">
                                        ${escapeHtml(item.objective)}
                                    </p>
                                    <div class="kv-grid" style="margin-bottom: 12px;">
                                        <div class="kv-box">
                                            <div class="kv-label">Étape courante</div>
                                            <div class="kv-value">${escapeHtml(item.current_step)}</div>
                                        </div>
                                        <div class="kv-box">
                                            <div class="kv-label">Dernière MAJ</div>
                                            <div class="kv-value" style="font-size: 11.5px;">${escapeHtml(formatDateTime(item.updated_at))}</div>
                                        </div>
                                    </div>
                                    ${
                                        item.error_message
                                            ? `<div class="alert alert-error" style="margin-bottom: 12px; font-size: 12px;">${escapeHtml(item.error_message)}</div>`
                                            : ""
                                    }
                                    <button type="button" class="btn btn-primary btn-sm" data-open-session="${escapeHtml(item.session_id)}">
                                        ${item.status === "waiting_for_human" ? "Intervenir / Reprendre" : "Ouvrir la session"}
                                    </button>
                                </div>
                            </article>
                        `;
                    })
                    .join("")}
               </div>`;

    container.innerHTML = `
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 18px;">
            <div class="chip-list">${filterButtons}</div>
            <button type="button" id="reload-sessions-btn" class="btn btn-secondary btn-sm">Rafraîchir la liste</button>
        </div>
        ${cardsHtml}
    `;

    container.querySelectorAll("[data-session-filter]").forEach((btn) => {
        btn.addEventListener("click", () => {
            statusFilter = btn.getAttribute("data-session-filter");
            renderSessionsPage(container, state);
        });
    });

    container.querySelector("#reload-sessions-btn")?.addEventListener("click", () => {
        sessionService.loadSessions();
    });

    container.querySelectorAll("[data-open-session]").forEach((btn) => {
        btn.addEventListener("click", () => {
            sessionService.selectSession(btn.getAttribute("data-open-session"));
        });
    });
}
