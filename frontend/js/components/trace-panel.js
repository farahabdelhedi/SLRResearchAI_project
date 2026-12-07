import {
    escapeHtml,
    formatDateTime,
    formatDuration,
    sessionService,
} from "../services/session.service.js";

const TRACE_FILTERS = [
    { id: "all", label: "All Events" },
    { id: "orchestrator", label: "Orchestrator" },
    { id: "agent", label: "Agents" },
    { id: "human", label: "Human Decisions" },
    { id: "error", label: "Errors" },
    { id: "retry_repair", label: "Retries & Repairs" },
];

function matchesFilter(event, filterId) {
    if (filterId === "all") return true;
    if (filterId === "orchestrator") return event.category === "orchestrator";
    if (filterId === "agent") return event.category === "agent";
    if (filterId === "human") return event.category === "human";
    if (filterId === "error") return event.is_error || event.category === "error";
    if (filterId === "retry_repair") return Boolean(event.is_retry_or_repair);
    return true;
}

function categoryClass(event) {
    if (event.is_error || event.category === "error") return "cat-error";
    return `cat-${event.category}`;
}

export function renderTracePanel(container, state) {
    const traceData = state.traceData;
    const events = traceData?.events || [];
    const activeFilter = state.traceFilter || "all";
    const filteredEvents = events.filter((event) => matchesFilter(event, activeFilter));
    const expandedIds = state.expandedTraceIds || new Set();

    const filtersHtml = TRACE_FILTERS.map((filter) => {
        const count = events.filter((e) => matchesFilter(e, filter.id)).length;
        return `
            <button type="button" class="filter-chip ${activeFilter === filter.id ? "active" : ""}" data-trace-filter="${escapeHtml(filter.id)}">
                ${escapeHtml(filter.label)} (${count})
            </button>
        `;
    }).join("");

    const eventsHtml =
        filteredEvents.length === 0
            ? `<div style="padding: 20px; text-align: center; color: var(--text-muted); font-size: 12.5px;">
                    Aucun événement enregistré pour ce filtre.
               </div>`
            : filteredEvents
                  .map((event) => {
                      const isExpanded = expandedIds.has(event.id);
                      const timeText = event.timestamp
                          ? formatDateTime(event.timestamp)
                          : "Sous-trace interne";
                      return `
                        <article class="trace-event ${categoryClass(event)}">
                            <div class="trace-event-header">
                                <div class="trace-event-title">${escapeHtml(event.title)}</div>
                                <div class="trace-event-time">${escapeHtml(timeText)}</div>
                            </div>
                            ${
                                event.summary
                                    ? `<div class="trace-event-summary">${escapeHtml(event.summary)}</div>`
                                    : ""
                            }
                            <div class="trace-event-tags">
                                <span class="tag">${escapeHtml(event.actor)}</span>
                                ${event.step ? `<span class="tag">step: ${escapeHtml(event.step)}</span>` : ""}
                                ${
                                    event.duration_seconds !== null && event.duration_seconds !== undefined
                                        ? `<span class="tag">durée: ${escapeHtml(formatDuration(event.duration_seconds))}</span>`
                                        : ""
                                }
                                ${event.attempt ? `<span class="tag">tentative #${escapeHtml(event.attempt)}</span>` : ""}
                                ${event.revision ? `<span class="tag">révision #${escapeHtml(event.revision)}</span>` : ""}
                                ${event.is_retry_or_repair ? `<span class="tag" style="color: #b45309; background: #fef3c7;">Retry / Repair</span>` : ""}
                            </div>
                            <div style="margin-top: 8px;">
                                <button type="button" class="btn btn-secondary btn-sm" data-toggle-trace="${escapeHtml(event.id)}">
                                    ${isExpanded ? "Masquer les détails" : "Voir les détails"}
                                </button>
                            </div>
                            ${
                                isExpanded
                                    ? `<pre class="trace-details-pre mono">${escapeHtml(JSON.stringify(event.details, null, 2))}</pre>`
                                    : ""
                            }
                        </article>
                      `;
                  })
                  .join("");

    container.innerHTML = `
        <div class="card">
            <div class="card-header">
                <div>
                    <div class="card-title">Execution Trace / Agent Activity</div>
                    <div class="card-subtitle">Décisions du Supervisor, exécutions des Workers et traces réelles des agents.</div>
                </div>
                ${
                    traceData?.is_running
                        ? `<span class="badge badge-running"><span class="dot dot-pulse"></span>Live</span>`
                        : ""
                }
            </div>
            <div class="trace-filters">${filtersHtml}</div>
            <div class="trace-list">${eventsHtml}</div>
        </div>
    `;

    container.querySelectorAll("[data-trace-filter]").forEach((btn) => {
        btn.addEventListener("click", () => {
            sessionService.setTraceFilter(btn.getAttribute("data-trace-filter"));
        });
    });

    container.querySelectorAll("[data-toggle-trace]").forEach((btn) => {
        btn.addEventListener("click", () => {
            sessionService.toggleTraceExpanded(btn.getAttribute("data-toggle-trace"));
        });
    });
}
