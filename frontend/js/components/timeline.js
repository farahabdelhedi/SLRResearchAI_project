import {
    WORKFLOW_STEPS,
    computeStepInfo,
    escapeHtml,
    formatDuration,
    getStatusLabel,
    sessionService,
} from "../services/session.service.js";

function stepMarkerSymbol(status, order) {
    if (status === "completed") return "✓";
    if (status === "failed") return "!";
    if (status === "waiting_for_human") return "⏸";
    if (status === "running") return "●";
    return String(order);
}

export function renderTimeline(container, state) {
    const slrState = state.slrState;
    const traceData = state.traceData;

    const stepsHtml = WORKFLOW_STEPS.map((stepDef) => {
        const info = computeStepInfo(stepDef, slrState, traceData);
        const isSelected = state.selectedStep === stepDef.id;
        return `
            <button type="button" class="timeline-step ${isSelected ? "selected" : ""}" data-step-id="${escapeHtml(stepDef.id)}">
                <div class="step-marker ${escapeHtml(info.status)}">
                    ${stepMarkerSymbol(info.status, stepDef.order)}
                </div>
                <div class="timeline-step-body">
                    <div class="timeline-step-top">
                        <span class="timeline-step-name">${escapeHtml(stepDef.label)}</span>
                        <span class="badge badge-${escapeHtml(info.status)}">${escapeHtml(getStatusLabel(info.status))}</span>
                    </div>
                    <div class="timeline-step-meta">
                        <span>${escapeHtml(stepDef.worker)}</span>
                        ${info.durationSeconds !== null ? `<span>· ${escapeHtml(formatDuration(info.durationSeconds))}</span>` : ""}
                        ${info.executions.length > 1 ? `<span>· ${info.executions.length} exécutions</span>` : ""}
                    </div>
                    ${
                        info.summary
                            ? `<div style="font-size: 11.5px; color: var(--text-secondary); margin-top: 4px;">${escapeHtml(info.summary)}</div>`
                            : ""
                    }
                </div>
            </button>
        `;
    }).join("");

    container.innerHTML = `
        <div class="card">
            <div class="card-header">
                <div>
                    <div class="card-title">Pipeline SLR (${WORKFLOW_STEPS.length} étapes)</div>
                    <div class="card-subtitle">Cliquez sur une étape pour inspecter son exécution et ses résultats.</div>
                </div>
            </div>
            <div class="card-body" style="padding: 14px;">
                <div class="timeline-list">
                    ${stepsHtml}
                </div>
            </div>
        </div>
    `;

    container.querySelectorAll("[data-step-id]").forEach((btn) => {
        btn.addEventListener("click", () => {
            const stepId = btn.getAttribute("data-step-id");
            if (stepId) sessionService.selectStep(stepId);
        });
    });
}
