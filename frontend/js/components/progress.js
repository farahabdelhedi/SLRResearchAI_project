import {
    computeOverallProgress,
    escapeHtml,
    getStatusLabel,
} from "../services/session.service.js";

export function renderProgress(slrState, traceData) {
    const progress = computeOverallProgress(slrState);
    const isRunning = Boolean(traceData?.is_running) || slrState.status === "in_progress";
    const barClass =
        slrState.status === "completed"
            ? "completed"
            : slrState.status === "failed"
                ? "failed"
                : "";

    const supervisorExplain =
        slrState.status === "waiting_for_human"
            ? "Processus suspendu par le Supervisor en attente d'une décision du chercheur."
            : slrState.status === "completed"
                ? "Toutes les étapes de la revue systématique ont été validées."
                : slrState.status === "failed"
                    ? "L'orchestration s'est arrêtée suite à une erreur ou un rejet."
                    : isRunning
                        ? "Le Supervisor pilote l'exécution des agents spécialisés..."
                        : "Session prête pour reprise.";

    return `
        <section class="card progress-card">
            <div class="card-body" style="padding: 16px 20px;">
                <div class="progress-header">
                    <div>
                        <strong style="color: var(--navy-900);">Progression globale : ${progress.completedCount} / ${progress.totalCount} étapes confirmées (${progress.percent}%)</strong>
                        <div class="card-subtitle">${escapeHtml(supervisorExplain)}</div>
                    </div>
                    <div class="chip-list">
                        <span class="tag">Statut : ${escapeHtml(getStatusLabel(isRunning ? "running" : slrState.status))}</span>
                        <span class="tag">Révisions : ${escapeHtml(slrState.revision_count ?? 0)} / ${escapeHtml(slrState.max_revisions ?? 0)}</span>
                        <span class="tag">Décisions Supervisor : ${(slrState.supervisor_decisions || []).length}</span>
                    </div>
                </div>
                <div class="progress-track" role="progressbar" aria-valuenow="${progress.percent}" aria-valuemin="0" aria-valuemax="100">
                    <div class="progress-fill ${barClass}" style="width: ${progress.percent}%"></div>
                </div>
            </div>
        </section>
    `;
}
