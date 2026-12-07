import { orchestrationApi } from "../api/orchestration.api.js";
import { escapeHtml, sessionService } from "../services/session.service.js";
import { setState } from "../services/state.service.js";

export function renderScreeningReview(container, slrState, loadingAction) {
    const result = slrState.screening_result;
    const queue = result?.human_review_queue || [];
    if (!result || queue.length === 0) {
        container.innerHTML = "";
        return;
    }

    const papersById = new Map(
        (result.deduplication?.unique_papers || []).map((paper) => [paper.id, paper]),
    );
    const comparisonsById = new Map(
        (result.title_abstract_decisions || []).map((comp) => [comp.paper_id, comp]),
    );

    const cardsHtml = queue
        .map((paperId) => {
            const paper = papersById.get(paperId);
            const comp = comparisonsById.get(paperId);
            return `
                <div class="review-card" data-screening-paper="${escapeHtml(paperId)}">
                    <div style="display: flex; justify-content: space-between; gap: 10px; align-items: flex-start;">
                        <div>
                            <div style="font-weight: 700; color: var(--navy-900);">${escapeHtml(paper?.title || paperId)}</div>
                            <div class="card-subtitle">ID : <code class="mono">${escapeHtml(paperId)}</code> · Source : ${escapeHtml(paper?.source || "—")}</div>
                        </div>
                        <span class="badge badge-waiting_for_human">Décision requise</span>
                    </div>
                    ${
                        paper?.abstract
                            ? `<p style="margin: 10px 0; font-size: 12.5px; color: var(--text-secondary);">${escapeHtml(paper.abstract)}</p>`
                            : ""
                    }
                    ${
                        comp
                            ? `<div class="chip-list" style="margin-bottom: 10px;">
                                <span class="tag">Déterministe : ${escapeHtml(comp.deterministic_decision?.decision)}</span>
                                <span class="tag">LLM : ${escapeHtml(comp.llm_decision?.decision)} (${Math.round((comp.llm_decision?.confidence || 0) * 100)}%)</span>
                                <span class="tag">Fusion : ${escapeHtml(comp.final_decision)}</span>
                                ${comp.escalation_reason ? `<span class="tag">Motif : ${escapeHtml(comp.escalation_reason)}</span>` : ""}
                            </div>`
                            : ""
                    }
                    <div style="display: grid; grid-template-columns: 180px 1fr; gap: 10px; align-items: start;">
                        <div>
                            <label class="form-label">Décision</label>
                            <select class="form-control screening-decision-select" data-paper-id="${escapeHtml(paperId)}">
                                <option value="">Choisir...</option>
                                <option value="include">Include</option>
                                <option value="exclude">Exclude</option>
                            </select>
                        </div>
                        <div>
                            <label class="form-label">Justification obligatoire</label>
                            <input type="text" class="form-control screening-reason-input" data-paper-id="${escapeHtml(paperId)}" placeholder="Justification scientifique de votre décision..." />
                        </div>
                    </div>
                </div>
            `;
        })
        .join("");

    container.innerHTML = `
        <section class="human-validation-banner">
            <div class="human-validation-header">
                <div>
                    <div class="human-validation-title">Human Validation Required · Title & Abstract Screening (${queue.length} article${queue.length > 1 ? "s" : ""})</div>
                    <div style="font-size: 13px; color: #78350f; margin-top: 4px;">
                        Les classifieurs automatiques nécessitent une décision humaine individuelle (include / exclude + justification) pour chaque article en attente.
                    </div>
                </div>
                <span class="badge badge-waiting_for_human">File de révision : ${queue.length}</span>
            </div>

            ${cardsHtml}

            <div class="review-actions">
                <button type="button" id="screening-submit-btn" class="btn btn-primary" ${loadingAction ? "disabled" : ""}>
                    ${loadingAction === "screening-review" ? '<span class="spinner"></span> Envoi...' : "Soumettre les décisions et reprendre"}
                </button>
            </div>
        </section>
    `;

    container.querySelector("#screening-submit-btn")?.addEventListener("click", async () => {
        const decisions = [];
        for (const paperId of queue) {
            const decision = container.querySelector(`.screening-decision-select[data-paper-id="${CSS.escape(paperId)}"]`)?.value;
            const reason = (container.querySelector(`.screening-reason-input[data-paper-id="${CSS.escape(paperId)}"]`)?.value || "").trim();
            if (!decision || !reason) {
                setState({
                    banner: {
                        type: "error",
                        text: `Décision et justification obligatoires pour l'article ${paperId}.`,
                    },
                });
                return;
            }
            decisions.push({ paper_id: paperId, decision, reason });
        }

        setState({ loadingAction: "screening-review", banner: null });
        try {
            await orchestrationApi.reviewScreening(slrState.session_id, decisions);
            setState({ loadingAction: null });
            await sessionService.resumeActiveSession();
        } catch (error) {
            setState({ loadingAction: null, banner: { type: "error", text: error.message } });
        }
    });
}
