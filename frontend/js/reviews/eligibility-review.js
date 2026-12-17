import { orchestrationApi } from "../api/orchestration.api.js";
import { escapeHtml, sessionService } from "../services/session.service.js";
import { setState } from "../services/state.service.js";

export function renderEligibilityReview(container, slrState, loadingAction) {
    const result = slrState.download_eligibility;
    const queue = result?.human_review_queue || [];
    if (!result || queue.length === 0) {
        container.innerHTML = "";
        return;
    }

    const papersById = new Map(
        (result.papers || []).map((item) => [item.paper_id, item]),
    );
    const metaById = new Map(
        (slrState.screening_result?.selected_papers || []).map((paper) => [paper.id, paper]),
    );

    const cardsHtml = queue
        .map((paperId) => {
            const item = papersById.get(paperId);
            const meta = metaById.get(paperId);
            const extraction = item?.extraction;
            const hasExtractedText = Boolean(extraction?.full_text?.trim());
            const hasUnextractedPages = Boolean(
                extraction?.pages?.some((page) => !page.success),
            );
            const extractionWarning = extraction?.error;

            return `
                <div class="review-card">
                    <div style="display: flex; justify-content: space-between; gap: 10px; align-items: flex-start;">
                        <div>
                            <div style="font-weight: 700; color: var(--navy-900);">${escapeHtml(meta?.title || paperId)}</div>
                            <div class="card-subtitle">ID : <code class="mono">${escapeHtml(paperId)}</code> · Statut : ${escapeHtml(item?.status || "—")} · PDF : ${escapeHtml(item?.retrieval?.status || "—")}</div>
                        </div>
                        <span class="badge ${hasExtractedText ? "badge-waiting_for_human" : "badge-failed"}">
                            ${hasExtractedText ? (hasUnextractedPages ? "Texte partiel" : "Texte extrait") : "Extraction PDF indisponible"}
                        </span>
                    </div>

                    ${
                        item?.error
                            ? `<div class="alert alert-error" style="margin: 10px 0;">${escapeHtml(item.error)}</div>`
                            : ""
                    }

                    ${
                        hasExtractedText && extractionWarning
                            ? `<div class="alert alert-warning" style="margin: 10px 0;">Texte disponible transmis à l'évaluation; certaines pages n'ont pas pu être extraites : ${escapeHtml(extractionWarning)}</div>`
                            : ""
                    }

                    ${
                        item?.eligibility
                            ? `<div class="chip-list" style="margin: 10px 0;">
                                <span class="tag">Évaluation LLM : ${escapeHtml(item.eligibility.decision)}</span>
                                <span class="tag">Confiance : ${Math.round((item.eligibility.confidence || 0) * 100)}%</span>
                                ${(item.eligibility.reasons || []).map((r) => `<span class="tag">${escapeHtml(r)}</span>`).join("")}
                            </div>`
                            : ""
                    }

                    ${
                        !hasExtractedText
                            ? `<div class="form-hint" style="color: var(--status-failed-fg);">Aucun texte exploitable n'a été extrait : seule l'exclusion est possible.</div>`
                            : ""
                    }

                    <div style="display: grid; grid-template-columns: 180px 1fr; gap: 10px; align-items: start;">
                        <div>
                            <label class="form-label">Décision</label>
                            <select class="form-control elig-decision-select" data-paper-id="${escapeHtml(paperId)}">
                                <option value="">Choisir...</option>
                                ${hasExtractedText ? '<option value="include">Include</option>' : ""}
                                <option value="exclude" ${!hasExtractedText ? "selected" : ""}>Exclude</option>
                            </select>
                        </div>
                        <div>
                            <label class="form-label">Justification obligatoire</label>
                            <input type="text" class="form-control elig-reason-input" data-paper-id="${escapeHtml(paperId)}" placeholder="Justification basée sur le texte extrait ou l'échec PDF..." />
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
                    <div class="human-validation-title">Human Validation Required · Full-text Eligibility (${queue.length} article${queue.length > 1 ? "s" : ""})</div>
                    <div style="font-size: 13px; color: #78350f; margin-top: 4px;">
                        Statuez sur l'éligibilité plein texte de chaque article en attente avant l'indexation RAG.
                    </div>
                </div>
                <span class="badge badge-waiting_for_human">File d'éligibilité : ${queue.length}</span>
            </div>

            ${cardsHtml}

            <div class="review-actions">
                <button type="button" id="elig-submit-btn" class="btn btn-primary" ${loadingAction ? "disabled" : ""}>
                    ${loadingAction === "elig-review" ? '<span class="spinner"></span> Envoi...' : "Soumettre les décisions et reprendre"}
                </button>
            </div>
        </section>
    `;

    container.querySelector("#elig-submit-btn")?.addEventListener("click", async () => {
        const decisions = [];
        for (const paperId of queue) {
            const decision = container.querySelector(`.elig-decision-select[data-paper-id="${CSS.escape(paperId)}"]`)?.value;
            const reason = (container.querySelector(`.elig-reason-input[data-paper-id="${CSS.escape(paperId)}"]`)?.value || "").trim();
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

        setState({ loadingAction: "elig-review", banner: null });
        try {
            await orchestrationApi.reviewEligibility(slrState.session_id, decisions);
            setState({ loadingAction: null });
            await sessionService.resumeActiveSession();
        } catch (error) {
            setState({ loadingAction: null, banner: { type: "error", text: error.message } });
        }
    });
}
