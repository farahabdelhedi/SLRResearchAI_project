import { orchestrationApi } from "../api/orchestration.api.js";
import { escapeHtml, sessionService } from "../services/session.service.js";
import { setState } from "../services/state.service.js";

let editingCriteriaSessionId = null;
let isEditingCriteria = false;

function linesToArray(text) {
    return text
        .split("\n")
        .map((line) => line.trim())
        .filter(Boolean);
}

export function renderCriteriaReview(container, slrState, loadingAction) {
    const recoveryIssue =
        slrState.output_validation_issue?.step === "screening_criteria"
            ? slrState.output_validation_issue
            : null;
    const canRecoverCriteria =
        !slrState.screening_criteria && Boolean(recoveryIssue);

    if (editingCriteriaSessionId !== slrState.session_id) {
        editingCriteriaSessionId = slrState.session_id;
        isEditingCriteria = canRecoverCriteria;
    }
    if (canRecoverCriteria) {
        isEditingCriteria = true;
    }

    const criteria = slrState.screening_criteria || {
        inclusion_criteria: [],
        exclusion_criteria: [],
        inclusion_terms: [],
        exclusion_terms: [],
    };
    if (!slrState.screening_criteria && !canRecoverCriteria) {
        container.innerHTML = `<div class="alert alert-warning">Critères de screening indisponibles dans l'état.</div>`;
        return;
    }

    container.innerHTML = `
        <section class="human-validation-banner">
            ${
                recoveryIssue
                    ? `<div class="alert alert-warning">
                        La sortie du LLM n'a pas passé la validation après les réparations automatiques.
                        Saisissez les critères manuellement, enregistrez-les, puis approuvez-les.
                        <div style="margin-top: 6px;">${escapeHtml(recoveryIssue.message)}</div>
                       </div>`
                    : ""
            }
            <div class="human-validation-header">
                <div>
                    <div class="human-validation-title">Human Validation Required · Screening Criteria</div>
                    <div style="font-size: 13px; color: #78350f; margin-top: 4px;">
                        Vérifiez ou modifiez les critères d'inclusion et d'exclusion avant de lancer la recherche bibliographique et le screening.
                    </div>
                </div>
                <span class="badge badge-waiting_for_human">En attente du chercheur</span>
            </div>

            ${
                isEditingCriteria
                    ? `<div class="review-card">
                        <div class="form-group">
                            <label class="form-label" for="crit-inc">Critères d'inclusion (1 par ligne)</label>
                            <textarea id="crit-inc" class="form-control" rows="4">${escapeHtml((criteria.inclusion_criteria || []).join("\n"))}</textarea>
                        </div>
                        <div class="form-group">
                            <label class="form-label" for="crit-exc">Critères d'exclusion (1 par ligne)</label>
                            <textarea id="crit-exc" class="form-control" rows="4">${escapeHtml((criteria.exclusion_criteria || []).join("\n"))}</textarea>
                        </div>
                        <div class="form-group">
                            <label class="form-label" for="crit-inc-terms">Termes lexicaux d'inclusion (optionnel, 1 par ligne)</label>
                            <textarea id="crit-inc-terms" class="form-control" rows="2">${escapeHtml((criteria.inclusion_terms || []).join("\n"))}</textarea>
                        </div>
                        <div class="form-group" style="margin-bottom: 0;">
                            <label class="form-label" for="crit-exc-terms">Termes lexicaux d'exclusion (optionnel, 1 par ligne)</label>
                            <textarea id="crit-exc-terms" class="form-control" rows="2">${escapeHtml((criteria.exclusion_terms || []).join("\n"))}</textarea>
                        </div>
                        <div class="review-actions">
                            ${canRecoverCriteria ? "" : '<button type="button" id="crit-cancel-btn" class="btn btn-secondary">Cancel</button>'}
                            <button type="button" id="crit-save-btn" class="btn btn-primary" ${loadingAction ? "disabled" : ""}>
                                ${loadingAction === "crit-save" ? '<span class="spinner"></span> Enregistrement...' : "Save Changes"}
                            </button>
                        </div>
                    </div>`
                    : `<div class="review-card">
                        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 16px;">
                            <div>
                                <h4 style="color: var(--status-completed-fg); margin-bottom: 6px;">Critères d'inclusion</h4>
                                <ul style="padding-left: 18px;">
                                    ${(criteria.inclusion_criteria || []).map((c) => `<li>${escapeHtml(c)}</li>`).join("")}
                                </ul>
                                ${(criteria.inclusion_terms || []).length > 0 ? `<div style="margin-top: 8px;" class="chip-list">${criteria.inclusion_terms.map((t) => `<span class="tag">${escapeHtml(t)}</span>`).join("")}</div>` : ""}
                            </div>
                            <div>
                                <h4 style="color: var(--status-failed-fg); margin-bottom: 6px;">Critères d'exclusion</h4>
                                <ul style="padding-left: 18px;">
                                    ${(criteria.exclusion_criteria || []).map((c) => `<li>${escapeHtml(c)}</li>`).join("")}
                                </ul>
                                ${(criteria.exclusion_terms || []).length > 0 ? `<div style="margin-top: 8px;" class="chip-list">${criteria.exclusion_terms.map((t) => `<span class="tag">${escapeHtml(t)}</span>`).join("")}</div>` : ""}
                            </div>
                        </div>
                        <div style="margin-top: 12px;">
                            <button type="button" id="crit-edit-open-btn" class="btn btn-secondary">Edit Criteria</button>
                        </div>
                    </div>`
            }

            <div class="review-card" style="margin-bottom: 0;">
                <div class="form-group" style="margin-bottom: 10px;">
                    <label class="form-label" for="crit-reject-reason">Motif du rejet (facultatif)</label>
                    <textarea id="crit-reject-reason" class="form-control" rows="2" placeholder="Expliquez pourquoi ces critères sont refusés..."></textarea>
                </div>
                <div class="review-actions" style="margin-top: 8px;">
                    <button type="button" id="crit-reject-btn" class="btn btn-danger" ${loadingAction ? "disabled" : ""}>Reject</button>
                    <button type="button" id="crit-approve-btn" class="btn btn-success" ${loadingAction || isEditingCriteria || !slrState.screening_criteria ? "disabled" : ""}>
                        ${loadingAction === "crit-approve" ? '<span class="spinner"></span> Approbation...' : "Approve & Continue"}
                    </button>
                </div>
            </div>
        </section>
    `;

    container.querySelector("#crit-edit-open-btn")?.addEventListener("click", () => {
        isEditingCriteria = true;
        setState({});
    });

    container.querySelector("#crit-cancel-btn")?.addEventListener("click", () => {
        isEditingCriteria = false;
        setState({});
    });

    container.querySelector("#crit-save-btn")?.addEventListener("click", async () => {
        const inclusion_criteria = linesToArray(container.querySelector("#crit-inc")?.value || "");
        const exclusion_criteria = linesToArray(container.querySelector("#crit-exc")?.value || "");
        const inclusion_terms = linesToArray(container.querySelector("#crit-inc-terms")?.value || "");
        const exclusion_terms = linesToArray(container.querySelector("#crit-exc-terms")?.value || "");

        if (inclusion_criteria.length === 0 || exclusion_criteria.length === 0) {
            setState({
                banner: {
                    type: "error",
                    text: "Au moins un critère d'inclusion et un critère d'exclusion sont requis.",
                },
            });
            return;
        }

        setState({ loadingAction: "crit-save", banner: null });
        try {
            const updated = await orchestrationApi.editCriteria(slrState.session_id, {
                inclusion_criteria,
                exclusion_criteria,
                inclusion_terms,
                exclusion_terms,
            });
            isEditingCriteria = false;
            setState({
                slrState: updated,
                loadingAction: null,
                banner: { type: "success", text: "Critères mis à jour." },
            });
        } catch (error) {
            setState({ loadingAction: null, banner: { type: "error", text: error.message } });
        }
    });

    container.querySelector("#crit-approve-btn")?.addEventListener("click", async () => {
        setState({ loadingAction: "crit-approve", banner: null });
        try {
            await orchestrationApi.reviewCriteria(slrState.session_id, {
                approve: true,
                criteria,
            });
            setState({ loadingAction: null });
            await sessionService.resumeActiveSession();
        } catch (error) {
            setState({ loadingAction: null, banner: { type: "error", text: error.message } });
        }
    });

    container.querySelector("#crit-reject-btn")?.addEventListener("click", async () => {
        const reason = (container.querySelector("#crit-reject-reason")?.value || "").trim();
        setState({ loadingAction: "crit-reject", banner: null });
        try {
            await orchestrationApi.reviewCriteria(slrState.session_id, {
                approve: false,
                reason,
            });
            setState({ loadingAction: null });
            await sessionService.resumeActiveSession();
        } catch (error) {
            setState({ loadingAction: null, banner: { type: "error", text: error.message } });
        }
    });
}
