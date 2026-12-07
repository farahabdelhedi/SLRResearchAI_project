import { orchestrationApi } from "../api/orchestration.api.js";
import { escapeHtml, sessionService } from "../services/session.service.js";
import { setState } from "../services/state.service.js";

let editingSessionId = null;
let isEditingQuestions = false;
let draftQuestionsText = "";

function questionsToText(questions) {
    if (!Array.isArray(questions) || questions.length === 0) {
        return "RQ1. \nRQ2. \nRQ3. ";
    }
    return questions.map((q) => `${q.identifier}. ${q.question}`).join("\n");
}

export function resetQuestionsEditorState() {
    editingSessionId = null;
    isEditingQuestions = false;
    draftQuestionsText = "";
}

export function renderQuestionsReview(container, slrState, loadingAction) {
    if (editingSessionId !== slrState.session_id) {
        editingSessionId = slrState.session_id;
        isEditingQuestions = false;
        draftQuestionsText = "";
    }
    const outcome = slrState.research_question_outcome;
    const questions =
        slrState.validated_questions && slrState.validated_questions.length > 0
            ? slrState.validated_questions
            : slrState.generated_questions || [];
    const needsManualInput = outcome?.status === "human_required" && questions.length === 0;
    const editing = isEditingQuestions || needsManualInput;

    if (editing && !draftQuestionsText) {
        draftQuestionsText = questionsToText(questions);
    }

    const reasonText =
        outcome?.status === "human_required"
            ? `La validation automatique a échoué (${outcome.error || "format non conforme"}). Saisissez ou corrigez les 3 questions (RQ1, RQ2, RQ3).`
            : "Les Research Questions ont été générées. Le workflow impose une approbation humaine explicite avant de construire les requêtes booléennes.";

    const cardsHtml =
        questions.length > 0
            ? questions
                  .map(
                      (q) => `
                <div class="review-card">
                    <div style="font-size: 12px; font-weight: 700; color: var(--blue-600); margin-bottom: 4px;">
                        ${escapeHtml(q.identifier)}
                    </div>
                    <div style="font-size: 14px; color: var(--text-primary);">
                        ${escapeHtml(q.question)}
                    </div>
                </div>
            `,
                  )
                  .join("")
            : `<div class="alert alert-warning" style="margin-bottom: 12px;">Aucune question validée automatiquement. Saisissez 3 questions au format RQ1 / RQ2 / RQ3 ci-dessous.</div>`;

    container.innerHTML = `
        <section class="human-validation-banner">
            <div class="human-validation-header">
                <div>
                    <div class="human-validation-title">Human Validation Required · Research Questions</div>
                    <div style="font-size: 13px; color: #78350f; margin-top: 4px;">
                        ${escapeHtml(reasonText)}
                    </div>
                </div>
                <span class="badge badge-waiting_for_human">En attente du chercheur</span>
            </div>

            ${
                outcome
                    ? `<div class="chip-list" style="margin-bottom: 12px;">
                        <span class="tag">Validation auto : ${escapeHtml(outcome.status)}</span>
                        <span class="tag">Tentatives de réparation : ${escapeHtml(outcome.repair_attempts ?? 0)}</span>
                        <span class="tag">Statut humain : ${escapeHtml(slrState.human_question_approval)}</span>
                    </div>`
                    : ""
            }

            ${cardsHtml}

            ${
                editing
                    ? `<div class="review-card">
                        <label class="form-label" for="rq-edit-textarea">Modifier les questions (format : RQ1. ..., RQ2. ..., RQ3. ...)</label>
                        <div class="form-hint">Enregistrer appelle <code>ResearchQuestionWorkflow.edit_questions</code> (validation + 1 réparation LLM automatique si besoin + revalidation, sans approuver automatiquement).</div>
                        <textarea id="rq-edit-textarea" class="form-control" rows="6">${escapeHtml(draftQuestionsText)}</textarea>
                        <div class="review-actions">
                            ${
                                !needsManualInput
                                    ? `<button type="button" id="rq-cancel-btn" class="btn btn-secondary">Cancel</button>`
                                    : ""
                            }
                            <button type="button" id="rq-save-btn" class="btn btn-primary" ${loadingAction ? "disabled" : ""}>
                                ${loadingAction === "rq-save" ? '<span class="spinner"></span> Validation...' : "Save Changes"}
                            </button>
                        </div>
                    </div>`
                    : `<div style="margin-bottom: 12px;">
                        <button type="button" id="rq-edit-open-btn" class="btn btn-secondary">Edit Questions</button>
                    </div>`
            }

            <div class="review-card" style="margin-bottom: 0;">
                <div class="form-group" style="margin-bottom: 10px;">
                    <label class="form-label" for="rq-reject-reason">Motif du rejet (si refus)</label>
                    <textarea id="rq-reject-reason" class="form-control" rows="2" placeholder="Précisez pourquoi ces questions sont refusées..."></textarea>
                </div>
                <div class="review-actions" style="margin-top: 8px;">
                    <button type="button" id="rq-reject-btn" class="btn btn-danger" ${loadingAction ? "disabled" : ""}>
                        ${loadingAction === "rq-reject" ? "Enregistrement..." : "Reject"}
                    </button>
                    <button type="button" id="rq-approve-btn" class="btn btn-success" ${loadingAction || questions.length !== 3 || editing ? "disabled" : ""}>
                        ${loadingAction === "rq-approve" ? '<span class="spinner"></span> Approbation...' : "Approve & Continue"}
                    </button>
                </div>
                ${editing ? `<div class="form-hint" style="margin-top: 6px; text-align: right;">Enregistrez ou annulez vos modifications avant d'approuver.</div>` : ""}
            </div>
        </section>
    `;

    container.querySelector("#rq-edit-open-btn")?.addEventListener("click", () => {
        isEditingQuestions = true;
        draftQuestionsText = questionsToText(questions);
        setState({});
    });

    container.querySelector("#rq-cancel-btn")?.addEventListener("click", () => {
        isEditingQuestions = false;
        draftQuestionsText = "";
        setState({});
    });

    container.querySelector("#rq-edit-textarea")?.addEventListener("input", (event) => {
        draftQuestionsText = event.target.value;
    });

    container.querySelector("#rq-save-btn")?.addEventListener("click", async () => {
        const text = (container.querySelector("#rq-edit-textarea")?.value || "").trim();
        if (!text) {
            setState({ banner: { type: "error", text: "Veuillez saisir les trois questions." } });
            return;
        }
        setState({ loadingAction: "rq-save", banner: null });
        try {
            const updated = await orchestrationApi.editQuestions(slrState.session_id, text);
            isEditingQuestions = false;
            draftQuestionsText = "";
            setState({
                slrState: updated,
                loadingAction: null,
                banner: {
                    type: "success",
                    text: "Modifications validées et enregistrées. Vous pouvez maintenant approuver les questions.",
                },
            });
        } catch (error) {
            setState({
                loadingAction: null,
                banner: { type: "error", text: error.message },
            });
        }
    });

    container.querySelector("#rq-approve-btn")?.addEventListener("click", async () => {
        setState({ loadingAction: "rq-approve", banner: null });
        try {
            await orchestrationApi.reviewQuestions(slrState.session_id, {
                approve: true,
                questions,
            });
            setState({ loadingAction: null });
            await sessionService.resumeActiveSession();
        } catch (error) {
            setState({
                loadingAction: null,
                banner: { type: "error", text: error.message },
            });
        }
    });

    container.querySelector("#rq-reject-btn")?.addEventListener("click", async () => {
        const reason = (container.querySelector("#rq-reject-reason")?.value || "").trim();
        setState({ loadingAction: "rq-reject", banner: null });
        try {
            await orchestrationApi.reviewQuestions(slrState.session_id, {
                approve: false,
                reason,
            });
            setState({ loadingAction: null });
            await sessionService.resumeActiveSession();
        } catch (error) {
            setState({
                loadingAction: null,
                banner: { type: "error", text: error.message },
            });
        }
    });
}
