import { renderProgress } from "../components/progress.js";
import { renderTimeline } from "../components/timeline.js";
import { renderTracePanel } from "../components/trace-panel.js";
import { renderCriteriaReview } from "../reviews/criteria-review.js";
import { renderEligibilityReview } from "../reviews/eligibility-review.js";
import { renderQuestionsReview } from "../reviews/questions-review.js";
import { renderScreeningReview } from "../reviews/screening-review.js";
import {
    WORKFLOW_STEPS,
    computeStepInfo,
    escapeHtml,
    formatDateTime,
    formatDuration,
    getStatusLabel,
} from "../services/session.service.js";
import { setState } from "../services/state.service.js";

function renderResearchQuestionsDetails(slr) {
    const outcome = slr.research_question_outcome;
    const questions =
        slr.approved_questions?.length > 0
            ? slr.approved_questions
            : slr.validated_questions?.length > 0
                ? slr.validated_questions
                : slr.generated_questions || [];

    return `
        <div class="section-block">
            <h4>Questions de recherche & validation</h4>
            <div class="kv-grid">
                <div class="kv-box">
                    <div class="kv-label">Validation automatique</div>
                    <div class="kv-value">${escapeHtml(outcome?.status || "—")}</div>
                </div>
                <div class="kv-box">
                    <div class="kv-label">Réparations LLM auto</div>
                    <div class="kv-value">${escapeHtml(outcome?.repair_attempts ?? 0)}</div>
                </div>
                <div class="kv-box">
                    <div class="kv-label">Approbation humaine</div>
                    <div class="kv-value">${escapeHtml(slr.human_question_approval || "pending")}</div>
                </div>
                <div class="kv-box">
                    <div class="kv-label">Questions modifiées</div>
                    <div class="kv-value">${(slr.modified_questions || []).length > 0 ? "Oui" : "Non"}</div>
                </div>
            </div>

            ${
                questions.length === 0
                    ? `<div class="card-subtitle">Aucune question enregistrée pour le moment.</div>`
                    : questions
                          .map(
                              (q) => `
                        <div class="report-section-card">
                            <strong style="color: var(--blue-600);">${escapeHtml(q.identifier)}</strong>
                            <div style="margin-top: 4px;">${escapeHtml(q.question)}</div>
                        </div>
                    `,
                          )
                          .join("")
            }

            ${
                slr.question_rejection_reason
                    ? `<div class="alert alert-error">Motif du rejet : ${escapeHtml(slr.question_rejection_reason)}</div>`
                    : ""
            }
        </div>
    `;
}

function renderQueryConstructionDetails(slr) {
    const qc = slr.query_construction;
    if (!qc) {
        return `<div class="section-block"><div class="card-subtitle">En attente de l'exécution de QueryConstructionWorker.</div></div>`;
    }

    const renderChips = (items) =>
        items && items.length > 0
            ? `<div class="chip-list">${items.map((item) => `<span class="concept-chip">${escapeHtml(item)}</span>`).join("")}</div>`
            : `<span class="card-subtitle">Aucun élément</span>`;

    const queriesHtml = Object.entries(qc.queries || {})
        .map(
            ([source, query], idx) => `
            <div style="margin-bottom: 12px;">
                <div style="display: flex; justify-content: space-between; align-items: center; gap: 8px;">
                    <strong>Source : ${escapeHtml(source)}</strong>
                    <button type="button" class="btn btn-secondary btn-sm" data-copy-query-idx="${idx}">Copier la requête</button>
                </div>
                <pre class="query-box mono" id="query-box-${idx}">${escapeHtml(query)}</pre>
            </div>
        `,
        )
        .join("");

    return `
        <div class="section-block">
            <h4>Technologies identifiées (${(qc.technologies || []).length})</h4>
            ${renderChips(qc.technologies)}
        </div>
        <div class="section-block">
            <h4>Concepts du domaine (${(qc.domain_concepts || []).length})</h4>
            ${renderChips(qc.domain_concepts)}
        </div>
        <div class="section-block">
            <h4>Research Tasks (${(qc.research_tasks || []).length})</h4>
            ${renderChips(qc.research_tasks)}
        </div>
        <div class="section-block">
            <h4>Requêtes booléennes générées</h4>
            ${queriesHtml || '<div class="card-subtitle">Aucune requête générée.</div>'}
        </div>
    `;
}

function renderScreeningCriteriaDetails(slr) {
    const criteria = slr.screening_criteria;
    if (!criteria) {
        return `<div class="section-block"><div class="card-subtitle">Critères non encore générés.</div></div>`;
    }

    return `
        <div class="section-block">
            <h4>Critères de screening (statut : ${escapeHtml(slr.human_criteria_approval || "—")})</h4>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 16px;">
                <div class="report-section-card">
                    <strong style="color: var(--status-completed-fg);">Inclusion Criteria</strong>
                    <ul style="padding-left: 18px; margin-top: 8px;">
                        ${(criteria.inclusion_criteria || []).map((c) => `<li>${escapeHtml(c)}</li>`).join("")}
                    </ul>
                    ${(criteria.inclusion_terms || []).length > 0 ? `<div class="chip-list" style="margin-top: 8px;">${criteria.inclusion_terms.map((t) => `<span class="tag">${escapeHtml(t)}</span>`).join("")}</div>` : ""}
                </div>
                <div class="report-section-card">
                    <strong style="color: var(--status-failed-fg);">Exclusion Criteria</strong>
                    <ul style="padding-left: 18px; margin-top: 8px;">
                        ${(criteria.exclusion_criteria || []).map((c) => `<li>${escapeHtml(c)}</li>`).join("")}
                    </ul>
                    ${(criteria.exclusion_terms || []).length > 0 ? `<div class="chip-list" style="margin-top: 8px;">${criteria.exclusion_terms.map((t) => `<span class="tag">${escapeHtml(t)}</span>`).join("")}</div>` : ""}
                </div>
            </div>
        </div>
    `;
}

function renderSearchDetails(slr) {
    const search = slr.search_state;
    if (!search) {
        return `<div class="section-block"><div class="card-subtitle">Recherche bibliographique non encore exécutée.</div></div>`;
    }

    const sources = [...new Set((search.observations || []).map((o) => o.tool).filter(Boolean))];
    const papers = search.papers || [];

    return `
        <div class="section-block">
            <h4>Résultats de la recherche scientifique</h4>
            <div class="kv-grid">
                <div class="kv-box">
                    <div class="kv-label">Articles collectés</div>
                    <div class="kv-value">${papers.length}</div>
                </div>
                <div class="kv-box">
                    <div class="kv-label">Étapes ReAct</div>
                    <div class="kv-value">${search.step ?? 0}</div>
                </div>
                <div class="kv-box">
                    <div class="kv-label">Sources interrogées</div>
                    <div class="kv-value">${escapeHtml(sources.join(", ") || "—")}</div>
                </div>
                <div class="kv-box">
                    <div class="kv-label">Motif d'arrêt</div>
                    <div class="kv-value">${escapeHtml(search.stop_reason || "—")}</div>
                </div>
            </div>

            ${
                papers.length > 0
                    ? `<div style="overflow-x: auto;">
                        <table class="data-table">
                            <thead>
                                <tr><th>ID</th><th>Titre</th><th>Source</th><th>DOI / Accès</th></tr>
                            </thead>
                            <tbody>
                                ${papers
                                    .map(
                                        (p) => `
                                    <tr>
                                        <td><code class="mono">${escapeHtml(p.id)}</code></td>
                                        <td>${escapeHtml(p.title)}</td>
                                        <td><span class="tag">${escapeHtml(p.source)}</span></td>
                                        <td>${p.doi ? escapeHtml(p.doi) : "—"}${p.open_access ? ' · <span class="tag">OA</span>' : ""}</td>
                                    </tr>
                                `,
                                    )
                                    .join("")}
                            </tbody>
                        </table>
                       </div>`
                    : `<div class="card-subtitle">Aucun article trouvé.</div>`
            }
        </div>
    `;
}

function renderScreeningDetails(slr) {
    const sr = slr.screening_result;
    if (!sr) {
        return `<div class="section-block"><div class="card-subtitle">Screening titre-résumé non encore exécuté.</div></div>`;
    }

    const papersById = new Map((sr.deduplication?.unique_papers || []).map((p) => [p.id, p]));
    const decisions = sr.title_abstract_decisions || [];

    return `
        <div class="section-block">
            <h4>Déduplication & Screening Titre / Résumé</h4>
            <div class="kv-grid">
                <div class="kv-box">
                    <div class="kv-label">Articles en entrée</div>
                    <div class="kv-value">${sr.deduplication?.total_input ?? 0}</div>
                </div>
                <div class="kv-box">
                    <div class="kv-label">Articles uniques</div>
                    <div class="kv-value">${sr.deduplication?.total_unique ?? 0}</div>
                </div>
                <div class="kv-box">
                    <div class="kv-label">Articles retenus</div>
                    <div class="kv-value">${(sr.selected_papers || []).length}</div>
                </div>
                <div class="kv-box">
                    <div class="kv-label">En attente humaine</div>
                    <div class="kv-value">${(sr.human_review_queue || []).length}</div>
                </div>
            </div>

            ${
                decisions.length > 0
                    ? `<div style="overflow-x: auto;">
                        <table class="data-table">
                            <thead>
                                <tr><th>Article</th><th>Déterministe</th><th>LLM</th><th>Décision finale</th><th>Justifications / Escalade</th></tr>
                            </thead>
                            <tbody>
                                ${decisions
                                    .map((d) => {
                                        const paper = papersById.get(d.paper_id);
                                        const badgeCls =
                                            d.final_decision === "include"
                                                ? "completed"
                                                : d.final_decision === "exclude"
                                                    ? "failed"
                                                    : "waiting_for_human";
                                        return `
                                            <tr>
                                                <td><strong>${escapeHtml(paper?.title || d.paper_id)}</strong><br><code class="mono">${escapeHtml(d.paper_id)}</code></td>
                                                <td>${escapeHtml(d.deterministic_decision?.decision)}</td>
                                                <td>${escapeHtml(d.llm_decision?.decision)} (${Math.round((d.llm_decision?.confidence || 0) * 100)}%)</td>
                                                <td><span class="badge badge-${badgeCls}">${escapeHtml(d.final_decision)}</span></td>
                                                <td>${escapeHtml(d.escalation_reason || (d.llm_decision?.reasons || []).join(" ; ") || "—")}</td>
                                            </tr>
                                        `;
                                    })
                                    .join("")}
                            </tbody>
                        </table>
                       </div>`
                    : ""
            }
        </div>
    `;
}

function renderEligibilityDetails(slr) {
    const dl = slr.download_eligibility;
    if (!dl) {
        return `<div class="section-block"><div class="card-subtitle">Éligibilité plein texte non encore exécutée.</div></div>`;
    }

    const items = dl.papers || [];
    const totalPapers = dl.total_papers || items.length;
    return `
        <div class="section-block">
            <h4>Téléchargement PDF & Éligibilité plein texte</h4>
            <div class="kv-grid">
                <div class="kv-box">
                    <div class="kv-label">Articles traités</div>
                    <div class="kv-value">${items.length} / ${totalPapers}</div>
                </div>
                <div class="kv-box">
                    <div class="kv-label">Articles inclus</div>
                    <div class="kv-value">${(dl.included_papers || []).length}</div>
                </div>
                <div class="kv-box">
                    <div class="kv-label">Articles exclus</div>
                    <div class="kv-value">${(dl.excluded_papers || []).length}</div>
                </div>
                <div class="kv-box">
                    <div class="kv-label">En attente humaine</div>
                    <div class="kv-value">${(dl.human_review_queue || []).length}</div>
                </div>
            </div>
            ${
                dl.current_paper_id
                    ? `<div class="card-subtitle" style="margin-top: 10px;">Article en cours : <code class="mono">${escapeHtml(dl.current_paper_id)}</code></div>`
                    : ""
            }

            ${
                items.length > 0
                    ? `<div style="overflow-x: auto;">
                        <table class="data-table">
                            <thead>
                                <tr><th>Paper ID</th><th>PDF</th><th>Extraction</th><th>Éligibilité</th><th>Statut / Erreur</th></tr>
                            </thead>
                            <tbody>
                                ${items
                                    .map(
                                        (item) => `
                                    <tr>
                                        <td><code class="mono">${escapeHtml(item.paper_id)}</code></td>
                                        <td>${escapeHtml(item.retrieval?.status || "—")}</td>
                                        <td>${item.extraction ? (item.extraction.success ? `OK (${escapeHtml(item.extraction.extraction_method)})` : "Échec") : "—"}</td>
                                        <td>${item.eligibility ? `${escapeHtml(item.eligibility.decision)} (${Math.round((item.eligibility.confidence || 0) * 100)}%)` : "—"}</td>
                                        <td>${escapeHtml(item.error || item.status)}</td>
                                    </tr>
                                `,
                                    )
                                    .join("")}
                            </tbody>
                        </table>
                       </div>`
                    : ""
            }
        </div>
    `;
}

function renderRagDetails(slr) {
    const ext = slr.extraction_result;
    if (!ext) {
        return `<div class="section-block"><div class="card-subtitle">Extraction RAG non encore exécutée.</div></div>`;
    }

    const processedPapers = ext.processed_papers || [];
    const totalChunks = ext.total_chunks ?? (slr.retrieved_chunks || []).length;
    const questionResults = ext.extraction_result?.results || [];

    return `
        <div class="section-block">
            <h4>Indexation Qdrant & Extraction Adaptive RAG</h4>
            <div class="kv-grid">
                <div class="kv-box">
                    <div class="kv-label">Articles indexés</div>
                    <div class="kv-value">${processedPapers.length}</div>
                </div>
                <div class="kv-box">
                    <div class="kv-label">Chunks générés</div>
                    <div class="kv-value">${totalChunks}</div>
                </div>
                <div class="kv-box">
                    <div class="kv-label">Questions extraites</div>
                    <div class="kv-value">${questionResults.length}</div>
                </div>
            </div>

            ${questionResults
                .map(
                    (qr) => `
                <div class="report-section-card">
                    <div style="display: flex; justify-content: space-between; align-items: center; gap: 8px;">
                        <strong>${escapeHtml(qr.question_id)} · ${escapeHtml(qr.question)}</strong>
                        <span class="badge badge-${qr.status === "completed" ? "completed" : "waiting_for_human"}">${escapeHtml(qr.status)}</span>
                    </div>
                    <div class="chip-list" style="margin: 8px 0;">
                        ${(qr.covered_facets || []).map((f) => `<span class="tag" style="color: var(--status-completed-fg);">Facette couverte : ${escapeHtml(f)}</span>`).join("")}
                        ${(qr.missing_facets || []).map((f) => `<span class="tag" style="color: var(--status-human-fg);">Manquante : ${escapeHtml(f)}</span>`).join("")}
                    </div>
                    ${(qr.retrieved_chunks || [])
                        .map(
                            (rc) => `
                        <div style="background: #fff; border: 1px solid var(--border-subtle); border-radius: 6px; padding: 10px; margin-top: 8px;">
                            <div style="font-size: 11px; color: var(--text-muted); margin-bottom: 4px;">
                                Paper <code class="mono">${escapeHtml(rc.chunk?.paper_id)}</code> · Chunk <code class="mono">${escapeHtml(rc.chunk?.chunk_id)}</code> · Page ${escapeHtml(rc.chunk?.page)}
                                · Provenance : ${(rc.provenance || []).map((p) => `${escapeHtml(p.retriever)} (it.${p.iteration})`).join(", ")}
                            </div>
                            <div style="font-size: 12.5px;">${escapeHtml(rc.chunk?.text)}</div>
                        </div>
                    `,
                        )
                        .join("")}
                </div>
            `,
                )
                .join("")}
        </div>
    `;
}

function renderWritingDetails(slr) {
    const writing = slr.writing_result;
    if (!writing) {
        return `<div class="section-block"><div class="card-subtitle">Rédaction scientifique non encore exécutée.</div></div>`;
    }

    const metrics = writing.plan_metrics;
    const sections = writing.sections || [];
    const steps = writing.plan?.steps || [];

    return `
        <div class="section-block">
            <h4>Planification ToT & Rédaction des sections</h4>
            <div class="kv-grid">
                <div class="kv-box">
                    <div class="kv-label">Statut rédaction</div>
                    <div class="kv-value">${escapeHtml(writing.status)}</div>
                </div>
                <div class="kv-box">
                    <div class="kv-label">Couverture RQ</div>
                    <div class="kv-value">${metrics ? Math.round(metrics.question_coverage * 100) + "%" : "—"}</div>
                </div>
                <div class="kv-box">
                    <div class="kv-label">Couverture preuves</div>
                    <div class="kv-value">${metrics ? Math.round(metrics.evidence_coverage * 100) + "%" : "—"}</div>
                </div>
                <div class="kv-box">
                    <div class="kv-label">Passages catalogue</div>
                    <div class="kv-value">${(slr.evidence_catalog || []).length}</div>
                </div>
            </div>

            ${
                steps.length > 0
                    ? `<div style="margin-bottom: 14px;">
                        <h4 style="margin-bottom: 6px;">Plan sélectionné (${escapeHtml(writing.plan?.strategy || "tot")})</h4>
                        <ul style="padding-left: 18px;">
                            ${steps.map((s) => `<li><strong>${escapeHtml(s.id)}</strong> [${escapeHtml((s.question_ids || []).join(", "))}] (${escapeHtml(s.mode)}) : ${escapeHtml(s.objective)}</li>`).join("")}
                        </ul>
                       </div>`
                    : ""
            }

            ${sections
                .map(
                    (sec) => `
                <article class="report-section-card">
                    <div style="display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px;">
                        <strong>Section ${escapeHtml(sec.step_id)}</strong>
                        <span class="badge badge-${sec.status === "success" ? "completed" : "waiting_for_human"}">${escapeHtml(sec.status)}</span>
                    </div>
                    <div class="report-content">${escapeHtml(sec.content || sec.explanation || "Aucun contenu généré.")}</div>
                    ${
                        (sec.citations || []).length > 0
                            ? `<div class="chip-list" style="margin-top: 10px;">
                                ${sec.citations.map((cid) => `<span class="tag mono">${escapeHtml(cid)}</span>`).join("")}
                               </div>`
                            : ""
                    }
                </article>
            `,
                )
                .join("")}
        </div>
    `;
}

function renderQualityDetails(slr) {
    const qr = slr.quality_report;
    if (!qr) {
        return `<div class="section-block"><div class="card-subtitle">Évaluation qualité non encore exécutée.</div></div>`;
    }

    const verdictClass =
        qr.verdict === "ACCEPT"
            ? "completed"
            : qr.verdict === "REVISE"
                ? "waiting_for_human"
                : "failed";

    return `
        <div class="section-block">
            <h4>Rapport d'évaluation qualité & Final Report</h4>
            <div class="kv-grid">
                <div class="kv-box">
                    <div class="kv-label">Verdict</div>
                    <div class="kv-value"><span class="badge badge-${verdictClass}">${escapeHtml(qr.verdict)}</span></div>
                </div>
                <div class="kv-box">
                    <div class="kv-label">Score de qualité</div>
                    <div class="kv-value">${(qr.quality_score * 100).toFixed(0)} %</div>
                </div>
                <div class="kv-box">
                    <div class="kv-label">Couverture RQ</div>
                    <div class="kv-value">${(qr.rq_coverage * 100).toFixed(0)} % (${(qr.covered_rq_ids || []).join(", ") || "—"})</div>
                </div>
                <div class="kv-box">
                    <div class="kv-label">Cible de réparation</div>
                    <div class="kv-value">${escapeHtml(qr.repair_target || "Aucune")}</div>
                </div>
            </div>

            <div class="report-section-card">
                <strong>Feedback du QualityAgent</strong>
                <p style="margin-top: 4px;">${escapeHtml(qr.feedback)}</p>
                ${qr.recommendation ? `<p style="margin-top: 6px; color: var(--text-secondary);"><strong>Recommandation :</strong> ${escapeHtml(qr.recommendation)}</p>` : ""}
            </div>

            ${
                (qr.findings || []).length > 0
                    ? `<div style="margin-top: 12px;">
                        <h4 style="margin-bottom: 6px;">Problèmes & vérifications détectés (${qr.findings.length})</h4>
                        ${qr.findings
                            .map(
                                (f) => `
                            <div class="report-section-card">
                                <div style="display: flex; justify-content: space-between; gap: 8px;">
                                    <strong>${escapeHtml(f.finding_type)}</strong>
                                    <span class="badge badge-${f.support_status === "supported" ? "completed" : "failed"}">${escapeHtml(f.support_status)}</span>
                                </div>
                                <div style="margin-top: 4px; font-size: 12.5px;">${escapeHtml(f.explanation)}</div>
                            </div>
                        `,
                            )
                            .join("")}
                       </div>`
                    : ""
            }

            ${
                (slr.revision_history || []).length > 0
                    ? `<div style="margin-top: 12px;">
                        <h4 style="margin-bottom: 6px;">Historique des révisions orchestrées</h4>
                        ${slr.revision_history
                            .map(
                                (rev) => `
                            <div class="report-section-card">
                                <strong>Révision #${rev.revision} → ${escapeHtml(rev.target || rev.step)}</strong>
                                <div class="card-subtitle">${escapeHtml(formatDateTime(rev.created_at))}</div>
                                <div style="margin-top: 4px;">${escapeHtml(rev.reason)}</div>
                            </div>
                        `,
                            )
                            .join("")}
                       </div>`
                    : ""
            }

            ${
                slr.status === "completed" && slr.writing_result
                    ? `<div class="section-block">
                        <h4>Rapport final validé</h4>
                        ${(slr.writing_result.sections || [])
                            .map(
                                (sec) => `
                            <div class="report-section-card">
                                <strong>${escapeHtml(sec.step_id)}</strong>
                                <div class="report-content" style="margin-top: 6px;">${escapeHtml(sec.content)}</div>
                            </div>
                        `,
                            )
                            .join("")}
                       </div>`
                    : ""
            }
        </div>
    `;
}

function renderStepSpecificBody(stepId, slr) {
    switch (stepId) {
        case "research_questions":
            return renderResearchQuestionsDetails(slr);
        case "query_construction":
            return renderQueryConstructionDetails(slr);
        case "screening_criteria":
            return renderScreeningCriteriaDetails(slr);
        case "search":
            return renderSearchDetails(slr);
        case "screening":
            return renderScreeningDetails(slr);
        case "full_text_eligibility":
            return renderEligibilityDetails(slr);
        case "rag_extraction":
            return renderRagDetails(slr);
        case "writing":
            return renderWritingDetails(slr);
        case "quality":
            return renderQualityDetails(slr);
        default:
            return "";
    }
}

export function renderDashboardPage(container, state) {
    const slr = state.slrState;
    if (!slr) {
        container.innerHTML = `<div class="card"><div class="card-body">Aucune session active sélectionnée.</div></div>`;
        return;
    }

    const selectedStepId = state.selectedStep || "research_questions";
    const stepDef =
        WORKFLOW_STEPS.find((s) => s.id === selectedStepId) || WORKFLOW_STEPS[0];
    const stepInfo = computeStepInfo(stepDef, slr, state.traceData);

    const progressHtml = renderProgress(slr, state.traceData);

    const failureAlertHtml =
        slr.status === "failed" && slr.error
            ? `<div class="alert alert-error" style="margin-bottom: 20px;">
                    <div>
                        <strong>Orchestration interrompue sur ${escapeHtml(slr.error.step)} (${escapeHtml(slr.error.error_type)}) :</strong>
                        <div>${escapeHtml(slr.error.message)}</div>
                    </div>
               </div>`
            : "";

    container.innerHTML = `
        ${progressHtml}
        ${failureAlertHtml}
        <div id="human-review-slot"></div>

        <div class="dashboard-grid">
            <div class="dashboard-col" id="timeline-col"></div>

            <div class="dashboard-col">
                <section class="card">
                    <div class="card-header">
                        <div>
                            <div class="card-title">${stepDef.order}. ${escapeHtml(stepDef.label)}</div>
                            <div class="card-subtitle">${escapeHtml(stepDef.description)}</div>
                        </div>
                        <span class="badge badge-${escapeHtml(stepInfo.status)}">${escapeHtml(getStatusLabel(stepInfo.status))}</span>
                    </div>
                    <div class="card-body">
                        <div class="kv-grid">
                            <div class="kv-box">
                                <div class="kv-label">Worker / Agent</div>
                                <div class="kv-value">${escapeHtml(stepDef.worker)}</div>
                            </div>
                            <div class="kv-box">
                                <div class="kv-label">Début</div>
                                <div class="kv-value" style="font-size: 12px;">${escapeHtml(formatDateTime(stepInfo.startedAt))}</div>
                            </div>
                            <div class="kv-box">
                                <div class="kv-label">Fin</div>
                                <div class="kv-value" style="font-size: 12px;">${escapeHtml(formatDateTime(stepInfo.completedAt))}</div>
                            </div>
                            <div class="kv-box">
                                <div class="kv-label">Durée</div>
                                <div class="kv-value">${escapeHtml(formatDuration(stepInfo.durationSeconds))}</div>
                            </div>
                        </div>

                        ${
                            stepInfo.summary
                                ? `<div class="alert ${stepInfo.status === "failed" ? "alert-error" : "alert-info"}" style="margin-bottom: 14px;">
                                    <span><strong>Résumé d'exécution :</strong> ${escapeHtml(stepInfo.summary)}</span>
                                   </div>`
                                : ""
                        }

                        ${
                            stepInfo.errors.length > 0
                                ? `<div class="alert alert-error" style="margin-bottom: 14px;">
                                    <div>
                                        <strong>Erreurs enregistrées :</strong>
                                        <ul style="padding-left: 18px; margin-top: 4px;">
                                            ${stepInfo.errors.map((err) => `<li>${escapeHtml(err.error_type)} : ${escapeHtml(err.message)}</li>`).join("")}
                                        </ul>
                                    </div>
                                   </div>`
                                : ""
                        }

                        <div class="section-block" style="margin-top: 10px; padding-top: 12px;">
                            <h4>Contexte de l'étude</h4>
                            <p style="font-size: 12.5px; color: var(--text-secondary);"><strong>Objectif :</strong> ${escapeHtml(slr.objective)}</p>
                            ${slr.context ? `<p style="font-size: 12.5px; color: var(--text-secondary); margin-top: 4px;"><strong>Contexte :</strong> ${escapeHtml(slr.context)}</p>` : ""}
                        </div>

                        ${renderStepSpecificBody(stepDef.id, slr)}
                    </div>
                </section>
            </div>

            <div class="dashboard-col dashboard-trace-col" id="trace-col"></div>
        </div>
    `;

    // Render Human Validation Required banner if applicable
    const humanSlot = container.querySelector("#human-review-slot");
    if (slr.status === "waiting_for_human") {
        if (slr.current_step === "research_questions" && slr.human_question_approval === "pending") {
            renderQuestionsReview(humanSlot, slr, state.loadingAction);
        } else if (slr.current_step === "screening_criteria" && slr.human_criteria_approval === "pending") {
            renderCriteriaReview(humanSlot, slr, state.loadingAction);
        } else if (slr.current_step === "screening" && (slr.screening_result?.human_review_queue || []).length > 0) {
            renderScreeningReview(humanSlot, slr, state.loadingAction);
        } else if (slr.current_step === "full_text_eligibility" && (slr.download_eligibility?.human_review_queue || []).length > 0) {
            renderEligibilityReview(humanSlot, slr, state.loadingAction);
        } else if (slr.current_step === "quality" && slr.quality_report?.verdict === "ESCALATE") {
            humanSlot.innerHTML = `
                <section class="human-validation-banner">
                    <div class="human-validation-header">
                        <div>
                            <div class="human-validation-title">Human Validation Required · Quality ESCALATE (Limitation Backend)</div>
                            <div style="font-size: 13px; color: #78350f; margin-top: 4px;">
                                Le QualityAgent a émis un verdict <strong>ESCALATE</strong> (${escapeHtml(slr.quality_report.feedback)}).
                                L'API FastAPI actuelle n'expose pas encore de route de résolution humaine pour ce verdict.
                            </div>
                        </div>
                        <span class="badge badge-waiting_for_human">Escalade Qualité</span>
                    </div>
                </section>
            `;
        }
    }

    renderTimeline(container.querySelector("#timeline-col"), state);
    renderTracePanel(container.querySelector("#trace-col"), state);

    // Copy query buttons
    container.querySelectorAll("[data-copy-query-idx]").forEach((btn) => {
        btn.addEventListener("click", async () => {
            const idx = btn.getAttribute("data-copy-query-idx");
            const pre = container.querySelector(`#query-box-${idx}`);
            if (!pre) return;
            try {
                await navigator.clipboard.writeText(pre.textContent || "");
                setState({ banner: { type: "success", text: "Requête booléenne copiée dans le presse-papiers." } });
            } catch {
                setState({ banner: { type: "error", text: "Impossible de copier automatiquement dans le presse-papiers." } });
            }
        });
    });
}
