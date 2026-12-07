import { escapeHtml, sessionService } from "../services/session.service.js";
import { setState } from "../services/state.service.js";

export function renderNewProjectPage(container, state) {
    const isLoading = state.loadingAction === "start";
    const recentCount = (state.sessions || []).length;

    container.innerHTML = `
        <div class="new-project-wrapper">
            <section class="card" style="margin-bottom: 20px; background: linear-gradient(135deg, #0f2447 0%, #17325c 65%, #1d5bd6 100%); color: #fff; border: none;">
                <div class="card-body" style="padding: 28px;">
                    <div style="font-size: 11px; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; color: #93c5fd; margin-bottom: 8px;">
                        Plateforme Scientifique Multi-Agents
                    </div>
                    <h1 style="font-size: 26px; font-weight: 700; line-height: 1.25; margin-bottom: 10px;">
                        SLRResearchAI — Systematic Literature Review Assistée par IA
                    </h1>
                    <p style="font-size: 14px; color: #dbeafe; max-width: 680px;">
                        Définissez votre sujet, votre objectif scientifique et votre contexte. L'architecture
                        <strong>Supervisor–Workers</strong> orchestre la formulation des questions, l'extraction de concepts,
                        les requêtes booléennes, la recherche multi-sources, le screening, l'analyse plein texte,
                        l'extraction RAG sourcée, la rédaction et l'évaluation qualité sous votre contrôle.
                    </p>
                    ${
                        recentCount > 0
                            ? `<div style="margin-top: 16px;">
                                <button type="button" id="hero-sessions-btn" class="btn btn-secondary btn-sm">
                                    Consulter les ${recentCount} sessions existantes
                                </button>
                               </div>`
                            : ""
                    }
                </div>
            </section>

            <section class="card">
                <div class="card-header">
                    <div>
                        <div class="card-title">Configuration d'une nouvelle étude SLR</div>
                        <div class="card-subtitle">Les trois champs ci-dessous sont obligatoires et conservés dans l'état global de la session.</div>
                    </div>
                </div>
                <div class="card-body">
                    <form id="new-slr-form" novalidate>
                        <div class="form-group">
                            <label class="form-label" for="topic-input">
                                Topic <span class="required">*</span>
                            </label>
                            <div class="form-hint">Sujet principal ou domaine scientifique de la revue systématique.</div>
                            <textarea
                                id="topic-input"
                                class="form-control"
                                rows="3"
                                required
                                placeholder="Exemple : Utilisation des Large Language Models pour l'automatisation du screening et de l'extraction de preuves dans les revues systématiques de littérature."
                            ></textarea>
                        </div>

                        <div class="form-group">
                            <label class="form-label" for="objective-input">
                                Objective <span class="required">*</span>
                            </label>
                            <div class="form-hint">Objectif scientifique détaillé de votre recherche.</div>
                            <textarea
                                id="objective-input"
                                class="form-control"
                                rows="4"
                                required
                                placeholder="Exemple : Analyser les architectures multi-agents, évaluer la fiabilité du screening titre-résumé et plein texte, et identifier les mécanismes de traçabilité des preuves scientifiques."
                            ></textarea>
                        </div>

                        <div class="form-group">
                            <label class="form-label" for="context-input">
                                Context <span class="required">*</span>
                            </label>
                            <div class="form-hint">Contexte complémentaire, domaine d'application, contraintes méthodologiques ou période d'étude.</div>
                            <textarea
                                id="context-input"
                                class="form-control"
                                rows="4"
                                required
                                placeholder="Exemple : Études empiriques évaluées par les pairs publiées entre 2022 et 2026 en génie logiciel et informatique biomédicale, nécessitant une validation humaine explicite (Human-in-the-Loop)."
                            ></textarea>
                        </div>

                        <div style="display: flex; justify-content: flex-end; gap: 12px; align-items: center;">
                            <button type="submit" id="start-slr-btn" class="btn btn-primary btn-lg" ${isLoading ? "disabled" : ""}>
                                ${
                                    isLoading
                                        ? '<span class="spinner"></span> Lancement de l\'orchestration...'
                                        : "Start Systematic Literature Review"
                                }
                            </button>
                        </div>
                    </form>
                </div>
            </section>
        </div>
    `;

    container.querySelector("#hero-sessions-btn")?.addEventListener("click", () => {
        sessionService.showSessionsView();
    });

    container.querySelector("#new-slr-form")?.addEventListener("submit", async (event) => {
        event.preventDefault();
        const topic = (container.querySelector("#topic-input")?.value || "").trim();
        const objective = (container.querySelector("#objective-input")?.value || "").trim();
        const context = (container.querySelector("#context-input")?.value || "").trim();

        if (!topic || !objective || !context) {
            setState({
                banner: {
                    type: "error",
                    text: "Les trois champs Topic, Objective et Context sont obligatoires pour démarrer une revue systématique.",
                },
            });
            return;
        }

        try {
            await sessionService.startNewReview({ topic, objective, context });
        } catch {
            // Erreur déjà affichée dans le banner via sessionService
        }
    });
}
