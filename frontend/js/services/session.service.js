import { orchestrationApi } from "../api/orchestration.api.js";
import { pollingService } from "./polling.service.js";
import {
    getState,
    persistActiveSessionId,
    readRestoredSessionId,
    setState,
} from "./state.service.js";

export const WORKFLOW_STEPS = [
    {
        id: "research_questions",
        order: 1,
        label: "Research Questions Generation",
        worker: "ResearchQuestionsWorker",
        agent: "ResearchQuestionAgent + ResearchQuestionWorkflow",
        description: "Génération de 3 questions (RQ1–RQ3), validation structurelle et approbation humaine.",
    },
    {
        id: "query_construction",
        order: 2,
        label: "Concept Extraction & Query Construction",
        worker: "QueryConstructionWorker",
        agent: "TechnologyExtractionAgent + QueryBuilder",
        description: "Extraction des technologies, concepts du domaine et tâches, puis génération des requêtes booléennes.",
    },
    {
        id: "screening_criteria",
        order: 3,
        label: "Screening Criteria",
        worker: "CriteriaGenerationWorker",
        agent: "CriteriaGenerationAgent + CriteriaGenerationWorkflow",
        description: "Élaboration des critères d'inclusion/exclusion et validation par le chercheur.",
    },
    {
        id: "search",
        order: 4,
        label: "Scientific Literature Search",
        worker: "SearchWorker",
        agent: "SearchExecutionAgent (ReAct)",
        description: "Recherche multi-sources (OpenAlex, Crossref, Semantic Scholar) pilotée par ReAct.",
    },
    {
        id: "screening",
        order: 5,
        label: "Article Screening",
        worker: "ScreeningWorker",
        agent: "ScreeningAgent (Déduplication + Déterministe + Sémantique + LLM)",
        description: "Déduplication et tri titre/résumé avec escalade humaine sur les cas incertains.",
    },
    {
        id: "full_text_eligibility",
        order: 6,
        label: "Full-text Eligibility",
        worker: "FullTextEligibilityWorker",
        agent: "DownloadEligibilityAgent",
        description: "Résolution PDF Open Access, extraction PyMuPDF/OCR et évaluation d'éligibilité plein texte.",
    },
    {
        id: "rag_extraction",
        order: 7,
        label: "RAG / Evidence Extraction",
        worker: "RAGExtractionWorker",
        agent: "ExtractionWorkflow (Qdrant + FacetGenerationAgent + ExtractionAgent)",
        description: "Chunking, indexation Qdrant, facettes par RQ et extraction adaptative avec provenance.",
    },
    {
        id: "writing",
        order: 8,
        label: "Scientific Writing",
        worker: "WritingWorker",
        agent: "WritingWorkflow (WritingAgent ToT)",
        description: "Planification Tree-of-Thoughts et rédaction des sections sourcées.",
    },
    {
        id: "quality",
        order: 9,
        label: "Quality Evaluation & Final Report",
        worker: "QualityWorker",
        agent: "QualityAgent",
        description: "Évaluation de couverture RQ, ancrage des preuves et décision finale (ACCEPT / REVISE / ESCALATE).",
    },
];

export function escapeHtml(value) {
    if (value === null || value === undefined) return "";
    return String(value)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

export function formatDateTime(isoString) {
    if (!isoString) return "—";
    const date = new Date(isoString);
    if (Number.isNaN(date.getTime())) return String(isoString);
    return date.toLocaleString("fr-FR", {
        dateStyle: "short",
        timeStyle: "medium",
    });
}

export function formatDuration(seconds) {
    if (typeof seconds !== "number" || Number.isNaN(seconds)) return "—";
    if (seconds < 1) return `${Math.round(seconds * 1000)} ms`;
    return `${seconds.toFixed(2)} s`;
}

export function getStatusLabel(status) {
    switch (status) {
        case "completed":
            return "Completed";
        case "running":
        case "in_progress":
            return "Running";
        case "waiting_for_human":
            return "Waiting for Human";
        case "failed":
            return "Failed";
        case "skipped":
            return "Skipped";
        default:
            return "Pending";
    }
}

export function computeStepInfo(stepDef, slrState, traceData) {
    if (!slrState) {
        return {
            ...stepDef,
            status: "pending",
            executions: [],
            decisions: [],
            errors: [],
            startedAt: null,
            completedAt: null,
            durationSeconds: null,
            summary: "",
        };
    }

    const completedSet = new Set(slrState.completed_steps || []);
    const failedSet = new Set(slrState.failed_steps || []);
    const executions = (slrState.execution_history || []).filter(
        (item) => item.step === stepDef.id,
    );
    const decisions = (slrState.supervisor_decisions || []).filter(
        (item) => item.current_step === stepDef.id || item.next_step === stepDef.id,
    );
    const errors = (slrState.errors || []).filter(
        (item) => item.step === stepDef.id,
    );

    const lastExec = executions.length > 0 ? executions[executions.length - 1] : null;
    const isCurrent = slrState.current_step === stepDef.id;
    const isRunningNow = Boolean(traceData?.is_running) || slrState.status === "in_progress";

    let status = "pending";
    if (slrState.status === "waiting_for_human" && isCurrent) {
        status = "waiting_for_human";
    } else if (isRunningNow && isCurrent) {
        status = "running";
    } else if (
        failedSet.has(stepDef.id) ||
        (slrState.status === "failed" && isCurrent)
    ) {
        status = "failed";
    } else if (completedSet.has(stepDef.id)) {
        status = "completed";
    }

    let durationSeconds = null;
    if (lastExec) {
        const metaDuration = lastExec.metadata?.duration_seconds;
        if (typeof metaDuration === "number") {
            durationSeconds = metaDuration;
        } else if (lastExec.started_at && lastExec.completed_at) {
            durationSeconds =
                (new Date(lastExec.completed_at) - new Date(lastExec.started_at)) / 1000;
        }
    }

    const summary =
        lastExec?.error ||
        lastExec?.message ||
        (errors.length > 0 ? errors[errors.length - 1].message : "");

    return {
        ...stepDef,
        status,
        executions,
        decisions,
        errors,
        startedAt: lastExec?.started_at || null,
        completedAt: lastExec?.completed_at || null,
        durationSeconds,
        summary,
    };
}

export function computeOverallProgress(slrState) {
    if (!slrState) return { completedCount: 0, totalCount: WORKFLOW_STEPS.length, percent: 0 };
    if (slrState.status === "completed") {
        return {
            completedCount: WORKFLOW_STEPS.length,
            totalCount: WORKFLOW_STEPS.length,
            percent: 100,
        };
    }
    const completedSet = new Set(slrState.completed_steps || []);
    const completedCount = WORKFLOW_STEPS.filter((step) => completedSet.has(step.id)).length;
    const percent = Math.round((completedCount / WORKFLOW_STEPS.length) * 100);
    return {
        completedCount,
        totalCount: WORKFLOW_STEPS.length,
        percent,
    };
}

function shouldPoll(slrState, traceData) {
    if (!slrState) return false;
    return slrState.status === "in_progress" || Boolean(traceData?.is_running);
}

function pickDefaultSelectedStep(slrState, previousStep) {
    if (!slrState) return null;
    if (
        slrState.status === "waiting_for_human" ||
        slrState.status === "in_progress" ||
        slrState.status === "failed"
    ) {
        if (slrState.current_step && slrState.current_step !== "wait_for_human" && slrState.current_step !== "finish") {
            return slrState.current_step;
        }
    }
    if (slrState.status === "completed") {
        return previousStep && WORKFLOW_STEPS.some((s) => s.id === previousStep)
            ? previousStep
            : "quality";
    }
    return previousStep || "research_questions";
}

function syncPollingForState(slrState, traceData) {
    if (shouldPoll(slrState, traceData)) {
        if (!pollingService.isActive()) {
            setState({ isPolling: true });
            pollingService.start(async () => {
                await sessionService.refreshActiveSession({ silent: true });
            }, 1500);
        }
    } else if (pollingService.isActive()) {
        pollingService.stop();
        setState({ isPolling: false });
    }
}

export const sessionService = {
    async init() {
        await this.checkHealth();
        await this.loadSessions();

        const restoredId = readRestoredSessionId();
        if (restoredId) {
            try {
                await this.selectSession(restoredId);
                return;
            } catch {
                persistActiveSessionId(null);
            }
        }
        setState({ view: "new-project" });
    },

    async checkHealth() {
        try {
            await orchestrationApi.checkHealth();
            setState({ apiConnected: true });
        } catch {
            setState({ apiConnected: false });
        }
    },

    async loadSessions() {
        try {
            const sessions = await orchestrationApi.listSessions();
            setState({ sessions, apiConnected: true });
            return sessions;
        } catch (error) {
            setState({
                apiConnected: false,
                banner: { type: "error", text: error.message },
            });
            return [];
        }
    },

    showNewProjectView() {
        pollingService.stop();
        setState({
            view: "new-project",
            isPolling: false,
            banner: null,
        });
    },

    showSessionsView() {
        pollingService.stop();
        setState({
            view: "sessions",
            isPolling: false,
            banner: null,
        });
        this.loadSessions();
    },

    async startNewReview({ topic, objective, context }) {
        setState({ loadingAction: "start", banner: null });
        try {
            const slrState = await orchestrationApi.startOrchestration(
                { topic, objective, context },
                true,
            );
            persistActiveSessionId(slrState.session_id);
            const traceData = await orchestrationApi.getSessionTrace(slrState.session_id);

            setState({
                view: "dashboard",
                activeSessionId: slrState.session_id,
                slrState,
                traceData,
                selectedStep: pickDefaultSelectedStep(slrState, null),
                loadingAction: null,
                banner: {
                    type: "info",
                    text: "Étude SLR créée et orchestration démarrée en arrière-plan.",
                },
            });

            await this.loadSessions();
            syncPollingForState(slrState, traceData);
            return slrState;
        } catch (error) {
            setState({
                loadingAction: null,
                banner: { type: "error", text: error.message },
            });
            throw error;
        }
    },

    async selectSession(sessionId) {
        setState({ loadingAction: "load-session", banner: null });
        try {
            const [slrState, traceData] = await Promise.all([
                orchestrationApi.getSessionState(sessionId),
                orchestrationApi.getSessionTrace(sessionId),
            ]);
            persistActiveSessionId(sessionId);
            setState({
                view: "dashboard",
                activeSessionId: sessionId,
                slrState,
                traceData,
                selectedStep: pickDefaultSelectedStep(slrState, getState().selectedStep),
                loadingAction: null,
            });
            syncPollingForState(slrState, traceData);
            return slrState;
        } catch (error) {
            setState({
                loadingAction: null,
                banner: { type: "error", text: error.message },
            });
            throw error;
        }
    },

    async refreshActiveSession({ silent = false } = {}) {
        const { activeSessionId, selectedStep, slrState: prevState } = getState();
        if (!activeSessionId) return null;

        try {
            const [slrState, traceData] = await Promise.all([
                orchestrationApi.getSessionState(activeSessionId),
                orchestrationApi.getSessionTrace(activeSessionId),
            ]);

            const stepChanged = prevState?.current_step !== slrState.current_step;
            const statusChanged = prevState?.status !== slrState.status;

            setState({
                apiConnected: true,
                slrState,
                traceData,
                selectedStep:
                    stepChanged || statusChanged
                        ? pickDefaultSelectedStep(slrState, selectedStep)
                        : selectedStep,
            });

            syncPollingForState(slrState, traceData);
            if (statusChanged || !shouldPoll(slrState, traceData)) {
                await this.loadSessions();
            }
            return slrState;
        } catch (error) {
            if (!silent) {
                setState({ banner: { type: "error", text: error.message } });
            }
            return null;
        }
    },

    async resumeActiveSession() {
        const { activeSessionId } = getState();
        if (!activeSessionId) return null;
        setState({ loadingAction: "resume", banner: null });
        try {
            const slrState = await orchestrationApi.resumeOrchestration(activeSessionId, true);
            const traceData = await orchestrationApi.getSessionTrace(activeSessionId);
            setState({
                slrState,
                traceData,
                selectedStep: pickDefaultSelectedStep(slrState, getState().selectedStep),
                loadingAction: null,
            });
            syncPollingForState(slrState, traceData);
            await this.loadSessions();
            return slrState;
        } catch (error) {
            setState({
                loadingAction: null,
                banner: { type: "error", text: error.message },
            });
            throw error;
        }
    },

    selectStep(stepId) {
        setState({ selectedStep: stepId });
    },

    setTraceFilter(filter) {
        setState({ traceFilter: filter });
    },

    toggleTraceExpanded(eventId) {
        const next = new Set(getState().expandedTraceIds);
        if (next.has(eventId)) {
            next.delete(eventId);
        } else {
            next.add(eventId);
        }
        setState({ expandedTraceIds: next });
    },

    clearBanner() {
        setState({ banner: null });
    },
};
