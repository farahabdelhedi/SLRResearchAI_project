import { apiRequest } from "./client.js";

export const orchestrationApi = {
    checkHealth() {
        return apiRequest("/api/health");
    },

    listSessions() {
        return apiRequest("/api/orchestration/sessions");
    },

    startOrchestration(payload, asyncRun = true) {
        const query = asyncRun ? "?async_run=true" : "";
        return apiRequest(`/api/orchestration/start${query}`, {
            method: "POST",
            body: payload,
        });
    },

    getSessionState(sessionId) {
        return apiRequest(`/api/orchestration/${encodeURIComponent(sessionId)}`);
    },

    getSessionTrace(sessionId) {
        return apiRequest(`/api/orchestration/${encodeURIComponent(sessionId)}/trace`);
    },

    editQuestions(sessionId, questionsText) {
        return apiRequest(`/api/orchestration/${encodeURIComponent(sessionId)}/questions/edit`, {
            method: "PUT",
            body: { questions_text: questionsText },
        });
    },

    reviewQuestions(sessionId, { approve, questions = null, reason = "" }) {
        return apiRequest(`/api/orchestration/${encodeURIComponent(sessionId)}/questions/review`, {
            method: "POST",
            body: { approve, questions, reason },
        });
    },

    editCriteria(sessionId, criteria) {
        return apiRequest(`/api/orchestration/${encodeURIComponent(sessionId)}/criteria/edit`, {
            method: "PUT",
            body: criteria,
        });
    },

    reviewCriteria(sessionId, { approve, criteria = null, reason = "" }) {
        return apiRequest(`/api/orchestration/${encodeURIComponent(sessionId)}/criteria/review`, {
            method: "POST",
            body: { approve, criteria, reason },
        });
    },

    reviewScreening(sessionId, decisions) {
        return apiRequest(`/api/orchestration/${encodeURIComponent(sessionId)}/screening/review`, {
            method: "POST",
            body: { decisions },
        });
    },

    reviewEligibility(sessionId, decisions) {
        return apiRequest(`/api/orchestration/${encodeURIComponent(sessionId)}/eligibility/review`, {
            method: "POST",
            body: { decisions },
        });
    },

    resumeOrchestration(sessionId, asyncRun = true) {
        const query = asyncRun ? "?async_run=true" : "";
        return apiRequest(`/api/orchestration/${encodeURIComponent(sessionId)}/resume${query}`, {
            method: "POST",
        });
    },
};
