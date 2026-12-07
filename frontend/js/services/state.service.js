const ACTIVE_SESSION_STORAGE_KEY = "slr_active_session_id";

const initialState = {
    apiConnected: null,
    view: "new-project", // "new-project" | "dashboard" | "sessions"
    sessions: [],
    activeSessionId: null,
    slrState: null,
    traceData: null,
    selectedStep: null,
    traceFilter: "all", // "all" | "orchestrator" | "agent" | "human" | "error" | "retry_repair"
    expandedTraceIds: new Set(),
    banner: null, // { type: "info"|"success"|"warning"|"error", text: string }
    loadingAction: null,
    isPolling: false,
};

let state = { ...initialState };
const listeners = new Set();

export function getState() {
    return state;
}

export function setState(patch) {
    const nextPatch = typeof patch === "function" ? patch(state) : patch;
    state = { ...state, ...nextPatch };
    for (const listener of listeners) {
        listener(state);
    }
}

export function subscribe(listener) {
    listeners.add(listener);
    return () => listeners.delete(listener);
}

export function persistActiveSessionId(sessionId) {
    if (typeof window === "undefined") return;
    if (sessionId) {
        window.localStorage.setItem(ACTIVE_SESSION_STORAGE_KEY, sessionId);
        const targetHash = `#session=${encodeURIComponent(sessionId)}`;
        if (window.location.hash !== targetHash) {
            window.history.replaceState(null, "", targetHash);
        }
    } else {
        window.localStorage.removeItem(ACTIVE_SESSION_STORAGE_KEY);
        if (window.location.hash) {
            window.history.replaceState(null, "", window.location.pathname + window.location.search);
        }
    }
}

export function readRestoredSessionId() {
    if (typeof window === "undefined") return null;
    const hash = window.location.hash || "";
    const match = hash.match(/session=([^&]+)/);
    if (match && match[1]) {
        return decodeURIComponent(match[1]);
    }
    return window.localStorage.getItem(ACTIVE_SESSION_STORAGE_KEY);
}
