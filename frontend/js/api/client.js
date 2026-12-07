const DEFAULT_API_BASE = "http://127.0.0.1:8000";

export function resolveApiBaseUrl() {
    if (typeof window === "undefined") {
        return DEFAULT_API_BASE;
    }
    const stored = window.localStorage.getItem("slr_api_base_url");
    if (stored && stored.trim()) {
        return stored.replace(/\/+$/, "");
    }
    if (
        window.location.protocol.startsWith("http") &&
        window.location.pathname.startsWith("/ui")
    ) {
        return window.location.origin;
    }
    return DEFAULT_API_BASE;
}

export class ApiError extends Error {
    constructor(message, status, payload = null) {
        super(message);
        this.name = "ApiError";
        this.status = status;
        this.payload = payload;
    }
}

export async function apiRequest(path, options = {}) {
    const baseUrl = resolveApiBaseUrl();
    const url = `${baseUrl}${path}`;
    const headers = {
        Accept: "application/json",
        ...(options.body !== undefined ? { "Content-Type": "application/json" } : {}),
        ...(options.headers || {}),
    };

    const config = {
        method: options.method || "GET",
        headers,
    };

    if (options.body !== undefined) {
        config.body =
            typeof options.body === "string"
                ? options.body
                : JSON.stringify(options.body);
    }

    let response;
    try {
        response = await fetch(url, config);
    } catch (networkError) {
        throw new ApiError(
            "Impossible de joindre le serveur FastAPI. Vérifiez que le backend est démarré.",
            0,
            { cause: networkError?.message || String(networkError) },
        );
    }

    const contentType = response.headers.get("content-type") || "";
    let data = null;
    if (contentType.includes("application/json")) {
        data = await response.json();
    } else {
        const text = await response.text();
        data = text ? { detail: text } : null;
    }

    if (!response.ok) {
        const detail =
            (data && (data.detail || data.message)) ||
            `Erreur HTTP ${response.status}`;
        throw new ApiError(
            typeof detail === "string" ? detail : JSON.stringify(detail),
            response.status,
            data,
        );
    }

    return data;
}
