import { renderHeader } from "./components/header.js";
import { renderSidebar } from "./components/sidebar.js";
import { renderDashboardPage } from "./pages/dashboard.js";
import { renderNewProjectPage } from "./pages/new-project.js";
import { renderSessionsPage } from "./pages/session-details.js";
import { escapeHtml, sessionService } from "./services/session.service.js";
import { getState, subscribe } from "./services/state.service.js";

const sidebarRoot = document.getElementById("sidebar-root");
const headerRoot = document.getElementById("header-root");
const bannerRoot = document.getElementById("banner-root");
const mainContent = document.getElementById("main-content");

function renderBanner(state) {
    if (!state.banner) {
        bannerRoot.innerHTML = "";
        return;
    }
    const { type, text } = state.banner;
    bannerRoot.innerHTML = `
        <div class="alert alert-${escapeHtml(type || "info")}" role="alert">
            <span>${escapeHtml(text)}</span>
            <button type="button" id="dismiss-banner-btn" class="btn btn-secondary btn-sm">Fermer</button>
        </div>
    `;
    bannerRoot.querySelector("#dismiss-banner-btn")?.addEventListener("click", () => {
        sessionService.clearBanner();
    });
}

function renderApp(state) {
    renderSidebar(sidebarRoot, state);
    renderHeader(headerRoot, state);
    renderBanner(state);

    if (state.view === "dashboard") {
        renderDashboardPage(mainContent, state);
    } else if (state.view === "sessions") {
        renderSessionsPage(mainContent, state);
    } else {
        renderNewProjectPage(mainContent, state);
    }
}

subscribe(renderApp);
renderApp(getState());
sessionService.init();
