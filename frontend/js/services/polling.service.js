let timerId = null;
let inFlight = false;

export const pollingService = {
    start(callback, intervalMs = 1500) {
        this.stop();
        const tick = async () => {
            if (inFlight) return;
            inFlight = true;
            try {
                await callback();
            } finally {
                inFlight = false;
            }
        };
        timerId = window.setInterval(tick, intervalMs);
    },

    stop() {
        if (timerId !== null) {
            window.clearInterval(timerId);
            timerId = null;
        }
        inFlight = false;
    },

    isActive() {
        return timerId !== null;
    },
};
