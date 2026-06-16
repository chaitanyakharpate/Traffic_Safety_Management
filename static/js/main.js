/**
 * Smart Traffic Safety System - Main JavaScript
 * Handles navigation, file uploads, drag-and-drop, and live stats.
 */

document.addEventListener('DOMContentLoaded', () => {
    initNavigation();
    initFileUploads();
    initLoadingOverlay();
    initLiveStats();
});

/**
 * Mobile navigation toggle
 */
function initNavigation() {
    const toggle = document.getElementById('navToggle');
    const navLinks = document.getElementById('navLinks');

    if (toggle && navLinks) {
        toggle.addEventListener('click', () => {
            navLinks.classList.toggle('open');
        });

        document.addEventListener('click', (e) => {
            if (!toggle.contains(e.target) && !navLinks.contains(e.target)) {
                navLinks.classList.remove('open');
            }
        });
    }
}

/**
 * File upload drag-and-drop and filename display
 */
function initFileUploads() {
    const dropZones = document.querySelectorAll('.drop-zone');

    dropZones.forEach((zone) => {
        const input = zone.querySelector('input[type="file"]');
        const fileNameEl = zone.parentElement.querySelector('.file-name');

        if (!input) return;

        ['dragenter', 'dragover'].forEach((event) => {
            zone.addEventListener(event, (e) => {
                e.preventDefault();
                zone.classList.add('dragover');
            });
        });

        ['dragleave', 'drop'].forEach((event) => {
            zone.addEventListener(event, (e) => {
                e.preventDefault();
                zone.classList.remove('dragover');
            });
        });

        zone.addEventListener('drop', (e) => {
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                input.files = files;
                updateFileName(fileNameEl, files[0].name);
            }
        });

        input.addEventListener('change', () => {
            if (input.files.length > 0) {
                updateFileName(fileNameEl, input.files[0].name);
            }
        });
    });
}

function updateFileName(element, name) {
    if (element) {
        element.textContent = name;
    }
}

/**
 * Show loading overlay during form submission
 */
function initLoadingOverlay() {
    const overlay = document.getElementById('loadingOverlay');
    const forms = document.querySelectorAll('.upload-form');

    forms.forEach((form) => {
        form.addEventListener('submit', () => {
            if (overlay) {
                overlay.classList.add('active');
            }
        });
    });
}

/**
 * Poll live dashboard statistics
 */
function initLiveStats() {
    const statElements = {
        vehicles: document.getElementById('statVehicles'),
        violations: document.getElementById('statViolations'),
        sessions: document.getElementById('statSessions'),
        density: document.getElementById('statDensity'),
    };

    if (!statElements.vehicles) return;

    async function refreshStats() {
        try {
            const response = await fetch('/api/stats');
            if (!response.ok) return;

            const data = await response.json();

            if (statElements.vehicles) statElements.vehicles.textContent = data.total_vehicles;
            if (statElements.violations) statElements.violations.textContent = data.helmet_violations;
            if (statElements.sessions) statElements.sessions.textContent = data.total_sessions;
            if (statElements.density) statElements.density.textContent = data.dominant_density;
        } catch (error) {
            console.warn('Failed to refresh stats:', error);
        }
    }

    setInterval(refreshStats, 30000);
}

/**
 * Auto-dismiss flash messages after 5 seconds
 */
document.querySelectorAll('.flash').forEach((flash) => {
    setTimeout(() => {
        flash.style.opacity = '0';
        flash.style.transition = 'opacity 0.5s ease';
        setTimeout(() => flash.remove(), 500);
    }, 5000);
});
