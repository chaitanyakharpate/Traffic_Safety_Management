/**
 * Smart Traffic Safety System - Chart.js Analytics
 * Renders vehicle distribution, helmet compliance, and density charts.
 */

document.addEventListener('DOMContentLoaded', () => {
    const dataEl = document.getElementById('analyticsData');
    if (!dataEl) return;

    let analyticsData;
    try {
        analyticsData = JSON.parse(dataEl.textContent);
    } catch (e) {
        console.error('Failed to parse analytics data:', e);
        return;
    }

    const chartDefaults = {
        color: '#9CA3AF',
        borderColor: '#1F2937',
    };

    Chart.defaults.color = chartDefaults.color;
    Chart.defaults.borderColor = chartDefaults.borderColor;

    renderVehicleChart(analyticsData.vehicle_distribution);
    renderHelmetChart(analyticsData.helmet_compliance);
    renderDensityChart(analyticsData.density_sessions);
});

/**
 * Vehicle distribution doughnut chart
 */
function renderVehicleChart(distribution) {
    const ctx = document.getElementById('vehicleChart');
    if (!ctx) return;

    const data = distribution || {};

    new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['Cars', 'Bikes', 'Buses', 'Trucks'],
            datasets: [{
                data: [
                    data.cars || 0,
                    data.bikes || 0,
                    data.buses || 0,
                    data.trucks || 0,
                ],
                backgroundColor: [
                    'rgba(59, 130, 246, 0.8)',
                    'rgba(139, 92, 246, 0.8)',
                    'rgba(16, 185, 129, 0.8)',
                    'rgba(245, 158, 11, 0.8)',
                ],
                borderColor: [
                    '#3B82F6',
                    '#8B5CF6',
                    '#10B981',
                    '#F59E0B',
                ],
                borderWidth: 2,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: { padding: 16, usePointStyle: true },
                },
            },
        },
    });
}

/**
 * Helmet compliance bar chart
 */
function renderHelmetChart(compliance) {
    const ctx = document.getElementById('helmetChart');
    if (!ctx) return;

    const data = compliance || {};

    new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['With Helmet', 'Without Helmet'],
            datasets: [{
                label: 'Riders',
                data: [
                    data.with_helmet || 0,
                    data.without_helmet || 0,
                ],
                backgroundColor: [
                    'rgba(16, 185, 129, 0.8)',
                    'rgba(239, 68, 68, 0.8)',
                ],
                borderColor: ['#10B981', '#EF4444'],
                borderWidth: 2,
                borderRadius: 8,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
            },
            scales: {
                y: {
                    beginAtZero: true,
                    grid: { color: 'rgba(31, 41, 55, 0.5)' },
                },
                x: {
                    grid: { display: false },
                },
            },
        },
    });
}

/**
 * Traffic density analysis bar chart
 */
function renderDensityChart(densitySessions) {
    const ctx = document.getElementById('densityChart');
    if (!ctx) return;

    const sessions = densitySessions || [];
    const densityMap = { Low: 0, Medium: 0, High: 0 };

    sessions.forEach((s) => {
        if (densityMap.hasOwnProperty(s.traffic_density)) {
            densityMap[s.traffic_density] = s.count;
        }
    });

    new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['Low', 'Medium', 'High'],
            datasets: [{
                label: 'Sessions by Density',
                data: [densityMap.Low, densityMap.Medium, densityMap.High],
                backgroundColor: [
                    'rgba(16, 185, 129, 0.8)',
                    'rgba(245, 158, 11, 0.8)',
                    'rgba(239, 68, 68, 0.8)',
                ],
                borderColor: ['#10B981', '#F59E0B', '#EF4444'],
                borderWidth: 2,
                borderRadius: 8,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
            },
            scales: {
                y: {
                    beginAtZero: true,
                    ticks: { stepSize: 1 },
                    grid: { color: 'rgba(31, 41, 55, 0.5)' },
                },
                x: {
                    grid: { display: false },
                },
            },
        },
    });
}
