/**
 * Sepsis Early Warning System — Frontend JavaScript
 * Premium Medical Dashboard with ML Prediction
 */

// ─── State ──────────────────────────────────────────────────────────────────
let appState = {
    stats: null,
    modelInfo: null,
    currentTab: 0,
    isLoading: false,
};

// ─── Init ───────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', async () => {
    setupTabs();
    await loadDashboardData();
    hideLoadingOverlay();
});

// ─── API Helpers ────────────────────────────────────────────────────────────
const API_BASE = '';

async function fetchJSON(url, options = {}) {
    const res = await fetch(API_BASE + url, options);
    if (!res.ok) throw new Error(`API error: ${res.status}`);
    return res.json();
}

// ─── Loading Overlay ────────────────────────────────────────────────────────
function hideLoadingOverlay() {
    const overlay = document.getElementById('loading-overlay');
    if (overlay) {
        overlay.classList.add('hidden');
        setTimeout(() => overlay.remove(), 500);
    }
}

// ─── Dashboard Data ─────────────────────────────────────────────────────────
async function loadDashboardData() {
    try {
        const [stats, modelInfo] = await Promise.all([
            fetchJSON('/api/stats'),
            fetchJSON('/api/model-info'),
        ]);
        appState.stats = stats;
        appState.modelInfo = modelInfo;
        renderDashboard(stats);
        renderModelInfo(modelInfo);
    } catch (err) {
        console.error('Failed to load dashboard:', err);
        showToast('Failed to connect to server. Make sure app.py is running.', 'error');
    }
}

function renderDashboard(stats) {
    setStatValue('stat-total', stats.total_patients.toLocaleString());
    setStatValue('stat-sepsis-rate', stats.sepsis_rate + '%');
    setStatValue('stat-avg-age', stats.avg_age);
    setStatValue('stat-avg-sofa', stats.avg_sofa);
    setStatValue('stat-avg-hr', stats.avg_heart_rate);
    setStatValue('stat-avg-temp', stats.avg_temperature + '°C');

    // Animate counters
    document.querySelectorAll('.stat-value[data-animate]').forEach(el => {
        animateCounter(el);
    });
}

function setStatValue(id, value) {
    const el = document.getElementById(id);
    if (el) el.textContent = value;
}

function animateCounter(el) {
    const target = parseFloat(el.textContent.replace(/[^0-9.]/g, ''));
    const suffix = el.textContent.replace(/[0-9.,]/g, '');
    if (isNaN(target)) return;

    const duration = 1200;
    const start = performance.now();

    function update(now) {
        const t = Math.min((now - start) / duration, 1);
        const eased = 1 - Math.pow(1 - t, 3); // easeOutCubic
        const current = (target * eased).toFixed(target % 1 === 0 ? 0 : 1);
        el.textContent = Number(current).toLocaleString() + suffix;
        if (t < 1) requestAnimationFrame(update);
    }
    requestAnimationFrame(update);
}

function renderModelInfo(info) {
    // Accuracy display
    const accEl = document.getElementById('model-accuracy');
    if (accEl) accEl.textContent = (info.test_accuracy * 100).toFixed(1) + '%';

    // Architecture layers
    const archContainer = document.getElementById('arch-layers');
    if (archContainer && info.architecture) {
        archContainer.innerHTML = '';
        info.architecture.forEach((layer, i) => {
            const div = document.createElement('div');
            div.className = 'arch-layer';
            if (layer.layer === 'Dense') {
                div.innerHTML = `<span class="layer-type">Dense</span><span class="layer-detail">${layer.units} units, ${layer.activation}</span>`;
            } else if (layer.layer === 'Dropout') {
                div.innerHTML = `<span class="layer-type">Dropout</span><span class="layer-detail">rate = ${layer.rate}</span>`;
            }
            archContainer.appendChild(div);
            if (i < info.architecture.length - 1) {
                const arrow = document.createElement('div');
                arrow.className = 'arch-arrow';
                arrow.textContent = '↓';
                archContainer.appendChild(arrow);
            }
        });
    }

    // Training chart
    drawTrainingChart(info.training_history);
}

// ─── Training Chart (Pure Canvas) ───────────────────────────────────────────
function drawTrainingChart(history) {
    const canvas = document.getElementById('training-chart');
    if (!canvas || !history) return;

    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.parentElement.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = 200 * dpr;
    canvas.style.width = rect.width + 'px';
    canvas.style.height = '200px';
    ctx.scale(dpr, dpr);

    const w = rect.width;
    const h = 200;
    const pad = { top: 20, right: 20, bottom: 30, left: 45 };
    const cw = w - pad.left - pad.right;
    const ch = h - pad.top - pad.bottom;

    const accData = history.accuracy;
    const valAccData = history.val_accuracy;
    const epochs = accData.length;

    // Background
    ctx.fillStyle = 'transparent';
    ctx.fillRect(0, 0, w, h);

    // Grid
    ctx.strokeStyle = 'rgba(100,116,139,0.15)';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
        const y = pad.top + (ch / 4) * i;
        ctx.beginPath();
        ctx.moveTo(pad.left, y);
        ctx.lineTo(w - pad.right, y);
        ctx.stroke();
    }

    // Y axis labels
    ctx.fillStyle = '#64748b';
    ctx.font = '11px JetBrains Mono, monospace';
    ctx.textAlign = 'right';
    const minVal = Math.min(...accData, ...valAccData) * 0.98;
    for (let i = 0; i <= 4; i++) {
        const val = minVal + ((1 - minVal) / 4) * (4 - i);
        const y = pad.top + (ch / 4) * i;
        ctx.fillText((val * 100).toFixed(0) + '%', pad.left - 8, y + 4);
    }

    // X axis labels
    ctx.textAlign = 'center';
    for (let i = 0; i < epochs; i += Math.max(1, Math.floor(epochs / 5))) {
        const x = pad.left + (cw / (epochs - 1)) * i;
        ctx.fillText(i + 1, x, h - 8);
    }

    // Draw line function
    function drawLine(data, color, dashed = false) {
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.setLineDash(dashed ? [6, 4] : []);
        ctx.beginPath();
        data.forEach((val, i) => {
            const x = pad.left + (cw / (epochs - 1)) * i;
            const y = pad.top + ch - ((val - minVal) / (1 - minVal)) * ch;
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.setLineDash([]);
    }

    drawLine(accData, '#00e5ff');
    drawLine(valAccData, '#7c4dff', true);

    // Legend
    ctx.fillStyle = '#00e5ff';
    ctx.fillRect(pad.left, h - 12, 12, 3);
    ctx.fillStyle = '#94a3b8';
    ctx.font = '10px Inter, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText('Train', pad.left + 16, h - 8);

    ctx.fillStyle = '#7c4dff';
    ctx.fillRect(pad.left + 60, h - 12, 12, 3);
    ctx.fillStyle = '#94a3b8';
    ctx.fillText('Val', pad.left + 76, h - 8);
}

// ─── Tab Navigation ─────────────────────────────────────────────────────────
function setupTabs() {
    const btns = document.querySelectorAll('.tab-btn');
    btns.forEach((btn, i) => {
        btn.addEventListener('click', () => switchTab(i));
    });
}

function switchTab(index) {
    appState.currentTab = index;
    document.querySelectorAll('.tab-btn').forEach((b, i) => {
        b.classList.toggle('active', i === index);
    });
    document.querySelectorAll('.tab-content').forEach((t, i) => {
        t.classList.toggle('active', i === index);
    });
}

// ─── Load Sample Patient ────────────────────────────────────────────────────
async function loadSample() {
    try {
        showToast('Loading sample patient data...', 'success');
        const sample = await fetchJSON('/api/sample');

        // Fill all form fields
        Object.keys(sample).forEach(key => {
            if (key === 'subject_id' || key === 'sepsis_label') return;
            const input = document.getElementById('input-' + key);
            if (!input) return;

            if (input.type === 'checkbox') {
                input.checked = sample[key] === 1;
            } else if (input.tagName === 'SELECT') {
                input.value = sample[key] || '';
            } else {
                input.value = sample[key] !== null ? sample[key] : '';
            }
        });

        showToast('✅ Sample patient loaded!', 'success');
    } catch (err) {
        showToast('Failed to load sample: ' + err.message, 'error');
    }
}

// ─── Clear Form ─────────────────────────────────────────────────────────────
function clearForm() {
    document.querySelectorAll('#prediction-form input').forEach(input => {
        if (input.type === 'checkbox') input.checked = false;
        else input.value = '';
    });
    document.querySelectorAll('#prediction-form select').forEach(sel => {
        sel.selectedIndex = 0;
    });
    const panel = document.getElementById('results-panel');
    if (panel) panel.classList.remove('visible');
    showToast('Form cleared', 'success');
}

// ─── Predict ────────────────────────────────────────────────────────────────
async function predict() {
    const btn = document.getElementById('predict-btn');
    const spinner = btn.querySelector('.spinner');

    btn.disabled = true;
    spinner.style.display = 'inline-block';

    try {
        const data = collectFormData();
        const result = await fetchJSON('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data),
        });

        if (result.error) {
            showToast('Prediction error: ' + result.error, 'error');
            return;
        }

        displayResult(result);
    } catch (err) {
        showToast('Prediction failed: ' + err.message, 'error');
    } finally {
        btn.disabled = false;
        spinner.style.display = 'none';
    }
}

function collectFormData() {
    const data = {};
    document.querySelectorAll('#prediction-form input, #prediction-form select').forEach(el => {
        const key = el.id.replace('input-', '');
        if (el.type === 'checkbox') {
            data[key] = el.checked ? 1 : 0;
        } else if (el.type === 'number') {
            data[key] = el.value !== '' ? parseFloat(el.value) : null;
        } else {
            data[key] = el.value || null;
        }
    });
    return data;
}

// ─── Display Result ─────────────────────────────────────────────────────────
function displayResult(result) {
    const panel = document.getElementById('results-panel');
    panel.classList.add('visible');
    panel.scrollIntoView({ behavior: 'smooth', block: 'start' });

    // Update gauge
    drawGauge(result.sepsis_probability, result.risk_color);

    // Update probability text
    const probEl = document.getElementById('gauge-value');
    probEl.textContent = (result.sepsis_probability * 100).toFixed(1) + '%';
    probEl.style.color = result.risk_color;

    // Risk badge
    const badgeEl = document.getElementById('risk-badge');
    badgeEl.textContent = result.risk_level + ' Risk';
    badgeEl.className = 'risk-badge ' + result.risk_level.toLowerCase();

    // Contributing factors
    const factorsEl = document.getElementById('factors-list');
    factorsEl.innerHTML = '';
    if (result.contributing_factors) {
        const maxImp = Math.max(...result.contributing_factors.map(f => f.importance));
        result.contributing_factors.forEach(f => {
            const pct = (f.importance / maxImp * 100).toFixed(0);
            const item = document.createElement('div');
            item.className = 'factor-item';
            item.innerHTML = `
                <span class="factor-name" title="${f.feature}">${formatFeatureName(f.feature)}</span>
                <div class="factor-bar-track">
                    <div class="factor-bar-fill" style="width: 0%"></div>
                </div>
                <span class="factor-value">${pct}%</span>
            `;
            factorsEl.appendChild(item);
            // Animate bar
            setTimeout(() => {
                item.querySelector('.factor-bar-fill').style.width = pct + '%';
            }, 100);
        });
    }

    // Clinical recommendation
    const recEl = document.getElementById('recommendation');
    const riskLower = result.risk_level.toLowerCase();
    recEl.className = 'recommendation ' + riskLower;
    const recommendations = {
        low: '✅ Low sepsis risk. Continue routine monitoring. Reassess if clinical status changes.',
        moderate: '⚠️ Moderate sepsis risk. Increase monitoring frequency. Consider blood cultures and lactate levels. Review antibiotic therapy.',
        high: '🔶 High sepsis risk detected. Initiate sepsis bundle: obtain blood cultures, measure lactate, administer broad-spectrum antibiotics, and begin aggressive fluid resuscitation.',
        critical: '🚨 CRITICAL sepsis risk! Immediate intervention required. Activate rapid response team. Initiate full Sepsis-3 bundle. Consider vasopressor support and ICU escalation.'
    };
    recEl.textContent = recommendations[riskLower] || '';
}

function formatFeatureName(name) {
    return name
        .replace(/_/g, ' ')
        .replace(/\b\w/g, c => c.toUpperCase())
        .replace('Hr ', 'HR ')
        .replace('Sbp ', 'SBP ')
        .replace('Dbp ', 'DBP ')
        .replace('Spo2', 'SpO₂')
        .replace('Wbc', 'WBC')
        .replace('Gcs', 'GCS')
        .replace('Fio2', 'FiO₂')
        .replace('Pao2', 'PaO₂');
}

// ─── Gauge Drawing ──────────────────────────────────────────────────────────
function drawGauge(probability, color) {
    const canvas = document.getElementById('gauge-canvas');
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    const size = 220;
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    canvas.style.width = size + 'px';
    canvas.style.height = size + 'px';
    ctx.scale(dpr, dpr);

    const cx = size / 2;
    const cy = size / 2;
    const radius = 85;
    const lineWidth = 12;
    const startAngle = 0.75 * Math.PI;
    const endAngle = 2.25 * Math.PI;
    const totalAngle = endAngle - startAngle;

    // Clear
    ctx.clearRect(0, 0, size, size);

    // Background arc
    ctx.beginPath();
    ctx.arc(cx, cy, radius, startAngle, endAngle);
    ctx.strokeStyle = 'rgba(100, 116, 139, 0.15)';
    ctx.lineWidth = lineWidth;
    ctx.lineCap = 'round';
    ctx.stroke();

    // Tick marks
    for (let i = 0; i <= 10; i++) {
        const angle = startAngle + (totalAngle / 10) * i;
        const innerR = radius - lineWidth / 2 - 6;
        const outerR = radius - lineWidth / 2 - 2;
        ctx.beginPath();
        ctx.moveTo(cx + innerR * Math.cos(angle), cy + innerR * Math.sin(angle));
        ctx.lineTo(cx + outerR * Math.cos(angle), cy + outerR * Math.sin(angle));
        ctx.strokeStyle = 'rgba(100, 116, 139, 0.3)';
        ctx.lineWidth = 1;
        ctx.stroke();
    }

    // Animated fill
    animateGauge(ctx, cx, cy, radius, lineWidth, startAngle, totalAngle, probability, color);
}

function animateGauge(ctx, cx, cy, radius, lineWidth, startAngle, totalAngle, target, color) {
    const duration = 1500;
    const start = performance.now();
    const dpr = window.devicePixelRatio || 1;
    const size = 220;

    function frame(now) {
        const t = Math.min((now - start) / duration, 1);
        const eased = 1 - Math.pow(1 - t, 4); // easeOutQuart
        const current = target * eased;

        // Clear only the arc area
        ctx.save();
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        // Just redraw the fill arc
        ctx.beginPath();
        ctx.arc(cx, cy, radius, startAngle, startAngle + totalAngle * current);
        ctx.strokeStyle = color;
        ctx.lineWidth = lineWidth;
        ctx.lineCap = 'round';
        ctx.shadowColor = color;
        ctx.shadowBlur = 15;
        ctx.stroke();
        ctx.shadowBlur = 0;
        ctx.restore();

        if (t < 1) requestAnimationFrame(frame);
    }

    requestAnimationFrame(frame);
}

// ─── ECG Animation ──────────────────────────────────────────────────────────
function initECG() {
    const svg = document.getElementById('ecg-svg');
    if (!svg) return;

    const w = 500;
    const h = 50;
    const mid = h / 2;

    // Simple ECG-like waveform path
    const segment = `M0,${mid} L20,${mid} L25,${mid - 5} L30,${mid + 5} L35,${mid} L50,${mid} L55,${mid - 20} L58,${mid + 15} L62,${mid - 25} L65,${mid + 8} L70,${mid} L100,${mid}`;
    const path = segment + ' ' + segment.replace(/M0/g, 'M100').replace(/L(\d+)/g, (m, n) => 'L' + (parseInt(n) + 100));

    svg.innerHTML = `
        <defs>
            <linearGradient id="ecg-gradient" x1="0%" y1="0%" x2="100%" y2="0%">
                <stop offset="0%" stop-color="#00e5ff" stop-opacity="0"/>
                <stop offset="50%" stop-color="#00e5ff" stop-opacity="1"/>
                <stop offset="100%" stop-color="#00e5ff" stop-opacity="0"/>
            </linearGradient>
        </defs>
        <path d="${createECGPath(w * 2, h)}" 
              fill="none" 
              stroke="url(#ecg-gradient)" 
              stroke-width="2"
              class="ecg-path"/>
    `;
}

function createECGPath(totalWidth, h) {
    const mid = h / 2;
    const segmentWidth = 100;
    const numSegments = Math.ceil(totalWidth / segmentWidth);
    let path = '';

    for (let i = 0; i < numSegments; i++) {
        const offset = i * segmentWidth;
        if (i === 0) {
            path += `M${offset},${mid} `;
        }
        path += `L${offset + 20},${mid} `;
        path += `L${offset + 25},${mid - 4} `;
        path += `L${offset + 30},${mid + 4} `;
        path += `L${offset + 35},${mid} `;
        path += `L${offset + 50},${mid} `;
        path += `L${offset + 55},${mid - 18} `;
        path += `L${offset + 58},${mid + 12} `;
        path += `L${offset + 62},${mid - 22} `;
        path += `L${offset + 65},${mid + 6} `;
        path += `L${offset + 70},${mid} `;
        path += `L${offset + segmentWidth},${mid} `;
    }

    return path;
}

// ─── Toast Notifications ────────────────────────────────────────────────────
function showToast(message, type = 'success') {
    // Remove existing toast
    const existing = document.querySelector('.toast');
    if (existing) existing.remove();

    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.textContent = message;
    document.body.appendChild(toast);

    requestAnimationFrame(() => toast.classList.add('show'));
    setTimeout(() => {
        toast.classList.remove('show');
        setTimeout(() => toast.remove(), 300);
    }, 3000);
}

// ─── Init ECG on load ───────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', initECG);
