/**
 * Pepper Wake Word Detector — Dashboard Client
 * Real-time confidence charting, spectrogram rendering, and controls.
 */

(function () {
    'use strict';

    // ---- State ----
    const MAX_CHART_POINTS = 300;
    const confidenceData = [];
    const smoothedData = [];
    const thresholdData = [];
    let lastDetectionCount = 0;
    let chartCtx, chartCanvas;
    let spectrogramCtx, spectrogramCanvas;

    // ---- Elements ----
    const els = {
        statusBadge: document.getElementById('statusBadge'),
        statusText: document.querySelector('.status-text'),
        logoPulse: document.getElementById('logoPulse'),
        metricConfidence: document.getElementById('metricConfidence'),
        metricSmoothed: document.getElementById('metricSmoothed'),
        metricInference: document.getElementById('metricInference'),
        metricDetections: document.getElementById('metricDetections'),
        metricFPR: document.getElementById('metricFPR'),
        barConfidence: document.getElementById('barConfidence'),
        barSmoothed: document.getElementById('barSmoothed'),
        cardConfidence: document.getElementById('cardConfidence'),
        frameCount: document.getElementById('frameCount'),
        thresholdSlider: document.getElementById('thresholdSlider'),
        thresholdValue: document.getElementById('thresholdValue'),
        btnFalsePositive: document.getElementById('btnFalsePositive'),
        logContainer: document.getElementById('logContainer'),
        logCount: document.getElementById('logCount'),
        statTotal: document.getElementById('statTotal'),
        statFP: document.getElementById('statFP'),
        statFPRate: document.getElementById('statFPRate'),
        detectionFlash: document.getElementById('detectionFlash'),
    };

    // ---- Socket.IO ----
    const socket = io();

    socket.on('connect', () => {
        els.statusBadge.className = 'status-badge active';
        els.statusText.textContent = 'Listening';
    });

    socket.on('disconnect', () => {
        els.statusBadge.className = 'status-badge disconnected';
        els.statusText.textContent = 'Disconnected';
    });

    socket.on('frame_data', (data) => {
        updateMetrics(data);
        updateChart(data);
        updateSpectrogram(data.mel);
        checkForNewDetections(data);
    });

    // ---- Metrics Update ----
    function updateMetrics(data) {
        const conf = data.confidence;
        const smooth = data.smoothed;
        const threshold = data.threshold;

        els.metricConfidence.textContent = conf.toFixed(3);
        els.metricSmoothed.textContent = smooth.toFixed(3);
        els.metricInference.innerHTML = data.inference_ms.toFixed(1) + '<span class="metric-unit">ms</span>';
        els.metricDetections.textContent = data.detections.total_detections;
        els.metricFPR.innerHTML = (data.detections.fp_rate * 100).toFixed(1) + '<span class="metric-unit">%</span>';

        els.barConfidence.style.width = (conf * 100) + '%';
        els.barSmoothed.style.width = (smooth * 100) + '%';

        // Glow card on high confidence
        els.cardConfidence.classList.toggle('alert', smooth >= threshold);

        els.frameCount.textContent = data.frames.toLocaleString() + ' frames';

        // Stats
        els.statTotal.textContent = data.detections.total_detections;
        els.statFP.textContent = data.detections.false_positives;
        els.statFPRate.textContent = (data.detections.fp_rate * 100).toFixed(1) + '%';
    }

    // ---- Confidence Chart (Canvas-based) ----
    function initChart() {
        chartCanvas = document.getElementById('confidenceChart');
        chartCtx = chartCanvas.getContext('2d');
        resizeChart();
        window.addEventListener('resize', resizeChart);
    }

    function resizeChart() {
        const container = chartCanvas.parentElement;
        const dpr = window.devicePixelRatio || 1;
        chartCanvas.width = container.clientWidth * dpr;
        chartCanvas.height = container.clientHeight * dpr;
        chartCtx.scale(dpr, dpr);
        chartCanvas.style.width = container.clientWidth + 'px';
        chartCanvas.style.height = container.clientHeight + 'px';
    }

    function updateChart(data) {
        confidenceData.push(data.confidence);
        smoothedData.push(data.smoothed);
        thresholdData.push(data.threshold);

        if (confidenceData.length > MAX_CHART_POINTS) {
            confidenceData.shift();
            smoothedData.shift();
            thresholdData.shift();
        }

        drawChart();
    }

    function drawChart() {
        const w = chartCanvas.clientWidth;
        const h = chartCanvas.clientHeight;
        const ctx = chartCtx;
        const n = confidenceData.length;
        if (n < 2) return;

        ctx.clearRect(0, 0, w, h);

        const padding = { top: 10, right: 10, bottom: 25, left: 40 };
        const plotW = w - padding.left - padding.right;
        const plotH = h - padding.top - padding.bottom;

        // Grid lines
        ctx.strokeStyle = 'rgba(255,255,255,0.05)';
        ctx.lineWidth = 1;
        for (let i = 0; i <= 4; i++) {
            const y = padding.top + plotH * (1 - i / 4);
            ctx.beginPath();
            ctx.moveTo(padding.left, y);
            ctx.lineTo(w - padding.right, y);
            ctx.stroke();

            ctx.fillStyle = 'rgba(255,255,255,0.25)';
            ctx.font = '10px Inter';
            ctx.textAlign = 'right';
            ctx.fillText((i / 4).toFixed(2), padding.left - 6, y + 3);
        }

        function drawLine(data, color, lineWidth = 2, dash = []) {
            ctx.beginPath();
            ctx.strokeStyle = color;
            ctx.lineWidth = lineWidth;
            ctx.setLineDash(dash);
            for (let i = 0; i < n; i++) {
                const x = padding.left + (i / (MAX_CHART_POINTS - 1)) * plotW;
                const y = padding.top + plotH * (1 - Math.min(1, Math.max(0, data[i])));
                if (i === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
            }
            ctx.stroke();
            ctx.setLineDash([]);
        }

        // Threshold line (dashed)
        drawLine(thresholdData, 'rgba(245, 158, 11, 0.5)', 1.5, [6, 4]);

        // Confidence area fill
        ctx.beginPath();
        for (let i = 0; i < n; i++) {
            const x = padding.left + (i / (MAX_CHART_POINTS - 1)) * plotW;
            const y = padding.top + plotH * (1 - Math.min(1, Math.max(0, confidenceData[i])));
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
        }
        ctx.lineTo(padding.left + ((n - 1) / (MAX_CHART_POINTS - 1)) * plotW, padding.top + plotH);
        ctx.lineTo(padding.left, padding.top + plotH);
        ctx.closePath();
        const grad = ctx.createLinearGradient(0, padding.top, 0, padding.top + plotH);
        grad.addColorStop(0, 'rgba(139, 92, 246, 0.2)');
        grad.addColorStop(1, 'rgba(139, 92, 246, 0.0)');
        ctx.fillStyle = grad;
        ctx.fill();

        // Raw confidence
        drawLine(confidenceData, 'rgba(139, 92, 246, 0.6)', 1.5);

        // Smoothed (main line)
        drawLine(smoothedData, '#06b6d4', 2.5);
    }

    // ---- Spectrogram ----
    function initSpectrogram() {
        spectrogramCanvas = document.getElementById('spectrogramCanvas');
        spectrogramCtx = spectrogramCanvas.getContext('2d');
    }

    function updateSpectrogram(melData) {
        if (!melData || melData.length === 0) return;

        const ctx = spectrogramCtx;
        const w = spectrogramCanvas.width;
        const h = spectrogramCanvas.height;
        const nMels = melData.length;
        const nTime = melData[0] ? melData[0].length : 0;
        if (nTime === 0) return;

        const imageData = ctx.createImageData(w, h);
        const pixels = imageData.data;

        for (let py = 0; py < h; py++) {
            const melIdx = Math.floor((1 - py / h) * nMels);
            const mi = Math.min(melIdx, nMels - 1);

            for (let px = 0; px < w; px++) {
                const timeIdx = Math.floor((px / w) * nTime);
                const ti = Math.min(timeIdx, nTime - 1);

                // Normalize: mel values are in dB (-80 to 0 typically)
                let val = melData[mi][ti];
                val = (val + 80) / 80;  // normalize to 0..1
                val = Math.max(0, Math.min(1, val));

                // Inferno-like colormap
                const r = Math.floor(255 * Math.min(1, val * 2.5));
                const g = Math.floor(255 * Math.max(0, Math.min(1, (val - 0.3) * 2)));
                const b = Math.floor(255 * Math.max(0, Math.min(1, (val - 0.6) * 3)));

                const idx = (py * w + px) * 4;
                pixels[idx] = r;
                pixels[idx + 1] = g;
                pixels[idx + 2] = b;
                pixels[idx + 3] = 255;
            }
        }

        ctx.putImageData(imageData, 0, 0);
    }

    // ---- Detection Events ----
    function checkForNewDetections(data) {
        const total = data.detections.total_detections;
        if (total > lastDetectionCount) {
            // New detection!
            triggerDetectionFlash();
            updateLog(data.recent);
            lastDetectionCount = total;
        }
    }

    function triggerDetectionFlash() {
        const flash = els.detectionFlash;
        flash.classList.remove('active');
        // Force reflow
        void flash.offsetWidth;
        flash.classList.add('active');

        // Pulse logo
        els.logoPulse.style.transform = 'scale(1.2)';
        setTimeout(() => { els.logoPulse.style.transform = 'scale(1)'; }, 300);
    }

    function updateLog(recent) {
        if (!recent || recent.length === 0) return;

        els.logContainer.innerHTML = '';
        recent.reverse().forEach((det) => {
            const entry = document.createElement('div');
            entry.className = 'log-entry';
            entry.innerHTML = `
                <div class="log-dot"></div>
                <span class="log-time">${det.time_str}</span>
                <span>Wake word detected</span>
                <span class="log-confidence">${det.confidence.toFixed(3)}</span>
            `;
            els.logContainer.appendChild(entry);
        });

        els.logCount.textContent = recent.length + ' events';
    }

    // ---- Controls ----
    els.thresholdSlider.addEventListener('input', (e) => {
        const val = (parseInt(e.target.value) / 100).toFixed(2);
        els.thresholdValue.textContent = val;
    });

    els.thresholdSlider.addEventListener('change', (e) => {
        const val = parseInt(e.target.value) / 100;
        fetch('/api/threshold', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ value: val }),
        });
    });

    els.btnFalsePositive.addEventListener('click', () => {
        fetch('/api/false-positive', { method: 'POST' })
            .then(r => r.json())
            .then(stats => {
                els.statFP.textContent = stats.false_positives;
                els.statFPRate.textContent = (stats.fp_rate * 100).toFixed(1) + '%';
            });

        // Button feedback
        els.btnFalsePositive.style.transform = 'scale(0.95)';
        setTimeout(() => { els.btnFalsePositive.style.transform = ''; }, 150);
    });

    // ---- Active Learning Review Queue ----
    window.fetchReviewClips = function() {
        fetch('/api/clips')
            .then(r => r.json())
            .then(clips => {
                renderReviewClips(clips);
            });
    };

    function renderReviewClips(clips) {
        const container = document.getElementById('reviewContainer');
        if (!clips || clips.length === 0) {
            container.innerHTML = '<div class="log-empty">Queue is empty — good job!</div>';
            return;
        }

        container.innerHTML = '';
        clips.forEach(clip => {
            const card = document.createElement('div');
            card.className = 'review-card';
            card.style = 'background: rgba(0,0,0,0.2); border: 1px solid rgba(255,255,255,0.1); padding: 12px; margin-bottom: 12px; border-radius: 8px;';
            card.innerHTML = `
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <div>
                        <span style="background: rgba(139, 92, 246, 0.3); padding: 2px 6px; border-radius: 4px; font-size: 12px;">${clip.candidate_type}</span>
                        <strong style="margin-left: 8px;">Score:</strong> ${clip.smoothed_peak_score.toFixed(3)}
                    </div>
                    <div style="font-size: 12px; color: #888;">${clip.recorded_at}</div>
                </div>
                <div style="margin-bottom: 12px;">
                    <audio controls src="/audio/${clip.clip_id}" style="height: 32px; width: 100%; outline: none;"></audio>
                </div>
                <div style="display: flex; gap: 8px;">
                    <button class="btn btn-sm" style="background: #10b981; color: white;" onclick="markClip('${clip.clip_id}', 'correct')">✅ Correct</button>
                    <button class="btn btn-sm" style="background: #ef4444; color: white;" onclick="markClip('${clip.clip_id}', 'false_positive')">❌ False Pos</button>
                    <button class="btn btn-sm" style="background: #f59e0b; color: white;" onclick="markClip('${clip.clip_id}', 'missed')">⚠️ Missed</button>
                    <button class="btn btn-sm" style="background: #374151; color: white;" onclick="markClip('${clip.clip_id}', 'ignore')">🗑️ Ignore</button>
                </div>
            `;
            container.appendChild(card);
        });
    }

    window.markClip = function(clipId, label) {
        fetch('/api/clips/' + clipId, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ label: label })
        }).then(() => {
            window.fetchReviewClips();
        });
    };

    // ---- Scripted Collection Mode ----
    const COLLECTION_PROMPTS = [
        { text: "Say: Pepper", label: "correct" },
        { text: "Say: What the heck", label: "false_positive" },
        { text: "Say: Let me see", label: "false_positive" },
        { text: "Say: Paper", label: "false_positive" },
        { text: "Say: Shut up", label: "false_positive" },
        { text: "Speak naturally for 30s", label: "ignore" }
    ];
    let collectionActive = false;
    let collectionPromptIdx = 0;
    let currentSessionId = "";

    window.toggleCollectionMode = function() {
        collectionActive = !collectionActive;
        const modal = document.getElementById('collectionModal');
        
        if (collectionActive) {
            currentSessionId = "session_" + Date.now();
            collectionPromptIdx = 0;
            modal.style.display = 'flex';
            updateCollectionBackend();
            renderCollectionPrompt();
        } else {
            modal.style.display = 'none';
            updateCollectionBackend();
        }
    };

    window.nextCollectionPrompt = function() {
        collectionPromptIdx++;
        if (collectionPromptIdx >= COLLECTION_PROMPTS.length) {
            collectionPromptIdx = 0;
            toggleCollectionMode();
            return;
        }
        renderCollectionPrompt();
        updateCollectionBackend();
    };

    function renderCollectionPrompt() {
        const p = COLLECTION_PROMPTS[collectionPromptIdx];
        document.getElementById('collectionPrompt').textContent = p.text;
    }

    function updateCollectionBackend() {
        const p = collectionActive ? COLLECTION_PROMPTS[collectionPromptIdx] : null;
        fetch('/api/collection', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                active: collectionActive,
                session_id: currentSessionId,
                prompt: p ? p.text : "",
                label: p ? p.label : ""
            })
        });
    }

    // ---- Init ----
    initChart();
    initSpectrogram();
    window.fetchReviewClips();

})();
