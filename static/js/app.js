/**
 * 😷 FaceMask AI - Dashboard Client Script
 * Handles Tab Switching, Image Detection, Video Processing, Live Camera Stream & History Logs
 */

document.addEventListener('DOMContentLoaded', () => {
    // ─── Elements ─────────────────────────────────────────────────────────────
    const navItems = document.querySelectorAll('.nav-item');
    const tabPages = document.querySelectorAll('.tab-page');

    // Global Stats Elements
    const statTotalFaces = document.getElementById('stat-total-faces');
    const statMaskCount = document.getElementById('stat-mask-count');
    const statNoMaskCount = document.getElementById('stat-no-mask-count');
    const statMaskPercent = document.getElementById('stat-mask-percent');
    const statNoMaskPercent = document.getElementById('stat-no-mask-percent');
    const statConfidence = document.getElementById('stat-confidence');

    // Image Upload Elements
    const imageInput = document.getElementById('image-input');
    const imageDropZone = document.getElementById('image-drop-zone');
    const btnProcessImage = document.getElementById('btn-process-image');
    const imageResultDisplay = document.getElementById('image-result-display');
    const imagePreviewContainer = document.getElementById('image-preview-container');
    const imageStatusTag = document.getElementById('image-status-tag');
    const faceCardsSection = document.getElementById('face-cards-section');
    const faceCardsContainer = document.getElementById('face-cards-container');

    // Video Upload Elements
    const videoInput = document.getElementById('video-input');
    const videoDropZone = document.getElementById('video-drop-zone');
    const btnProcessVideo = document.getElementById('btn-process-video');
    const videoResultPlayer = document.getElementById('video-result-player');
    const videoPlaceholder = document.getElementById('video-placeholder');
    const videoStatusTag = document.getElementById('video-status-tag');
    const videoProgressBox = document.getElementById('video-progress-box');
    const videoProgressPercent = document.getElementById('video-progress-percent');
    const videoProgressFill = document.getElementById('video-progress-fill');

    // Live Camera Elements
    const btnCamStart = document.getElementById('btn-cam-start');
    const btnCamStop = document.getElementById('btn-cam-stop');
    const btnSnapPhoto = document.getElementById('btn-snap-photo');
    const webcamVideo = document.getElementById('webcam-video');
    const webcamCanvas = document.getElementById('webcam-canvas');
    const camOutputStream = document.getElementById('cam-output-stream');
    const camPlaceholder = document.getElementById('cam-placeholder');
    const violationBanner = document.getElementById('violation-banner');
    const camHud = document.getElementById('cam-hud');
    const camFps = document.getElementById('cam-fps');
    const camLatency = document.getElementById('cam-latency');
    const toggleAudioAlert = document.getElementById('toggle-audio-alert');

    // History Elements
    const historyTableBody = document.getElementById('history-table-body');
    const btnClearHistory = document.getElementById('btn-clear-history');

    // Quick Action Buttons
    const btnQuickCam = document.getElementById('btn-quick-cam');
    const btnQuickUpload = document.getElementById('btn-quick-upload');

    let selectedImageFile = null;
    let selectedVideoFile = null;

    let mediaStream = null;
    let camInterval = null;
    let isStreaming = false;
    let lastFrameTime = Date.now();
    let frameCount = 0;
    let fpsTimer = null;

    // Web Audio Beep generator for safety warnings
    let audioCtx = null;

    function playWarningBeep() {
        if (!toggleAudioAlert.checked) return;
        try {
            if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
            if (audioCtx.state === 'suspended') audioCtx.resume();
            
            const osc = audioCtx.createOscillator();
            const gain = audioCtx.createGain();
            osc.type = 'sawtooth';
            osc.frequency.setValueAtTime(880, audioCtx.currentTime); // A5 note warning tone
            gain.gain.setValueAtTime(0.1, audioCtx.currentTime);
            osc.connect(gain);
            gain.connect(audioCtx.destination);
            osc.start();
            osc.stop(audioCtx.currentTime + 0.15);
        } catch (e) {
            console.error('Audio alert playback error', e);
        }
    }

    // ─── Tab Switching ────────────────────────────────────────────────────────
    window.switchTab = function(tabName) {
        navItems.forEach(item => {
            if (item.getAttribute('data-tab') === tabName) {
                item.classList.add('active');
            } else {
                item.classList.remove('active');
            }
        });

        tabPages.forEach(page => {
            if (page.id === `tab-${tabName}`) {
                page.classList.add('active');
            } else {
                page.classList.remove('active');
            }
        });

        if (tabName === 'history') {
            loadHistoryLogs();
        }

        // Stop camera if user leaves live camera tab
        if (tabName !== 'camera' && isStreaming) {
            stopCameraStream();
        }
    };

    navItems.forEach(item => {
        item.addEventListener('click', (e) => {
            e.preventDefault();
            const tabName = item.getAttribute('data-tab');
            switchTab(tabName);
        });
    });

    if (btnQuickCam) btnQuickCam.addEventListener('click', () => switchTab('camera'));
    if (btnQuickUpload) btnQuickUpload.addEventListener('click', () => switchTab('image'));

    // ─── Global Metric Stats Updater ─────────────────────────────────────────
    function updateMetricStats(total, mask, noMask, confidence) {
        statTotalFaces.textContent = total;
        statMaskCount.textContent = mask;
        statNoMaskCount.textContent = noMask;
        statConfidence.textContent = `${confidence}%`;

        const totalValid = total > 0 ? total : 1;
        const maskPct = Math.round((mask / totalValid) * 100);
        const noMaskPct = Math.round((noMask / totalValid) * 100);

        statMaskPercent.textContent = total > 0 ? `${maskPct}%` : '0%';
        statNoMaskPercent.textContent = total > 0 ? `${noMaskPct}%` : '0%';
    }

    // ─── Image Upload & Processing ────────────────────────────────────────────
    function handleFileSelection(file) {
        if (!file || !file.type.startsWith('image/')) return;
        selectedImageFile = file;
        btnProcessImage.disabled = false;

        const reader = new FileReader();
        reader.onload = (e) => {
            const placeholder = imagePreviewContainer.querySelector('.placeholder-box');
            if (placeholder) placeholder.classList.add('hidden');

            imageResultDisplay.src = e.target.result;
            imageResultDisplay.classList.remove('hidden');

            imageStatusTag.innerHTML = '<span class="status-tag idle">Image Ready</span>';
            faceCardsSection.classList.add('hidden');
        };
        reader.readAsDataURL(file);
    }

    imageInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileSelection(e.target.files[0]);
        }
    });

    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        imageDropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
        });
    });

    imageDropZone.addEventListener('dragover', () => imageDropZone.classList.add('dragover'));
    imageDropZone.addEventListener('dragleave', () => imageDropZone.classList.remove('dragover'));
    imageDropZone.addEventListener('drop', (e) => {
        imageDropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) {
            handleFileSelection(e.dataTransfer.files[0]);
        }
    });

    btnProcessImage.addEventListener('click', async () => {
        if (!selectedImageFile) return;

        btnProcessImage.disabled = true;
        btnProcessImage.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Analyzing...';
        imageStatusTag.innerHTML = '<span class="status-tag idle">AI Analyzing...</span>';

        const formData = new FormData();
        formData.append('image', selectedImageFile);

        try {
            const resp = await fetch('/api/detect-image', {
                method: 'POST',
                body: formData
            });
            const data = await resp.json();

            if (data.success) {
                imageResultDisplay.src = data.annotated_image;
                updateMetricStats(data.total_faces, data.mask_count, data.no_mask_count, data.avg_confidence);

                const statusClass = data.no_mask_count > 0 ? 'danger' : 'success';
                const statusText = data.no_mask_count > 0 ? '⚠️ Mask Violation' : '✅ Compliant';
                imageStatusTag.innerHTML = `<span class="status-tag ${statusClass}">${statusText}</span>`;

                // Render individual face cards
                if (data.faces && data.faces.length > 0) {
                    faceCardsContainer.innerHTML = '';
                    data.faces.forEach(face => {
                        const isMask = face.label === 'Mask';
                        const card = document.createElement('div');
                        card.className = 'face-card';
                        card.innerHTML = `
                            <img src="${face.thumbnail}" class="face-thumb ${isMask ? 'mask' : 'no-mask'}" alt="Face #${face.id}">
                            <div class="face-meta">
                                <h5>Face #${face.id}</h5>
                                <span class="face-pill ${isMask ? 'mask' : 'no-mask'}">${face.label} ${face.confidence}%</span>
                            </div>
                        `;
                        faceCardsContainer.appendChild(card);
                    });
                    faceCardsSection.classList.remove('hidden');
                }
            } else {
                alert('Image detection failed: ' + (data.error || 'Unknown error'));
            }
        } catch (err) {
            console.error(err);
            alert('Server error occurred during processing.');
        } finally {
            btnProcessImage.disabled = false;
            btnProcessImage.innerHTML = '<i class="fa-solid fa-wand-magic-sparkles"></i> Analyze Mask Status';
        }
    });

    // ─── Video Upload & Processing ────────────────────────────────────────────
    videoInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            selectedVideoFile = e.target.files[0];
            btnProcessVideo.disabled = false;
            videoStatusTag.innerHTML = '<span class="status-tag idle">Video Selected</span>';
        }
    });

    btnProcessVideo.addEventListener('click', async () => {
        if (!selectedVideoFile) return;

        btnProcessVideo.disabled = true;
        btnProcessVideo.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Processing Video...';
        videoStatusTag.innerHTML = '<span class="status-tag idle">Processing...</span>';
        videoProgressBox.classList.remove('hidden');
        videoProgressFill.style.width = '30%';
        videoProgressPercent.textContent = '30%';

        const formData = new FormData();
        formData.append('video', selectedVideoFile);

        try {
            const resp = await fetch('/api/detect-video', {
                method: 'POST',
                body: formData
            });
            const data = await resp.json();

            if (data.success) {
                videoProgressFill.style.width = '100%';
                videoProgressPercent.textContent = '100%';
                setTimeout(() => videoProgressBox.classList.add('hidden'), 1000);

                videoPlaceholder.classList.add('hidden');
                videoResultPlayer.src = data.processed_url;
                videoResultPlayer.classList.remove('hidden');
                videoResultPlayer.play();

                updateMetricStats(data.max_faces, Math.round(data.avg_mask_per_frame), Math.round(data.avg_no_mask_per_frame), 95.0);
                videoStatusTag.innerHTML = '<span class="status-tag success">Video Complete</span>';
            } else {
                alert('Video processing failed: ' + (data.error || 'Unknown error'));
            }
        } catch (err) {
            console.error(err);
            alert('Server error processing video.');
        } finally {
            btnProcessVideo.disabled = false;
            btnProcessVideo.innerHTML = '<i class="fa-solid fa-play"></i> Process Video Frames';
        }
    });

    // ─── Live Camera Webcam Processing ────────────────────────────────────────
    async function startCameraStream() {
        try {
            mediaStream = await navigator.mediaDevices.getUserMedia({
                video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }
            });
            webcamVideo.srcObject = mediaStream;
            await webcamVideo.play();

            isStreaming = true;
            btnCamStart.style.display = 'none';
            btnCamStop.style.display = 'inline-flex';
            btnSnapPhoto.disabled = false;

            camPlaceholder.classList.add('hidden');
            camOutputStream.classList.remove('hidden');
            camHud.classList.remove('hidden');

            frameCount = 0;
            fpsTimer = setInterval(() => {
                camFps.textContent = frameCount;
                frameCount = 0;
            }, 1000);

            // Send frames every 120ms (~8 FPS inference rate)
            camInterval = setInterval(captureAndSendFrame, 120);

        } catch (err) {
            console.error("Camera access error:", err);
            alert("Unable to access webcam. Please ensure camera permissions are granted.");
        }
    }

    function stopCameraStream() {
        isStreaming = false;
        if (camInterval) clearInterval(camInterval);
        if (fpsTimer) clearInterval(fpsTimer);

        if (mediaStream) {
            mediaStream.getTracks().forEach(track => track.stop());
            mediaStream = null;
        }

        btnCamStart.style.display = 'inline-flex';
        btnCamStop.style.display = 'none';
        btnSnapPhoto.disabled = true;

        camPlaceholder.classList.remove('hidden');
        camOutputStream.classList.add('hidden');
        camHud.classList.add('hidden');
        violationBanner.classList.add('hidden');
    }

    async function captureAndSendFrame() {
        if (!isStreaming || webcamVideo.paused || webcamVideo.ended) return;

        const startT = Date.now();
        const ctx = webcamCanvas.getContext('2d');
        webcamCanvas.width = webcamVideo.videoWidth || 640;
        webcamCanvas.height = webcamVideo.videoHeight || 480;

        ctx.drawImage(webcamVideo, 0, 0, webcamCanvas.width, webcamCanvas.height);
        const dataUrl = webcamCanvas.toDataURL('image/jpeg', 0.7);

        try {
            const resp = await fetch('/api/detect-frame', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ image: dataUrl })
            });

            const data = await resp.json();

            if (data.success && isStreaming) {
                camOutputStream.src = data.annotated_image;
                const latency = Date.now() - startT;
                camLatency.textContent = `${latency} ms`;
                frameCount++;

                updateMetricStats(data.total_faces, data.mask_count, data.no_mask_count, data.avg_confidence);

                if (data.no_mask_count > 0) {
                    violationBanner.classList.remove('hidden');
                    playWarningBeep();
                } else {
                    violationBanner.classList.add('hidden');
                }
            }
        } catch (e) {
            console.error("Live frame inference error", e);
        }
    }

    btnCamStart.addEventListener('click', startCameraStream);
    btnCamStop.addEventListener('click', stopCameraStream);

    btnSnapPhoto.addEventListener('click', () => {
        if (!camOutputStream.src) return;
        const link = document.createElement('a');
        link.download = `mask_snapshot_${Date.now()}.jpg`;
        link.href = camOutputStream.src;
        link.click();
    });

    // ─── History Logs API ────────────────────────────────────────────────────
    async function loadHistoryLogs() {
        try {
            const resp = await fetch('/api/history');
            const data = await resp.json();

            historyTableBody.innerHTML = '';
            if (data.length === 0) {
                historyTableBody.innerHTML = '<tr><td colspan="9" style="text-align:center; color: var(--text-dim);">No detection logs recorded yet.</td></tr>';
                return;
            }

            data.forEach(item => {
                const tr = document.createElement('tr');
                const isViolation = item.no_mask_count > 0;
                const statusTag = isViolation 
                    ? '<span class="status-tag danger">No Mask Violation</span>'
                    : '<span class="status-tag success">All Masked</span>';

                tr.innerHTML = `
                    <td>${item.timestamp}</td>
                    <td><strong>${item.type}</strong></td>
                    <td>${item.filename || 'N/A'}</td>
                    <td>${item.total_faces}</td>
                    <td class="text-success">${item.mask_count}</td>
                    <td class="text-danger">${item.no_mask_count}</td>
                    <td>${item.avg_confidence}%</td>
                    <td>${statusTag}</td>
                    <td>
                        <a href="${item.processed_url}" target="_blank" class="btn btn-glass" style="padding:4px 10px; font-size:12px;">
                            <i class="fa-solid fa-eye"></i> View
                        </a>
                    </td>
                `;
                historyTableBody.appendChild(tr);
            });
        } catch (e) {
            console.error("History fetch error", e);
        }
    }

    if (btnClearHistory) {
        btnClearHistory.addEventListener('click', async () => {
            if (!confirm('Are you sure you want to clear detection history logs?')) return;
            try {
                await fetch('/api/history', { method: 'DELETE' });
                loadHistoryLogs();
            } catch (e) {
                console.error(e);
            }
        });
    }

    // Check system status on launch
    fetch('/api/status').then(res => res.json()).then(data => {
        console.log("FaceMask AI Backend Status:", data);
    }).catch(err => console.warn("Backend not yet active", err));
});
