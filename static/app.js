(() => {
  const MAX_BYTES = 10 * 1024 * 1024;
  const MAX_HISTORY = 8;

  const state = {
    currentStep: 1,
    submode: "upload", // "upload" | "camera" | "presets"
    sourceType: null, // "file" | "url" | "preset"
    selectedFile: null,
    selectedUrl: "",
    selectedPresetId: "",
    targetUsage: "retail",
    minFreshness: 75,
    sensitivity: 1.0,
    viewMode: "overlay",
    showRoi: false,
    isLoading: false,
    lastResult: null,
    history: [],
    cameraStream: null,
  };

  // DOM References
  const el = {
    engineBadge: document.getElementById("engineBadge"),
    engineBadgeText: document.getElementById("engineBadgeText"),
    quickCameraBtn: document.getElementById("quickCameraBtn"),
    quickUploadBtn: document.getElementById("quickUploadBtn"),
    quickPresetsBtn: document.getElementById("quickPresetsBtn"),
    historyToggleBtn: document.getElementById("historyToggleBtn"),
    historyCount: document.getElementById("historyCount"),
    historyPanel: document.getElementById("historyPanel"),
    clearHistoryBtn: document.getElementById("clearHistoryBtn"),
    historyList: document.getElementById("historyList"),
    errorBanner: document.getElementById("errorBanner"),
    errorMessage: document.getElementById("errorMessage"),
    dismissErrorBtn: document.getElementById("dismissErrorBtn"),

    stepPills: document.querySelectorAll(".step-pill"),
    wizardSteps: {
      1: document.getElementById("step-1"),
      2: document.getElementById("step-2"),
      3: document.getElementById("step-3"),
      4: document.getElementById("step-4"),
    },
    submodePanels: {
      upload: document.getElementById("submode-upload"),
      camera: document.getElementById("submode-camera"),
      presets: document.getElementById("submode-presets"),
    },

    toggleUrlBtn: document.getElementById("toggleUrlBtn"),
    urlInputRow: document.getElementById("urlInputRow"),
    imageUrlInput: document.getElementById("imageUrlInput"),
    loadUrlBtn: document.getElementById("loadUrlBtn"),
    dropZone: document.getElementById("dropZone"),
    fileInput: document.getElementById("fileInput"),
    selectedFileStrip: document.getElementById("selectedFileStrip"),
    selectedFileName: document.getElementById("selectedFileName"),
    clearSourceBtn: document.getElementById("clearSourceBtn"),
    presetsGrid: document.getElementById("presetsGrid"),

    cameraVideo: document.getElementById("cameraVideo"),
    cameraCanvas: document.getElementById("cameraCanvas"),
    cameraPlaceholder: document.getElementById("cameraPlaceholder"),
    startCameraBtn: document.getElementById("startCameraBtn"),
    captureCameraBtn: document.getElementById("captureCameraBtn"),
    stopCameraBtn: document.getElementById("stopCameraBtn"),

    step1ResetBtn: document.getElementById("step1ResetBtn"),
    openCameraTileBtn: document.getElementById("openCameraTileBtn"),
    openPresetsTileBtn: document.getElementById("openPresetsTileBtn"),
    step1NextBtn: document.getElementById("step1NextBtn"),

    inspectSourceChip: document.getElementById("inspectSourceChip"),
    step2PreviewImg: document.getElementById("step2PreviewImg"),
    step2UrlPlaceholder: document.getElementById("step2UrlPlaceholder"),
    step2UrlText: document.getElementById("step2UrlText"),
    step2BackBtn: document.getElementById("step2BackBtn"),
    step2QuickAnalyzeBtn: document.getElementById("step2QuickAnalyzeBtn"),
    step2NextBtn: document.getElementById("step2NextBtn"),

    usageBtns: document.querySelectorAll(".seg-btn"),
    minFreshnessSlider: document.getElementById("minFreshnessSlider"),
    minFreshnessValue: document.getElementById("minFreshnessValue"),
    sensitivityBtns: document.querySelectorAll(".seg-dark-btn"),
    sensitivitySlider: document.getElementById("sensitivitySlider"),
    sensitivityValueBadge: document.getElementById("sensitivityValueBadge"),
    step3BackBtn: document.getElementById("step3BackBtn"),
    step3AnalyzeBtn: document.getElementById("step3AnalyzeBtn"),

    viewPills: document.querySelectorAll(".view-pill"),
    roiToggleBtn: document.getElementById("roiToggleBtn"),
    analyzeBtn: document.getElementById("analyzeBtn"),
    exportBtn: document.getElementById("exportBtn"),
    previewContainer: document.getElementById("previewContainer"),
    inspectionImg: document.getElementById("inspectionImg"),
    roiOverlay: document.getElementById("roiOverlay"),
    floatingVerdictPill: document.getElementById("floatingVerdictPill"),
    floatingSourceText: document.getElementById("floatingSourceText"),
    floatingStatusBadge: document.getElementById("floatingStatusBadge"),

    summaryOverline: document.getElementById("summaryOverline"),
    summarySourceName: document.getElementById("summarySourceName"),
    summaryGradePill: document.getElementById("summaryGradePill"),
    summaryStatusCard: document.getElementById("summaryStatusCard"),
    summaryStatusLabel: document.getElementById("summaryStatusLabel"),
    summaryScoreSub: document.getElementById("summaryScoreSub"),

    durationHeadline: document.getElementById("durationHeadline"),
    durationStorageTip: document.getElementById("durationStorageTip"),
    durationFridge: document.getElementById("durationFridge"),
    durationRoom: document.getElementById("durationRoom"),

    thresholdBanner: document.getElementById("thresholdBanner"),
    thresholdIcon: document.getElementById("thresholdIcon"),
    thresholdTitle: document.getElementById("thresholdTitle"),
    thresholdSubtitle: document.getElementById("thresholdSubtitle"),
    verdictPill: document.getElementById("verdictPill"),

    diagnosticCard: document.getElementById("diagnosticCard"),
    diagnosticHeading: document.getElementById("diagnosticHeading"),
    diagnosticText: document.getElementById("diagnosticText"),
    resolutionBar: document.getElementById("resolutionBar"),
    switchProcessingBtn: document.getElementById("switchProcessingBtn"),
    matchThresholdBtn: document.getElementById("matchThresholdBtn"),
    matchThresholdScore: document.getElementById("matchThresholdScore"),

    metricFreshness: document.getElementById("metricFreshness"),
    metricFreshnessNote: document.getElementById("metricFreshnessNote"),
    metricSpoilage: document.getElementById("metricSpoilage"),
    metricSpoilageNote: document.getElementById("metricSpoilageNote"),
    metricSmoothness: document.getElementById("metricSmoothness"),
    metricAiLabel: document.getElementById("metricAiLabel"),
    metricAiValue: document.getElementById("metricAiValue"),
    metricAiNote: document.getElementById("metricAiNote"),

    step4CriteriaBtn: document.getElementById("step4CriteriaBtn"),
    step4NewScanBtn: document.getElementById("step4NewScanBtn"),
    loadingOverlay: document.getElementById("loadingOverlay"),
  };

  function showError(msg) {
    el.errorMessage.textContent = msg;
    el.errorBanner.classList.remove("hidden");
  }

  function hideError() {
    el.errorBanner.classList.add("hidden");
  }

  function setWizardStep(step) {
    state.currentStep = step;
    el.stepPills.forEach((pill) => {
      const s = Number(pill.dataset.step);
      const active = s === step;
      const completed = s < step;
      pill.classList.toggle("active", active);
      pill.classList.toggle("completed", completed);
      pill.disabled = !completed && !active && !state.sourceType;
      if (active) pill.setAttribute("aria-current", "step");
      else pill.removeAttribute("aria-current");
    });

    Object.entries(el.wizardSteps).forEach(([k, sec]) => {
      sec.classList.toggle("hidden", Number(k) !== step);
    });

    if (step === 2) updateStep2Preview();
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function setSubmode(mode) {
    state.submode = mode;
    Object.entries(el.submodePanels).forEach(([k, pan]) => {
      pan.classList.toggle("hidden", k !== mode);
    });

    el.quickUploadBtn.classList.toggle("active", mode === "upload");
    el.quickCameraBtn.classList.toggle("active", mode === "camera");
    el.quickPresetsBtn.classList.toggle("active", mode === "presets");

    if (mode !== "camera") stopCamera();
  }

  function paintSliderTrack(slider) {
    const min = Number(slider.min);
    const max = Number(slider.max);
    const val = Number(slider.value);
    const pct = ((val - min) / (max - min)) * 100;
    slider.style.background = `linear-gradient(to right, #4f46e5 0%, #4f46e5 ${pct}%, #e2e8f0 ${pct}%, #e2e8f0 100%)`;
  }

  function syncSensitivityUI(val) {
    const num = Math.max(0.1, Math.min(2.0, Number(val)));
    state.sensitivity = Number(num.toFixed(2));
    el.sensitivitySlider.value = String(state.sensitivity);
    el.sensitivityValueBadge.textContent = `${state.sensitivity.toFixed(2)}×`;
    paintSliderTrack(el.sensitivitySlider);

    el.sensitivityBtns.forEach((btn) => {
      const target = Number(btn.dataset.sensitivity);
      btn.classList.toggle("active", Math.abs(target - state.sensitivity) < 0.08);
    });
  }

  function syncFreshnessSlider(val) {
    const clamped = Math.max(30, Math.min(95, Math.round(Number(val))));
    state.minFreshness = clamped;
    el.minFreshnessSlider.value = String(clamped);
    el.minFreshnessValue.textContent = `${clamped}%`;
    paintSliderTrack(el.minFreshnessSlider);
  }

  function setActiveUsageButton(usage) {
    state.targetUsage = usage;
    el.usageBtns.forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.usage === usage);
    });
  }

  async function fetchEngineHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) throw new Error("Health check failed");
      const data = await res.json();
      if (data.model_loaded) {
        el.engineBadge.classList.add("ai-active");
        el.engineBadgeText.textContent = `Hybrid AI + CV (${data.architecture})`;
      } else {
        el.engineBadge.classList.remove("ai-active");
        el.engineBadgeText.textContent = "Heuristic CV Mode";
      }
    } catch {
      el.engineBadgeText.textContent = "Backend Disconnected";
    }
  }

  async function loadPresets() {
    try {
      const res = await fetch("/api/presets");
      if (!res.ok) throw new Error("Unable to load presets");
      const data = await res.json();
      const presets = data.presets || [];
      if (!presets.length) {
        el.presetsGrid.innerHTML = '<p class="history-empty">No sample presets found.</p>';
        return;
      }

      el.presetsGrid.innerHTML = "";
      presets.forEach((preset) => {
        const card = document.createElement("button");
        card.type = "button";
        card.className = "preset-card";
        card.dataset.presetId = preset.id;
        card.innerHTML = `
          <img src="${preset.image_url}" alt="${preset.name}" class="preset-thumb" />
          <div class="preset-body">
            <span class="preset-cat">${preset.category}</span>
            <p class="preset-name">${preset.name}</p>
          </div>
        `;
        card.addEventListener("click", () => {
          state.sourceType = "preset";
          state.selectedPresetId = preset.id;
          state.selectedFile = null;
          state.selectedUrl = "";
          document.querySelectorAll(".preset-card").forEach((c) => {
            c.classList.toggle("active", c.dataset.presetId === preset.id);
          });
          el.step1NextBtn.disabled = false;
          setWizardStep(2);
        });
        el.presetsGrid.appendChild(card);
      });
    } catch {
      el.presetsGrid.innerHTML = '<p class="history-empty">Could not load sample presets.</p>';
    }
  }

  function handleFileSelected(file) {
    hideError();
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      showError("Please choose a valid image file (JPEG, PNG, or WebP).");
      return;
    }
    if (file.size > MAX_BYTES) {
      showError("File exceeds 10 MB limit.");
      return;
    }

    state.sourceType = "file";
    state.selectedFile = file;
    state.selectedPresetId = "";
    state.selectedUrl = "";

    el.selectedFileName.textContent = `${file.name} (${(file.size / 1024).toFixed(0)} KB)`;
    el.selectedFileStrip.classList.remove("hidden");
    el.step1NextBtn.disabled = false;
    setWizardStep(2);
  }

  function clearCurrentSource() {
    state.sourceType = null;
    state.selectedFile = null;
    state.selectedUrl = "";
    state.selectedPresetId = "";
    state.lastResult = null;

    el.fileInput.value = "";
    el.imageUrlInput.value = "";
    el.selectedFileStrip.classList.add("hidden");
    el.step1NextBtn.disabled = true;

    setWizardStep(1);
  }

  function updateStep2Preview() {
    if (state.sourceType === "file" && state.selectedFile) {
      const url = URL.createObjectURL(state.selectedFile);
      el.step2PreviewImg.src = url;
      el.step2PreviewImg.classList.remove("hidden");
      el.step2UrlPlaceholder.classList.add("hidden");
      el.inspectSourceChip.textContent = state.selectedFile.name;
    } else if (state.sourceType === "preset" && state.selectedPresetId) {
      const card = document.querySelector(`.preset-card[data-preset-id="${state.selectedPresetId}"]`);
      const img = card ? card.querySelector("img") : null;
      if (img) el.step2PreviewImg.src = img.src;
      el.step2PreviewImg.classList.remove("hidden");
      el.step2UrlPlaceholder.classList.add("hidden");
      el.inspectSourceChip.textContent = `Preset: ${state.selectedPresetId}`;
    } else if (state.sourceType === "url" && state.selectedUrl) {
      el.step2PreviewImg.classList.add("hidden");
      el.step2UrlPlaceholder.classList.remove("hidden");
      el.step2UrlText.textContent = state.selectedUrl;
      el.inspectSourceChip.textContent = "URL Source";
    } else {
      el.inspectSourceChip.textContent = "No File Selected";
    }
  }

  function setLoading(loading) {
    state.isLoading = loading;
    el.loadingOverlay.classList.toggle("hidden", !loading);
  }

  async function runAnalysis() {
    if (!state.sourceType) {
      showError("Please select a photo, camera capture, URL, or preset first.");
      return;
    }
    hideError();
    setLoading(true);

    const formData = new FormData();
    formData.append("sensitivity", String(state.sensitivity));
    formData.append("target_usage", state.targetUsage);
    formData.append("min_freshness", String(state.minFreshness));

    if (state.sourceType === "file" && state.selectedFile) {
      formData.append("file", state.selectedFile);
    } else if (state.sourceType === "preset" && state.selectedPresetId) {
      formData.append("preset_id", state.selectedPresetId);
    } else if (state.sourceType === "url" && state.selectedUrl) {
      formData.append("image_url", state.selectedUrl);
    }

    try {
      const response = await fetch("/api/analyze", {
        method: "POST",
        body: formData,
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Analysis failed.");

      state.lastResult = data;
      addToHistory(data);
      renderResults(data);
      setWizardStep(4);
    } catch (err) {
      showError(err.message || "Unexpected error during analysis.");
    } finally {
      setLoading(false);
    }
  }

  function statusTone(status) {
    if (status === "FRESH") return "fresh";
    if (status === "STALE / AGING") return "aging";
    return "rotten";
  }

  function updateFrameImage(data) {
    if (!data) return;
    if (state.viewMode === "original") {
      el.inspectionImg.src = data.original_image;
    } else if (state.viewMode === "heatmap") {
      el.inspectionImg.src = data.heatmap_image;
    } else {
      el.inspectionImg.src = data.overlay_image;
    }

    const roi = data.roi_box || { x_pct: 0, y_pct: 0, w_pct: 100, h_pct: 100 };
    el.roiOverlay.style.left = `${roi.x_pct}%`;
    el.roiOverlay.style.top = `${roi.y_pct}%`;
    el.roiOverlay.style.width = `${roi.w_pct}%`;
    el.roiOverlay.style.height = `${roi.h_pct}%`;
    el.roiOverlay.classList.toggle("hidden", !state.showRoi);
  }

  function renderResults(data) {
    updateFrameImage(data);
    const tone = statusTone(data.status);

    // Floating pill badge
    el.floatingVerdictPill.className = `floating-verdict-pill is-${tone}`;
    el.floatingSourceText.textContent = data.source_name || "Produce";
    el.floatingStatusBadge.textContent = `${data.status} (${data.freshness_score.toFixed(1)}%)`;

    // Dark Summary Banner
    el.summaryOverline.textContent = data.model_loaded
      ? `HYBRID AI + CV (${data.architecture.toUpperCase()})`
      : "HEURISTIC CV ANALYSIS (NO AI WEIGHTS)";
    el.summarySourceName.textContent = data.source_name || "Produce Sample";
    el.summaryGradePill.textContent = data.grade;

    el.summaryStatusCard.className = `summary-status-card status-${tone}`;
    el.summaryStatusLabel.textContent = data.status;
    el.summaryScoreSub.textContent = `${data.freshness_score.toFixed(1)}% Freshness Score · ${data.analysis_ms} ms`;

    // Duration Card
    el.durationHeadline.textContent = data.estimated_fresh_label || "N/A";
    el.durationStorageTip.textContent = data.storage_tip || "";
    el.durationFridge.textContent = data.refrigerated_days_label || "--";
    el.durationRoom.textContent = data.ambient_days_label || "--";

    // Threshold Verdict Banner
    const pass = Boolean(data.passes_threshold);
    el.thresholdBanner.className = `threshold-banner ${pass ? "pass" : "reject"}`;
    el.verdictPill.className = `verdict-pill ${pass ? "pass" : "reject"}`;
    el.verdictPill.textContent = data.verdict;

    const usageCap = data.target_usage.charAt(0).toUpperCase() + data.target_usage.slice(1);
    if (pass) {
      el.thresholdIcon.innerHTML = `<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path><polyline points="22 4 12 14.01 9 11.01"></polyline></svg>`;
      el.thresholdTitle.textContent = `Meets Commercial Target Requirement (${usageCap})`;
      el.thresholdSubtitle.textContent = `Freshness Score (${data.freshness_score.toFixed(1)}%) meets target threshold (${data.min_freshness}%). Estimated shelf life: ${data.estimated_fresh_label}.`;
    } else {
      el.thresholdIcon.innerHTML = `<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>`;
      el.thresholdTitle.textContent = `Below Target Requirement (Not Suitable for ${usageCap})`;
      el.thresholdSubtitle.textContent = `Freshness Score (${data.freshness_score.toFixed(1)}%) vs Target (${data.min_freshness}%). Estimated shelf life: ${data.estimated_fresh_label}.`;
    }

    // Diagnostic Card & Resolutions
    el.diagnosticCard.classList.toggle("is-pass", pass);
    el.diagnosticHeading.textContent = pass ? "Diagnostic Breakdown" : `Why was this sample flagged for ${usageCap}?`;
    el.diagnosticText.textContent = data.explanation;

    if (!pass) {
      el.resolutionBar.classList.remove("hidden");
      const qualifiesProcessing = data.target_usage !== "processing" && data.freshness_score >= 60;
      el.switchProcessingBtn.classList.toggle("hidden", !qualifiesProcessing);
      const floored = Math.max(30, Math.floor(data.freshness_score));
      el.matchThresholdScore.textContent = String(floored);
      el.matchThresholdBtn.dataset.score = String(floored);
    } else {
      el.resolutionBar.classList.add("hidden");
    }

    // 4 KPI Cards
    el.metricFreshness.textContent = `${data.freshness_score.toFixed(1)}%`;
    el.metricFreshness.className = `metric-value ${tone === "fresh" ? "tone-emerald" : tone === "aging" ? "tone-amber" : "tone-rose"}`;
    el.metricFreshnessNote.textContent = data.heuristic_override ? "Capped by rot override" : data.grade;

    el.metricSpoilage.textContent = `${data.spoilage_percent.toFixed(1)}%`;
    el.metricSpoilage.className = `metric-value ${data.spoilage_percent < 8 ? "tone-emerald" : data.spoilage_percent < 18 ? "tone-amber" : "tone-rose"}`;

    el.metricSmoothness.textContent = data.texture_smoothness.toFixed(2);
    el.metricSmoothness.className = "metric-value tone-sky";

    el.metricAiLabel.textContent = "FRESH DURATION";
    el.metricAiValue.textContent = data.estimated_fresh_label;
    el.metricAiValue.className = "metric-value tone-emerald";
    el.metricAiNote.textContent = "Estimated shelf life";
  }

  function addToHistory(data) {
    state.history.unshift({
      id: Date.now(),
      timestamp: new Date().toLocaleTimeString(),
      data,
    });
    if (state.history.length > MAX_HISTORY) state.history.pop();
    renderHistory();
  }

  function renderHistory() {
    el.historyCount.textContent = String(state.history.length);
    if (!state.history.length) {
      el.historyList.innerHTML = '<p class="history-empty">No inspections recorded yet.</p>';
      return;
    }
    el.historyList.innerHTML = "";
    state.history.forEach((entry) => {
      const d = entry.data;
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "history-chip";
      chip.innerHTML = `
        <img src="${d.original_image}" alt="${d.source_name}" class="history-thumb" />
        <div class="history-meta">
          <span class="history-name">${d.source_name}</span>
          <span class="history-score">${d.freshness_score.toFixed(1)}% · ${d.estimated_fresh_label} · ${entry.timestamp}</span>
        </div>
      `;
      chip.addEventListener("click", () => {
        state.lastResult = d;
        renderResults(d);
        setWizardStep(4);
      });
      el.historyList.appendChild(chip);
    });
  }

  function exportReport() {
    if (!state.lastResult) return;
    const d = state.lastResult;
    const payload = {
      exported_at: new Date().toISOString(),
      source_name: d.source_name,
      engine: {
        mode: d.mode,
        architecture: d.architecture,
        model_loaded: d.model_loaded,
        ai_status: d.ai_status,
        ai_confidence: d.ai_confidence,
      },
      criteria: {
        target_usage: d.target_usage,
        min_freshness_threshold: d.min_freshness,
        defect_sensitivity: d.sensitivity,
      },
      results: {
        status: d.status,
        grade: d.grade,
        verdict: d.verdict,
        freshness_score: d.freshness_score,
        spoilage_percent: d.spoilage_percent,
        estimated_freshness_duration: d.estimated_fresh_label,
        refrigerated_days: d.refrigerated_days_label,
        ambient_days: d.ambient_days_label,
        storage_tip: d.storage_tip,
        explanation: d.explanation,
      },
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const safeName = (d.source_name || "produce").replace(/[^a-z0-9_-]+/gi, "_");
    a.href = url;
    a.download = `quality-report-${safeName}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  // Camera Handling
  async function startCamera() {
    hideError();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError("Camera not supported in this browser context.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment" },
        audio: false,
      });
      state.cameraStream = stream;
      el.cameraVideo.srcObject = stream;
      el.cameraVideo.classList.remove("hidden");
      el.cameraPlaceholder.classList.add("hidden");
      el.startCameraBtn.classList.add("hidden");
      el.captureCameraBtn.classList.remove("hidden");
      el.stopCameraBtn.classList.remove("hidden");
    } catch {
      showError("Unable to access camera. Check browser permissions.");
    }
  }

  function stopCamera() {
    if (state.cameraStream) {
      state.cameraStream.getTracks().forEach((t) => t.stop());
      state.cameraStream = null;
    }
    el.cameraVideo.srcObject = null;
    el.cameraVideo.classList.add("hidden");
    el.cameraPlaceholder.classList.remove("hidden");
    el.startCameraBtn.classList.remove("hidden");
    el.captureCameraBtn.classList.add("hidden");
    el.stopCameraBtn.classList.add("hidden");
  }

  function captureCameraFrame() {
    if (!state.cameraStream || !el.cameraVideo.videoWidth) {
      showError("Camera stream not ready.");
      return;
    }
    const canvas = el.cameraCanvas;
    canvas.width = el.cameraVideo.videoWidth;
    canvas.height = el.cameraVideo.videoHeight;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(el.cameraVideo, 0, 0, canvas.width, canvas.height);

    canvas.toBlob((blob) => {
      if (!blob) return;
      const file = new File([blob], `camera-capture-${Date.now()}.png`, { type: "image/png" });
      handleFileSelected(file);
    }, "image/png");
  }

  // Event Bindings
  el.dismissErrorBtn.addEventListener("click", hideError);

  el.historyToggleBtn.addEventListener("click", () => {
    const isHidden = el.historyPanel.classList.toggle("hidden");
    el.historyToggleBtn.setAttribute("aria-expanded", String(!isHidden));
  });

  el.clearHistoryBtn.addEventListener("click", () => {
    state.history = [];
    renderHistory();
  });

  el.stepPills.forEach((pill) => {
    pill.addEventListener("click", () => {
      const s = Number(pill.dataset.step);
      if (s <= state.currentStep || state.sourceType) {
        setWizardStep(s);
      }
    });
  });

  el.quickUploadBtn.addEventListener("click", () => {
    setSubmode("upload");
    setWizardStep(1);
  });
  el.quickCameraBtn.addEventListener("click", () => {
    setSubmode("camera");
    setWizardStep(1);
  });
  el.quickPresetsBtn.addEventListener("click", () => {
    setSubmode("presets");
    setWizardStep(1);
  });

  el.openCameraTileBtn.addEventListener("click", () => setSubmode("camera"));
  el.openPresetsTileBtn.addEventListener("click", () => setSubmode("presets"));
  el.step1ResetBtn.addEventListener("click", clearCurrentSource);
  el.step1NextBtn.addEventListener("click", () => setWizardStep(2));

  el.toggleUrlBtn.addEventListener("click", () => {
    const hidden = el.urlInputRow.classList.toggle("hidden");
    if (!hidden) el.imageUrlInput.focus();
  });

  el.loadUrlBtn.addEventListener("click", () => {
    const url = el.imageUrlInput.value.trim();
    if (!url) {
      showError("Please paste an image URL first.");
      return;
    }
    state.sourceType = "url";
    state.selectedUrl = url;
    state.selectedFile = null;
    state.selectedPresetId = "";
    el.selectedFileName.textContent = url;
    el.selectedFileStrip.classList.remove("hidden");
    el.step1NextBtn.disabled = false;
    setWizardStep(2);
  });

  el.dropZone.addEventListener("click", () => el.fileInput.click());
  el.fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) handleFileSelected(e.target.files[0]);
  });
  el.dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    el.dropZone.classList.add("drag-over");
  });
  el.dropZone.addEventListener("dragleave", () => el.dropZone.classList.remove("drag-over"));
  el.dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    el.dropZone.classList.remove("drag-over");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileSelected(e.dataTransfer.files[0]);
    }
  });

  el.clearSourceBtn.addEventListener("click", clearCurrentSource);
  el.startCameraBtn.addEventListener("click", startCamera);
  el.stopCameraBtn.addEventListener("click", stopCamera);
  el.captureCameraBtn.addEventListener("click", captureCameraFrame);

  el.step2BackBtn.addEventListener("click", () => setWizardStep(1));
  el.step2QuickAnalyzeBtn.addEventListener("click", runAnalysis);
  el.step2NextBtn.addEventListener("click", () => setWizardStep(3));

  el.usageBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      setActiveUsageButton(btn.dataset.usage);
      syncFreshnessSlider(btn.dataset.threshold);
    });
  });

  el.minFreshnessSlider.addEventListener("input", (e) => syncFreshnessSlider(e.target.value));
  el.sensitivityBtns.forEach((btn) => {
    btn.addEventListener("click", () => syncSensitivityUI(btn.dataset.sensitivity));
  });
  el.sensitivitySlider.addEventListener("input", (e) => syncSensitivityUI(e.target.value));

  el.step3BackBtn.addEventListener("click", () => setWizardStep(2));
  el.step3AnalyzeBtn.addEventListener("click", runAnalysis);

  el.viewPills.forEach((pill) => {
    pill.addEventListener("click", () => {
      if (!state.lastResult) return;
      state.viewMode = pill.dataset.view;
      el.viewPills.forEach((p) => p.classList.toggle("active", p === pill));
      updateFrameImage(state.lastResult);
    });
  });

  el.roiToggleBtn.addEventListener("click", () => {
    state.showRoi = !state.showRoi;
    el.roiToggleBtn.classList.toggle("active-toggle", state.showRoi);
    el.roiOverlay.classList.toggle("hidden", !state.showRoi);
  });

  el.analyzeBtn.addEventListener("click", runAnalysis);
  el.exportBtn.addEventListener("click", exportReport);

  el.switchProcessingBtn.addEventListener("click", () => {
    setActiveUsageButton("processing");
    syncFreshnessSlider(60);
    runAnalysis();
  });

  el.matchThresholdBtn.addEventListener("click", () => {
    const score = Number(el.matchThresholdBtn.dataset.score || 60);
    syncFreshnessSlider(score);
    runAnalysis();
  });

  el.step4CriteriaBtn.addEventListener("click", () => setWizardStep(3));
  el.step4NewScanBtn.addEventListener("click", () => setWizardStep(1));

  // Initialize
  paintSliderTrack(el.minFreshnessSlider);
  syncSensitivityUI(1.0);
  renderHistory();
  fetchEngineHealth();
  loadPresets();
  setWizardStep(1);
})();
