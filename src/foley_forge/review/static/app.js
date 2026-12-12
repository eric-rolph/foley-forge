(() => {
  "use strict";

  const state = {
    timeline: null,
    selectedIndex: null,
    filter: "all",
    routingFilter: "all",
    query: "",
  };

  const els = {
    projectMeta: document.getElementById("project-meta"),
    statAuto: document.getElementById("stat-auto"),
    statNeedsReview: document.getElementById("stat-needs-review"),
    statAccepted: document.getElementById("stat-accepted"),
    statPending: document.getElementById("stat-pending"),
    statRejected: document.getElementById("stat-rejected"),
    btnAcceptAuto: document.getElementById("btn-accept-auto"),
    exportFormat: document.getElementById("export-format"),
    btnExport: document.getElementById("btn-export"),
    timelineRuler: document.getElementById("timeline-ruler"),
    timelineCuts: document.getElementById("timeline-cuts"),
    timelinePins: document.getElementById("timeline-pins"),
    routingFilterGroup: document.getElementById("routing-filter-group"),
    filterGroup: document.getElementById("filter-group"),
    cueSearch: document.getElementById("cue-search"),
    cueList: document.getElementById("cue-list"),
    inspectorEmpty: document.getElementById("inspector-empty"),
    inspectorBody: document.getElementById("inspector-body"),
    inspEvent: document.getElementById("insp-event"),
    inspRouting: document.getElementById("insp-routing"),
    inspTc: document.getElementById("insp-tc"),
    inspStatus: document.getElementById("insp-status"),
    inspDesc: document.getElementById("insp-desc"),
    inspSfxSelect: document.getElementById("insp-sfx-select"),
    inspTime: document.getElementById("insp-time"),
    inspGain: document.getElementById("insp-gain"),
    inspGainVal: document.getElementById("insp-gain-val"),
    btnAudition: document.getElementById("btn-audition"),
    btnAccept: document.getElementById("btn-accept"),
    btnReject: document.getElementById("btn-reject"),
    btnPreviewCatalog: document.getElementById("btn-preview-catalog"),
    btnSwapSfx: document.getElementById("btn-swap-sfx"),
    sceneCount: document.getElementById("scene-count"),
    sceneList: document.getElementById("scene-list"),
    audioPlayer: document.getElementById("audio-player"),
    toast: document.getElementById("toast"),
  };

  let toastTimer = null;
  function showToast(msg) {
    els.toast.textContent = msg;
    els.toast.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => els.toast.classList.add("hidden"), 3200);
  }

  function formatTimecode(sec, fps) {
    const rate = fps && fps > 0 ? fps : 30;
    const totalFrames = Math.max(0, Math.round(sec * rate));
    const nominal = Math.round(rate);
    const ff = totalFrames % nominal;
    const totalSec = Math.floor(totalFrames / nominal);
    const ss = totalSec % 60;
    const mm = Math.floor(totalSec / 60) % 60;
    const hh = Math.floor(totalSec / 3600);
    const pad = (n) => String(n).padStart(2, "0");
    return `${pad(hh)}:${pad(mm)}:${pad(ss)}:${pad(ff)}`;
  }

  function playAudioUrl(url) {
    if (!url) {
      showToast("No audio asset linked to this cue.");
      return;
    }
    els.audioPlayer.pause();
    els.audioPlayer.src = url;
    els.audioPlayer.currentTime = 0;
    els.audioPlayer.play().catch((err) => {
      showToast(`Audio playback failed: ${err.message}`);
    });
  }

  function getSelectedCue() {
    if (!state.timeline || state.selectedIndex === null) return null;
    return state.timeline.cues.find((c) => c.index === state.selectedIndex) || null;
  }

  function formatRoutingBadge(cue) {
    const isAuto = cue.review_status === "auto";
    const score = typeof cue.routing_score === "number" ? cue.routing_score : (cue.confidence || 0);
    const pct = Math.round(score * 100);
    return {
      isAuto,
      label: `${isAuto ? "AUTO" : "REVIEW"} ${pct}%`,
      cls: isAuto ? "routing-badge routing-auto" : "routing-badge routing-review",
    };
  }

  function getFilteredCues() {
    if (!state.timeline) return [];
    const q = state.query.trim().toLowerCase();
    return state.timeline.cues.filter((cue) => {
      if (state.routingFilter !== "all" && cue.review_status !== state.routingFilter) return false;
      if (state.filter !== "all" && cue.status !== state.filter) return false;
      if (!q) return true;
      const hay = `${cue.event} ${cue.description} ${cue.sfx ? cue.sfx.name : ""} ${cue.review_status || ""}`.toLowerCase();
      return hay.includes(q);
    });
  }

  function renderHeader() {
    const tl = state.timeline;
    const res = Array.isArray(tl.resolution) ? `${tl.resolution[0]}x${tl.resolution[1]}` : "";
    const thresh = typeof tl.auto_threshold === "number" ? `· auto >= ${Math.round(tl.auto_threshold * 100)}%` : "";
    els.projectMeta.textContent =
      `${tl.project_name} · ${tl.duration.toFixed(2)}s @ ${tl.fps.toFixed(2)}fps ${res ? "· " + res : ""} ${thresh}`.trim();
    els.statAuto.textContent = tl.stats.auto ?? 0;
    els.statNeedsReview.textContent = tl.stats.needs_review ?? 0;
    els.statAccepted.textContent = tl.stats.accepted;
    els.statPending.textContent = tl.stats.pending;
    els.statRejected.textContent = tl.stats.rejected;
  }

  function renderTimeline() {
    const tl = state.timeline;
    const dur = Math.max(tl.duration || 1, 0.1);

    els.timelineRuler.innerHTML = "";
    const tickCount = 6;
    for (let i = 0; i <= tickCount; i++) {
      const pct = (i / tickCount) * 100;
      const t = (i / tickCount) * dur;
      const tick = document.createElement("span");
      tick.className = "ruler-tick";
      tick.style.left = `${Math.min(97, Math.max(3, pct))}%`;
      tick.textContent = `${t.toFixed(1)}s`;
      els.timelineRuler.appendChild(tick);
    }

    els.timelineCuts.innerHTML = "";
    (tl.cuts || []).forEach((cutT) => {
      const el = document.createElement("div");
      el.className = "cut-marker";
      el.style.left = `${Math.min(100, Math.max(0, (cutT / dur) * 100))}%`;
      el.title = `Scene cut @ ${cutT.toFixed(2)}s`;
      els.timelineCuts.appendChild(el);
    });

    els.timelinePins.innerHTML = "";
    tl.cues.forEach((cue) => {
      const pin = document.createElement("button");
      pin.type = "button";
      pin.className = `cue-pin status-${cue.status}` + (cue.index === state.selectedIndex ? " selected" : "");
      pin.style.left = `${Math.min(99, Math.max(1, (cue.t / dur) * 100))}%`;
      pin.title = `#${cue.index + 1} ${cue.event} @ ${cue.t.toFixed(2)}s (${cue.status})`;
      pin.addEventListener("click", () => selectCue(cue.index));
      els.timelinePins.appendChild(pin);
    });
  }

  function renderCueList() {
    const tl = state.timeline;
    const cues = getFilteredCues();
    els.cueList.innerHTML = "";

    if (!cues.length) {
      const empty = document.createElement("div");
      empty.className = "inspector-empty";
      empty.textContent = "No cues match this filter.";
      els.cueList.appendChild(empty);
      return;
    }

    cues.forEach((cue) => {
      const row = document.createElement("div");
      row.className = `cue-row status-${cue.status}` + (cue.index === state.selectedIndex ? " selected" : "");
      row.addEventListener("click", () => selectCue(cue.index));

      const tcCol = document.createElement("div");
      tcCol.innerHTML = `<span class="cue-tc">${formatTimecode(cue.t, tl.fps)}</span><span class="cue-sec">${cue.t.toFixed(2)}s</span>`;

      const mainCol = document.createElement("div");
      const sfxName = cue.sfx ? cue.sfx.name : "Unassigned";
      const routing = formatRoutingBadge(cue);

      const titleDiv = document.createElement("div");
      titleDiv.className = "cue-main-title";

      const evSpan = document.createElement("span");
      evSpan.textContent = cue.event;

      const routeSpan = document.createElement("span");
      routeSpan.className = routing.cls;
      routeSpan.textContent = routing.label;

      const gainSpan = document.createElement("span");
      gainSpan.className = "muted";
      gainSpan.textContent = `${cue.gain_db.toFixed(1)} dB`;

      titleDiv.append(evSpan, routeSpan, gainSpan);

      const subDiv = document.createElement("div");
      subDiv.className = "cue-sfx-name";
      subDiv.textContent = `${sfxName} · ${cue.source}`;

      mainCol.append(titleDiv, subDiv);

      const actions = document.createElement("div");
      actions.className = "cue-quick-actions";

      const playBtn = document.createElement("button");
      playBtn.type = "button";
      playBtn.className = "btn btn-ghost btn-xs";
      playBtn.textContent = "▶";
      playBtn.title = "Audition SFX";
      playBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        playAudioUrl(cue.sfx && cue.sfx.audio_url);
      });

      const accBtn = document.createElement("button");
      accBtn.type = "button";
      accBtn.className = "btn btn-accept btn-xs";
      accBtn.textContent = "✓";
      accBtn.title = "Accept cue";
      accBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        patchCue(cue.index, { status: "accepted" });
      });

      const rejBtn = document.createElement("button");
      rejBtn.type = "button";
      rejBtn.className = "btn btn-reject btn-xs";
      rejBtn.textContent = "✕";
      rejBtn.title = "Reject cue";
      rejBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        patchCue(cue.index, { status: "rejected" });
      });

      actions.append(playBtn, accBtn, rejBtn);
      row.append(tcCol, mainCol, actions);
      els.cueList.appendChild(row);
    });
  }

  function renderCatalogSelect(selectedSfxId) {
    const catalog = state.timeline.sfx_catalog || [];
    els.inspSfxSelect.innerHTML = "";
    catalog.forEach((asset) => {
      const opt = document.createElement("option");
      opt.value = asset.id;
      opt.textContent = `${asset.name} (${asset.duration.toFixed(2)}s)`;
      if (asset.id === selectedSfxId) opt.selected = true;
      els.inspSfxSelect.appendChild(opt);
    });
  }

  function renderInspector() {
    const cue = getSelectedCue();
    if (!cue) {
      els.inspectorEmpty.classList.remove("hidden");
      els.inspectorBody.classList.add("hidden");
      return;
    }
    els.inspectorEmpty.classList.add("hidden");
    els.inspectorBody.classList.remove("hidden");

    const routing = formatRoutingBadge(cue);
    els.inspEvent.textContent = cue.event;
    els.inspRouting.textContent = routing.label;
    els.inspRouting.className = routing.cls;
    els.inspTc.textContent = `${formatTimecode(cue.t, state.timeline.fps)} (${cue.t.toFixed(3)}s)`;
    els.inspStatus.textContent = cue.status;
    els.inspStatus.className = `status-tag ${cue.status}`;
    const matchInfo = cue.sfx ? `Match ${cue.sfx.match_type || "lexical"} ${(cue.sfx.score * 100).toFixed(0)}%` : "Unmatched";
    els.inspDesc.textContent = cue.description
      ? `${cue.description} (${matchInfo})`
      : `Source: ${cue.source} · Confidence ${(cue.confidence * 100).toFixed(0)}% · ${matchInfo}`;
    els.inspTime.value = cue.t.toFixed(3);
    els.inspGain.value = cue.gain_db;
    els.inspGainVal.textContent = `${cue.gain_db.toFixed(1)} dB`;
    renderCatalogSelect(cue.sfx ? cue.sfx.asset_id : "");
  }

  function renderScenes() {
    const scenes = state.timeline.scenes || [];
    els.sceneCount.textContent = `${scenes.length} observation(s)`;
    els.sceneList.innerHTML = "";
    if (!scenes.length) {
      els.sceneList.innerHTML = `<div class="muted">No scene narrative observations in this timeline JSON.</div>`;
      return;
    }
    scenes.forEach((sc) => {
      const div = document.createElement("div");
      div.className = "scene-item";
      const t = typeof sc.t === "number" ? sc.t : 0;
      const tsSpan = document.createElement("span");
      tsSpan.className = "scene-t";
      tsSpan.textContent = formatTimecode(t, state.timeline.fps);
      div.appendChild(tsSpan);
      div.appendChild(document.createTextNode(sc.description || ""));
      els.sceneList.appendChild(div);
    });
  }

  function renderAll() {
    renderHeader();
    renderTimeline();
    renderCueList();
    renderInspector();
    renderScenes();
  }

  function selectCue(index) {
    state.selectedIndex = index;
    renderTimeline();
    renderCueList();
    renderInspector();
  }

  async function patchCue(index, body) {
    try {
      const res = await fetch(`/api/cues/${index}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!res.ok) {
        showToast(data.error || "Failed to update cue");
        return;
      }
      const pos = state.timeline.cues.findIndex((c) => c.index === index);
      if (pos >= 0) {
        state.timeline.cues[pos] = data.cue;
      }
      state.timeline.stats = data.stats;
      renderAll();
    } catch (err) {
      showToast(`Error: ${err.message}`);
    }
  }

  async function acceptAllAuto() {
    try {
      const res = await fetch("/api/cues/accept-auto", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      const data = await res.json();
      if (!res.ok) {
        showToast(data.error || "Failed to accept auto cues");
        return;
      }
      state.timeline.cues = data.cues;
      state.timeline.stats = data.stats;
      renderAll();
      if (data.updated_count > 0) {
        showToast(`Accepted ${data.updated_count} auto cue(s)`);
      } else {
        showToast("All auto cues are already accepted");
      }
    } catch (err) {
      showToast(`Error: ${err.message}`);
    }
  }

  async function exportTimeline() {
    const fmt = els.exportFormat.value;
    try {
      const res = await fetch("/api/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ format: fmt, write: true }),
      });
      const data = await res.json();
      if (!res.ok) {
        showToast(data.error || "Export failed");
        return;
      }
      // Trigger browser download as well as notifying disk path.
      const blob = new Blob([data.content], { type: data.mime_type || "text/plain" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = data.filename || `reviewed.${fmt}`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      showToast(`Exported ${data.cue_count} cue(s) -> ${data.written_path || data.filename}`);
    } catch (err) {
      showToast(`Export failed: ${err.message}`);
    }
  }

  async function loadTimeline() {
    const res = await fetch("/api/timeline");
    state.timeline = await res.json();
    if (state.timeline.cues.length > 0 && state.selectedIndex === null) {
      state.selectedIndex = state.timeline.cues[0].index;
    }
    renderAll();
  }

  // Event wiring
  els.routingFilterGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".filter-btn");
    if (!btn) return;
    state.routingFilter = btn.dataset.routing;
    els.routingFilterGroup.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    renderCueList();
  });

  els.filterGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".filter-btn");
    if (!btn) return;
    state.filter = btn.dataset.filter;
    els.filterGroup.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    renderCueList();
  });

  els.btnAcceptAuto.addEventListener("click", acceptAllAuto);

  els.cueSearch.addEventListener("input", (e) => {
    state.query = e.target.value;
    renderCueList();
  });

  els.btnAudition.addEventListener("click", () => {
    const cue = getSelectedCue();
    if (cue) playAudioUrl(cue.sfx && cue.sfx.audio_url);
  });

  els.btnAccept.addEventListener("click", () => {
    const cue = getSelectedCue();
    if (cue) patchCue(cue.index, { status: "accepted" });
  });

  els.btnReject.addEventListener("click", () => {
    const cue = getSelectedCue();
    if (cue) patchCue(cue.index, { status: "rejected" });
  });

  els.btnPreviewCatalog.addEventListener("click", () => {
    const sfxId = els.inspSfxSelect.value;
    if (sfxId) playAudioUrl(`/api/sfx/${encodeURIComponent(sfxId)}`);
  });

  els.btnSwapSfx.addEventListener("click", () => {
    const cue = getSelectedCue();
    const sfxId = els.inspSfxSelect.value;
    if (cue && sfxId) {
      patchCue(cue.index, { sfx_id: sfxId, status: "accepted" });
      showToast(`Swapped SFX to ${sfxId}`);
    }
  });

  els.inspTime.addEventListener("change", () => {
    const cue = getSelectedCue();
    const val = parseFloat(els.inspTime.value);
    if (cue && !Number.isNaN(val) && val >= 0) {
      patchCue(cue.index, { t: val });
    }
  });

  document.querySelectorAll("[data-nudge]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const cue = getSelectedCue();
      if (!cue) return;
      const delta = parseFloat(btn.dataset.nudge);
      const nextT = Math.max(0, +(cue.t + delta).toFixed(4));
      patchCue(cue.index, { t: nextT });
    });
  });

  els.inspGain.addEventListener("input", () => {
    els.inspGainVal.textContent = `${parseFloat(els.inspGain.value).toFixed(1)} dB`;
  });

  els.inspGain.addEventListener("change", () => {
    const cue = getSelectedCue();
    if (cue) patchCue(cue.index, { gain_db: parseFloat(els.inspGain.value) });
  });

  els.btnExport.addEventListener("click", exportTimeline);

  document.addEventListener("keydown", (e) => {
    if (e.target.matches("input, select, textarea")) return;
    const cue = getSelectedCue();
    if (!cue) return;
    const key = e.key.toLowerCase();
    if (key === " ") {
      e.preventDefault();
      playAudioUrl(cue.sfx && cue.sfx.audio_url);
    } else if (key === "a") {
      patchCue(cue.index, { status: "accepted" });
    } else if (key === "r") {
      patchCue(cue.index, { status: "rejected" });
    } else if (key === "j" || e.key === "ArrowDown") {
      const list = getFilteredCues();
      const idx = list.findIndex((c) => c.index === cue.index);
      if (idx >= 0 && idx + 1 < list.length) selectCue(list[idx + 1].index);
    } else if (key === "k" || e.key === "ArrowUp") {
      const list = getFilteredCues();
      const idx = list.findIndex((c) => c.index === cue.index);
      if (idx > 0) selectCue(list[idx - 1].index);
    }
  });

  loadTimeline().catch((err) => {
    els.projectMeta.textContent = `Failed to load timeline: ${err.message}`;
  });
})();
