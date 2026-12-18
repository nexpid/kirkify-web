// Kirkify Web Frontend — Bubbly ES6 SPA (Translucent face boxes, presets, theme toggle, WS queue)

const state = {
  apiKey: localStorage.getItem("kirkify_api_key") || "",
  authRequired: false,
  settings: null,
  hardware: null,
  models: [],
  requiredModelsReady: false,
  sources: { presets: [], builtins: [], customs: [] },
  selectedSources: [], // [{ source_id, face_index }]
  media: null,
  detectResult: null,
  selectedTargetFaces: new Set(),
  hoveredTargetFace: null,
  jobs: [],
  activeStudioJobId: null,
  ws: null,
  modalSourceId: null,
  modalSourceFaces: [],
  hoveredModalFace: null,
  activePreset: "hd",
};

const $ = (id) => document.getElementById(id);

function withApiKeyUrl(url) {
  if (!url || !state.apiKey) return url;
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}api_key=${encodeURIComponent(state.apiKey)}`;
}

async function apiFetch(path, options = {}) {
  const headers = new Headers(options.headers || {});
  if (state.apiKey) {
    headers.set("X-API-Key", state.apiKey);
  }
  const resp = await fetch(path, { ...options, headers });
  if (resp.status === 401) {
    showAuthModal(true);
    throw new Error("Vyžadován platný API klíč.");
  }
  if (!resp.ok) {
    let msg = `HTTP ${resp.status}`;
    try {
      const data = await resp.json();
      msg = data.detail || msg;
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  const ct = resp.headers.get("content-type") || "";
  return ct.includes("application/json") ? resp.json() : resp.text();
}

function toast(message, type = "info") {
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = message;
  $("toast-container").appendChild(el);
  setTimeout(() => el.remove(), 4200);
}

// ==================== Theme Toggle (Soft Dark / Light Bubbly) ====================

function applyTheme(theme) {
  const normalized = theme === "light" ? "light" : "dark";
  document.documentElement.dataset.theme = normalized;
  localStorage.setItem("kirkify_theme", normalized);
  $("btn-theme-toggle").textContent = normalized === "light" ? "☀️" : "🌙";
  $("btn-theme-toggle").title =
    normalized === "light" ? "Přepnout na tmavý režim" : "Přepnout na světlý režim";
}

$("btn-theme-toggle").addEventListener("click", () => {
  const current = document.documentElement.dataset.theme || "dark";
  applyTheme(current === "dark" ? "light" : "dark");
});

applyTheme(localStorage.getItem("kirkify_theme") || "dark");

// ==================== Canvas Helpers: Translucent Rounded Face Boxes ====================

function traceRoundedRect(ctx, x, y, w, h, radius) {
  const r = Math.max(0, Math.min(radius, w / 2, h / 2));
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function drawTranslucentFaceBox(ctx, { x, y, w, h, label, active, hovered, mode = "target" }) {
  const radius = Math.min(20, Math.max(8, Math.min(w, h) * 0.16));

  let fillStyle;
  let strokeStyle;
  let badgeBg;
  let badgeText;
  let glowColor;

  if (active) {
    fillStyle = hovered ? "rgba(52, 211, 153, 0.34)" : "rgba(52, 211, 153, 0.21)";
    strokeStyle = hovered ? "rgba(52, 211, 153, 0.98)" : "rgba(52, 211, 153, 0.78)";
    badgeBg = "rgba(16, 185, 129, 0.92)";
    badgeText = "#031c12";
    glowColor = "rgba(52, 211, 153, 0.45)";
  } else if (mode === "source") {
    fillStyle = hovered ? "rgba(74, 54, 221, 0.32)" : "rgba(74, 54, 221, 0.20)";
    strokeStyle = hovered ? "rgba(126, 111, 245, 0.98)" : "rgba(126, 111, 245, 0.72)";
    badgeBg = "rgba(74, 54, 221, 0.92)";
    badgeText = "#ffffff";
    glowColor = "rgba(74, 54, 221, 0.35)";
  } else {
    fillStyle = hovered ? "rgba(148, 163, 184, 0.28)" : "rgba(148, 163, 184, 0.15)";
    strokeStyle = hovered ? "rgba(226, 232, 240, 0.85)" : "rgba(148, 163, 184, 0.55)";
    badgeBg = "rgba(30, 41, 59, 0.82)";
    badgeText = "#e2e8f0";
    glowColor = "transparent";
  }

  ctx.save();
  // Soft translucent fill
  traceRoundedRect(ctx, x, y, w, h, radius);
  ctx.fillStyle = fillStyle;
  ctx.fill();

  // Subtle glow + thin rounded border
  if (active || hovered) {
    ctx.shadowColor = glowColor;
    ctx.shadowBlur = hovered ? 16 : 9;
  }
  ctx.lineWidth = hovered ? 2.5 : 1.75;
  ctx.strokeStyle = strokeStyle;
  ctx.stroke();
  ctx.restore();

  // Floating pill badge above (or inside top-left if near canvas top edge)
  ctx.save();
  ctx.font = "700 11.5px -apple-system, BlinkMacSystemFont, sans-serif";
  const padX = 9;
  const pillH = 22;
  const pillW = ctx.measureText(label).width + padX * 2;
  const px = Math.min(Math.max(4, x), Math.max(4, ctx.canvas.width - pillW - 4));
  const py = y >= pillH + 6 ? y - pillH - 6 : y + 6;

  traceRoundedRect(ctx, px, py, pillW, pillH, pillH / 2);
  ctx.fillStyle = badgeBg;
  ctx.fill();

  ctx.fillStyle = badgeText;
  ctx.textBaseline = "middle";
  ctx.fillText(label, px + padX, py + pillH / 2 + 0.5);
  ctx.restore();
}

function findFaceAtPointer(canvas, faces, clientX, clientY) {
  if (!faces || !faces.length) return null;
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return null;
  const nx = (clientX - rect.left) / rect.width;
  const ny = (clientY - rect.top) / rect.height;
  for (const f of faces) {
    const [nx1, ny1, nx2, ny2] = f.bbox_norm;
    if (nx >= nx1 && nx <= nx2 && ny >= ny1 && ny <= ny2) {
      return f;
    }
  }
  return null;
}

// ==================== Quality Presets ====================

const QUALITY_PRESETS = {
  fast: {
    label: "Rychlá",
    enhancer: "none",
    enhancer_blend: 0,
    det_size: 320,
    mask_feather: 12,
    color_match: true,
    crf: 23,
  },
  hd: {
    label: "HD",
    enhancer: "gfpgan_1.4",
    enhancer_blend: 80,
    det_size: 640,
    mask_feather: 15,
    color_match: true,
    crf: 20,
  },
  ultra: {
    label: "Ultra HD",
    enhancer: "gfpgan_1.4",
    enhancer_blend: 100,
    det_size: 640,
    mask_feather: 15,
    color_match: true,
    crf: 15,
  },
};

function applyQualityPreset(presetKey) {
  const p = QUALITY_PRESETS[presetKey];
  if (!p) return;
  state.activePreset = presetKey;
  $("sel-enhancer").value = p.enhancer;
  $("rng-enh-blend").value = String(p.enhancer_blend);
  $("val-enh-blend").textContent = `${p.enhancer_blend}%`;
  $("sel-det-size").value = String(p.det_size);
  $("rng-mask-feather").value = String(p.mask_feather);
  $("val-mask-feather").textContent = `${p.mask_feather}%`;
  $("chk-color-match").checked = p.color_match;
  $("rng-crf").value = String(p.crf);
  $("val-crf").textContent = String(p.crf);
  syncPresetHighlight(presetKey);
  updateEnhancerWarning();
}

function syncPresetHighlight(presetKey) {
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.preset === presetKey);
  });
  const badge = $("quality-badge");
  badge.textContent = QUALITY_PRESETS[presetKey]?.label || "Vlastní";
}

function detectCurrentPreset() {
  const enh = $("sel-enhancer").value;
  const blend = Number($("rng-enh-blend").value);
  if (enh === "none") return "fast";
  if (blend >= 92) return "ultra";
  if (enh === "gfpgan_1.4" && blend >= 65 && blend < 92) return "hd";
  return "custom";
}

document.querySelectorAll(".preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => applyQualityPreset(btn.dataset.preset));
});

// ==================== Tabs & Navigation ====================

function switchTab(tabName) {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${tabName}`);
  });
}

document.querySelectorAll(".nav-tab").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});
$("btn-goto-models").addEventListener("click", () => switchTab("settings"));
$("btn-open-faces-tab").addEventListener("click", () => switchTab("faces"));

// ==================== Auth ====================

function showAuthModal(showError = false) {
  $("auth-modal").classList.remove("hidden");
  $("auth-error").classList.toggle("hidden", !showError);
  $("input-api-key").value = state.apiKey;
  $("input-api-key").focus();
}

$("btn-auth-modal").addEventListener("click", () => showAuthModal(false));
$("btn-submit-api-key").addEventListener("click", async () => {
  state.apiKey = $("input-api-key").value.trim();
  localStorage.setItem("kirkify_api_key", state.apiKey);
  try {
    const res = await fetch("/api/v1/auth/status", {
      headers: state.apiKey ? { "X-API-Key": state.apiKey } : {},
    }).then((r) => r.json());
    if (res.authenticated) {
      $("auth-modal").classList.add("hidden");
      await bootstrapData();
    } else {
      $("auth-error").classList.remove("hidden");
    }
  } catch {
    $("auth-error").classList.remove("hidden");
  }
});

// ==================== WebSocket Live Events ====================

function setWsStatus(online) {
  const pill = $("pill-ws");
  pill.className = `status-dot-pill ${online ? "ok" : "warn"}`;
  const txt = pill.querySelector(".ws-text");
  if (txt) txt.textContent = online ? "Live" : "Offline";
}

function connectWebSocket() {
  if (state.ws) {
    try {
      state.ws.close();
    } catch {
      // ignore
    }
  }
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  let url = `${proto}//${location.host}/ws/events`;
  if (state.apiKey) url += `?api_key=${encodeURIComponent(state.apiKey)}`;

  const ws = new WebSocket(url);
  state.ws = ws;

  ws.onopen = () => setWsStatus(true);
  ws.onclose = () => {
    setWsStatus(false);
    setTimeout(() => {
      if (state.ws === ws) connectWebSocket();
    }, 3000);
  };

  ws.onmessage = (ev) => {
    try {
      const msg = JSON.parse(ev.data);
      if (msg.type === "snapshot") {
        if (msg.data.models) {
          state.models = msg.data.models;
          renderModels();
        }
        if (msg.data.jobs) {
          state.jobs = msg.data.jobs;
          renderJobs();
        }
      } else if (msg.type === "model_update") {
        upsertModel(msg.data);
      } else if (msg.type === "job_update") {
        upsertJob(msg.data);
      }
    } catch {
      // ignore
    }
  };
}

function upsertModel(model) {
  const idx = state.models.findIndex((m) => m.id === model.id);
  if (idx >= 0) state.models[idx] = model;
  else state.models.push(model);
  state.requiredModelsReady = state.models
    .filter((m) => m.required)
    .every((m) => m.installed);
  renderModels();
  updateModelWarnings();
}

function upsertJob(job) {
  const idx = state.jobs.findIndex((j) => j.id === job.id);
  if (idx >= 0) {
    const prev = state.jobs[idx];
    // Keep the last rendered preview frame visible between periodic preview updates
    if (job.status === "running" && !job.preview_frame && prev.preview_frame) {
      job = { ...job, preview_frame: prev.preview_frame };
    }
    state.jobs[idx] = job;
  } else {
    state.jobs.unshift(job);
  }
  renderJobs();
  if (state.activeStudioJobId === job.id) {
    renderStudioActiveJob(job);
  }
}

// ==================== Hardware & Settings ====================

async function loadHardware(refresh = false) {
  const data = await apiFetch(`/api/v1/hardware${refresh ? "?refresh=true" : ""}`);
  state.hardware = data;
  renderHardware(data);
}

async function loadSettings() {
  const s = await apiFetch("/api/v1/settings");
  state.settings = s;
  applySettingsToUI(s);
}

function applySettingsToUI(s) {
  $("cfg-ai-provider").value = s.ai_provider;
  $("cfg-ffmpeg-accel").value = s.ffmpeg_accel;
  $("cfg-hw-decode").checked = !!s.ffmpeg_hw_decode;
  $("cfg-vaapi-device").value = s.vaapi_device || "/dev/dri/renderD128";

  $("sel-enhancer").value = s.enhancer;
  $("rng-enh-blend").value = Math.round((s.enhancer_blend ?? 0.8) * 100);
  $("val-enh-blend").textContent = `${$("rng-enh-blend").value}%`;
  $("rng-mask-feather").value = Math.round((s.mask_feather ?? 0.15) * 100);
  $("val-mask-feather").textContent = `${$("rng-mask-feather").value}%`;
  $("chk-color-match").checked = !!s.color_match;
  $("sel-det-size").value = String(s.det_size || 640);
  $("rng-det-thresh").value = String(s.det_thresh ?? 0.5);
  $("val-det-thresh").textContent = Number(s.det_thresh ?? 0.5).toFixed(2);
  $("sel-vid-codec").value = s.video_codec || "h264";
  $("rng-crf").value = String(s.video_crf ?? 20);
  $("val-crf").textContent = String(s.video_crf ?? 20);
  $("rng-workers").value = String(s.workers || 4);
  $("val-workers").textContent = String(s.workers || 4);

  syncPresetHighlight(detectCurrentPreset());
  updateEnhancerWarning();
}

function renderHardware(hw) {
  const onnx = hw.onnx || {};
  const ff = hw.ffmpeg || {};
  const plat = hw.platform || {};

  const aiLabel = (onnx.recommended_mode || "cpu").toUpperCase();
  $("pill-ai").textContent = `AI: ${onnx.available ? aiLabel : "CHYBÍ"}`;
  $("pill-ai").className = `status-pill ${onnx.available ? "ok" : "warn"}`;

  const ffLabel = (ff.recommended_accel || "cpu").toUpperCase();
  $("pill-ffmpeg").textContent = `FFmpeg: ${ff.available ? ffLabel : "CHYBÍ"}`;
  $("pill-ffmpeg").className = `status-pill ${ff.available ? "ok" : "warn"}`;

  const modes = onnx.supported_modes || {};
  Array.from($("cfg-ai-provider").options).forEach((opt) => {
    if (opt.value === "auto") return;
    const base = opt.dataset.base || opt.textContent;
    opt.dataset.base = base;
    opt.textContent = `${modes[opt.value] ? "✓" : "✗"} ${base}`;
  });

  const workingEnc = ff.working_encoders || {};
  Array.from($("cfg-ffmpeg-accel").options).forEach((opt) => {
    if (opt.value === "auto") return;
    const base = opt.dataset.base || opt.textContent;
    opt.dataset.base = base;
    const ok = (workingEnc[opt.value] || []).length > 0;
    opt.textContent = `${ok ? "✓" : "✗"} ${base}`;
  });

  const encSummary = Object.entries(workingEnc)
    .filter(([, list]) => list.length > 0)
    .map(([k, list]) => `<strong>${k}</strong>: ${list.join(", ")}`)
    .join("<br/>");

  const notesHtml = (onnx.notes || [])
    .map((n) => `<div class="warn-bubble">⚠ ${escapeHtml(n)}</div>`)
    .join("");

  $("hw-diagnostics").innerHTML = `
    <strong>Diagnostika systému</strong>
    <table class="diag-table">
      <tr><td>Systém</td><td>${escapeHtml(plat.os || "")} ${escapeHtml(plat.arch || "")} • Python ${escapeHtml(plat.python || "")} • ${plat.cpu_count || 1} CPU</td></tr>
      <tr><td>ONNX Runtime</td><td>${onnx.available ? `v${escapeHtml(onnx.version)}` : "Nenainstalováno"}<br/><code>${escapeHtml((onnx.available_providers || []).join(", ") || "—")}</code></td></tr>
      <tr><td>FFmpeg</td><td>${ff.available ? escapeHtml(ff.version) : "Nenalezeno v PATH"}</td></tr>
      <tr><td>Funkční HW enkodéry</td><td>${encSummary || "Žádné"}</td></tr>
      <tr><td>HW dekodéry</td><td><code>${escapeHtml((ff.working_decoders || []).join(", ") || "cpu")}</code></td></tr>
      <tr><td>VAAPI zařízení</td><td><code>${escapeHtml(ff.vaapi_device || "—")}</code></td></tr>
    </table>
    ${notesHtml}
  `;
}

$("btn-refresh-hw").addEventListener("click", async () => {
  $("btn-refresh-hw").disabled = true;
  try {
    await loadHardware(true);
    toast("Hardware znovu otestován.", "success");
  } catch (e) {
    toast(e.message, "error");
  } finally {
    $("btn-refresh-hw").disabled = false;
  }
});

$("btn-save-hw-settings").addEventListener("click", async () => {
  try {
    const updated = await apiFetch("/api/v1/settings", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ai_provider: $("cfg-ai-provider").value,
        ffmpeg_accel: $("cfg-ffmpeg-accel").value,
        ffmpeg_hw_decode: $("cfg-hw-decode").checked,
        vaapi_device: $("cfg-vaapi-device").value.trim(),
        enhancer: $("sel-enhancer").value,
        enhancer_blend: Number($("rng-enh-blend").value) / 100,
        mask_feather: Number($("rng-mask-feather").value) / 100,
        color_match: $("chk-color-match").checked,
        det_size: Number($("sel-det-size").value),
        det_thresh: Number($("rng-det-thresh").value),
        video_codec: $("sel-vid-codec").value,
        video_crf: Number($("rng-crf").value),
        workers: Number($("rng-workers").value),
      }),
    });
    state.settings = updated;
    await loadHardware(false);
    toast("Nastavení uloženo do config.json.", "success");
  } catch (e) {
    toast(e.message, "error");
  }
});

// ==================== Model Manager ====================

async function loadModels() {
  const data = await apiFetch("/api/v1/models");
  state.models = data.models || [];
  state.requiredModelsReady = !!data.required_ready;
  renderModels();
  updateModelWarnings();
}

function updateModelWarnings() {
  $("models-banner").classList.toggle("hidden", state.requiredModelsReady);
  $("nav-models-warn").classList.toggle("hidden", state.requiredModelsReady);
  updateEnhancerWarning();
  updateStartButtonState();
}

function updateEnhancerWarning() {
  const enh = $("sel-enhancer").value;
  if (enh === "none") {
    $("enhancer-missing-hint").classList.add("hidden");
    return;
  }
  const m = state.models.find((x) => x.id === enh);
  const missing = m && !m.installed;
  $("enhancer-missing-hint").classList.toggle("hidden", !missing);
}

function renderModels() {
  const list = $("models-list");
  list.innerHTML = "";
  for (const m of state.models) {
    const card = document.createElement("div");
    card.className = "model-card";

    let badge = `<span class="badge badge-muted">Není stažen</span>`;
    if (m.status === "installed") badge = `<span class="badge badge-ok">Nainstalován</span>`;
    else if (m.status === "downloading") badge = `<span class="badge badge-run">Stahuji ${m.progress}% (${m.speed_mbps} MB/s)</span>`;
    else if (m.status === "extracting") badge = `<span class="badge badge-run">Rozbaluji…</span>`;
    else if (m.status === "error") badge = `<span class="badge badge-err">Chyba</span>`;

    const actions = [];
    if (m.status === "downloading" || m.status === "extracting") {
      actions.push(`<button class="btn btn-xs btn-danger" data-cancel-model="${m.id}">Zrušit</button>`);
    } else if (m.installed) {
      actions.push(`<button class="btn btn-xs btn-ghost" data-delete-model="${m.id}">Smazat</button>`);
    } else {
      actions.push(`<button class="btn btn-xs btn-primary" data-dl-model="${m.id}">Stáhnout (~${m.size_mb} MB)</button>`);
    }

    card.innerHTML = `
      <div class="model-card-top">
        <div>
          <strong>${escapeHtml(m.name)}</strong>
          ${m.required ? '<span class="badge badge-warn">Povinný</span>' : '<span class="badge badge-muted">Volitelný HD</span>'}
          ${badge}
        </div>
        <div class="header-actions">${actions.join("")}</div>
      </div>
      <p class="muted-text">${escapeHtml(m.description)}</p>
      ${(m.status === "downloading" || m.status === "extracting")
        ? `<div class="progress-track"><div class="progress-fill" style="width:${m.progress}%"></div></div>`
        : ""}
      ${m.error ? `<div class="warn-bubble">${escapeHtml(m.error)}</div>` : ""}
    `;
    list.appendChild(card);
  }

  list.querySelectorAll("[data-dl-model]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        await apiFetch(`/api/v1/models/${btn.dataset.dlModel}/download`, { method: "POST" });
      } catch (e) {
        toast(e.message, "error");
      }
    });
  });
  list.querySelectorAll("[data-cancel-model]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await apiFetch(`/api/v1/models/${btn.dataset.cancelModel}/cancel`, { method: "POST" });
    });
  });
  list.querySelectorAll("[data-delete-model]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        await apiFetch(`/api/v1/models/${btn.dataset.deleteModel}`, { method: "DELETE" });
        toast("Model smazán.");
      } catch (e) {
        toast(e.message, "error");
      }
    });
  });
}

$("btn-download-recommended").addEventListener("click", async () => {
  const recommended = ["buffalo_l", "inswapper_128", "gfpgan_1.4"];
  for (const id of recommended) {
    const m = state.models.find((x) => x.id === id);
    if (m && !m.installed && m.status !== "downloading") {
      apiFetch(`/api/v1/models/${id}/download`, { method: "POST" }).catch((e) => toast(e.message, "error"));
    }
  }
  toast("Spuštěno stahování doporučených modelů.");
});

// ==================== Source Faces Library ====================

async function loadSources() {
  state.sources = await apiFetch("/api/v1/faces");
  renderSourcePickers();
}

function isSourceSelected(sourceId, faceIndex = null) {
  return state.selectedSources.some(
    (s) => s.source_id === sourceId && (faceIndex === null || s.face_index === faceIndex)
  );
}

function toggleSourceSelection(sourceId, faceIndex = 0) {
  const idx = state.selectedSources.findIndex(
    (s) => s.source_id === sourceId && s.face_index === faceIndex
  );
  if (idx >= 0) {
    state.selectedSources.splice(idx, 1);
  } else {
    state.selectedSources.push({ source_id: sourceId, face_index: faceIndex });
  }
  if (state.selectedSources.length > 0) {
    document.querySelector('input[name="source-mode"][value="selected"]').checked = true;
  }
  renderSourcePickers();
}

function renderSourcePickers() {
  $("selected-sources-count").textContent = String(state.selectedSources.length);
  const all = [...(state.sources.customs || []), ...(state.sources.builtins || [])];

  const quick = $("quick-source-picker");
  quick.innerHTML = "";
  for (const item of all) {
    const active = isSourceSelected(item.id);
    const el = document.createElement("div");
    el.className = `quick-source-item ${active ? "active" : ""}`;
    el.title = `${item.name} — klikni pro výběr, dvojklik pro detail detekce obličejů`;
    el.innerHTML = `
      <img src="${withApiKeyUrl(item.image_url)}" alt="${escapeHtml(item.name)}" loading="lazy" />
      <span class="badge-mini">${escapeHtml(item.name)}</span>
    `;
    el.addEventListener("click", () => toggleSourceSelection(item.id, 0));
    el.addEventListener("dblclick", (e) => {
      e.preventDefault();
      openSourceInspector(item);
    });
    quick.appendChild(el);
  }

  renderLibraryGrid($("custom-faces-grid"), state.sources.customs || [], true);
  renderLibraryGrid($("builtin-faces-grid"), state.sources.builtins || [], false);
}

function renderLibraryGrid(container, items, deletable) {
  container.innerHTML = "";
  if (!items.length) {
    container.innerHTML = `<p class="muted-text">Zatím žádné vlastní fotky. Nahraj fotku tlačítkem výše.</p>`;
    return;
  }
  for (const item of items) {
    const card = document.createElement("div");
    card.className = "source-card";
    const selectedCount = state.selectedSources.filter((s) => s.source_id === item.id).length;
    const facesCount = Array.isArray(item.faces) ? `${item.faces.length} obličej(ů)` : `${item.size_kb} KB`;

    card.innerHTML = `
      <div class="source-card-img-wrap">
        <img src="${withApiKeyUrl(item.image_url)}" alt="${escapeHtml(item.name)}" loading="lazy" />
        ${item.hd ? '<span class="hd-tag">HD</span>' : ""}
      </div>
      <div class="source-card-body">
        <div class="source-card-title">${escapeHtml(item.name)}</div>
        <div class="muted-text">${facesCount}${selectedCount ? ` • Vybráno (${selectedCount})` : ""}</div>
        <div class="source-card-actions">
          <button class="btn btn-xs btn-secondary" data-inspect="${item.id}">Detekovat / Vybrat</button>
          ${deletable ? `<button class="btn btn-xs btn-danger" data-del-src="${item.id}">Smazat</button>` : ""}
        </div>
      </div>
    `;
    card.querySelector(".source-card-img-wrap").addEventListener("click", () => openSourceInspector(item));
    card.querySelector("[data-inspect]").addEventListener("click", () => openSourceInspector(item));
    const delBtn = card.querySelector("[data-del-src]");
    if (delBtn) {
      delBtn.addEventListener("click", async () => {
        try {
          await apiFetch(`/api/v1/faces/${item.id}`, { method: "DELETE" });
          state.selectedSources = state.selectedSources.filter((s) => s.source_id !== item.id);
          await loadSources();
          toast("Zdrojový obrázek smazán.");
        } catch (e) {
          toast(e.message, "error");
        }
      });
    }
    container.appendChild(card);
  }
}

$("input-source-file").addEventListener("change", async (e) => {
  const files = Array.from(e.target.files || []);
  if (!files.length) return;
  const customName = $("input-source-name").value.trim();
  let lastAdded = null;
  for (const file of files) {
    const fd = new FormData();
    fd.append("file", file);
    if (customName && files.length === 1) fd.append("name", customName);
    try {
      lastAdded = await apiFetch("/api/v1/faces", { method: "POST", body: fd });
      toast(`Přidán zdroj: ${lastAdded.name}`, "success");
    } catch (err) {
      toast(err.message, "error");
    }
  }
  $("input-source-name").value = "";
  e.target.value = "";
  await loadSources();
  if (lastAdded && state.requiredModelsReady) {
    openSourceInspector(lastAdded);
  }
});

// Source Face Inspector Modal (with Translucent Rounded Boxes + Hover)
async function openSourceInspector(item) {
  state.modalSourceId = item.id;
  state.modalSourceFaces = [];
  state.hoveredModalFace = null;
  $("source-modal-title").textContent = `Zdroj: ${item.name}`;
  $("source-modal-faces").innerHTML = `<span class="muted-text">Detekuji obličeje…</span>`;
  $("source-modal").classList.remove("hidden");

  const imgEl = $("source-modal-img");
  imgEl.src = withApiKeyUrl(item.image_url);

  if (!state.requiredModelsReady) {
    $("source-modal-faces").innerHTML = `<div class="warn-bubble">Pro detekci obličejů nejprve stáhni povinné modely (buffalo_l, inswapper_128).</div>`;
    return;
  }

  try {
    const res = await apiFetch(`/api/v1/faces/${item.id}/detect`, { method: "POST" });
    state.modalSourceFaces = res.faces || [];
    const draw = () => drawSourceModalOverlay();
    if (imgEl.complete && imgEl.naturalWidth > 0) draw();
    imgEl.onload = draw;
    renderSourceModalChips();
    await loadSources();
  } catch (e) {
    $("source-modal-faces").innerHTML = `<div class="warn-bubble">${escapeHtml(e.message)}</div>`;
  }
}

function drawSourceModalOverlay() {
  const img = $("source-modal-img");
  const canvas = $("source-modal-canvas");
  if (!img.clientWidth || !img.clientHeight) return;
  canvas.width = img.clientWidth;
  canvas.height = img.clientHeight;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  for (const f of state.modalSourceFaces) {
    const [nx1, ny1, nx2, ny2] = f.bbox_norm;
    const selected = isSourceSelected(state.modalSourceId, f.index);
    const hovered = state.hoveredModalFace === f.index;
    drawTranslucentFaceBox(ctx, {
      x: nx1 * canvas.width,
      y: ny1 * canvas.height,
      w: (nx2 - nx1) * canvas.width,
      h: (ny2 - ny1) * canvas.height,
      label: `#${f.index} • ${Math.round(f.score * 100)}%`,
      active: selected,
      hovered,
      mode: "source",
    });
  }
}

const sourceModalCanvas = $("source-modal-canvas");
sourceModalCanvas.addEventListener("mousemove", (e) => {
  const hit = findFaceAtPointer(sourceModalCanvas, state.modalSourceFaces, e.clientX, e.clientY);
  const nextHover = hit ? hit.index : null;
  sourceModalCanvas.style.cursor = hit ? "pointer" : "default";
  if (nextHover !== state.hoveredModalFace) {
    state.hoveredModalFace = nextHover;
    drawSourceModalOverlay();
  }
});
sourceModalCanvas.addEventListener("mouseleave", () => {
  if (state.hoveredModalFace !== null) {
    state.hoveredModalFace = null;
    drawSourceModalOverlay();
  }
});
sourceModalCanvas.addEventListener("click", (e) => {
  const hit = findFaceAtPointer(sourceModalCanvas, state.modalSourceFaces, e.clientX, e.clientY);
  if (hit) {
    toggleSourceSelection(state.modalSourceId, hit.index);
    drawSourceModalOverlay();
    renderSourceModalChips();
  }
});

function renderSourceModalChips() {
  const wrap = $("source-modal-faces");
  wrap.innerHTML = "";
  if (!state.modalSourceFaces.length) {
    wrap.innerHTML = `<span class="warn-text">V tomto obrázku nebyl nalezen žádný obličej.</span>`;
    return;
  }
  for (const f of state.modalSourceFaces) {
    const selected = isSourceSelected(state.modalSourceId, f.index);
    const chip = document.createElement("div");
    chip.className = `face-chip ${selected ? "selected" : ""}`;
    chip.innerHTML = `
      <img src="${f.thumbnail}" alt="Obličej #${f.index}" />
      <div class="face-chip-meta">
        <strong>Obličej #${f.index}</strong>
        <span>${selected ? "Vybráno pro swap" : `Jistota ${Math.round(f.score * 100)}%`}</span>
      </div>
    `;
    chip.addEventListener("mouseenter", () => {
      state.hoveredModalFace = f.index;
      drawSourceModalOverlay();
    });
    chip.addEventListener("mouseleave", () => {
      state.hoveredModalFace = null;
      drawSourceModalOverlay();
    });
    chip.addEventListener("click", () => {
      toggleSourceSelection(state.modalSourceId, f.index);
      drawSourceModalOverlay();
      renderSourceModalChips();
    });
    wrap.appendChild(chip);
  }
}

document.querySelectorAll("[data-close-modal]").forEach((el) => {
  el.addEventListener("click", () => {
    $(el.dataset.closeModal).classList.add("hidden");
  });
});

// ==================== Target Media Upload & Detection ====================

const dropzone = $("media-dropzone");
dropzone.addEventListener("click", () => $("input-target-media").click());
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  const file = e.dataTransfer?.files?.[0];
  if (file) handleTargetUpload(file);
});

$("input-target-media").addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (file) handleTargetUpload(file);
  e.target.value = "";
});

async function handleTargetUpload(file) {
  const fd = new FormData();
  fd.append("file", file);
  toast(`Nahrávám ${file.name}…`);
  try {
    const media = await apiFetch("/api/v1/media", { method: "POST", body: fd });
    state.media = media;
    state.detectResult = null;
    state.selectedTargetFaces.clear();
    state.hoveredTargetFace = null;
    setupMediaWorkspace(media);
    if (state.requiredModelsReady) {
      await runFaceDetection();
    }
  } catch (e) {
    toast(e.message, "error");
  }
}

function setupMediaWorkspace(media) {
  $("media-dropzone").classList.add("hidden");
  $("media-workspace").classList.remove("hidden");
  $("btn-clear-media").classList.remove("hidden");

  const sizeMb = (media.size_bytes / (1024 * 1024)).toFixed(2);
  if (media.kind === "image") {
    $("media-meta-text").textContent = `${media.filename} • Obrázek ${media.width}×${media.height} (${sizeMb} MB)`;
    $("video-scrubber-bar").classList.add("hidden");
    $("opts-image-only").classList.remove("hidden");
    $("opts-video-only").classList.add("hidden");
    $("preview-base-img").src = withApiKeyUrl(media.url);
  } else {
    const v = media.video || {};
    $("media-meta-text").textContent = `${media.filename} • Video ${media.width}×${media.height} • ${v.fps || "?"} FPS • ${v.duration || 0}s (${sizeMb} MB)`;
    $("video-scrubber-bar").classList.remove("hidden");
    $("opts-image-only").classList.add("hidden");
    $("opts-video-only").classList.remove("hidden");
    const vidEl = $("target-video-el");
    vidEl.src = withApiKeyUrl(media.url);
    const dur = Math.max(0.1, v.duration || 10);
    $("video-scrub-slider").max = String(dur);
    $("video-scrub-slider").value = "0";
    $("scrub-time-label").textContent = "0.00 s";
  }

  setStageView("detect");
  $("detected-faces-list").innerHTML = "";
  $("detected-count").textContent = "0";
  updateStartButtonState();
}

$("btn-clear-media").addEventListener("click", async () => {
  if (state.media) {
    apiFetch(`/api/v1/media/${state.media.id}`, { method: "DELETE" }).catch(() => {});
  }
  state.media = null;
  state.detectResult = null;
  state.selectedTargetFaces.clear();
  state.hoveredTargetFace = null;
  $("media-dropzone").classList.remove("hidden");
  $("media-workspace").classList.add("hidden");
  $("btn-clear-media").classList.add("hidden");
  $("media-meta-text").textContent = "Nahraj fotku nebo video a vyber obličeje k výměně";
  updateStartButtonState();
});

$("video-scrub-slider").addEventListener("input", () => {
  const ts = Number($("video-scrub-slider").value);
  $("scrub-time-label").textContent = `${ts.toFixed(2)} s`;
  const vidEl = $("target-video-el");
  if (Number.isFinite(vidEl.duration)) {
    vidEl.currentTime = ts;
  }
});

$("btn-sync-video-time").addEventListener("click", () => {
  const ts = $("target-video-el").currentTime || 0;
  $("video-scrub-slider").value = String(ts);
  $("scrub-time-label").textContent = `${ts.toFixed(2)} s`;
});

$("btn-detect-at-time").addEventListener("click", () => runFaceDetection());
$("btn-run-detect").addEventListener("click", () => runFaceDetection());

async function runFaceDetection() {
  if (!state.media) return;
  if (!state.requiredModelsReady) {
    toast("Nejprve stáhni povinné AI modely v sekci HW & Modely.", "error");
    return;
  }
  setStageView("detect");
  $("detect-loading").classList.remove("hidden");
  try {
    const timestamp = state.media.kind === "video" ? Number($("video-scrub-slider").value || 0) : 0;
    const res = await apiFetch(`/api/v1/media/${state.media.id}/detect`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        timestamp,
        det_size: Number($("sel-det-size").value),
        det_thresh: Number($("rng-det-thresh").value),
      }),
    });
    state.detectResult = res;
    state.selectedTargetFaces = new Set((res.faces || []).map((f) => f.index));
    state.hoveredTargetFace = null;

    const imgEl = $("preview-base-img");
    imgEl.src = res.frame_image ? res.frame_image : withApiKeyUrl(state.media.url);

    const redraw = () => drawTargetDetectionOverlay();
    if (imgEl.complete && imgEl.naturalWidth > 0) redraw();
    imgEl.onload = redraw;

    renderDetectedTargetChips();
    updateEnginePill(res.engine);
  } catch (e) {
    toast(e.message, "error");
  } finally {
    $("detect-loading").classList.add("hidden");
  }
}

function drawTargetDetectionOverlay() {
  const img = $("preview-base-img");
  const canvas = $("detect-overlay-canvas");
  if (!img.clientWidth || !img.clientHeight) return;
  canvas.width = img.clientWidth;
  canvas.height = img.clientHeight;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const faces = state.detectResult?.faces || [];
  const swapAll = $("chk-swap-all").checked;

  for (const f of faces) {
    const [nx1, ny1, nx2, ny2] = f.bbox_norm;
    const active = swapAll || state.selectedTargetFaces.has(f.index);
    const hovered = state.hoveredTargetFace === f.index;
    drawTranslucentFaceBox(ctx, {
      x: nx1 * canvas.width,
      y: ny1 * canvas.height,
      w: (nx2 - nx1) * canvas.width,
      h: (ny2 - ny1) * canvas.height,
      label: `#${f.index} • ${Math.round(f.score * 100)}%`,
      active,
      hovered,
      mode: "target",
    });
  }
}

window.addEventListener("resize", () => {
  drawTargetDetectionOverlay();
  drawSourceModalOverlay();
});

const targetCanvas = $("detect-overlay-canvas");
targetCanvas.addEventListener("mousemove", (e) => {
  const faces = state.detectResult?.faces || [];
  const hit = findFaceAtPointer(targetCanvas, faces, e.clientX, e.clientY);
  const nextHover = hit ? hit.index : null;
  targetCanvas.style.cursor = hit ? "pointer" : "default";
  if (nextHover !== state.hoveredTargetFace) {
    state.hoveredTargetFace = nextHover;
    drawTargetDetectionOverlay();
  }
});
targetCanvas.addEventListener("mouseleave", () => {
  if (state.hoveredTargetFace !== null) {
    state.hoveredTargetFace = null;
    drawTargetDetectionOverlay();
  }
});
targetCanvas.addEventListener("click", (e) => {
  const faces = state.detectResult?.faces || [];
  const hit = findFaceAtPointer(targetCanvas, faces, e.clientX, e.clientY);
  if (hit) toggleTargetFace(hit.index);
});

function toggleTargetFace(idx) {
  if ($("chk-swap-all").checked) {
    $("chk-swap-all").checked = false;
    state.selectedTargetFaces.delete(idx);
  } else if (state.selectedTargetFaces.has(idx)) {
    state.selectedTargetFaces.delete(idx);
  } else {
    state.selectedTargetFaces.add(idx);
  }
  drawTargetDetectionOverlay();
  renderDetectedTargetChips();
}

$("chk-swap-all").addEventListener("change", () => {
  drawTargetDetectionOverlay();
  renderDetectedTargetChips();
});

function renderDetectedTargetChips() {
  const faces = state.detectResult?.faces || [];
  const swapAll = $("chk-swap-all").checked;
  $("detected-count").textContent = String(faces.length);
  const list = $("detected-faces-list");
  list.innerHTML = "";

  const showTracking = state.media?.kind === "video" && !swapAll && state.selectedTargetFaces.size > 0;
  $("video-tracking-row").classList.toggle("hidden", !showTracking);

  if (!faces.length) {
    list.innerHTML = `<span class="muted-text">Žádné obličeje nedetekovány. Zkus snížit práh v Pokročilém nastavení nebo posunout čas videa.</span>`;
    return;
  }

  for (const f of faces) {
    const active = swapAll || state.selectedTargetFaces.has(f.index);
    const chip = document.createElement("div");
    chip.className = `face-chip ${active ? "selected" : "dimmed"}`;
    chip.innerHTML = `
      <img src="${f.thumbnail}" alt="Obličej #${f.index}" />
      <div class="face-chip-meta">
        <strong>Osoba #${f.index}</strong>
        <span>${active ? "Vyměnit" : "Přeskočit"} • ${Math.round(f.score * 100)}%</span>
      </div>
    `;
    chip.addEventListener("mouseenter", () => {
      state.hoveredTargetFace = f.index;
      drawTargetDetectionOverlay();
    });
    chip.addEventListener("mouseleave", () => {
      state.hoveredTargetFace = null;
      drawTargetDetectionOverlay();
    });
    chip.addEventListener("click", () => toggleTargetFace(f.index));
    list.appendChild(chip);
  }
}

// ==================== 1-Frame Preview ====================

function setStageView(mode) {
  const isPreview = mode === "preview";
  $("detect-view-wrap").classList.toggle("hidden", isPreview);
  $("preview-view-wrap").classList.toggle("hidden", !isPreview);
  $("btn-back-detect").classList.toggle("hidden", !isPreview);
  $("preview-meta-pill").classList.toggle("hidden", !isPreview);
}

$("btn-back-detect").addEventListener("click", () => setStageView("detect"));

function getSelectedSourceMode() {
  return document.querySelector('input[name="source-mode"]:checked')?.value || "kirk_hd_avg";
}

$("btn-run-preview").addEventListener("click", async () => {
  if (!state.media) return;
  if (!state.requiredModelsReady) {
    toast("Nejprve stáhni povinné AI modely.", "error");
    return;
  }
  const btn = $("btn-run-preview");
  btn.disabled = true;
  btn.textContent = "Generuji…";
  try {
    const timestamp = state.media.kind === "video" ? Number($("video-scrub-slider").value || 0) : 0;
    const res = await apiFetch(`/api/v1/media/${state.media.id}/preview-swap`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        timestamp,
        source_mode: getSelectedSourceMode(),
        source_selections: state.selectedSources,
        swap_all_faces: $("chk-swap-all").checked,
        selected_face_indices: Array.from(state.selectedTargetFaces),
        det_size: Number($("sel-det-size").value),
        det_thresh: Number($("rng-det-thresh").value),
        enhancer: $("sel-enhancer").value,
        enhancer_blend: Number($("rng-enh-blend").value) / 100,
        mask_feather: Number($("rng-mask-feather").value) / 100,
        color_match: $("chk-color-match").checked,
      }),
    });
    $("preview-result-img").src = res.after_image;
    $("preview-meta-pill").textContent = `${res.swapped_count} obličej(ů) • ${res.elapsed_ms} ms • ${res.source_label}`;
    setStageView("preview");
    updateEnginePill(res.engine);
  } catch (e) {
    toast(e.message, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Preview";
  }
});

// ==================== Create & Monitor Jobs ====================

function updateStartButtonState() {
  $("btn-start-kirkify").disabled = !state.media || !state.requiredModelsReady;
}

$("btn-start-kirkify").addEventListener("click", async () => {
  if (!state.media) return;
  const payload = {
    media_id: state.media.id,
    source_mode: getSelectedSourceMode(),
    source_selections: state.selectedSources,
    swap_all_faces: $("chk-swap-all").checked,
    selected_face_indices: Array.from(state.selectedTargetFaces),
    preview_id: state.detectResult?.preview_id || null,
    similarity_thresh: Number($("rng-sim-thresh").value),
    det_size: Number($("sel-det-size").value),
    det_thresh: Number($("rng-det-thresh").value),
    enhancer: $("sel-enhancer").value,
    enhancer_blend: Number($("rng-enh-blend").value) / 100,
    mask_feather: Number($("rng-mask-feather").value) / 100,
    color_match: $("chk-color-match").checked,
    frame_step: Number($("rng-frame-step").value),
    workers: Number($("rng-workers").value),
    output_format: $("sel-vid-fmt").value,
    video_codec: $("sel-vid-codec").value,
    video_crf: Number($("rng-crf").value),
    image_format: $("sel-img-fmt").value,
  };

  try {
    const job = await apiFetch("/api/v1/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.activeStudioJobId = job.id;
    upsertJob(job);
    renderStudioActiveJob(job);
    toast("Úloha přidána do fronty.", "success");
  } catch (e) {
    toast(e.message, "error");
  }
});

function renderStudioActiveJob(job) {
  const box = $("studio-active-job");
  box.classList.remove("hidden");

  const statusLabels = {
    queued: "Čeká ve frontě…",
    running: `Zpracovávám (${job.progress}%)`,
    completed: "Hotovo!",
    failed: "Selhalo",
    cancelled: "Zrušeno",
  };

  $("studio-job-title").textContent = `${job.media_filename} — ${statusLabels[job.status] || job.status}`;
  $("studio-job-sub").textContent = job.source_label ? `Zdroj: ${job.source_label}` : "";
  $("studio-job-bar").style.width = `${job.progress}%`;

  const actions = [];
  if (job.status === "queued" || job.status === "running") {
    actions.push(`<button class="btn btn-xs btn-danger" id="btn-studio-cancel">Zrušit</button>`);
  }
  if (job.status === "completed" && job.download_url) {
    const dlUrl = withApiKeyUrl(`${job.download_url}?download=true`);
    actions.push(`<a class="btn btn-sm btn-primary" href="${dlUrl}" download="${escapeHtml(job.output_filename || "kirkified")}">Stáhnout výsledek</a>`);
  }
  $("studio-job-actions").innerHTML = actions.join("");
  const cancelBtn = $("btn-studio-cancel");
  if (cancelBtn) {
    cancelBtn.addEventListener("click", () =>
      apiFetch(`/api/v1/jobs/${job.id}/cancel`, { method: "POST" }).catch((e) => toast(e.message, "error"))
    );
  }

  const st = job.stats || {};
  const parts = [];
  if (st.processed_frames != null) parts.push(`Snímky: ${st.processed_frames}/${st.total_frames || "?"}`);
  if (st.fps_speed != null) parts.push(`Rychlost: ${st.fps_speed} FPS`);
  if (st.eta_seconds != null && job.status === "running") parts.push(`ETA: ${st.eta_seconds}s`);
  if (st.elapsed_seconds != null && job.status === "completed") parts.push(`Čas: ${st.elapsed_seconds}s`);
  if (st.faces_swapped != null) parts.push(`Vyměněno obličejů: ${st.faces_swapped}`);
  if (st.ai_mode) parts.push(`AI: ${st.ai_mode}`);
  if (st.encoder) parts.push(`Enc: ${st.encoder}`);
  if (job.error) parts.push(`Chyba: ${job.error}`);
  $("studio-job-stats").textContent = parts.join(" • ");

  if (job.status === "running" && job.preview_frame) {
    $("studio-job-preview").classList.remove("hidden");
    const previewImg = $("studio-job-preview-img");
    if (previewImg.src !== job.preview_frame) {
      previewImg.src = job.preview_frame;
    }
  } else if (job.status !== "running") {
    $("studio-job-preview").classList.add("hidden");
  }

  const resWrap = $("studio-job-result");
  if (job.status === "completed" && job.download_url) {
    const inlineUrl = withApiKeyUrl(job.download_url);
    resWrap.classList.remove("hidden");
    if ((job.output_mime || "").startsWith("video/")) {
      resWrap.innerHTML = `<video src="${inlineUrl}" controls autoplay loop playsinline></video>`;
    } else {
      resWrap.innerHTML = `<img src="${inlineUrl}" alt="Výsledek" />`;
    }
  } else {
    resWrap.classList.add("hidden");
    resWrap.innerHTML = "";
  }
}

async function loadJobs() {
  const data = await apiFetch("/api/v1/jobs");
  state.jobs = data.jobs || [];
  renderJobs();
}

function renderJobs() {
  const activeCount = state.jobs.filter((j) => j.status === "queued" || j.status === "running").length;
  const badge = $("nav-jobs-badge");
  badge.textContent = String(activeCount);
  badge.classList.toggle("hidden", activeCount === 0);

  const list = $("jobs-list");
  list.innerHTML = "";
  if (!state.jobs.length) {
    list.innerHTML = `<p class="muted-text">Žádné úlohy v aktuální session.</p>`;
    return;
  }

  for (const job of state.jobs) {
    const card = document.createElement("div");
    card.className = "job-card";
    const badgeCls =
      job.status === "completed" ? "badge-ok"
      : job.status === "running" ? "badge-run"
      : job.status === "failed" ? "badge-err"
      : "badge-muted";

    const st = job.stats || {};
    const statLine = [
      job.source_label ? `Zdroj: ${job.source_label}` : "",
      st.processed_frames != null ? `Snímky: ${st.processed_frames}/${st.total_frames || "?"}` : "",
      st.fps_speed != null ? `${st.fps_speed} FPS` : "",
      st.elapsed_seconds != null ? `Čas: ${st.elapsed_seconds}s` : "",
      st.ai_mode ? `AI: ${st.ai_mode}` : "",
      st.encoder ? `Enc: ${st.encoder}` : "",
    ]
      .filter(Boolean)
      .join(" • ");

    const actions = [];
    if (job.status === "queued" || job.status === "running") {
      actions.push(`<button class="btn btn-xs btn-danger" data-cancel-job="${job.id}">Zrušit</button>`);
    }
    if (job.status === "completed" && job.download_url) {
      actions.push(
        `<a class="btn btn-xs btn-primary" href="${withApiKeyUrl(`${job.download_url}?download=true`)}" download="${escapeHtml(job.output_filename || "kirkified")}">Stáhnout</a>`
      );
      actions.push(`<button class="btn btn-xs btn-secondary" data-view-job="${job.id}">Zobrazit</button>`);
    }
    if (job.status !== "running") {
      actions.push(`<button class="btn btn-xs btn-ghost" data-del-job="${job.id}">Smazat</button>`);
    }

    card.innerHTML = `
      <div class="job-card-top">
        <div>
          <strong>${escapeHtml(job.media_filename)}</strong>
          <span class="badge ${badgeCls}">${job.status}</span>
        </div>
        <div class="header-actions">${actions.join("")}</div>
      </div>
      <div class="progress-track"><div class="progress-fill" style="width:${job.progress}%"></div></div>
      <div class="job-stats-row">${escapeHtml(statLine)}</div>
      ${job.error ? `<div class="warn-bubble">${escapeHtml(job.error)}</div>` : ""}
    `;
    list.appendChild(card);
  }

  list.querySelectorAll("[data-cancel-job]").forEach((btn) => {
    btn.addEventListener("click", () =>
      apiFetch(`/api/v1/jobs/${btn.dataset.cancelJob}/cancel`, { method: "POST" }).catch((e) => toast(e.message, "error"))
    );
  });
  list.querySelectorAll("[data-del-job]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await apiFetch(`/api/v1/jobs/${btn.dataset.delJob}`, { method: "DELETE" });
      state.jobs = state.jobs.filter((j) => j.id !== btn.dataset.delJob);
      renderJobs();
    });
  });
  list.querySelectorAll("[data-view-job]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const job = state.jobs.find((j) => j.id === btn.dataset.viewJob);
      if (job) {
        state.activeStudioJobId = job.id;
        renderStudioActiveJob(job);
        switchTab("studio");
      }
    });
  });
}

$("btn-refresh-jobs").addEventListener("click", () => loadJobs().catch((e) => toast(e.message, "error")));

// ==================== Sliders & Advanced Sync ====================

function onAdvancedTweak() {
  syncPresetHighlight(detectCurrentPreset());
}

$("rng-enh-blend").addEventListener("input", () => {
  $("val-enh-blend").textContent = `${$("rng-enh-blend").value}%`;
  onAdvancedTweak();
});
$("rng-mask-feather").addEventListener("input", () => {
  $("val-mask-feather").textContent = `${$("rng-mask-feather").value}%`;
});
$("rng-det-thresh").addEventListener("input", () => {
  $("val-det-thresh").textContent = Number($("rng-det-thresh").value).toFixed(2);
});
$("rng-crf").addEventListener("input", () => {
  $("val-crf").textContent = $("rng-crf").value;
});
$("rng-frame-step").addEventListener("input", () => {
  $("val-frame-step").textContent = $("rng-frame-step").value;
});
$("rng-workers").addEventListener("input", () => {
  $("val-workers").textContent = $("rng-workers").value;
});
$("rng-sim-thresh").addEventListener("input", () => {
  $("val-sim-thresh").textContent = Number($("rng-sim-thresh").value).toFixed(2);
});
$("sel-enhancer").addEventListener("change", () => {
  updateEnhancerWarning();
  onAdvancedTweak();
});
$("sel-det-size").addEventListener("change", onAdvancedTweak);

function updateEnginePill(engine) {
  if (!engine || !engine.loaded) return;
  $("pill-ai").textContent = `AI: ${String(engine.active_ai_mode || "cpu").toUpperCase()}`;
  $("pill-ai").className = "status-pill ok";
}

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

// ==================== Bootstrap ====================

async function bootstrapData() {
  await Promise.all([loadSettings(), loadHardware(false), loadModels(), loadSources(), loadJobs()]);
  connectWebSocket();
}

async function init() {
  try {
    const auth = await fetch("/api/v1/auth/status", {
      headers: state.apiKey ? { "X-API-Key": state.apiKey } : {},
    }).then((r) => r.json());
    state.authRequired = !!auth.auth_required;
    $("btn-auth-modal").classList.toggle("hidden", !state.authRequired);
    if (state.authRequired && !auth.authenticated) {
      showAuthModal(false);
      return;
    }
    await bootstrapData();
  } catch (e) {
    toast(`Nepodařilo se připojit k serveru: ${e.message}`, "error");
  }
}

init();
