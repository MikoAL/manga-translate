const PALETTE = [
  "#e65a28", "#28a0f0", "#3cbe5a", "#c83cc8",
  "#1ec8dc", "#f0a01e", "#785ae6", "#5ad2aa",
];

const state = {
  project: null,
  page: null,
  layer: "final",
  showPolys: true,
  selectedId: null,
  image: null,
  scale: 1,
  offsetX: 0,
  offsetY: 0,
  dragMode: null, // "pan" | "vertex"
  dragVertexIdx: -1,
  panStart: { x: 0, y: 0 },
  drawing: false,
  drawPoints: [],
  busy: false,
};

const els = {
  projectName: document.getElementById("project-name"),
  pageSelect: document.getElementById("page-select"),
  layerTabs: document.getElementById("layer-tabs"),
  togglePolys: document.getElementById("toggle-polys"),
  btnDraw: document.getElementById("btn-draw"),
  btnFit: document.getElementById("btn-fit"),
  btnReclean: document.getElementById("btn-reclean"),
  btnRetypeset: document.getElementById("btn-retypeset"),
  btnRetranslate: document.getElementById("btn-retranslate"),
  btnExport: document.getElementById("btn-export"),
  canvasPane: document.getElementById("canvas-pane"),
  canvas: document.getElementById("canvas"),
  statusMsg: document.getElementById("status-msg"),
  zoomLabel: document.getElementById("zoom-label"),
  editsBadge: document.getElementById("edits-badge"),
  drawBanner: document.getElementById("draw-banner"),
  uploadInput: document.getElementById("upload-input"),
  uploadLlm: document.getElementById("upload-llm"),
  regionCount: document.getElementById("region-count"),
  ocrIssueCount: document.getElementById("ocr-issue-count"),
  regionList: document.getElementById("region-list"),
  inspTitle: document.getElementById("insp-title"),
  inspBody: document.getElementById("insp-body"),
  btnDeleteRegion: document.getElementById("btn-delete-region"),
  inspKind: document.getElementById("insp-kind"),
  inspMethod: document.getElementById("insp-method"),
  inspOrient: document.getElementById("insp-orient"),
  inspMetrics: document.getElementById("insp-metrics"),
  inspOcr: document.getElementById("insp-ocr"),
  inspOcrIssue: document.getElementById("insp-ocr-issue"),
  inspTrans: document.getElementById("insp-trans"),
  btnReocr: document.getElementById("btn-reocr"),
  btnSaveRegion: document.getElementById("btn-save-region"),
  btnSaveReclean: document.getElementById("btn-save-reclean"),
  storySummary: document.getElementById("story-summary"),
  btnSaveSummary: document.getElementById("btn-save-summary"),
};

const ctx = els.canvas.getContext("2d");

const ACTION_BUTTONS = [
  els.btnReclean,
  els.btnRetypeset,
  els.btnRetranslate,
  els.btnSaveRegion,
  els.btnSaveReclean,
  els.btnReocr,
  els.btnDeleteRegion,
  els.btnSaveSummary,
];

function setStatus(msg) {
  els.statusMsg.textContent = msg;
}

function setBusy(busy) {
  state.busy = busy;
  for (const btn of ACTION_BUTTONS) {
    if (btn) btn.disabled = busy;
  }
}

async function withBusy(startMsg, fn) {
  if (state.busy) return;
  setBusy(true);
  if (startMsg) setStatus(startMsg);
  try {
    return await fn();
  } catch (err) {
    setStatus(`Error: ${err?.message || err}`);
  } finally {
    setBusy(false);
  }
}

function defaultCleanMethod(kind) {
  if (kind === "solid") return "fill";
  if (kind === "skip") return "skip";
  return "lama";
}

function clampToImage(ix, iy) {
  if (!state.page) return [Math.round(ix), Math.round(iy)];
  return [
    Math.max(0, Math.min(state.page.width - 1, Math.round(ix))),
    Math.max(0, Math.min(state.page.height - 1, Math.round(iy))),
  ];
}

function isInspectorDirty() {
  const r = getSelectedRegion();
  if (!r) return false;
  return (
    els.inspKind.value !== r.kind ||
    els.inspMethod.value !== r.clean_method ||
    els.inspOrient.value !== (r.orientation || "auto") ||
    els.inspOcr.value !== (r.ocr_text || "") ||
    els.inspOcrIssue.checked !== !!r.ocr_issue ||
    els.inspTrans.value !== (r.translation || "")
  );
}

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(txt || `HTTP ${res.status}`);
  }
  return res.json();
}

function getSelectedRegion() {
  if (!state.page || state.selectedId == null) return null;
  return state.page.regions.find((r) => r.id === state.selectedId) || null;
}

function resizeCanvas() {
  const rect = els.canvasPane.getBoundingClientRect();
  els.canvas.width = Math.max(1, Math.floor(rect.width));
  els.canvas.height = Math.max(1, Math.floor(rect.height));
  render();
}

function fitImage() {
  if (!state.image) return;
  const pad = 24;
  const cw = els.canvas.width - pad * 2;
  const ch = els.canvas.height - pad * 2;
  state.scale = Math.min(cw / state.image.width, ch / state.image.height, 1.5);
  state.offsetX = (els.canvas.width - state.image.width * state.scale) / 2;
  state.offsetY = (els.canvas.height - state.image.height * state.scale) / 2;
  els.zoomLabel.textContent = `${Math.round(state.scale * 100)}%`;
  render();
}

function screenToImage(sx, sy) {
  return [
    (sx - state.offsetX) / state.scale,
    (sy - state.offsetY) / state.scale,
  ];
}

function imageToScreen(ix, iy) {
  return [
    ix * state.scale + state.offsetX,
    iy * state.scale + state.offsetY,
  ];
}

function pointInPoly(x, y, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0], yi = poly[i][1];
    const xj = poly[j][0], yj = poly[j][1];
    const intersect = ((yi > y) !== (yj > y)) && (x < ((xj - xi) * (y - yi)) / (yj - yi + 1e-9) + xi);
    if (intersect) inside = !inside;
  }
  return inside;
}

function distToSegment(px, py, x1, y1, x2, y2) {
  const dx = x2 - x1, dy = y2 - y1;
  const len2 = dx * dx + dy * dy;
  if (len2 === 0) return Math.hypot(px - x1, py - y1);
  let t = ((px - x1) * dx + (py - y1) * dy) / len2;
  t = Math.max(0, Math.min(1, t));
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}

function render() {
  ctx.clearRect(0, 0, els.canvas.width, els.canvas.height);
  if (!state.image) return;

  ctx.save();
  ctx.translate(state.offsetX, state.offsetY);
  ctx.scale(state.scale, state.scale);
  ctx.drawImage(state.image, 0, 0);

  if (state.showPolys && state.page) {
    for (const r of state.page.regions) {
      const color = PALETTE[(r.id - 1) % PALETTE.length];
      const selected = r.id === state.selectedId;
      ctx.beginPath();
      r.polygon.forEach(([x, y], idx) => {
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.closePath();

      ctx.fillStyle = selected ? `${color}44` : `${color}22`;
      ctx.fill();
      ctx.lineWidth = (selected ? 3.2 : 1.8) / state.scale;
      ctx.strokeStyle = r.ocr_issue ? "#f0a530" : color;
      ctx.stroke();

      // Label badge
      const xs = r.polygon.map((p) => p[0]);
      const ys = r.polygon.map((p) => p[1]);
      const lx = Math.min(...xs);
      const ly = Math.max(18 / state.scale, Math.min(...ys) - 6 / state.scale);
      ctx.font = `bold ${13 / state.scale}px sans-serif`;
      const tag = `#${r.id}${r.ocr_issue ? " ⚠" : ""}`;
      ctx.lineWidth = 3 / state.scale;
      ctx.strokeStyle = "#000";
      ctx.strokeText(tag, lx, ly);
      ctx.fillStyle = r.ocr_issue ? "#ffd68a" : "#fff";
      ctx.fillText(tag, lx, ly);

      // Vertices for selected region
      if (selected) {
        const rad = 5.5 / state.scale;
        for (const [vx, vy] of r.polygon) {
          ctx.beginPath();
          ctx.arc(vx, vy, rad, 0, Math.PI * 2);
          ctx.fillStyle = "#fff";
          ctx.fill();
          ctx.lineWidth = 2 / state.scale;
          ctx.strokeStyle = color;
          ctx.stroke();
        }
      }
    }
  }

  // Draw in-progress new polygon
  if (state.drawing && state.drawPoints.length > 0) {
    ctx.beginPath();
    state.drawPoints.forEach(([x, y], idx) => {
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.lineWidth = 2.5 / state.scale;
    ctx.strokeStyle = "#f0a530";
    ctx.stroke();
    for (const [vx, vy] of state.drawPoints) {
      ctx.beginPath();
      ctx.arc(vx, vy, 5 / state.scale, 0, Math.PI * 2);
      ctx.fillStyle = "#f0a530";
      ctx.fill();
    }
  }

  ctx.restore();
}

function loadLayerImage(keepView = false) {
  if (!state.page) return;
  const img = new Image();
  img.onload = () => {
    state.image = img;
    if (!keepView) fitImage();
    else render();
  };
  img.src = `/api/pages/${encodeURIComponent(state.page.page_id)}/image/${state.layer}?t=${Date.now()}`;
  els.btnExport.href = `/api/pages/${encodeURIComponent(state.page.page_id)}/image/final`;
  els.btnExport.download = `${state.page.page_id}_translated.png`;
}

function updateSidebar() {
  if (!state.page) return;
  const regions = state.page.regions;
  els.regionCount.textContent = regions.length;
  const issueCount = regions.filter((r) => r.ocr_issue).length;
  els.ocrIssueCount.textContent = `${issueCount} OCR flag${issueCount === 1 ? "" : "s"}`;
  els.ocrIssueCount.classList.toggle("hidden", issueCount === 0);

  const edits = Object.values(state.page.human_edits || {}).reduce((a, b) => a + b, 0);
  els.editsBadge.textContent = `Human edits: ${edits}`;

  els.regionList.innerHTML = "";
  for (const r of regions) {
    const item = document.createElement("div");
    item.className = "region-item" + (r.id === state.selectedId ? " selected" : "") + (r.ocr_issue ? " has-issue" : "");

    const top = document.createElement("div");
    top.className = "region-top";

    const title = document.createElement("b");
    title.textContent = `#${r.id} · ${r.kind}`;
    top.appendChild(title);

    const badges = document.createElement("div");
    if (r.ocr_issue) {
      const b = document.createElement("span");
      b.className = "badge warn";
      b.textContent = "OCR?";
      badges.appendChild(b);
    }
    if (r.typeset_failed) {
      const b = document.createElement("span");
      b.className = "badge fail";
      b.textContent = "FIT-FAIL";
      badges.appendChild(b);
    }
    const methodBadge = document.createElement("span");
    methodBadge.className = "badge";
    methodBadge.textContent = r.clean_method;
    badges.appendChild(methodBadge);
    top.appendChild(badges);

    const trans = document.createElement("div");
    trans.className = "region-trans";
    trans.textContent = r.translation || "(no translation)";

    const ocr = document.createElement("div");
    ocr.className = "region-ocr";
    ocr.textContent = r.ocr_text || "(no OCR)";

    item.append(top, trans, ocr);
    item.onclick = () => selectRegion(r.id);
    els.regionList.appendChild(item);
  }
  updateInspector();
}

function updateInspector() {
  const r = getSelectedRegion();
  if (!r) {
    els.inspTitle.textContent = "Select a Region";
    els.inspBody.classList.add("hidden");
    els.btnDeleteRegion.classList.add("hidden");
    return;
  }
  els.inspTitle.textContent = `Region #${r.id} (${r.source})`;
  els.inspBody.classList.remove("hidden");
  els.btnDeleteRegion.classList.remove("hidden");
  els.inspKind.value = r.kind;
  els.inspMethod.value = r.clean_method;
  els.inspOrient.value = r.orientation || "auto";
  els.inspOcr.value = r.ocr_text || "";
  els.inspOcrIssue.checked = !!r.ocr_issue;
  els.inspTrans.value = r.translation || "";
  els.inspMetrics.textContent = `u=${(r.uniformity || 0).toFixed(2)} | bg=${r.bg_color} | ${r.rendered_orientation?.[0]?.toUpperCase() || "V"}${r.font_size || 0}`;
}

function selectRegion(id, force = false) {
  if (!force && id !== state.selectedId && isInspectorDirty()) {
    if (!window.confirm("Discard unsaved edits to the current region?")) {
      return;
    }
  }
  state.selectedId = id;
  updateSidebar();
  render();
}

async function loadProject(preferredPageId = null) {
  setStatus("Loading project...");
  try {
    state.project = await api("/api/project");
    els.projectName.textContent = `${state.project.name} (${state.project.pages.length} pages)`;
    els.storySummary.value = state.project.story_summary || "";

    els.pageSelect.innerHTML = "";
    for (const p of state.project.pages) {
      const opt = document.createElement("option");
      opt.value = p.page_id;
      opt.textContent = p.page_id;
      els.pageSelect.appendChild(opt);
    }

    if (state.project.pages.length > 0) {
      const target = preferredPageId || state.project.pages[0].page_id;
      els.pageSelect.value = target;
      await selectPage(target, false, true);
    } else {
      state.page = null;
      setStatus("No pages yet — upload a manga page on the right.");
    }
  } catch (err) {
    setStatus(`Load error: ${err?.message || err}`);
  }
}

async function selectPage(pageId, keepView = false, force = false) {
  if (!force && state.page && pageId !== state.page.page_id && isInspectorDirty()) {
    if (!window.confirm("Discard unsaved edits before switching pages?")) {
      els.pageSelect.value = state.page.page_id;
      return;
    }
  }
  state.page = await api(`/api/pages/${encodeURIComponent(pageId)}`);
  state.selectedId = state.page.regions[0]?.id ?? null;
  updateSidebar();
  loadLayerImage(keepView);
  setStatus(`Loaded ${pageId} (${state.page.regions.length} regions)`);
}

async function saveRegionEdits(alsoReclean = false) {
  const r = getSelectedRegion();
  if (!r || !state.page) return;
  const payload = {};
  if (els.inspKind.value !== r.kind) payload.kind = els.inspKind.value;
  if (els.inspMethod.value !== r.clean_method) payload.clean_method = els.inspMethod.value;
  if (els.inspOrient.value !== (r.orientation || "auto")) payload.orientation = els.inspOrient.value;
  if (els.inspOcr.value !== (r.ocr_text || "")) payload.ocr_text = els.inspOcr.value;
  if (els.inspOcrIssue.checked !== !!r.ocr_issue) payload.ocr_issue = els.inspOcrIssue.checked;
  if (els.inspTrans.value !== (r.translation || "")) payload.translation = els.inspTrans.value;

  await withBusy(`Saving region #${r.id}...`, async () => {
    if (Object.keys(payload).length > 0) {
      await api(`/api/pages/${encodeURIComponent(state.page.page_id)}/regions/${r.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
    }
    const endpoint = alsoReclean ? "reclean" : "retypeset";
    setStatus(alsoReclean ? "Re-cleaning & re-typesetting..." : "Re-typesetting...");
    state.page = await api(`/api/pages/${encodeURIComponent(state.page.page_id)}/${endpoint}`, { method: "POST" });
    updateSidebar();
    loadLayerImage(true);
    setStatus(`Saved #${r.id} and ran ${endpoint}.`);
  });
}

async function persistPolygon(r) {
  try {
    await api(`/api/pages/${encodeURIComponent(state.page.page_id)}/regions/${r.id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ polygon: r.polygon }),
    });
    setStatus(`Updated polygon for #${r.id} (click Re-clean or Re-typeset to apply).`);
  } catch (err) {
    setStatus(`Polygon save error: ${err?.message || err}`);
  }
}

async function finishDrawingPolygon() {
  if (!state.drawing) return;
  const pts = state.drawPoints.slice();
  state.drawing = false;
  state.drawPoints = [];
  els.btnDraw.classList.remove("active-tool");
  els.drawBanner.classList.add("hidden");
  if (pts.length >= 3 && state.page) {
    await withBusy("Creating new region...", async () => {
      const created = await api(`/api/pages/${encodeURIComponent(state.page.page_id)}/regions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ polygon: pts, kind: "solid" }),
      });
      await selectPage(state.page.page_id, true, true);
      selectRegion(created.id, true);
      setStatus(`Added manual region #${created.id}.`);
    });
  } else {
    render();
  }
}

// --- Canvas interaction ---
els.canvas.addEventListener("mousedown", (e) => {
  if (!state.image || !state.page) return;
  const rect = els.canvas.getBoundingClientRect();
  const sx = e.clientX - rect.left;
  const sy = e.clientY - rect.top;
  const [ix, iy] = screenToImage(sx, sy);

  if (state.drawing) {
    if (e.button !== 0) return;
    if (state.drawPoints.length >= 3) {
      const [fx, fy] = imageToScreen(state.drawPoints[0][0], state.drawPoints[0][1]);
      if (Math.hypot(sx - fx, sy - fy) < 12) {
        finishDrawingPolygon();
        return;
      }
    }
    const pt = clampToImage(ix, iy);
    const prev = state.drawPoints[state.drawPoints.length - 1];
    // Avoid adding duplicate vertex when double-clicking to close the polygon.
    if (!prev || Math.hypot(pt[0] - prev[0], pt[1] - prev[1]) >= 4 / state.scale) {
      state.drawPoints.push(pt);
    }
    render();
    return;
  }

  if (e.button === 2) return; // handled by contextmenu

  // 1) Check vertices of currently selected region
  const sel = getSelectedRegion();
  if (sel && state.showPolys) {
    for (let i = 0; i < sel.polygon.length; i++) {
      const [vx, vy] = imageToScreen(sel.polygon[i][0], sel.polygon[i][1]);
      if (Math.hypot(sx - vx, sy - vy) <= 10) {
        state.dragMode = "vertex";
        state.dragVertexIdx = i;
        return;
      }
    }
  }

  // 2) Check polygon hit to select
  if (state.showPolys && e.button === 0) {
    for (const r of state.page.regions) {
      if (pointInPoly(ix, iy, r.polygon)) {
        selectRegion(r.id);
        return;
      }
    }
  }

  // 3) Pan
  state.dragMode = "pan";
  state.panStart = { x: sx - state.offsetX, y: sy - state.offsetY };
});

els.canvas.addEventListener("mousemove", (e) => {
  if (!state.dragMode) return;
  const rect = els.canvas.getBoundingClientRect();
  const sx = e.clientX - rect.left;
  const sy = e.clientY - rect.top;

  if (state.dragMode === "pan") {
    state.offsetX = sx - state.panStart.x;
    state.offsetY = sy - state.panStart.y;
    render();
  } else if (state.dragMode === "vertex") {
    const sel = getSelectedRegion();
    if (!sel) return;
    const [ix, iy] = screenToImage(sx, sy);
    sel.polygon[state.dragVertexIdx] = [
      Math.max(0, Math.min(state.page.width - 1, Math.round(ix))),
      Math.max(0, Math.min(state.page.height - 1, Math.round(iy))),
    ];
    render();
  }
});

window.addEventListener("mouseup", async () => {
  if (state.dragMode === "vertex") {
    const sel = getSelectedRegion();
    state.dragMode = null;
    state.dragVertexIdx = -1;
    if (sel) await persistPolygon(sel);
  } else {
    state.dragMode = null;
  }
});

els.canvas.addEventListener("dblclick", async (e) => {
  if (state.drawing) {
    await finishDrawingPolygon();
    return;
  }
  const sel = getSelectedRegion();
  if (!sel || !state.showPolys) return;
  const rect = els.canvas.getBoundingClientRect();
  const [ix, iy] = screenToImage(e.clientX - rect.left, e.clientY - rect.top);
  let bestIdx = -1, bestDist = 14 / state.scale;
  for (let i = 0; i < sel.polygon.length; i++) {
    const a = sel.polygon[i];
    const b = sel.polygon[(i + 1) % sel.polygon.length];
    const d = distToSegment(ix, iy, a[0], a[1], b[0], b[1]);
    if (d < bestDist) {
      bestDist = d;
      bestIdx = i + 1;
    }
  }
  if (bestIdx !== -1) {
    sel.polygon.splice(bestIdx, 0, clampToImage(ix, iy));
    render();
    await persistPolygon(sel);
  }
});

els.canvas.addEventListener("contextmenu", async (e) => {
  e.preventDefault();
  const sel = getSelectedRegion();
  if (!sel || sel.polygon.length <= 3) return;
  const rect = els.canvas.getBoundingClientRect();
  const sx = e.clientX - rect.left;
  const sy = e.clientY - rect.top;
  for (let i = 0; i < sel.polygon.length; i++) {
    const [vx, vy] = imageToScreen(sel.polygon[i][0], sel.polygon[i][1]);
    if (Math.hypot(sx - vx, sy - vy) <= 10) {
      sel.polygon.splice(i, 1);
      render();
      await persistPolygon(sel);
      return;
    }
  }
});

els.canvas.addEventListener("wheel", (e) => {
  if (!state.image) return;
  e.preventDefault();
  const rect = els.canvas.getBoundingClientRect();
  const sx = e.clientX - rect.left;
  const sy = e.clientY - rect.top;
  const factor = e.deltaY < 0 ? 1.12 : 0.89;
  const nextScale = Math.max(0.15, Math.min(6, state.scale * factor));
  state.offsetX = sx - ((sx - state.offsetX) / state.scale) * nextScale;
  state.offsetY = sy - ((sy - state.offsetY) / state.scale) * nextScale;
  state.scale = nextScale;
  els.zoomLabel.textContent = `${Math.round(state.scale * 100)}%`;
  render();
}, { passive: false });

window.addEventListener("keydown", (e) => {
  if (state.drawing && e.key === "Enter") finishDrawingPolygon();
  if (state.drawing && e.key === "Escape") {
    state.drawing = false;
    state.drawPoints = [];
    els.btnDraw.classList.remove("active-tool");
    els.drawBanner.classList.add("hidden");
    render();
  }
});

// --- Controls wiring ---
els.pageSelect.onchange = () => {
  selectPage(els.pageSelect.value).catch((err) => setStatus(`Error: ${err?.message || err}`));
};

els.layerTabs.onclick = (e) => {
  const btn = e.target.closest("button[data-layer]");
  if (!btn) return;
  state.layer = btn.dataset.layer;
  els.layerTabs.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b === btn));
  loadLayerImage(true);
};

els.togglePolys.onchange = () => {
  state.showPolys = els.togglePolys.checked;
  render();
};

els.btnFit.onclick = fitImage;

els.btnDraw.onclick = () => {
  state.drawing = !state.drawing;
  state.drawPoints = [];
  els.btnDraw.classList.toggle("active-tool", state.drawing);
  els.drawBanner.classList.toggle("hidden", !state.drawing);
  render();
};

els.inspKind.onchange = () => {
  els.inspMethod.value = defaultCleanMethod(els.inspKind.value);
};

els.btnReclean.onclick = () => {
  if (!state.page) return;
  withBusy("Running Stage 2A re-clean & Stage 3 re-typeset...", async () => {
    state.page = await api(`/api/pages/${encodeURIComponent(state.page.page_id)}/reclean`, { method: "POST" });
    updateSidebar();
    loadLayerImage(true);
    setStatus("Re-cleaned & re-typeset.");
  });
};

els.btnRetypeset.onclick = () => {
  if (!state.page) return;
  withBusy("Re-typesetting page...", async () => {
    state.page = await api(`/api/pages/${encodeURIComponent(state.page.page_id)}/retypeset`, { method: "POST" });
    updateSidebar();
    loadLayerImage(true);
    setStatus("Re-typeset complete.");
  });
};

els.btnRetranslate.onclick = () => {
  if (!state.page) return;
  withBusy("Calling LLM to re-translate page...", async () => {
    state.page = await api(`/api/pages/${encodeURIComponent(state.page.page_id)}/retranslate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ use_image: true, use_summary: true }),
    });
    updateSidebar();
    loadLayerImage(true);
    setStatus("Re-translation complete.");
  });
};

els.btnSaveRegion.onclick = () => saveRegionEdits(false);
els.btnSaveReclean.onclick = () => saveRegionEdits(true);

els.btnReocr.onclick = () => {
  const r = getSelectedRegion();
  if (!r || !state.page) return;
  withBusy(`Running manga-ocr on #${r.id}...`, async () => {
    const updated = await api(`/api/pages/${encodeURIComponent(state.page.page_id)}/regions/${r.id}/reocr`, { method: "POST" });
    r.ocr_text = updated.ocr_text;
    updateSidebar();
    setStatus(`Re-OCR done for #${r.id}.`);
  });
};

els.btnDeleteRegion.onclick = () => {
  const r = getSelectedRegion();
  if (!r || !state.page) return;
  withBusy(`Deleting region #${r.id}...`, async () => {
    await api(`/api/pages/${encodeURIComponent(state.page.page_id)}/regions/${r.id}`, { method: "DELETE" });
    await selectPage(state.page.page_id, true, true);
    setStatus(`Deleted region #${r.id}.`);
  });
};

els.btnSaveSummary.onclick = () => {
  withBusy("Saving story summary...", async () => {
    await api("/api/project/summary", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ story_summary: els.storySummary.value }),
    });
    setStatus("Story summary saved.");
  });
};

els.uploadInput.onchange = async () => {
  const file = els.uploadInput.files?.[0];
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  fd.append("run_ocr", "true");
  fd.append("run_llm", els.uploadLlm.checked ? "true" : "false");
  await withBusy(`Uploading and processing ${file.name}...`, async () => {
    try {
      const page = await api("/api/pages/upload", { method: "POST", body: fd });
      await loadProject(page.page_id);
      setStatus(`Uploaded & processed ${page.page_id}.`);
    } finally {
      els.uploadInput.value = "";
    }
  });
};

window.addEventListener("resize", resizeCanvas);
resizeCanvas();
loadProject();
