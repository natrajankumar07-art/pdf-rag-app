/* DocQA frontend: plain JavaScript, no build step. */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const els = {
    dropzone: $("dropzone"), fileInput: $("file-input"), dzHint: $("dz-hint"),
    progress: $("upload-progress"), progressLabel: $("progress-label"), progressPct: $("progress-pct"), progressFill: $("progress-fill"),
    docCard: $("doc-card"), docName: $("doc-name"), docSize: $("doc-size"), docPages: $("doc-pages"),
    docChars: $("doc-chars"), docChunks: $("doc-chunks"), docWarning: $("doc-warning"),
    sizeRange: $("size-range"), sizeNumber: $("size-number"), overlapRange: $("overlap-range"), overlapNumber: $("overlap-number"),
    chunkError: $("chunk-error"), resetChunking: $("reset-chunking"),
    status: $("status"), statusText: $("status-text"), engine: $("engine"),
    emptyState: $("empty-state"), emptyUpload: $("empty-upload"), workspace: $("workspace"),
    askForm: $("ask-form"), question: $("question"), askBtn: $("ask-btn"), answers: $("answers"),
    chunkTotal: $("chunk-total"), chunkSub: $("chunk-sub"), chunkSearch: $("chunk-search"), searchCount: $("search-count"),
    chunkList: $("chunk-list"), chunkMore: $("chunk-more"), chunkOverlay: $("chunk-overlay"),
    expandAll: $("expand-all"), collapseAll: $("collapse-all"), toasts: $("toasts"),
  };

  const PAGE = 100; // chunks rendered per batch
  const state = {
    config: null,
    doc: null,
    chunks: [],
    version: 0,
    applied: { size: 1000, overlap: 200 },
    search: "",
    limit: PAGE,
    open: new Set(),
    activeCite: null, // { chunkId, start, end }
    busy: { upload: false, rechunk: false, ask: false },
    rechunkSeq: 0,
  };

  // ---------- utils ----------
  const fmtInt = (n) => Number(n).toLocaleString();
  const fmtBytes = (b) => {
    if (b < 1024) return `${b} B`;
    if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
    return `${(b / 1024 / 1024).toFixed(2)} MB`;
  };
  const fmtPages = (pages) => {
    if (!pages || !pages.length) return "p. ?";
    if (pages.length === 1) return `p. ${pages[0]}`;
    const contiguous = pages.every((p, i) => i === 0 || p === pages[i - 1] + 1);
    return contiguous ? `pp. ${pages[0]}–${pages[pages.length - 1]}` : `pp. ${pages.join(", ")}`;
  };
  const escapeHtml = (s) =>
    s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const debounce = (fn, ms) => {
    let t;
    return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); };
  };

  function toast(message, kind = "info", title = "") {
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.innerHTML = (title ? `<b>${escapeHtml(title)}</b>` : "") + escapeHtml(message);
    els.toasts.appendChild(el);
    setTimeout(() => el.remove(), kind === "error" ? 7000 : 4000);
  }

  function setStatus(kind, text) {
    els.status.className = `status status-${kind}`;
    els.statusText.textContent = text;
  }

  async function api(path, options = {}) {
    let res;
    try {
      res = await fetch(path, options);
    } catch {
      throw new Error("Cannot reach the server. Is it running?");
    }
    let body = null;
    try { body = await res.json(); } catch { /* non-JSON */ }
    if (!res.ok) {
      const detail = body && body.detail;
      throw new Error(typeof detail === "string" ? detail : `Request failed (${res.status})`);
    }
    return body;
  }

  // ---------- config ----------
  async function loadConfig() {
    try {
      const cfg = await api("/api/config");
      state.config = cfg;
      for (const [range, num, c] of [
        [els.sizeRange, els.sizeNumber, cfg.chunk_size],
        [els.overlapRange, els.overlapNumber, cfg.chunk_overlap],
      ]) {
        range.min = num.min = c.min; range.max = num.max = c.max;
        range.value = num.value = c.default;
      }
      state.applied = { size: cfg.chunk_size.default, overlap: cfg.chunk_overlap.default };
      els.dzHint.textContent = `PDF only · up to ${cfg.max_upload_mb} MB`;
      const llm = cfg.llm
        ? `<span class="tag tag-llm">LLM</span> <b>${escapeHtml(cfg.llm.provider)}</b> · ${escapeHtml(cfg.llm.model)}`
        : `<span class="tag tag-extractive">Extractive mode</span> no LLM key set: answers are verbatim quotes`;
      els.engine.innerHTML =
        `<div>${llm}</div>` +
        `<div>Embeddings: <b>${escapeHtml(cfg.embedding.provider)}</b> · ${escapeHtml(cfg.embedding.model)}</div>` +
        `<div>Retrieval: top ${cfg.top_k}, similarity ≥ ${cfg.similarity_threshold}</div>`;
      if (cfg.embedding.note) toast(cfg.embedding.note, "warn", "Embedding fallback");
    } catch (e) {
      setStatus("error", "Server unavailable");
      toast(e.message, "error", "Could not load configuration");
    }
  }

  // ---------- upload ----------
  function validateFile(file) {
    if (!file) return "No file selected.";
    const isPdf = file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf");
    if (!isPdf) return "Only PDF files are supported.";
    if (file.size === 0) return "The selected file is empty.";
    const max = (state.config?.max_upload_mb || 50) * 1024 * 1024;
    if (file.size > max) return `File is larger than the ${state.config?.max_upload_mb || 50} MB limit.`;
    return null;
  }

  function showProgress(label, pct) {
    els.progress.classList.remove("hidden");
    els.progressLabel.textContent = label;
    if (pct == null) {
      els.progress.classList.add("indeterminate");
      els.progressPct.textContent = "";
      els.progressFill.style.width = "";
    } else {
      els.progress.classList.remove("indeterminate");
      els.progressPct.textContent = `${Math.round(pct)}%`;
      els.progressFill.style.width = `${pct}%`;
    }
  }

  function uploadFile(file) {
    const err = validateFile(file);
    if (err) { toast(err, "error", "Upload rejected"); return; }
    if (state.busy.upload) return;
    const settings = currentSettings();
    if (settings.error) { toast(settings.error, "error"); return; }

    state.busy.upload = true;
    els.dropzone.classList.add("busy");
    setStatus("busy", `Uploading ${file.name}…`);
    showProgress("Uploading…", 0);

    if (state.config?.upload === "direct") { directUpload(file, settings); return; }

    const form = new FormData();
    form.append("file", file);
    form.append("chunk_size", settings.size);
    form.append("chunk_overlap", settings.overlap);

    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/documents");
    xhr.responseType = "json";
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) showProgress("Uploading…", (e.loaded / e.total) * 100); };
    xhr.upload.onload = () => { showProgress("Extracting text and building the index…", null); setStatus("busy", "Extracting text and indexing…"); };
    xhr.onerror = () => finishUpload(new Error("Network error during upload."));
    xhr.onload = () => {
      const body = xhr.response || {};
      if (xhr.status >= 200 && xhr.status < 300) finishUpload(null, body);
      else if (typeof body.detail === "string") finishUpload(new Error(body.detail));
      // A 413 without our JSON comes from the hosting platform (e.g. Vercel's 4.5 MB request limit).
      else if (xhr.status === 413) finishUpload(new Error("This PDF is larger than the server accepts. Try a smaller file."));
      else finishUpload(new Error(`Upload failed (${xhr.status})`));
    };
    xhr.send(form);
  }

  // Persistent storage (Supabase): 1) get a signed URL, 2) upload the PDF straight to
  // Storage (no server request-size limit), 3) let the server extract and index it.
  async function directUpload(file, settings) {
    let ticket;
    try {
      ticket = await api("/api/uploads", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: file.name, size_bytes: file.size }),
      });
    } catch (e) { finishUpload(e); return; }

    const form = new FormData();
    form.append("cacheControl", "3600");
    // Same layout as supabase-js uploadToSignedUrl. The bucket only accepts
    // application/pdf, and some systems report an empty type for PDFs.
    form.append("", new File([file], file.name, { type: "application/pdf" }));
    const xhr = new XMLHttpRequest();
    xhr.open("PUT", ticket.upload_url);
    for (const [k, v] of Object.entries(ticket.headers || {})) xhr.setRequestHeader(k, v);
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) showProgress("Uploading…", (e.loaded / e.total) * 100); };
    xhr.onerror = () => finishUpload(new Error("Network error while uploading the file to storage."));
    xhr.onload = async () => {
      if (xhr.status < 200 || xhr.status >= 300) {
        const tooBig = xhr.status === 413 || /too large|exceeded the maximum/i.test(xhr.responseText || "");
        finishUpload(new Error(tooBig ? "This PDF is larger than the storage limit. Try a smaller file."
                                      : `Storage rejected the upload (${xhr.status}).`));
        return;
      }
      showProgress("Extracting text and building the index…", null);
      setStatus("busy", "Extracting text and indexing…");
      try {
        const body = await api(`/api/documents/${ticket.document_id}/process`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ filename: file.name, chunk_size: settings.size, chunk_overlap: settings.overlap }),
        });
        finishUpload(null, body);
      } catch (e) { finishUpload(e); }
    };
    xhr.send(form);
  }

  function finishUpload(error, body) {
    state.busy.upload = false;
    els.dropzone.classList.remove("busy");
    els.progress.classList.add("hidden");
    els.fileInput.value = "";
    if (error) {
      setStatus(state.doc ? "ready" : "error", state.doc ? "Ready (previous document kept)" : "Upload failed");
      toast(error.message, "error", "Could not process PDF");
      return;
    }
    state.doc = body.document;
    state.open.clear();
    state.activeCite = null;
    state.search = "";
    els.chunkSearch.value = "";
    els.answers.innerHTML = `<div class="answers-empty">Ask your first question about <b>${escapeHtml(body.document.filename)}</b>.</div>`;
    applyChunks(body);
    renderDoc();
    updateAskEnabled();
    els.emptyState.classList.add("hidden");
    els.workspace.classList.remove("hidden");
    setStatus("ready", `Ready · ${fmtInt(body.total)} chunks indexed`);
    toast(`${body.document.filename}: ${body.document.page_count} pages, ${body.total} chunks.`, "success", "Document processed");
    els.question.focus();
  }

  function renderDoc() {
    const d = state.doc;
    els.docCard.classList.remove("hidden");
    els.docName.textContent = d.filename;
    els.docSize.textContent = fmtBytes(d.size_bytes);
    els.docPages.textContent = fmtInt(d.page_count);
    els.docChars.textContent = fmtInt(d.char_count);
    els.docChunks.textContent = fmtInt(state.chunks.length);
    if (d.empty_pages && d.empty_pages.length) {
      const list = d.empty_pages.length > 8 ? `${d.empty_pages.slice(0, 8).join(", ")}…` : d.empty_pages.join(", ");
      els.docWarning.textContent = `${d.empty_pages.length} page(s) have no extractable text (likely scanned images) and were skipped: ${list}.`;
      els.docWarning.classList.remove("hidden");
    } else {
      els.docWarning.classList.add("hidden");
    }
  }

  // ---------- chunk settings ----------
  function currentSettings() {
    const size = Number(els.sizeNumber.value);
    const overlap = Number(els.overlapNumber.value);
    const c = state.config || { chunk_size: { min: 100, max: 5000 }, chunk_overlap: { min: 0, max: 1000 } };
    let error = null;
    let bad = null;
    if (!Number.isInteger(size) || size < c.chunk_size.min || size > c.chunk_size.max) {
      error = `Chunk size must be a whole number between ${fmtInt(c.chunk_size.min)} and ${fmtInt(c.chunk_size.max)}.`; bad = "size";
    } else if (!Number.isInteger(overlap) || overlap < c.chunk_overlap.min || overlap > c.chunk_overlap.max) {
      error = `Overlap must be a whole number between ${c.chunk_overlap.min} and ${fmtInt(c.chunk_overlap.max)}.`; bad = "overlap";
    } else if (overlap >= size) {
      error = `Overlap (${overlap}) must be smaller than chunk size (${size}).`; bad = "overlap";
    }
    els.sizeNumber.classList.toggle("invalid", bad === "size");
    els.overlapNumber.classList.toggle("invalid", bad === "overlap");
    els.chunkError.textContent = error || "";
    els.chunkError.classList.toggle("hidden", !error);
    return { size, overlap, error };
  }

  const scheduleRechunk = debounce(() => rechunk(), 450);

  function bindPair(range, number) {
    range.addEventListener("input", () => { number.value = range.value; onSettingsChanged(); });
    number.addEventListener("input", () => {
      if (number.value !== "" && Number(number.value) >= Number(range.min) && Number(number.value) <= Number(range.max)) range.value = number.value;
      onSettingsChanged();
    });
  }

  function onSettingsChanged() {
    const s = currentSettings();
    if (s.error || !state.doc) return;
    scheduleRechunk();
  }

  async function rechunk() {
    const s = currentSettings();
    if (s.error || !state.doc) return;
    if (s.size === state.applied.size && s.overlap === state.applied.overlap) return;
    const seq = ++state.rechunkSeq;
    state.busy.rechunk = true;
    updateAskEnabled();
    els.chunkOverlay.classList.remove("hidden");
    setStatus("busy", "Regenerating chunks…");
    try {
      const body = await api(`/api/documents/${state.doc.id}/chunks`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ chunk_size: s.size, chunk_overlap: s.overlap }),
      });
      if (seq !== state.rechunkSeq) return; // a newer request superseded this one
      state.activeCite = null;
      state.open.clear();
      applyChunks(body);
      els.docChunks.textContent = fmtInt(state.chunks.length);
      setStatus("ready", `Ready · ${fmtInt(body.total)} chunks indexed`);
    } catch (e) {
      if (seq !== state.rechunkSeq) return;
      setStatus("error", "Re-chunking failed");
      toast(e.message, "error", "Could not regenerate chunks");
      if (/not found/i.test(e.message)) resetToEmpty();
    } finally {
      if (seq === state.rechunkSeq) {
        state.busy.rechunk = false;
        els.chunkOverlay.classList.add("hidden");
        updateAskEnabled();
        if (state.doc) markStaleAnswers();
      }
    }
  }

  function applyChunks(body) {
    state.chunks = body.chunks;
    state.version = body.version;
    state.applied = { size: body.chunk_size, overlap: body.chunk_overlap };
    state.limit = PAGE;
    els.chunkTotal.textContent = fmtInt(body.total);
    els.chunkSub.textContent = `Chunk size ${fmtInt(body.chunk_size)} · overlap ${fmtInt(body.chunk_overlap)} characters`;
    renderChunks();
  }

  function resetToEmpty() {
    state.doc = null;
    els.workspace.classList.add("hidden");
    els.emptyState.classList.remove("hidden");
    els.docCard.classList.add("hidden");
    updateAskEnabled();
    setStatus("idle", "Waiting for a PDF");
  }

  // ---------- chunk rendering ----------
  function findAll(text, term) {
    const ranges = [];
    if (!term) return ranges;
    const lower = text.toLowerCase();
    const t = term.toLowerCase();
    let i = lower.indexOf(t);
    while (i !== -1) { ranges.push([i, i + t.length, ""]); i = lower.indexOf(t, i + t.length); }
    return ranges;
  }

  function highlight(text, ranges) {
    ranges.sort((a, b) => a[0] - b[0] || (b[2] ? 1 : -1));
    let out = "", pos = 0;
    for (const [s, e, cls] of ranges) {
      if (s < pos) continue; // overlapping range: keep the first
      out += escapeHtml(text.slice(pos, s));
      out += `<mark${cls ? ` class="${cls}"` : ""}>${escapeHtml(text.slice(s, e))}</mark>`;
      pos = e;
    }
    return out + escapeHtml(text.slice(pos));
  }

  function filteredChunks() {
    const term = state.search.trim().toLowerCase();
    if (!term) return state.chunks;
    return state.chunks.filter((c) => c.text.toLowerCase().includes(term));
  }

  function chunkHtml(c) {
    const term = state.search.trim();
    const ranges = findAll(c.text, term);
    if (state.activeCite && state.activeCite.chunkId === c.id) {
      const { start, end } = state.activeCite;
      // the citation mark takes precedence over overlapping search marks
      const cite = [start, end, "cite-mark"];
      const kept = ranges.filter(([s, e]) => e <= start || s >= end);
      ranges.length = 0; ranges.push(cite, ...kept);
    }
    const open = state.open.has(c.id);
    return `<article class="chunk${open ? " open" : ""}" id="chunk-${c.id}" data-id="${c.id}">
      <div class="chunk-head" role="button" tabindex="0" aria-expanded="${open}">
        <span class="chunk-id">Chunk ${c.id}</span>
        <span class="badge badge-page">${fmtPages(c.pages)}</span>
        <span class="badge">${fmtInt(c.char_count)} chars</span>
        <svg class="chev" viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="m6 9 6 6 6-6" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>
      </div>
      <div class="chunk-text">${highlight(c.text, ranges)}</div>
    </article>`;
  }

  function renderChunks() {
    const list = filteredChunks();
    const shown = list.slice(0, state.limit);
    els.chunkList.innerHTML = shown.length
      ? shown.map(chunkHtml).join("")
      : `<div class="no-results">${state.chunks.length ? "No chunks match your search." : "No chunks."}</div>`;
    els.chunkMore.classList.toggle("hidden", list.length <= state.limit);
    if (list.length > state.limit) els.chunkMore.querySelector("button").textContent = `Show more (${fmtInt(list.length - state.limit)} remaining)`;
    els.searchCount.textContent = state.search.trim() ? `${fmtInt(list.length)} of ${fmtInt(state.chunks.length)}` : "";
  }

  function toggleChunk(id, force) {
    const open = force ?? !state.open.has(id);
    open ? state.open.add(id) : state.open.delete(id);
    const el = document.getElementById(`chunk-${id}`);
    if (el) {
      el.classList.toggle("open", open);
      el.querySelector(".chunk-head").setAttribute("aria-expanded", String(open));
    }
  }

  function jumpToChunk(chunkId, quote, answerVersion, mark = true) {
    let chunk = state.chunks.find((c) => c.id === chunkId);
    let start = -1;
    if (chunk && quote) start = chunk.text.indexOf(quote);
    // Chunks may have been regenerated since the answer: locate the quote instead.
    if (answerVersion !== state.version || start === -1) {
      const holder = quote ? state.chunks.find((c) => c.text.includes(quote)) : null;
      if (holder) {
        if (answerVersion !== state.version) toast(`Chunks were regenerated, so this passage is now in chunk ${holder.id}.`, "info");
        chunk = holder; start = holder.text.indexOf(quote);
      } else if (answerVersion !== state.version) {
        toast("Chunks were regenerated and this passage now spans two chunks. Showing the closest chunk.", "warn");
      }
    }
    if (!chunk) { toast("That chunk no longer exists.", "error"); return; }

    state.activeCite = mark && start >= 0 ? { chunkId: chunk.id, start, end: start + quote.length } : null;
    if (state.search && !chunk.text.toLowerCase().includes(state.search.trim().toLowerCase())) {
      state.search = ""; els.chunkSearch.value = "";
    }
    const idx = filteredChunks().findIndex((c) => c.id === chunk.id);
    if (idx >= state.limit) state.limit = Math.ceil((idx + 1) / PAGE) * PAGE;
    state.open.add(chunk.id);
    renderChunks();
    const el = document.getElementById(`chunk-${chunk.id}`);
    if (!el) return;
    el.scrollIntoView({ behavior: "smooth", block: "start" });
    el.classList.add("flash");
    setTimeout(() => el.classList.remove("flash"), 1600);
  }

  // ---------- Q&A ----------
  // The Ask button is usable only when a document is indexed, a question is typed and nothing is in flight.
  function canAsk() {
    return Boolean(state.doc) && !state.busy.ask && !state.busy.rechunk &&
      els.question.value.trim().length > 0;
  }

  function updateAskEnabled() {
    els.askBtn.disabled = !canAsk();
    els.askBtn.querySelector(".spinner").classList.toggle("hidden", !state.busy.ask);
    els.askBtn.querySelector(".btn-label").textContent = state.busy.ask ? "Asking" : "Ask";
  }

  async function ask(question) {
    if (!state.doc || state.busy.ask || state.busy.rechunk) return;
    const empty = els.answers.querySelector(".answers-empty");
    if (empty) empty.remove();

    const card = document.createElement("div");
    card.className = "qa";
    card.innerHTML = `<div class="qa-q"><span class="who">Q</span><span></span></div>
      <div class="qa-body"><div class="qa-loading"><span class="spinner"></span> Retrieving chunks and generating a grounded answer…</div></div>`;
    card.querySelector(".qa-q span:last-child").textContent = question;
    els.answers.prepend(card);
    els.answers.scrollTop = 0;

    state.busy.ask = true;
    updateAskEnabled();
    setStatus("busy", "Answering…");
    try {
      const res = await api(`/api/documents/${state.doc.id}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
      });
      renderAnswer(card, res);
      setStatus("ready", `Ready · ${fmtInt(state.chunks.length)} chunks indexed`);
    } catch (e) {
      card.querySelector(".qa-body").innerHTML = `<div class="qa-error"></div>`;
      card.querySelector(".qa-error").textContent = e.message;
      setStatus("error", "Question failed");
      toast(e.message, "error", "Could not answer");
      if (/not found/i.test(e.message)) resetToEmpty();
    } finally {
      state.busy.ask = false;
      updateAskEnabled();
    }
  }

  function renderAnswer(card, res) {
    card.dataset.version = res.chunk_version;
    const body = card.querySelector(".qa-body");
    const parts = [];
    if (res.status === "answered") {
      parts.push(`<div class="qa-answer"></div>`);
    } else {
      parts.push(`<div class="qa-error"></div>`);
    }
    if (res.reason) parts.push(`<div class="qa-reason"></div>`);
    parts.push(`<div class="qa-stale hidden">Chunk settings changed after this answer. Citations still open the cited passage.</div>`);

    if (res.citations && res.citations.length) {
      parts.push(`<div><div class="sub-title">Sources</div><div class="citations">${res.citations
        .map((c, i) => `<button type="button" class="cite" data-chunk="${c.chunk_id}" data-i="${i}">
            <span class="cite-num">${i + 1}</span>
            <span class="cite-main"><span class="cite-meta">Chunk ${c.chunk_id} · ${fmtPages(c.pages)}</span>
            <span class="cite-quote">“${escapeHtml(c.quote)}”</span></span></button>`)
        .join("")}</div></div>`);
    }
    if (res.retrieved && res.retrieved.length) {
      parts.push(`<details class="retrieved"><summary>Retrieved chunks (${res.retrieved.length}) · threshold ${res.threshold}</summary>
        <div class="ret-list">${res.retrieved
          .map((r) => `<button type="button" class="ret${r.passed ? "" : " below"}" data-chunk="${r.chunk_id}">
              <span class="ret-id">Chunk ${r.chunk_id} <span class="badge badge-page">${fmtPages(r.pages)}</span>
              <span class="ret-tag ${r.passed ? "ok" : "no"}">${r.passed ? "used" : "below threshold"}</span></span>
              <span class="ret-bar"><div style="width:${Math.max(2, Math.min(100, r.score * 100)).toFixed(0)}%"></div></span>
              <span class="ret-score">${r.score.toFixed(3)}</span>
              <span class="ret-text">${escapeHtml(r.text.slice(0, 240))}</span></button>`)
          .join("")}</div></details>`);
    }
    const mode = res.mode.startsWith("llm:") ? res.mode.split(":").slice(1).join(" · ") : "extractive";
    parts.push(`<div class="qa-foot"><span>Mode: ${escapeHtml(mode)}</span><span>${res.elapsed_ms} ms</span></div>`);
    body.innerHTML = parts.join("");

    if (res.status === "answered") body.querySelector(".qa-answer").textContent = res.answer;
    else body.querySelector(".qa-error").textContent = res.answer;
    if (res.reason) body.querySelector(".qa-reason").textContent = res.reason;

    const version = res.chunk_version;
    body.querySelectorAll(".cite").forEach((btn) => {
      const c = res.citations[Number(btn.dataset.i)];
      btn.addEventListener("click", () => jumpToChunk(c.chunk_id, c.quote, version));
    });
    body.querySelectorAll(".ret").forEach((btn) => {
      const r = res.retrieved.find((x) => String(x.chunk_id) === btn.dataset.chunk);
      btn.addEventListener("click", () => jumpToChunk(r.chunk_id, r.text.slice(0, 120), version, false));
    });
  }

  function markStaleAnswers() {
    els.answers.querySelectorAll(".qa").forEach((card) => {
      const stale = card.dataset.version && Number(card.dataset.version) !== state.version;
      const note = card.querySelector(".qa-stale");
      if (note) note.classList.toggle("hidden", !stale);
    });
  }

  // ---------- events ----------
  function bindEvents() {
    els.fileInput.addEventListener("change", () => uploadFile(els.fileInput.files[0]));
    els.emptyUpload.addEventListener("click", () => els.fileInput.click());
    els.dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); els.fileInput.click(); }
    });
    ["dragenter", "dragover"].forEach((t) =>
      document.addEventListener(t, (e) => { e.preventDefault(); els.dropzone.classList.add("dragging"); }));
    ["dragleave", "drop"].forEach((t) =>
      document.addEventListener(t, (e) => {
        e.preventDefault();
        if (t === "dragleave" && e.relatedTarget) return;
        els.dropzone.classList.remove("dragging");
      }));
    document.addEventListener("drop", (e) => {
      const files = e.dataTransfer && e.dataTransfer.files;
      if (!files || !files.length) return;
      if (files.length > 1) toast("Only one PDF at a time. Using the first file.", "warn");
      uploadFile(files[0]);
    });

    bindPair(els.sizeRange, els.sizeNumber);
    bindPair(els.overlapRange, els.overlapNumber);
    els.resetChunking.addEventListener("click", () => {
      const c = state.config;
      els.sizeRange.value = els.sizeNumber.value = c ? c.chunk_size.default : 1000;
      els.overlapRange.value = els.overlapNumber.value = c ? c.chunk_overlap.default : 200;
      onSettingsChanged();
    });

    els.chunkSearch.addEventListener("input", debounce(() => {
      state.search = els.chunkSearch.value;
      state.limit = PAGE;
      renderChunks();
    }, 150));
    els.chunkList.addEventListener("click", (e) => {
      const head = e.target.closest(".chunk-head");
      if (head) toggleChunk(Number(head.parentElement.dataset.id));
    });
    els.chunkList.addEventListener("keydown", (e) => {
      const head = e.target.closest(".chunk-head");
      if (head && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); toggleChunk(Number(head.parentElement.dataset.id)); }
    });
    els.chunkMore.querySelector("button").addEventListener("click", () => { state.limit += PAGE; renderChunks(); });
    els.expandAll.addEventListener("click", () => { filteredChunks().forEach((c) => state.open.add(c.id)); renderChunks(); });
    els.collapseAll.addEventListener("click", () => { state.open.clear(); renderChunks(); });

    els.askForm.addEventListener("submit", (e) => {
      e.preventDefault();
      const q = els.question.value.trim();
      if (!q) { toast("Type a question first.", "warn"); els.question.focus(); return; }
      if (!canAsk()) return; // busy or no document: keep the typed question
      els.question.value = "";
      ask(q);
      updateAskEnabled();
    });
    els.question.addEventListener("input", updateAskEnabled);
    els.question.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); els.askForm.requestSubmit(); }
    });
  }

  bindEvents();
  updateAskEnabled();
  loadConfig();
})();
