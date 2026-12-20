/* Local LLM Studio — interface logic.
   Vanilla JS, no build step. Every number shown comes from the API. */

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const AGENT_NAME = "Hannah";

function assistantLabel(m) {
  const variant = m.variant || state.variant || "chat";
  const baseTools = state.health && state.health.variants
    && state.health.variants.base_tools;
  const mode = variant === "finetuned" || (variant === "base" && baseTools)
    ? "store" : "general";
  return `${AGENT_NAME} · ${mode}`;
}

const state = {
  view: "chat",
  temperature: 0.35,
  maxTokens: 4096,
  loaded: false,
  model: null,
  health: null,
  streaming: null,
  // Each variant keeps its own thread. Finetuned is the store chat; Base is
  // the general chat.
  variant: "finetuned",
  messages: [],                       // alias for chats[variant]
  chats: { base: [], finetuned: [] }, // one conversation per model
  playground: [
    { name: "Greedy", temperature: 0.0, top_p: null, top_k: null, max_tokens: 32, rep: 1.0 },
    { name: "Warm",   temperature: 0.7, top_p: null, top_k: null, max_tokens: 32, rep: 1.0 },
    { name: "Wide",   temperature: 0.7, top_p: 0.9,  top_k: null, max_tokens: 32, rep: 1.0 },
  ],
  reports: { benchmarks: [], problems: [] },
  system: null,
  responseHistory: [],
};

/* ── conversations ──────────────────────────────────────────
   Base and finetuned are different models, so they keep different
   conversations. Switching variants swaps the visible thread; neither one
   sees the other's turns. */
// History lives in memory only: it survives navigation between screens for the
// whole session, and a reload or restart starts clean. Persisting it meant a
// stale conversation from yesterday reappeared after a restart.

function useChatFor(variant) {
  state.messages = state.chats[variant];
}

// Finetuned is always store chat. Base is general chat unless the server was
// started with the evaluation-only --base-tools switch.
function isStoreMode() {
  if (state.variant === "finetuned") return true;
  return Boolean(
    state.variant === "base"
    && state.health
    && state.health.variants
    && state.health.variants.base_tools
  );
}

async function clearChat() {
  log("info", "chat.clear", { variant: state.variant,
                              messages: state.messages.length,
                              scope: "this conversation" });
  state.chats[state.variant] = [];
  useChatFor(state.variant);
  await renderMessages();
  setResponseMetrics({ ttft: null, tokens: null, tps: null, total: null });
  setGroundedBadge(null);
  const badge = $("#cacheBadge");
  if (badge) badge.hidden = true;
}

/* ── logging ────────────────────────────────────────────────
   Every action writes here: console for devtools, a ring buffer for the
   Logs screen, and /logs for whatever the server recorded. */
const LOG_RING = [];
const LOG_MAX = 800;

function stamp() {
  const d = new Date();
  return d.toTimeString().slice(0, 8) + "." +
    String(d.getMilliseconds()).padStart(3, "0");
}

function log(level, event, fields) {
  const entry = { ts: stamp(), level, event, fields: fields || {}, source: "ui" };
  LOG_RING.push(entry);
  if (LOG_RING.length > LOG_MAX) LOG_RING.shift();
  const text = Object.entries(entry.fields)
    .map(([k, v]) => `${k}=${typeof v === "object" ? JSON.stringify(v) : v}`)
    .join(" ");
  const fn = level === "error" ? console.error
    : level === "warn" ? console.warn : console.debug;
  fn(`[${entry.ts}] ${level.padEnd(5)} ${event} ${text}`);
  if (state.view === "logs") renderLogs();
  return entry;
}

/* ── formatting ─────────────────────────────────────────── */
const round1 = (v) => Math.round(v * 10) / 10;
const round2 = (v) => Math.round(v * 100) / 100;
const ms = (v) => (v == null ? "—" : `${v.toFixed(0)} ms`);
const gb = (v) => (v == null ? "—" : `${v.toFixed(2)} GB`);
const rate = (v) => (v == null ? "—" : `${v.toFixed(1)} tok/s`);
const pct = (v) => (v == null ? "—" : `${(v * 100).toFixed(0)}%`);

const CHART_COLORS = {
  ink: "#0C3038",
  ivory: "#F5F0E3",
  panel: "#FBF7ED",
  saffron: "#E3A233",
  muted: "#6E7D7C",
  line: "#D4C7AF",
  grid: "#E5DBC9",
};

const prefersReducedMotion = () =>
  typeof window.matchMedia === "function" &&
  window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function chartFor(element) {
  if (!element || !window.echarts) return null;
  const existing = window.echarts.getInstanceByDom(element);
  if (existing) return existing;
  if (!element.clientWidth) return null;
  return window.echarts.init(element, null, { renderer: "canvas" });
}

function disposeChart(element) {
  if (!element || !window.echarts) return;
  const existing = window.echarts.getInstanceByDom(element);
  if (existing) existing.dispose();
}

function chartTooltip() {
  return {
    backgroundColor: CHART_COLORS.ink,
    borderWidth: 0,
    padding: [8, 10],
    textStyle: { color: CHART_COLORS.ivory, fontFamily: "General Sans", fontSize: 11 },
    extraCssText: "box-shadow: 0 12px 28px rgba(4,24,29,.22); border-radius: 9px;",
  };
}

async function api(path, options) {
  const method = (options && options.method) || "GET";
  const started = performance.now();
  let res;
  try {
    res = await fetch(path, options);
  } catch (err) {
    log("error", "fetch.failed", { method, path, error: err.message });
    throw err;
  }
  const elapsed = performance.now() - started;
  if (!res.ok) {
    log("error", "fetch.status", { method, path, status: res.status, ms: elapsed.toFixed(0) });
    let detail = res.statusText;
    try { const j = await res.json(); detail = j.detail || JSON.stringify(j); } catch (_) {}
    throw new Error(`${res.status} — ${typeof detail === "string" ? detail : JSON.stringify(detail)}`);
  }
  log("debug", "fetch.ok", { method, path, ms: elapsed.toFixed(0) });
  return res.json();
}

/* ── router ─────────────────────────────────────────────── */
function setView(name) {
  if (!document.getElementById(`view-${name}`)) name = "chat";
  if (state.view !== name) log("info", "view", { from: state.view, to: name });
  state.view = name;
  $$(".view").forEach((v) => (v.hidden = v.id !== `view-${name}`));
  $$(".nav-item").forEach((a) => a.classList.toggle("active", a.dataset.view === name));
  const active = document.getElementById(`view-${name}`);
  if (active && window.anime && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    window.anime.remove(active);
    window.anime({
      targets: active,
      opacity: [0, 1],
      translateY: [8, 0],
      duration: 300,
      easing: "easeOutCubic",
    });
  }
  if (name === "benchmarks") loadBenchmarks();
  if (name === "system") loadSystem();
  if (name === "logs") {
    renderLogs();
    void refreshServerLogs().then(() => renderLogs());
  }
}

window.addEventListener("hashchange", () => setView(location.hash.slice(1) || "chat"));
window.addEventListener("resize", () => {
  if (!window.echarts) return;
  document.querySelectorAll(".chart, #responseSpark").forEach((element) => {
    const chart = window.echarts.getInstanceByDom(element);
    if (chart) chart.resize();
  });
});

/* ── status polling ─────────────────────────────────────── */
async function refreshStatus() {
  let health = null;
  let stats = null;
  try {
    health = await api("/health");
    state.loaded = health.loaded;
    state.model = health.model;
    state.health = health;
    syncVariantUI();
  } catch (err) {
    state.health = null;
    $("#footStats").textContent = "offline";
    syncVariantUI();
    return;
  }
  try {
    stats = await api("/stats");
  } catch (err) {
    log("warn", "stats.poll_failed", { error: err.message });
    stats = { requests: 0, new_tokens: 0, memory: {} };
  }
  updateSidebar(health, stats);
  updateInspector(stats);
  $("#footStats").textContent =
    `${stats.requests ?? 0} req · ${stats.new_tokens ?? 0} tok`;
}

function updateSidebar(health, stats) {
  const dot = $("#modelDot");
  if (dot) dot.className = "dot " + (health.loaded ? "ok" : "warn");
  const modelName = $("#modelName");
  if (modelName) {
    modelName.textContent = health.model || (health.loaded ? "model" : "no model");
  }
  const chip = $("#adapterChip");
  if (chip) {
    chip.hidden = !health.adapter;
    if (health.adapter) chip.textContent = `LoRA: ${health.adapter}`;
  }
  $("#modelMeta").textContent = health.loaded
    ? `loaded · warm · ${gb(stats.memory ? stats.memory.active_gb : null)}`
    : "not loaded · cold";
  $("#footStats").textContent =
    `${stats.requests ?? 0} req · ${stats.new_tokens ?? 0} tok`;
}

function updateInspector(stats) {
  const mem = stats.memory || {};
  $("#sessionMetrics").innerHTML = [
    ["requests", stats.requests ?? 0],
    ["tokens", stats.new_tokens ?? 0],
    ["memory", gb(mem.active_gb)],
    ["peak", gb(mem.peak_gb)],
  ].map(([k, v]) => `<div><span>${k}</span><b class="mono">${v}</b></div>`).join("");

  const used = mem.active_gb || 0;
  const fill = Math.min(100, (used / 36) * 100);
  $("#memoryFill").style.width = `${fill}%`;
  const fill2 = $("#memoryFill2");
  if (fill2) fill2.style.width = `${fill}%`;

  const cache = stats.prefix_cache;
  const block = $("#cacheBlock");
  const showCache = Boolean(cache) && isStoreMode();
  if (block) block.hidden = !showCache;
  const badge = $("#cacheBadge");
  if (badge) badge.hidden = true;
  if (badge && cache && showCache) {
    const saved = cache.tokens_saved || 0;
    badge.hidden = saved <= 0;
    if (saved > 0) badge.textContent = `${saved} tokens reused`;
  }
  if (cache) {
    $("#cacheMetrics").innerHTML = [
      ["hits", cache.hits ?? 0],
      ["misses", cache.misses ?? 0],
      ["reused", `${cache.tokens_saved ?? 0} tok`],
    ].map(([k, v]) => `<div><span>${k}</span><b class="mono">${v}</b></div>`).join("");
  }
}

function syncVariantUI() {
  // Paint the control from state, so the highlight can never disagree with
  // the variant actually being used.
  $$("#variantSwitch button").forEach((button) => {
    const on = button.dataset.variant === state.variant;
    button.classList.toggle("active", on);
    button.setAttribute("aria-pressed", on ? "true" : "false");
  });
  updateVariantNote();
}

function updateVariantNote() {
  const note = $("#variantNote");
  if (!note) return;
  const tuned = $("#variantSwitch button[data-variant=finetuned]");
  const health = state.health || {};
  const configured = health.variants && health.variants.adapter_configured;
  const loaded = health.variants && health.variants.finetuned;
  const baseTools = Boolean(health.variants && health.variants.base_tools);
  const base = $("#variantSwitch button[data-variant=base]");
  if (base) base.textContent = baseTools ? "Base · store (eval)" : "Base · general";

  if (tuned) {
    tuned.disabled = !configured;
    tuned.title = configured
      ? (loaded ? "LoRA adapter loaded" : "loads on first use (~8 s)")
      : "start the server with --adapter to enable";
  }
  if (!state.health || !Object.keys(state.health).length) {
    note.textContent = "checking server…";
  } else if (state.variant === "finetuned") {
    note.textContent = !configured
      ? "no adapter configured"
      : loaded ? "store chat · fine-tuned adapter" : "store chat · loads on first use";
  } else if (baseTools) {
    note.textContent = "store chat · base model + tools (eval only)";
  } else {
    note.textContent = "general chat · base model";
  }
}

function setResponseMetrics({ ttft, tokens, tps, total }) {
  $("#respMetrics").innerHTML = [
    ["TTFT", ttft == null ? "—" : ms(ttft)],
    ["tokens", tokens == null ? "—" : tokens],
    ["tok/s", tps == null ? "—" : tps.toFixed(1)],
    ["total", total == null ? "—" : ms(total)],
  ].map(([k, v]) => `<div><span>${k}</span><b class="mono">${v}</b></div>`).join("");
  if (!Array.isArray(state.responseHistory)) state.responseHistory = [];
  if (ttft == null && tokens == null && tps == null) {
    state.responseHistory = [];
  } else if (tps != null) {
    state.responseHistory.push({
      tps: Number(tps) || 0,
      tokens: Number(tokens) || 0,
      ttft: Number(ttft) || 0,
    });
    state.responseHistory = state.responseHistory.slice(-18);
  }
  renderResponseSpark();
}

function renderResponseSpark() {
  const element = $("#responseSpark");
  if (!element) return;
  const history = state.responseHistory || [];
  if (!history.length) {
    disposeChart(element);
    element.innerHTML = "";
    element.hidden = true;
    return;
  }
  element.hidden = false;
  const chart = chartFor(element);
  if (!chart) return;
  chart.setOption({
    animationDuration: prefersReducedMotion() ? 0 : 320,
    animationDurationUpdate: 220,
    grid: { left: 1, right: 1, top: 5, bottom: 2 },
    xAxis: { type: "category", show: false, data: history.map((_, index) => index + 1) },
    yAxis: { type: "value", show: false, min: 0 },
    tooltip: {
      trigger: "axis",
      backgroundColor: "rgba(6,28,34,.92)",
      borderWidth: 0,
      textStyle: { color: CHART_COLORS.ivory, fontSize: 10, fontFamily: "General Sans" },
      formatter: (params) => {
        const item = history[params[0].dataIndex];
        return `tok/s ${item.tps.toFixed(1)} · ${item.tokens} tok · TTFT ${ms(item.ttft)}`;
      },
    },
    series: [{
      type: "line",
      data: history.map((item) => Number(item.tps.toFixed(2))),
      smooth: 0.35,
      symbol: "circle",
      symbolSize: 3,
      showSymbol: true,
      lineStyle: { color: CHART_COLORS.saffron, width: 1.5 },
      itemStyle: { color: CHART_COLORS.saffron, borderWidth: 0 },
      areaStyle: { color: "rgba(227,162,51,.14)" },
    }],
  }, true);
}

function setGroundedBadge(meta) {
  const host = $("#groundedBadge");
  if (!host) return;
  if (!meta || !meta.grounded) {
    host.hidden = true;
    host.textContent = "";
    return;
  }
  host.hidden = false;
  if (Array.isArray(meta.tools) && meta.tools.length) {
    host.textContent = `store · ${meta.tools.join(", ")}`;
    return;
  }
  if (meta.tool) {
    const chars = meta.context_chars != null ? ` · ${meta.context_chars} chars` : "";
    const via = meta.route_via && meta.route_via !== "regex" ? ` · ${meta.route_via}` : "";
    host.textContent = `store · ${meta.tool}${via}${chars}`;
  } else {
    host.textContent = `store · ${meta.reason || "no tool"}`;
  }
}

/* ── models ─────────────────────────────────────────────── */
async function loadModels() {
  log("info", "models.load");
  try {
    const data = await api("/models");
    const menu = $("#modelMenu");
    menu.innerHTML = data.models.map((m) => `
      <button data-name="${m.name}">
        ${m.name}${m.active ? " ✓" : ""}
        <div class="size">${m.size_gb} GB · ${m.complete ? "complete" : "incomplete"}</div>
      </button>`).join("") || `<button disabled>no models found</button>`;
    menu.querySelectorAll("button[data-name]").forEach((b) => {
      b.onclick = async () => {
        menu.hidden = true;
        log("info", "models.select", { name: b.dataset.name });
        try {
          await api("/select", {
            method: "POST",
            headers: { "content-type": "application/json" },
            body: JSON.stringify({ name: b.dataset.name }),
          });
        } catch (err) {
          log("error", "models.select_failed", { name: b.dataset.name, error: err.message });
        }
        await refreshStatus();
        if (state.view === "system") loadSystem();
      };
    });
    const active = data.models.find((m) => m.active);
    if (active) $("#modelName").textContent = active.name;
  } catch (err) {
    $("#modelMenu").innerHTML = `<button disabled>${err.message}</button>`;
  }
}

/* ── markdown ───────────────────────────────────────────────
   Deliberately small: escape, then fenced code, inline code, bold,
   italic, headings, lists, links, paragraphs. No dependency, because
   this app runs offline and cannot fetch a library from a CDN. */

function renderMarkdown(src) {
  const blocks = [];
  let raw = String(src);

  // A stream can stop mid-fence; close it so a partial block still renders as
  // code instead of leaking backticks into the text.
  if (/^```/m.test(raw) && ((raw.match(/```/g) || []).length % 2) === 1) {
    raw += "\n```";
  }

  // Pull fenced code out first so nothing inside it is treated as markdown.
  let text = raw.replace(/^```(\w*)\n?([\s\S]*?)^```[ \t]*$/gm, (_, lang, body) => {
    const code = body.replace(/\n$/, "");
    blocks.push(
      `<pre><code${lang ? ` class="language-${lang}"` : ""}>${escapeHtml(code)}</code></pre>`);
    return `\u0000CODE${blocks.length - 1}\u0000`;
  });

  const lines = escapeHtml(text).split("\n");
  const out = [];
  let quote = false;
  let i = 0;

  const closeList = () => {};   // lists are rendered as whole blocks
  const closeQuote = () => {
    if (quote) { out.push("</blockquote>"); quote = false; }
  };

  const renderList = (items) => {
    if (!items.length) return "";
    const kind = items[0].kind;
    let html = `<${kind}>`;
    let idx = 0;
    while (idx < items.length) {
      const item = items[idx];
      let end = idx + 1;
      while (end < items.length && items[end].depth > item.depth) end++;
      const children = items.slice(idx + 1, end);
      html += `<li>${inline(item.text)}${children.length ? renderList(children) : ""}</li>`;
      idx = end;
    }
    return html + `</${kind}>`;
  };

  const inline = (t) => t
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/__([^_]+)__/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>")
    .replace(/~~([^~]+)~~/g, "<del>$1</del>")
    .replace(/\$([^$\n]+)\$/g, '<span class="math">$1</span>')
    .replace(/\[([^\]]+)\]\((https?:[^)]+)\)/g,
             '<a href="$2" target="_blank" rel="noopener">$1</a>');

  const splitRow = (line) => {
    let body = line.trim();
    if (body.startsWith("|")) body = body.slice(1);
    if (body.endsWith("|")) body = body.slice(0, -1);
    return body.split("|").map((cell) => cell.trim());
  };

  const isTableSeparator = (line) =>
    /\|/.test(line) && /^[\s|:-]+$/.test(line) && /-/.test(line);

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    // ── fenced code placeholder ──────────────────────────────────────
    if (/^\u0000CODE\d+\u0000$/.test(trimmed)) {
      closeList(); closeQuote();
      out.push(trimmed);
      i++;
      continue;
    }

    // ── table: header, then a separator (blank lines between rows are
    //    common in model output, so they are tolerated inside a table) ──
    if (trimmed.includes("|") && trimmed.replace(/\|/g, "").trim() !== "") {
      let sep = i + 1;
      while (sep < lines.length && lines[sep].trim() === "") sep++;
      if (sep < lines.length && isTableSeparator(lines[sep])) {
        closeList(); closeQuote();
        const head = splitRow(lines[i]);
        const align = splitRow(lines[sep]).map((cell) => {
          const left = cell.startsWith(":");
          const right = cell.endsWith(":");
          if (left && right) return "center";
          if (right) return "right";
          if (left) return "left";
          return "";
        });

        const rows = [];
        let j = sep + 1;
        while (j < lines.length) {
          const cand = lines[j];
          if (cand.trim() === "") { j++; continue; }
          if (!cand.includes("|")) break;
          rows.push(splitRow(cand));
          j++;
        }

        const style = (idx) => (align[idx] ? ` style="text-align:${align[idx]}"` : "");
        let html = "<table><thead><tr>";
        head.forEach((cell, idx) => {
          html += `<th${style(idx)}>${inline(cell)}</th>`;
        });
        html += "</tr></thead><tbody>";
        for (const row of rows) {
          html += "<tr>";
          for (let c = 0; c < head.length; c++) {
            html += `<td${style(c)}>${inline(row[c] || "")}</td>`;
          }
          html += "</tr>";
        }
        html += "</tbody></table>";
        out.push(html);
        i = j;
        continue;
      }
    }

    // ── heading ──────────────────────────────────────────────────────
    const heading = line.match(/^(#{1,4})\s+(.*)$/);
    if (heading) {
      closeList(); closeQuote();
      const level = heading[1].length;
      out.push(`<h${level}>${inline(heading[2])}</h${level}>`);
      i++;
      continue;
    }

    // ── horizontal rule ─────────────────────────────────────────────
    if (/^\s*([-*_])\1{2,}\s*$/.test(line)) {
      closeList(); closeQuote();
      out.push("<hr />");
      i++;
      continue;
    }

    // ── blockquote ──────────────────────────────────────────────────
    if (/^\s*&gt;\s?/.test(line)) {
      closeList();
      if (!quote) { out.push("<blockquote>"); quote = true; }
      out.push(`<p>${inline(line.replace(/^\s*&gt;\s?/, ""))}</p>`);
      i++;
      continue;
    }
    closeQuote();

    // ── lists: collect the whole block, then render recursively ─────
    const bullet = line.match(/^(\s*)[-*+]\s+(.*)$/);
    const ordered = line.match(/^(\s*)\d+[.)]\s+(.*)$/);
    if (bullet || ordered) {
      closeQuote();
      const items = [];
      while (i < lines.length) {
        const b = lines[i].match(/^(\s*)[-*+]\s+(.*)$/);
        const o = lines[i].match(/^(\s*)\d+[.)]\s+(.*)$/);
        if (!b && !o) break;
        const source = b || o;
        items.push({
          kind: b ? "ul" : "ol",
          depth: Math.floor(source[1].length / 2),
          text: source[2],
        });
        i++;
      }
      out.push(renderList(items));
      continue;
    }

    // ── blank ───────────────────────────────────────────────────────
    if (trimmed === "") { i++; continue; }

    // ── paragraph ───────────────────────────────────────────────────
    out.push(`<p>${inline(line)}</p>`);
    i++;
  }

  closeQuote();

  return out.join("").replace(/\u0000CODE(\d+)\u0000/g, (_, idx) => blocks[Number(idx)]);
}

/* ── chat ───────────────────────────────────────────────── */
function nearChatBottom() {
  const box = $("#messages");
  if (!box) return true;
  return box.scrollHeight - box.scrollTop - box.clientHeight < 90;
}

function updateJumpLatest() {
  const button = $("#jumpLatest");
  if (!button) return;
  button.hidden = !state.messages.length || nearChatBottom();
}

async function renderMessages({stickToBottom = true} = {}) {
  const box = $("#messages");
  if (!box) return;

  if (!state.messages.length) {
    // Rebuild the empty state rather than holding a reference to it. Clearing
    // the box deletes the node, and appending a stale (null) reference threw
    // and left a blank pane.
    box.innerHTML = `
      <div class="empty" id="chatEmpty">
        <div class="empty-title">Chat with Hannah — on your machine.</div>
        <div class="empty-sub" id="emptySub">4.5 B parameters, 4-bit, local inference.</div>
        <div class="suggestions" id="suggestions"></div>
      </div>`;
    await renderSuggestions();
    updateJumpLatest();
    return;
  }

  const previousTop = box.scrollTop;
  box.innerHTML = "";
  for (const message of state.messages) {
    try {
      box.appendChild(renderMessage(message));
    } catch (err) {
      log("error", "chat.render_message_failed", { role: message.role, error: err.message });
      const fallback = document.createElement("div");
      fallback.className = "msg";
      fallback.textContent = message.text || "";
      box.appendChild(fallback);
    }
  }
  box.scrollTop = stickToBottom ? box.scrollHeight : previousTop;
  updateJumpLatest();
}

function renderMessage(m) {
  const el = document.createElement("div");
  el.className = "msg";
  if (m.role === "user") {
    el.classList.add("msg-user-turn");
    el.innerHTML = `
      <div class="msg-user">
        <div class="msg-user-role">You</div>
        <div class="msg-user-body"></div>
      </div>`;
    el.querySelector(".msg-user-body").textContent = m.text;
    return el;
  }
  el.classList.add("msg-assistant-turn");
  if (m.streaming) el.classList.add("is-streaming");
  el.innerHTML = `
    <div class="msg-assistant">
      <div class="msg-head">
        <span class="msg-role">${assistantLabel(m)}</span>
        ${m.streaming ? `<span class="typing-dots" aria-label="Hannah is responding"><i></i><i></i><i></i></span>` : ""}
        ${m.streaming ? `<span class="live" data-live>${m.tokens || 0} tok</span>` : ""}
        <button class="copy">copy</button>
      </div>
      <div class="msg-body"></div>
      <div class="msg-foot">${m.foot || ""}</div>
    </div>`;
  const body = el.querySelector(".msg-body");
  body.classList.add("md");
  body.innerHTML = m.streaming
    ? escapeHtml(m.text).replace(/\n/g, "<br />")
    : renderMarkdown(m.text);
  if (m.streaming) {
    const cur = document.createElement("span");
    cur.className = "cursor";
    el.querySelector(".msg-body").appendChild(cur);
  }
  el.querySelector(".copy").onclick = () => {
    navigator.clipboard.writeText(m.text).then(() => {
      const button = el.querySelector(".copy");
      if (button) {
        button.textContent = "copied";
        window.setTimeout(() => { button.textContent = "copy"; }, 1200);
      }
    });
    log("debug", "chat.copy", { chars: m.text.length });
  };
  if (Array.isArray(m.tool_groups) && m.tool_groups.length) {
    const trace = buildToolTrace(m.tool_groups);
    if (trace) el.querySelector(".msg-assistant").insertBefore(
      trace, el.querySelector(".msg-body"));
  }
  if (Array.isArray(m.products) && m.products.length) {
    const cards = buildProductCards(m.products);
    if (cards) {
      el.querySelector(".msg-assistant").insertBefore(
        cards, el.querySelector(".msg-foot"));
    }
  }
  return el;
}

function buildToolTrace(toolGroups) {
  const groups = (toolGroups || []).filter((g) => Array.isArray(g.calls) && g.calls.length);
  if (!groups.length) return null;
  const callCount = groups.reduce((sum, group) => sum + group.calls.length, 0);
  const names = [];
  for (const group of groups) {
    for (const call of group.calls) {
      if (call.name && !names.includes(call.name)) names.push(call.name);
    }
  }
  const details = document.createElement("details");
  details.className = "tool-trace";
  const summary = document.createElement("summary");
  summary.innerHTML = `
    <span class="tool-trace-dot" aria-hidden="true"></span>
    <span class="tool-trace-label">${groups.length} step${groups.length === 1 ? "" : "s"} · ${escapeHtml(names.slice(0, 4).join(", "))}${names.length > 4 ? " …" : ""}</span>
    <span class="tool-trace-count">${callCount} call${callCount === 1 ? "" : "s"}</span>`;
  details.appendChild(summary);
  const body = document.createElement("div");
  body.className = "tool-trace-body";
  groups.forEach((group, groupIndex) => {
    group.calls.forEach((call, callIndex) => {
      const response = (group.responses || [])[callIndex] || {};
      const data = response.response;
      let outcome = "result received";
      if (data == null) outcome = "no match";
      else if (Array.isArray(data)) outcome = `${data.length} record${data.length === 1 ? "" : "s"}`;
      else if (typeof data === "object" && data.error) outcome = String(data.error);
      const args = JSON.stringify(call.arguments || {});
      const step = document.createElement("div");
      step.className = "tool-step";
      step.innerHTML = `
        <span class="tool-step-no">${String(groupIndex + 1).padStart(2, "0")}.${callIndex + 1}</span>
        <span class="tool-step-name">${escapeHtml(call.name || "tool")}</span>
        <code class="tool-step-args">${escapeHtml(args)}</code>
        <span class="tool-step-outcome">${escapeHtml(outcome)}</span>`;
      body.appendChild(step);
    });
  });
  details.appendChild(body);
  return details;
}

const PRODUCT_CACHE = new Map();

function safeImageUrl(value) {
  if (typeof value !== "string") return "";
  const text = value.trim();
  if (!text) return "";
  try {
    const parsed = new URL(text, window.location.origin);
    if (!["http:", "https:"].includes(parsed.protocol)) return "";
    return parsed.href;
  } catch (_) {
    return "";
  }
}

function formatMoney(value) {
  const number = Number(value);
  return Number.isFinite(number) ? `$${number.toFixed(2)}` : "—";
}

function formatDiscount(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "";
  return number.toFixed(2).replace(/\.?0+$/, "");
}

function productPriceInfo(product) {
  const current = Number(product.price);
  const discount = Number(product.discountPercentage || 0);
  const valid = Number.isFinite(current) && current > 0;
  const validDiscount = valid && Number.isFinite(discount) && discount > 0 && discount < 100;
  const original = validDiscount
    ? Math.round((current / (1 - discount / 100)) * 100) / 100
    : null;
  return {
    current: valid ? current : null,
    original,
    discount: validDiscount ? discount : 0,
    savings: original != null ? Math.max(0, original - current) : 0,
  };
}

function starGlyphs(rating) {
  const value = Math.max(0, Math.min(5, Number(rating) || 0));
  const full = Math.floor(value);
  const half = value - full >= 0.5 ? 1 : 0;
  return "★".repeat(full) + (half ? "⯪" : "") + "☆".repeat(Math.max(0, 5 - full - half));
}

function productReviewCount(product) {
  return Array.isArray(product.reviews) ? product.reviews.length : null;
}

function productImageUrls(product) {
  const urls = [];
  const raw = [product.thumbnail, ...(Array.isArray(product.images) ? product.images : [])];
  for (const item of raw) {
    const safe = safeImageUrl(item);
    if (safe && !urls.includes(safe)) urls.push(safe);
  }
  return urls;
}

function productAvailability(product) {
  const text = String(product.availabilityStatus || "").trim();
  const lower = text.toLowerCase();
  if (!text && Number(product.stock) <= 0) return { label: "Out of stock", tone: "out" };
  if (lower.includes("out")) return { label: text || "Out of stock", tone: "out" };
  if (lower.includes("low")) return { label: text || "Low stock", tone: "low" };
  return { label: text || "In stock", tone: "in" };
}

function productPriceInlineHtml(product, {compact = false} = {}) {
  const info = productPriceInfo(product);
  if (info.current == null) return `<span class="product-price-now">—</span>`;
  const old = info.original
    ? `<s class="product-price-was" title="Original price derived from price and discountPercentage">${formatMoney(info.original)}</s>`
    : "";
  const discount = info.discount
    ? `<span class="product-discount">−${formatDiscount(info.discount)}%</span>`
    : "";
  const savings = !compact && info.savings > 0
    ? `<span class="product-savings">save ${formatMoney(info.savings)}</span>`
    : "";
  return `${old}<span class="product-price-now">${formatMoney(info.current)}</span>${discount}${savings}`;
}

function buildProductMedia(product, {large = false, thumbs = false} = {}) {
  const urls = productImageUrls(product);
  const media = document.createElement("div");
  media.className = "product-media" + (large ? " product-media-large" : "");
  media.tabIndex = 0;
  media.setAttribute("role", "group");
  media.setAttribute("aria-label", `Product images for ${product.title || product.name || product.sku || "product"}`);

  if (!urls.length) {
    const empty = document.createElement("div");
    empty.className = "product-media-empty";
    empty.textContent = "No image";
    media.appendChild(empty);
    return media;
  }

  const track = document.createElement("div");
  track.className = "product-media-track";
  urls.forEach((url, index) => {
    const slide = document.createElement("div");
    slide.className = "product-media-slide is-loading";
    const img = document.createElement("img");
    img.addEventListener("load", () => slide.classList.remove("is-loading"));
    img.addEventListener("error", () => {
      slide.classList.remove("is-loading");
      slide.classList.add("is-broken");
    });
    img.alt = product.title || product.name || `${product.sku || "Product"} image ${index + 1}`;
    img.loading = index === 0 ? "eager" : "lazy";
    img.decoding = "async";
    img.referrerPolicy = "no-referrer";
    img.draggable = false;
    img.src = url;
    slide.appendChild(img);
    track.appendChild(slide);
  });
  media.appendChild(track);

  if (urls.length === 1) return media;

  let index = 0;
  const prev = document.createElement("button");
  prev.type = "button";
  prev.className = "carousel-btn carousel-prev";
  prev.setAttribute("aria-label", "Previous image");
  prev.innerHTML = "‹";
  const next = document.createElement("button");
  next.type = "button";
  next.className = "carousel-btn carousel-next";
  next.setAttribute("aria-label", "Next image");
  next.innerHTML = "›";
  const counter = document.createElement("span");
  counter.className = "carousel-count";
  const dots = document.createElement("div");
  dots.className = "carousel-dots";
  urls.forEach((_, dotIndex) => {
    const dot = document.createElement("button");
    dot.type = "button";
    dot.setAttribute("aria-label", `Go to image ${dotIndex + 1}`);
    dot.onclick = (event) => {
      event.stopPropagation();
      show(dotIndex);
    };
    dots.appendChild(dot);
  });
  media.appendChild(prev);
  media.appendChild(next);
  media.appendChild(counter);
  media.appendChild(dots);
  let thumbsWrap = null;
  if (thumbs) {
    thumbsWrap = document.createElement("div");
    thumbsWrap.className = "product-media-thumbs";
    urls.forEach((url, thumbIndex) => {
      const thumb = document.createElement("button");
      thumb.type = "button";
      thumb.setAttribute("aria-label", `Image ${thumbIndex + 1}`);
      const img = document.createElement("img");
      img.src = url;
      img.alt = "";
      img.loading = "lazy";
      img.decoding = "async";
      img.referrerPolicy = "no-referrer";
      thumb.appendChild(img);
      thumb.onclick = (event) => {
        event.stopPropagation();
        show(thumbIndex);
      };
      thumbsWrap.appendChild(thumb);
    });
    media.appendChild(thumbsWrap);
  }

  function show(nextIndex) {
    index = (nextIndex + urls.length) % urls.length;
    track.style.transform = `translate3d(-${index * 100}%, 0, 0)`;
    counter.textContent = `${index + 1} / ${urls.length}`;
    dots.querySelectorAll("button").forEach((dot, dotIndex) => {
      dot.classList.toggle("active", dotIndex === index);
      dot.setAttribute("aria-current", dotIndex === index ? "true" : "false");
    });
    if (thumbsWrap) {
      thumbsWrap.querySelectorAll("button").forEach((thumb, thumbIndex) => {
        thumb.classList.toggle("active", thumbIndex === index);
      });
    }
  }
  prev.onclick = (event) => { event.stopPropagation(); show(index - 1); };
  next.onclick = (event) => { event.stopPropagation(); show(index + 1); };
  media.addEventListener("keydown", (event) => {
    if (event.key === "ArrowLeft") { event.preventDefault(); show(index - 1); }
    if (event.key === "ArrowRight") { event.preventDefault(); show(index + 1); }
  });

  let swipeStart = null;
  media.addEventListener("pointerdown", (event) => {
    if (event.pointerType === "mouse" && event.button !== 0) return;
    swipeStart = event.clientX;
  });
  media.addEventListener("pointercancel", () => { swipeStart = null; });
  media.addEventListener("pointerup", (event) => {
    if (swipeStart == null) return;
    const dx = event.clientX - swipeStart;
    swipeStart = null;
    if (Math.abs(dx) > 36) {
      event.preventDefault();
      show(index + (dx < 0 ? 1 : -1));
      media.dataset.justSwiped = "1";
      window.setTimeout(() => { delete media.dataset.justSwiped; }, 80);
    }
  });
  show(0);
  return media;
}

function productCardHtml(product, single) {
  const esc = escapeHtml;
  const title = product.title || product.name || product.sku || "Product";
  const brand = product.brand || "Unbranded";
  const category = product.category_name || product.category || product.category_slug || "";
  const availability = productAvailability(product);
  const ratingValue = Number(product.rating);
  const reviews = productReviewCount(product);
  const priceHtml = productPriceInlineHtml(product, {compact: !single});
  const ratingHtml = Number.isFinite(ratingValue)
    ? `<span class="rating-stars" aria-label="Rated ${ratingValue.toFixed(2)} out of 5">${starGlyphs(ratingValue)}</span>
       <span class="rating-value">${ratingValue.toFixed(2)}</span>${reviews != null ? `<span class="review-count">(${reviews})</span>` : ""}`
    : "";
  const description = single && product.description
    ? `<p class="product-card-description">${esc(product.description)}</p>`
    : "";
  const tags = single && Array.isArray(product.tags) && product.tags.length
    ? `<div class="product-card-tags">${product.tags.slice(0, 6).map((tag) => `<span>${esc(tag)}</span>`).join("")}</div>`
    : "";
  const extra = single ? `
    <div class="product-card-facts">
      ${product.warrantyInformation ? `<div><span>Warranty</span><b>${esc(product.warrantyInformation)}</b></div>` : ""}
      ${product.shippingInformation ? `<div><span>Shipping</span><b>${esc(product.shippingInformation)}</b></div>` : ""}
      ${product.returnPolicy ? `<div><span>Return</span><b>${esc(product.returnPolicy)}</b></div>` : ""}
      ${product.minimumOrderQuantity != null ? `<div><span>Min. order</span><b>${esc(product.minimumOrderQuantity)}</b></div>` : ""}
    </div>` : "";
  return `
    <div class="product-card-body">
      <div class="product-kicker">${esc([brand, category].filter(Boolean).join(" · "))}</div>
      <div class="product-card-title">${esc(title)}</div>
      <div class="product-price-line">${priceHtml}</div>
      <div class="product-card-meta">${ratingHtml}</div>
      <div class="product-card-badges">
        <span class="product-stock product-stock-${availability.tone}">${esc(availability.label)}</span>
        ${product.stock != null ? `<span class="product-stock-count">${esc(product.stock)} in stock</span>` : ""}
      </div>
      ${description}${tags}${extra}
      <div class="product-card-foot">
        <span class="product-sku">${esc(product.sku || "")}</span>
        <span class="product-view">View details <span aria-hidden="true">↗</span></span>
      </div>
    </div>`;
}

function makeProductCard(product, single) {
  const esc = escapeHtml;
  const sku = String(product.sku || "").trim();
  const title = product.title || product.name || sku || "Product";
  const card = document.createElement("article");
  card.className = "product-card" + (single ? " product-card-featured" : "");
  card.tabIndex = 0;
  card.setAttribute("role", "button");
  card.setAttribute("aria-label", `Open full details for ${title}`);
  card.dataset.sku = sku;

  const media = buildProductMedia(product, {large: single});
  card.appendChild(media);
  const body = document.createElement("div");
  body.innerHTML = productCardHtml(product, single);
  card.appendChild(body.firstElementChild);

  const open = () => { void openProductDialog(sku, product); };
  card.addEventListener("click", (event) => {
    if (card.querySelector("[data-just-swiped]")) return;
    if (event.target.closest(".carousel-btn")) return;
    open();
  });
  card.addEventListener("keydown", (event) => {
    if (event.target.closest(".carousel-btn")) return;
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      open();
    }
  });
  if (window.matchMedia("(pointer: fine)").matches && !prefersReducedMotion()) {
    card.addEventListener("pointermove", (event) => {
      const rect = card.getBoundingClientRect();
      const x = (event.clientX - rect.left) / rect.width - 0.5;
      const y = (event.clientY - rect.top) / rect.height - 0.5;
      card.style.setProperty("--tilt-x", `${(-y * 2.4).toFixed(2)}deg`);
      card.style.setProperty("--tilt-y", `${(x * 2.4).toFixed(2)}deg`);
    });
    card.addEventListener("pointerleave", () => {
      card.style.removeProperty("--tilt-x");
      card.style.removeProperty("--tilt-y");
    });
  }
  return card;
}

function buildProductCards(products) {
  const seen = new Set();
  const unique = [];
  for (const product of products || []) {
    const sku = String(product.sku || "").trim();
    if (!sku || seen.has(sku)) continue;
    seen.add(sku);
    unique.push(product);
  }
  if (!unique.length) return null;
  const wrap = document.createElement("div");
  wrap.className = "product-cards" + (unique.length === 1 ? " product-cards-single" : "");
  wrap.setAttribute("aria-label", "Products from this response");
  for (const product of unique) {
    wrap.appendChild(makeProductCard(product, unique.length === 1));
  }
  return wrap;
}

function fact(label, value) {
  if (value == null || value === "") return "";
  const text = typeof value === "object" ? JSON.stringify(value) : String(value);
  return `<div><span>${escapeHtml(label)}</span><b>${escapeHtml(text)}</b></div>`;
}

function productDetailHtml(product) {
  const esc = escapeHtml;
  const title = product.title || product.name || product.sku || "Product";
  const price = productPriceInfo(product);
  const availability = productAvailability(product);
  const rating = Number(product.rating);
  const categoryName = product.category_name || product.category || "";
  const reviews = Array.isArray(product.reviews) ? product.reviews : [];
  const dimensions = product.dimensions && typeof product.dimensions === "object"
    ? Object.entries(product.dimensions).map(([key, value]) => `${key}: ${value}`).join(" × ")
    : "";
  const priceLine = `${price.original != null ? `<s class="product-detail-was">${formatMoney(price.original)}</s>` : ""}
    <span class="product-detail-now">${formatMoney(price.current)}</span>
    ${price.discount ? `<span class="product-discount">−${formatDiscount(price.discount)}%</span>` : ""}
    ${price.savings ? `<span class="product-savings">save ${formatMoney(price.savings)}</span>` : ""}`;

  const facts = [
    fact("Product ID", product.id),
    fact("SKU", product.sku),
    fact("Brand", product.brand || "Unbranded"),
    fact("Category", categoryName),
    fact("Store category", product.category_slug),
    fact("Rating", Number.isFinite(rating) ? `${rating.toFixed(2)} / 5` : null),
    fact("Stock", product.stock),
    fact("Availability", product.availabilityStatus || product.availability_status),
    fact("Discount", price.discount ? `${formatDiscount(price.discount)}%` : null),
    fact("Minimum order", product.minimumOrderQuantity),
    fact("Weight", product.weight),
    fact("Dimensions", dimensions),
    fact("Warranty", product.warrantyInformation),
    fact("Shipping", product.shippingInformation),
    fact("Return policy", product.returnPolicy),
    fact("Barcode", product.meta && product.meta.barcode),
    fact("Source created", product.meta && product.meta.createdAt),
    fact("Source updated", product.meta && product.meta.updatedAt),
    fact("Stored created", product.created_at),
  ].join("");

  const attributeFacts = product.attributes && typeof product.attributes === "object"
    ? Object.entries(product.attributes).map(([key, value]) => fact(key.replaceAll("_", " "), value)).join("")
    : "";

  const tags = Array.isArray(product.tags) && product.tags.length
    ? `<div class="product-detail-tags">${product.tags.map((tag) => `<span>${esc(tag)}</span>`).join("")}</div>`
    : "";

  const reviewHtml = reviews.length
    ? `<div class="product-detail-section">
        <h3>Reviews <span class="section-count">${reviews.length}</span></h3>
        ${reviews.map((review) => `
          <article class="product-review">
            <div class="product-review-top"><b>${esc(review.rating)}/5</b><span>${esc(review.reviewerName || "")}</span></div>
            <p>${esc(review.comment || "")}</p>
            <div class="product-review-meta">${esc(review.date || "")} · ${esc(review.reviewerEmail || "")}</div>
          </article>`).join("")}
      </div>`
    : `<div class="product-detail-section"><h3>Reviews</h3><div class="product-detail-missing">No reviews in the API record.</div></div>`;

  const qr = product.meta && product.meta.qrCode
    ? `<a class="product-qr-link" href="${esc(safeImageUrl(product.meta.qrCode))}" target="_blank" rel="noreferrer">QR code ↗</a>`
    : "";

  const raw = JSON.stringify(product, null, 2);
  return `
    <div class="product-detail-hero">
      <div class="product-detail-media-slot" id="productDetailMediaSlot"></div>
      <div class="product-detail-head">
        <div class="product-kicker">${esc([product.brand || "Unbranded", categoryName].filter(Boolean).join(" · "))}</div>
        <h2>${esc(title)}</h2>
        <div class="product-detail-price">${priceLine}</div>
        <div class="product-detail-rating">
          <span class="rating-stars">${starGlyphs(rating)}</span>
          <span>${Number.isFinite(rating) ? rating.toFixed(2) : "—"} / 5</span>
          <span class="product-detail-sep">·</span>
          <span>${reviews.length} reviews</span>
        </div>
        <div class="product-detail-badges">
          <span class="product-stock product-stock-${availability.tone}">${esc(availability.label)}</span>
          ${product.stock != null ? `<span class="product-stock-count">${esc(product.stock)} in stock</span>` : ""}
          ${product.minimumOrderQuantity != null ? `<span class="product-stock-count">min. order ${esc(product.minimumOrderQuantity)}</span>` : ""}
        </div>
        ${product.description ? `<p class="product-detail-description">${esc(product.description)}</p>` : ""}
        <div class="product-detail-actions">
          <button class="primary" type="button" data-ask-product>Ask Hannah about this product</button>
          <button class="ghost" type="button" data-copy-sku>Copy SKU</button>
          ${qr}
        </div>
      </div>
    </div>
    ${tags}
    <div class="product-detail-section">
      <h3>Product details</h3>
      <div class="product-detail-facts">${facts}</div>
      ${attributeFacts ? `<h3>Store attributes</h3><div class="product-detail-facts">${attributeFacts}</div>` : ""}
    </div>
    ${reviewHtml}
    <details class="product-raw">
      <summary>All API fields</summary>
      <pre>${esc(raw)}</pre>
    </details>`;
}

async function openProductDialog(sku, seed = null) {
  const dialog = $("#productDialog");
  const body = $("#productDialogBody");
  if (!dialog || !body) return;
  if (!dialog.dataset.wired) {
    dialog.dataset.wired = "1";
    const close = dialog.querySelector(".product-dialog-close");
    if (close) close.onclick = () => dialog.close();
    dialog.addEventListener("click", (event) => {
      if (event.target === dialog) dialog.close();
    });
  }
  if (!dialog.open) dialog.showModal();
  let product = PRODUCT_CACHE.get(sku) || null;
  if (!product && seed && Array.isArray(seed.images)) product = seed;
  if (!product) {
    body.innerHTML = `<div class="product-detail-loading">Loading ${escapeHtml(sku)}…</div>`;
    try {
      product = await api(`/product/${encodeURIComponent(sku)}`);
      PRODUCT_CACHE.set(sku, product);
    } catch (err) {
      body.innerHTML = `<div class="product-detail-error">${escapeHtml(err.message)}</div>`;
      log("error", "chat.product.error", { sku, error: err.message });
      return;
    }
  }
  PRODUCT_CACHE.set(sku, product);
  body.innerHTML = productDetailHtml(product);
  const slot = body.querySelector("#productDetailMediaSlot");
  if (slot) slot.appendChild(buildProductMedia(product, {large: true, thumbs: true}));

  const ask = body.querySelector("[data-ask-product]");
  if (ask) ask.onclick = () => {
    const input = $("#prompt");
    if (!input) return;
    input.value = `Tell me more about ${product.title || product.name || sku} (${sku}).`;
    autoGrow(input);
    const send = $("#sendButton");
    if (send && !state.streaming) send.disabled = false;
    dialog.close();
    input.focus();
  };
  const copy = body.querySelector("[data-copy-sku]");
  if (copy) copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(sku);
      copy.textContent = "Copied";
      window.setTimeout(() => { copy.textContent = "Copy SKU"; }, 1100);
    } catch (_) {}
  };
  log("info", "chat.product.open", { sku });
}

function agentHistory(messages) {
  const out = [];
  for (const message of messages) {
    if (!message || !message.role) continue;
    if (message.role === "user") {
      out.push({ role: "user", content: message.text || "" });
      continue;
    }
    if (message.role !== "assistant") continue;
    if (message.failed) continue;
    if (Array.isArray(message.model_messages) && message.model_messages.length) {
      out.push(...message.model_messages);
    } else if (message.text) {
      out.push({ role: "assistant", content: message.text });
    }
  }
  return out;
}

async function sendMessage() {
  // Sending while a reply is streaming used to swallow the new prompt:
  // it stopped the old stream and returned without sending anything.
  if (state.streaming) {
    log("warn", "send.while_streaming", { action: "stop then send" });
    stopStreaming();
    await new Promise((r) => setTimeout(r, 60));
  }
  const input = $("#prompt");
  const text = input.value.trim();
  if (!text) return;

  input.value = "";
  autoGrow(input);
  log("info", "chat.send", { variant: state.variant, chars: text.length,
                             max_tokens: state.maxTokens,
                             temperature: state.temperature });
  const storeChat = isStoreMode();
  const toolMode = storeChat;
  const priorAgentMessages = toolMode
    ? agentHistory(state.messages)
    : [];
  state.messages.push({ role: "user", text });
  const assistant = { role: "assistant", text: "",
                      foot: toolMode ? "using store tools…" : "",
                      streaming: true,
                      variant: state.variant };
  state.messages.push(assistant);
  try {
    renderMessages();
  } catch (err) {
    log("error", "chat.render_failed", { error: err.message });
  }

  const controller = new AbortController();
  state.streaming = controller;
  $("#sendButton").textContent = "Stop";
  $("#sendButton").disabled = false;

  const started = performance.now();
  let tokens = 0, ttft = null;
  let finished = false;

  // Finalising is driven by the `done` frame, not by the read loop exiting.
  // If the connection lingers open the loop may never resolve, which left the
  // message spinning with a cursor even though the answer was complete.
  const finalize = () => {
    if (finished) return;
    finished = true;
    assistant.streaming = false;
    state.streaming = null;
    if (assistant.paintScheduled) {
      cancelAnimationFrame(assistant.paintScheduled);
      assistant.paintScheduled = 0;
    }
    $("#sendButton").textContent = "Send";
    const box = $("#prompt");
    $("#sendButton").disabled = !(box && box.value.trim());
    if (!assistant.foot) {
      assistant.foot = tokens
        ? `${tokens} tokens · stream ended without a final count`
        : "no tokens received";
    }
    const stick = nearChatBottom();
    try {
      renderMessages({stickToBottom: stick});
    } catch (err) {
      console.error("render failed", err);
      assistant.foot += ` · render error: ${err.message}`;
    }
    refreshStatus();
  };

  try {
    await streamGenerate(
      { prompt: text, max_tokens: state.maxTokens, temperature: state.temperature,
        repetition_penalty: 1.2, variant: state.variant, grounded: storeChat,
        grounded_llm: storeChat,
        tool_mode: toolMode,
        messages: toolMode
          ? [...priorAgentMessages, { role: "user", content: text }]
          : [] },
      (evt, payload) => {
        if (payload.event === "start") {
          setGroundedBadge(payload);
          return;
        }
        if (payload.event === "tool") {
          const names = Array.isArray(payload.tools) ? payload.tools : [];
          if (names.length) {
            assistant.foot = `using ${names.join(", ")}…`;
            const foot = $("#messages").querySelector(".msg:last-child .msg-foot");
            if (foot) foot.textContent = assistant.foot;
          }
          return;
        }
        if (payload.token != null) {
          assistant.text += payload.token;
          tokens += 1;
          if (payload.ttft_ms != null && ttft == null) ttft = payload.ttft_ms;
          const live = $("#messages").querySelector(".msg:last-child [data-live]");
          if (live) live.textContent = `${tokens} tok`;
          const body = $("#messages").querySelector(".msg:last-child .msg-body");
          // Let many SSE tokens land in one frame before repainting Markdown.
          // The final `done` render is always untouched and exact.
          if (body && !assistant.paintScheduled) {
            assistant.paintScheduled = requestAnimationFrame(() => {
              assistant.paintScheduled = 0;
              if (!assistant.streaming) return;
              const currentBody = document.querySelector(".msg:last-child .msg-body");
              if (!currentBody) return;
              currentBody.innerHTML =
                renderMarkdown(assistant.text) + '<span class="cursor"></span>';
              const box = $("#messages");
              if (nearChatBottom()) box.scrollTop = box.scrollHeight;
            });
          }
        }
      },
      (done) => {
        const reportedTokens = Number.isFinite(done.new_tokens) ? done.new_tokens : tokens;
        const elapsed = performance.now() - started;
        const stepMs = done.mean_step_ms ?? 0;
        const tps = done.tokens_per_second ?? (reportedTokens ? reportedTokens / (elapsed / 1000) : 0);
        log("info", "chat.done", { tokens: reportedTokens, ttft_ms: ttft, tps: tps.toFixed(1),
                                   step_ms: stepMs });
        if (Array.isArray(done.messages)) assistant.model_messages = done.messages;
        if (Array.isArray(done.tool_groups)) assistant.tool_groups = done.tool_groups;
        if (Array.isArray(done.products)) assistant.products = done.products;
        if (done.failed) assistant.failed = true;
        const toolNames = Array.isArray(done.tools) ? done.tools : [];
        const toolSuffix = toolNames.length
          ? ` · tools: ${toolNames.join(", ")}`
          : "";
        assistant.foot = `${reportedTokens} tokens · ${ms(ttft)} TTFT · ${tps.toFixed(1)} tok/s · ${ms(stepMs)} / step${toolSuffix}`;
        if (done.failed) assistant.foot = "tool loop failed — see logs/studio.log";
        setResponseMetrics({ ttft, tokens: reportedTokens, tps, total: elapsed });
        if (toolNames.length || (Array.isArray(done.tool_groups) && done.tool_groups.length)) {
          setGroundedBadge({
            grounded: true,
            tool: "agent",
            tools: toolNames,
            route_via: "model",
          });
        }
        finalize();
      },
      controller.signal
    );
  } catch (err) {
    log(err.name === "AbortError" ? "warn" : "error", "chat.error",
        { name: err.name, error: err.message, tokens });
    if (err.name !== "AbortError") {
      assistant.text = assistant.text || "";
      assistant.foot = `error — ${err.message}`;
    } else {
      assistant.foot = `stopped after ${tokens} tokens`;
    }
  } finally {
    finalize();
    document.querySelectorAll(".cursor").forEach((c) => c.remove());
  }
}

function stopStreaming() {
  if (state.streaming) {
    log("warn", "chat.stop", { tokens: state.messages.length });
    state.streaming.abort();
  }
}

async function streamGenerate(body, onToken, onDone, signal) {
  const res = await fetch("/generate/stream", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok || !res.body) throw new Error(`${res.status} ${res.statusText}`);

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  // If no frame arrives for this long, give up rather than leave the message
  // spinning forever. 20 s is far longer than any single decode step.
  let idle = null;
  const armWatchdog = (rejectable) => {
    if (idle) clearTimeout(idle);
    idle = setTimeout(() => rejectable(), 20000);
  };

  while (true) {
    const next = await Promise.race([
      reader.read(),
      new Promise((_, reject) =>
        armWatchdog(() => reject(new Error("stream stalled — no tokens for 20 s")))),
    ]);
    const { value, done } = next;
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let cut;
    while ((cut = buffer.indexOf("\n\n")) >= 0) {
      const frame = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      const line = frame.split("\n").find((l) => l.startsWith("data: "));
      if (!line) continue;
      const payload = line.slice(6);
      if (payload === "[DONE]") return;
      let evt;
      try { evt = JSON.parse(payload); } catch (_) { continue; }
      if (evt.event === "done") onDone(evt);
      else onToken(evt, evt);
    }
  }
  if (idle) clearTimeout(idle);
}

/* ── playground ─────────────────────────────────────────── */
function renderPlayground() {
  const host = $("#pgCards");
  host.innerHTML = "";
  state.playground.forEach((cfg, i) => host.appendChild(playgroundCard(cfg, i)));
}

function playgroundCard(cfg, i) {
  const el = document.createElement("div");
  el.className = "card";
  el.innerHTML = `
    <div class="card-head"><input value="${cfg.name}" /></div>
    <div class="card-controls">
      ${slider("temperature", cfg.temperature, 0, 2, 0.1)}
      ${slider("top_p", cfg.top_p ?? 1, 0, 1, 0.05, cfg.top_p == null)}
      ${slider("max_tokens", cfg.max_tokens, 1, 128, 1)}
      ${slider("rep", cfg.rep, 0.5, 2, 0.05)}
    </div>
    <div class="card-out" data-out>press run</div>
    <div class="card-foot" data-foot></div>
    <div class="card-actions">
      <button class="primary" data-run>Run</button>
      <button class="ghost" data-tops>top-k ${cfg.top_k ?? "off"}</button>
    </div>`;

  el.querySelector(".card-head input").oninput = (e) => {
    cfg.name = e.target.value;
    log("debug", "playground.rename", { index: i, name: cfg.name });
  };
  el.querySelectorAll("input[type=range]").forEach((input) => {
    input.oninput = () => {
      cfg[input.dataset.key] = parseFloat(input.value);
      input.parentElement.querySelector(".val").textContent = fmt(input.dataset.key, input.value);
      log("debug", "playground.control", {
        card: cfg.name, control: input.dataset.key, value: input.value,
      });
    };
  });
  el.querySelector("[data-tops]").onclick = (e) => {
    cfg.top_k = cfg.top_k == null ? 40 : null;
    e.target.textContent = `top-k ${cfg.top_k ?? "off"}`;
    log("info", "playground.topk", { card: cfg.name, top_k: cfg.top_k });
  };
  el.querySelector("[data-run]").onclick = () => runCard(cfg, el);
  return el;
}

function fmt(key, v) {
  const n = parseFloat(v);
  if (key === "max_tokens") return n.toFixed(0);
  return n.toFixed(2);
}

function slider(key, value, min, max, step, off = false) {
  return `<div class="control">
    <label>${key}</label>
    <input type="range" data-key="${key}" min="${min}" max="${max}"
           step="${step}" value="${value}" ${off ? 'data-off="1"' : ""} />
    <span class="val">${key === "max_tokens" ? value.toFixed(0) : value.toFixed(2)}</span>
  </div>`;
}

async function runCard(cfg, el) {
  const prompt = $("#pgPrompt").value.trim();
  if (!prompt) {
    log("warn", "playground.empty_prompt", { card: cfg.name });
    return;
  }
  log("info", "playground.run", {
    card: cfg.name, temperature: cfg.temperature, top_p: cfg.top_p,
    top_k: cfg.top_k, max_tokens: Math.round(cfg.max_tokens), rep: cfg.rep,
    prompt_chars: prompt.length,
  });
  el.classList.add("active");
  el.querySelector("[data-out]").textContent = "…";
  const started = performance.now();

  try {
    const result = await api("/generate", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        prompt,
        variant: state.variant,
        max_tokens: Math.round(cfg.max_tokens),
        temperature: cfg.temperature,
        top_p: cfg.top_p,
        top_k: cfg.top_k,
        repetition_penalty: cfg.rep,
      }),
    });
    log("info", "playground.done", {
      card: cfg.name, tokens: result.new_tokens,
      ttft_ms: round1(result.ttft * 1000), step_ms: round1(result.mean_step_ms),
      tps: round2(result.tokens_per_second),
    });
    el.querySelector("[data-out]").textContent = result.text || "(empty)";
    el.querySelector("[data-foot]").textContent =
      `${result.new_tokens} tokens · ${ms(result.ttft * 1000)} TTFT · ` +
      `${ms(result.mean_step_ms)} / step · ${result.tokens_per_second.toFixed(1)} tok/s`;
  } catch (err) {
    log("error", "playground.error", { card: cfg.name, error: err.message });
    el.querySelector("[data-out]").textContent = `error — ${err.message}`;
    el.querySelector("[data-foot]").textContent = "";
  } finally {
    setTimeout(() => el.classList.remove("active"), 600);
    refreshStatus();
  }
}

async function runAll() {
  log("info", "playground.run_all", { cards: state.playground.length });
  for (const [i, cfg] of state.playground.entries()) {
    const card = $$("#pgCards .card")[i];
    if (!card) {
      log("warn", "playground.card_missing", { index: i, card: cfg.name });
      continue;
    }
    await runCard(cfg, card);
  }
}

/* ── benchmarks ─────────────────────────────────────────── */
async function loadBenchmarks() {
  log("info", "benchmarks.load");
  try {
    const data = await api("/reports");
    state.reports = data;
    const latest = data.benchmarks[0];

    const kpis = [];
    if (latest) {
      kpis.push(["tokens / second", latest.metric_value != null ? latest.metric_value.toFixed(2) : "—"]);
    }
    try {
      const sys = await api("/system");
      if (sys.memory) {
        kpis.push(["resident", gb(sys.memory.active_gb)]);
        kpis.push(["peak", gb(sys.memory.peak_gb)]);
      }
    } catch (_) {}

    $("#benchKpis").innerHTML = kpis
      .map(([k, v]) => `<div class="kpi"><div class="v">${v}</div><div class="k">${k}</div></div>`)
      .join("");

    const tbody = $("#benchTable tbody");
    tbody.innerHTML = data.benchmarks.map((b) => `
      <tr>
        <td class="name">${b.name}</td>
        <td class="mono">${(b.created_at || "").slice(0, 19).replace("T", " ")}</td>
        <td class="mono">${String(b.model || "—").split("/").pop()}</td>
        <td class="r">${b.metric_name}</td>
        <td class="r">${b.metric_value != null ? b.metric_value.toFixed(2) : "—"}</td>
      </tr>`).join("");

    if (!kpis.length) {
      $("#benchKpis").innerHTML =
        `<div class="kpi"><div class="v">—</div><div class="k">no runs recorded</div></div>`;
    }
    $("#benchEmpty").hidden = data.benchmarks.length > 0;
    $("#benchTable").hidden = data.benchmarks.length === 0;

    log("info", "benchmarks.ready", {
      rows: data.benchmarks.length, problems: (data.problems || []).length,
    });
    renderTrend(data.benchmarks);
    $("#benchDetail").hidden = true;

    tbody.querySelectorAll("tr").forEach((tr, i) => {
      tr.style.cursor = "pointer";
      tr.onclick = () => {
        log("info", "benchmarks.open", { name: data.benchmarks[i].name,
                                         source: data.benchmarks[i].source });
        showBenchmark(data.benchmarks[i]);
      };
    });
  } catch (err) {
    log("error", "benchmarks.error", { error: err.message });
    $("#benchEmpty").hidden = false;
    $("#benchEmpty").textContent = `could not load reports — ${err.message}`;
  }
}

function renderTrend(benchmarks) {
  const box = $("#benchTrend");
  const canvas = $("#trendChart");
  const note = $("#trendNote");
  const series = benchmarks
    .filter((b) => b.metric_value != null)
    .slice()
    .reverse();

  if (series.length < 2) {
    box.hidden = false;
    disposeChart(canvas);
    canvas.innerHTML = series.length
      ? `<div class="chart-empty">One run recorded — a trend needs two.</div>`
      : `<div class="chart-empty">No completed runs yet.</div>`;
    note.textContent = `${series.length} run recorded — a trend needs two.`;
    return;
  }

  const values = series.map((b) => b.metric_value);
  box.hidden = false;
  if (!window.echarts?.getInstanceByDom(canvas)) canvas.innerHTML = "";
  const chart = chartFor(canvas);
  if (!chart) {
    note.textContent = `${series.length} runs · chart library unavailable`;
    return;
  }
  const labels = series.map((b) => b.name?.length > 14 ? `${b.name.slice(0, 13)}…` : b.name || "run");
  chart.setOption({
    animationDuration: prefersReducedMotion() ? 0 : 650,
    animationDurationUpdate: 420,
    animationEasing: "cubicOut",
    aria: { enabled: true, label: { description: "Benchmark metric trend over time." } },
    grid: { left: 8, right: 30, top: 12, bottom: 24, containLabel: true },
    tooltip: { ...chartTooltip(), trigger: "axis" },
    xAxis: {
      type: "category",
      boundaryGap: false,
      data: labels,
      axisLine: { lineStyle: { color: CHART_COLORS.line } },
      axisTick: { show: false },
      axisLabel: { color: CHART_COLORS.muted, fontSize: 10, hideOverlap: true },
    },
    yAxis: {
      type: "value",
      scale: true,
      splitLine: { lineStyle: { color: CHART_COLORS.grid } },
      axisLabel: { color: CHART_COLORS.muted, fontSize: 10 },
    },
    series: [{
      name: series[0].metric_name || "metric",
      type: "line",
      data: values,
      smooth: 0.35,
      symbol: "circle",
      symbolSize: 6,
      showSymbol: false,
      lineStyle: { color: CHART_COLORS.ink, width: 2 },
      itemStyle: { color: CHART_COLORS.saffron, borderColor: CHART_COLORS.panel, borderWidth: 2 },
      areaStyle: { color: "rgba(227, 162, 51, .14)" },
    }],
  }, true);

  const delta = values[values.length - 1] - values[values.length - 2];
  const pctChange = values[values.length - 2]
    ? (delta / values[values.length - 2]) * 100 : 0;
  const min = Math.min(...values), max = Math.max(...values);
  note.textContent =
    `${series.length} runs · ${min.toFixed(2)}–${max.toFixed(2)} · ` +
    `${pctChange >= 0 ? "+" : ""}${pctChange.toFixed(1)}% vs previous`;
}

async function showBenchmark(entry) {
  const detail = $("#benchDetail");
  disposeChart($("#benchDetailChart"));
  detail.hidden = false;
  detail.innerHTML = `<h2>${entry.name}</h2><div class="empty-inline">loading…</div>`;
  try {
    log("info", "benchmarks.detail", { source: entry.source });
    const report = await api(`/reports/benchmark/${encodeURIComponent(entry.source)}`);
    const metrics = report.metrics || {};
    const config = report.config || {};
    const rows = Object.entries(metrics).map(([name, s]) => `
      <tr>
        <td class="name">${name}</td>
        <td class="r">${s.n ?? "—"}</td>
        <td class="r">${s.p50 != null ? s.p50.toFixed(4) : "—"}</td>
        <td class="r">${s.p95 != null ? s.p95.toFixed(4) : "—"}</td>
        <td class="r">${s.mean != null ? s.mean.toFixed(4) : "—"}</td>
        <td class="r">${s.unit || ""}</td>
      </tr>`).join("");

    detail.innerHTML = `
      <h2>${entry.name}</h2>
      <div class="kv wide" style="margin-bottom:12px">
        <div><span>created</span><b class="mono">${(report.created_at || "").slice(0, 19)}</b></div>
        <div><span>requests</span><b class="mono">${config.requests ?? "—"}</b></div>
        <div><span>tokens / request</span><b class="mono">${config.max_tokens ?? "—"}</b></div>
        <div><span>prompt tokens</span><b class="mono">${config.prompt_tokens ?? "—"}</b></div>
        <div><span>throughput</span><b class="mono">${config.tokens_per_second ?? "—"} tok/s</b></div>
      </div>
      <div class="table-wrap">
        <table class="data">
          <thead><tr><th>metric</th><th class="r">n</th><th class="r">p50</th>
            <th class="r">p95</th><th class="r">mean</th><th class="r">unit</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
      <div class="panel">
        <h2>Latency · p50</h2>
        <div class="chart chart-benchdetail" id="benchDetailChart"></div>
      </div>`;
    renderBenchmarkDetailChart(metrics, detail);
  } catch (err) {
    detail.innerHTML = `<div class="empty-inline">${err.message}</div>`;
  }
}

function renderBenchmarkDetailChart(metrics, root) {
  const element = root.querySelector("#benchDetailChart");
  if (!element) return;
  const entries = Object.entries(metrics).filter(([, row]) =>
    row && row.p50 != null && String(row.unit || "").toLowerCase() === "s");
  if (!entries.length) {
    element.innerHTML = `<div class="chart-empty">No latency metrics in this run.</div>`;
    return;
  }
  const chart = chartFor(element);
  if (!chart) return;
  chart.setOption({
    animationDuration: prefersReducedMotion() ? 0 : 600,
    aria: { enabled: true, label: { description: "p50 latency by metric for this benchmark." } },
    grid: { left: 8, right: 26, top: 10, bottom: 8, containLabel: true },
    tooltip: {
      ...chartTooltip(),
      trigger: "axis",
      axisPointer: { type: "shadow" },
      formatter: (params) => {
        const [name, row] = entries[params[0].dataIndex];
        return `<b>${escapeHtml(name)}</b><br />p50 ${Number(row.p50).toFixed(3)} s · p95 ${Number(row.p95 || 0).toFixed(3)} s`;
      },
    },
    xAxis: {
      type: "value",
      axisLabel: { color: CHART_COLORS.muted, fontSize: 10, formatter: (v) => `${v}s` },
      splitLine: { lineStyle: { color: CHART_COLORS.grid } },
    },
    yAxis: {
      type: "category",
      inverse: true,
      data: entries.map(([name]) => name),
      axisLine: { show: false },
      axisTick: { show: false },
      axisLabel: { color: CHART_COLORS.ink, fontSize: 11 },
    },
    series: [{
      type: "bar",
      data: entries.map(([, row]) => row.p50),
      barWidth: "40%",
      itemStyle: { color: CHART_COLORS.ink, borderRadius: [0, 6, 6, 0] },
    }],
  }, true);
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

/* ── system ─────────────────────────────────────────────── */
async function loadSystem() {
  log("info", "system.load");
  try {
    const [health, system] = await Promise.all([api("/health"), api("/system")]);
    state.system = system;

    const strip = $("#healthStrip");
    strip.className = "health-strip " + (health.loaded ? "ok" : "cold");
    strip.textContent = health.loaded
      ? `● ready · ${health.model} · /health ok`
      : "● cold · model not loaded";

    if (!system.spec) {
      $("#specMetrics").innerHTML = `<div><span>status</span><b>not loaded</b></div>`;
      $("#runtimeMetrics").innerHTML = "";
      $("#capacityTable tbody").innerHTML = "";
      const emptyChart = $("#capacityChart");
      if (emptyChart) {
        disposeChart(emptyChart);
        emptyChart.hidden = true;
      }
      return;
    }

    const s = system.spec;
    $("#specMetrics").innerHTML = [
      ["architecture", s.architecture],
      ["parameters", `${(s.total_params / 1e9).toFixed(2)} B`],
      ["quantization", `${s.quantization_bits}-bit`],
      ["context window", s.context_length.toLocaleString()],
      ["layers", s.layers],
      ["hidden", s.hidden],
      ["heads / kv", `${s.heads} / ${s.kv_heads}`],
      ["head dim", s.head_dim],
      ["vocab", s.vocab.toLocaleString()],
      ["weights", gb(s.weight_bytes / 1e9)],
    ].map(([k, v]) => `<div><span>${k}</span><b class="mono">${v}</b></div>`).join("");

    const m = system.memory || {};
    $("#runtimeMetrics").innerHTML = [
      ["state", "loaded · warm"],
      ["load time", `${system.load_seconds} s`],
      ["active", gb(m.active_gb)],
      ["MLX allocator cache", gb(m.cache_gb)],
      ["peak", gb(m.peak_gb)],
    ].map(([k, v]) => `<div><span>${k}</span><b class="mono">${v}</b></div>`).join("");

    $("#capacityTable tbody").innerHTML = system.capacity.map((row) => `
      <tr>
        <td class="mono">${row.context.toLocaleString()}</td>
        <td class="r">${row.cache_gb.toFixed(2)} GB</td>
        <td class="r">${row.requests}</td>
      </tr>`).join("");
    renderCapacityChart(system.capacity || []);

    const fill = Math.min(100, ((m.active_gb || 0) / 36) * 100);
    const bar = $("#memoryFill2");
    if (bar) bar.style.width = `${fill}%`;
  } catch (err) {
    log("error", "system.error", { error: err.message });
    $("#healthStrip").className = "health-strip cold";
    $("#healthStrip").textContent = `error — ${err.message}`;
  }
}

function renderCapacityChart(rows) {
  const element = $("#capacityChart");
  if (!element) return;
  if (!rows.length) {
    disposeChart(element);
    element.hidden = true;
    return;
  }
  element.hidden = false;
  const chart = chartFor(element);
  if (!chart) return;
  chart.setOption({
    animationDuration: prefersReducedMotion() ? 0 : 600,
    aria: { enabled: true, label: { description: "Concurrent requests supported at each context length." } },
    grid: { left: 8, right: 18, top: 8, bottom: 14, containLabel: true },
    tooltip: {
      ...chartTooltip(),
      trigger: "axis",
      axisPointer: { type: "shadow" },
      formatter: (params) => {
        const row = rows[params[0].dataIndex];
        return `<b>${Number(row.context).toLocaleString()} context</b><br />concurrent: ${row.requests}<br />cache / request: ${Number(row.cache_gb).toFixed(2)} GB`;
      },
    },
    xAxis: {
      type: "category",
      data: rows.map((row) => Number(row.context).toLocaleString()),
      axisLine: { lineStyle: { color: CHART_COLORS.line } },
      axisTick: { show: false },
      axisLabel: { color: CHART_COLORS.muted, fontSize: 10 },
    },
    yAxis: {
      type: "value",
      splitLine: { lineStyle: { color: CHART_COLORS.grid } },
      axisLabel: { color: CHART_COLORS.muted, fontSize: 10 },
    },
    series: [{
      type: "bar",
      name: "concurrent requests",
      data: rows.map((row) => row.requests),
      barWidth: "44%",
      itemStyle: { color: CHART_COLORS.saffron, borderRadius: [6, 6, 0, 0] },
    }],
  }, true);
}

async function toggleLoad() {
  const note = $("#lifecycleNote");
  log("info", "system.lifecycle", { action: state.loaded ? "unload" : "load" });
  try {
    if (state.loaded) {
      note.textContent = "unloading…";
      await api("/unload", { method: "POST" });
    } else {
      note.textContent = "loading (about 4 s)…";
      const res = await api("/load", { method: "POST" });
      note.textContent = `loaded in ${res.seconds} s`;
    }
    await refreshStatus();
    await loadSystem();
  } catch (err) {
    log("error", "system.lifecycle_error", { error: err.message });
    note.textContent = `error — ${err.message}`;
  }
}

/* ── logs ───────────────────────────────────────────────── */
let serverLogs = [];

async function refreshServerLogs() {
  try {
    const data = await api("/logs?limit=300");
    serverLogs = (data.entries || []).map((e) => ({
      ts: e.ts, level: e.level, event: e.event,
      fields: Object.fromEntries(
        Object.entries(e).filter(([k]) => !["ts", "level", "event"].includes(k))),
      source: "server",
    }));
    log("debug", "logs.synced", { server: serverLogs.length });
  } catch (err) {
    log("warn", "logs.unavailable", { error: err.message });
  }
}

function renderLogs() {
  const host = $("#logList");
  if (!host) return;
  const level = (document.querySelector("#logFilter button.active") || {}).dataset
    ? document.querySelector("#logFilter button.active").dataset.level : "debug";
  const order = ["debug", "info", "warn", "error"];
  const min = order.indexOf(level);

  const sourceEl = document.querySelector("#logSource button.active");
  const source = sourceEl ? sourceEl.dataset.source : "all";
  const needle = (($("#logSearch") || {}).value || "").toLowerCase();

  const all = [...serverLogs, ...LOG_RING]
    .filter((e) => order.indexOf(e.level) >= min)
    .filter((e) => source === "all" || e.source === source)
    .filter((e) => {
      if (!needle) return true;
      const hay = (e.event + " " + Object.entries(e.fields || {})
        .map(([k, v]) => `${k}=${v}`).join(" ")).toLowerCase();
      return hay.includes(needle);
    })
    .slice(-400);

  $("#logCount").textContent = `${all.length} entries`;
  if (!all.length) {
    host.innerHTML = `<div class="log-empty">nothing logged yet</div>`;
    return;
  }
  host.innerHTML = all.map((e) => {
    const fields = Object.entries(e.fields || {})
      .map(([k, v]) => `${k}=${typeof v === "object" ? JSON.stringify(v) : v}`)
      .join(" ");
    return `<div class="log-row">
      <span class="log-time">${e.ts}</span>
      <span class="log-level ${e.level}">${e.level}</span>
      <span><span class="log-event">${e.source === "ui" ? "" : "srv "}${escapeHtml(e.event)}</span>
        <span class="log-fields">${escapeHtml(fields)}</span></span>
    </div>`;
  }).join("");
  host.scrollTop = host.scrollHeight;
}

/* ── wiring ─────────────────────────────────────────────── */
const BASE_SUGGESTIONS = [
  "Name a colour and say why it is pleasant.",
  "Explain what a queue is in one sentence.",
  "Write a haiku about compilers.",
  "What does 4-bit quantization do to a model?",
];

const GROUNDED_SUGGESTIONS = [
  "Show me the Essence Mascara Lash Princess.",
  "Show full details for BEA-ESS-ESS-001.",
  "Which Android phones do you have under $500 in stock?",
  "Show in-stock laptops under $2000.",
  "My customer id is 3 — list my orders.",
];

async function renderSuggestions() {
  const host = $("#suggestions");
  const emptySub = document.querySelector("#emptySub");
  if (!host) return;
  let items = BASE_SUGGESTIONS;
  let note = "general chat · base model · 4.5 B parameters, 4-bit, local inference.";

  if (isStoreMode()) {
    items = GROUNDED_SUGGESTIONS;
    note = `${AGENT_NAME} · store chat — fine-tuned tool calling`;
  }

  if (emptySub) emptySub.textContent = note;
  host.innerHTML = items.map((s) => `<button>${escapeHtml(s)}</button>`).join("");
  host.querySelectorAll("button").forEach((b) => {
    b.onclick = () => {
      log("info", "chat.suggestion", { text: b.textContent.slice(0, 60) });
      $("#prompt").value = b.textContent;
      autoGrow($("#prompt"));
      const send = $("#sendButton");
      if (send && !state.streaming) send.disabled = false;
      $("#prompt").focus();
    };
  });
}

function relabelTempButton() {
  const b = $("#tempButton");
  if (!b) return;
  b.innerHTML = `temp <span class="mono" id="tempValue">${state.temperature.toFixed(1)}</span>`
    + ` · <span class="mono">${state.maxTokens} tok</span>`;
}

function autoGrow(el) {
  el.style.height = "auto";
  el.style.height = `${Math.min(el.scrollHeight, 140)}px`;
}

window.addEventListener("error", (event) => {
  log("error", "window.error", { message: String(event.message).slice(0, 140) });
});
window.addEventListener("unhandledrejection", (event) => {
  log("error", "window.unhandled", {
    reason: String(event.reason && event.reason.message || event.reason).slice(0, 140),
  });
});

async function bootApp() {
  try {
    renderPlayground();
  } catch (err) {
    log("error", "playground.init_failed", { error: err.message });
  }
  useChatFor(state.variant);
  await renderMessages();
  await refreshStatus();
  setInterval(() => { void refreshStatus(); }, 3000);
}

document.addEventListener("DOMContentLoaded", () => {
  setView(location.hash.slice(1) || "chat");

  $("#sendButton").onclick = sendMessage;
  const input = $("#prompt");
  input.addEventListener("input", () => {
    autoGrow(input);
    const button = $("#sendButton");
    if (button && !state.streaming) button.disabled = !input.value.trim();
  });
  const sendButton = $("#sendButton");
  if (sendButton) sendButton.disabled = true;
  const messageBox = $("#messages");
  if (messageBox) messageBox.addEventListener("scroll", () => updateJumpLatest(), {passive: true});
  const jumpButton = $("#jumpLatest");
  if (jumpButton) jumpButton.onclick = () => {
    const box = $("#messages");
    if (!box) return;
    box.scrollTo({ top: box.scrollHeight, behavior: prefersReducedMotion() ? "auto" : "smooth" });
  };
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMessage(); }
  });

  $("#tempButton").onclick = () => {
    $("#tempPopover").hidden = !$("#tempPopover").hidden;
    log("debug", "chat.controls", { open: !$("#tempPopover").hidden });
  };
  $("#tempSlider").oninput = (e) => {
    state.temperature = parseFloat(e.target.value);
    log("debug", "chat.temperature", { value: state.temperature });
    $("#tempValue").textContent = state.temperature.toFixed(1);
    $("#tempButton").dataset.temp = state.temperature.toFixed(1);
    relabelTempButton();
  };
  const maxSlider = $("#maxTokensSlider");
  if (maxSlider) {
    maxSlider.value = String(state.maxTokens);
    $("#maxTokensValue").textContent = String(state.maxTokens);
    maxSlider.oninput = (e) => {
      state.maxTokens = Number(e.target.value);
      log("debug", "chat.max_tokens", { value: state.maxTokens });
      $("#maxTokensValue").textContent = String(state.maxTokens);
      relabelTempButton();
    };
  }
  relabelTempButton();

  $("#modelButton").onclick = () => {
    const menu = $("#modelMenu");
    menu.hidden = !menu.hidden;
    log("info", "models.menu", { open: !menu.hidden });
    if (!menu.hidden) loadModels();
  };
  document.addEventListener("click", (e) => {
    if (!e.target.closest(".model-picker")) $("#modelMenu").hidden = true;
    if (!e.target.closest(".composer-bar")) $("#tempPopover").hidden = true;
  });

  $$("#variantSwitch button").forEach((b) => {
    b.onclick = async () => {
      const next = b.dataset.variant;
      if (next === state.variant) return;

      // A reply in flight belongs to the OLD conversation. Switching used to
      // leave it writing tokens into whichever thread was now visible.
      if (state.streaming) {
        log("warn", "variant.switch_streaming", { from: state.variant, to: next });
        stopStreaming();
        await new Promise((r) => setTimeout(r, 80));
      }

      const previous = state.variant;
      state.variant = next;
      useChatFor(next);
      log("info", "variant.switch", {
        from: previous, to: next, messages: state.messages.length,
      });

      const box = $("#messages");
      if (box) {
        box.classList.add("switching");
        await new Promise((r) => setTimeout(r, 90));
      }
      await renderMessages();
      if (box) {
        // requestAnimationFrame is browser-only; fall back so this never throws.
        const nextFrame = typeof requestAnimationFrame === "function"
          ? requestAnimationFrame
          : (fn) => setTimeout(fn, 16);
        nextFrame(() => box.classList.remove("switching"));
      }

      setResponseMetrics({ ttft: null, tokens: null, tps: null, total: null });
      setGroundedBadge(null);
      await refreshStatus();
    };
  });

  const clearButton = $("#clearChat");
  if (clearButton) clearButton.onclick = clearChat;

  const pgRunAll = $("#pgRunAll");
  if (pgRunAll) pgRunAll.onclick = runAll;

  $$("#logSource button").forEach((b) => {
    b.onclick = () => {
      $$("#logSource button").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      renderLogs();
    };
  });
  const search = $("#logSearch");
  if (search) search.oninput = () => renderLogs();

  $$("#logFilter button").forEach((b) => {
    b.onclick = () => {
      $$("#logFilter button").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      renderLogs();
    };
  });
  const logRefresh = $("#logRefresh");
  if (logRefresh) {
    logRefresh.onclick = async () => {
      log("info", "logs.refresh");
      await refreshServerLogs();
      renderLogs();
    };
  }
  const logClear = $("#logClear");
  if (logClear) logClear.onclick = () => { LOG_RING.length = 0; renderLogs(); };

  const loadButton = $("#loadButton");
  if (loadButton) loadButton.onclick = toggleLoad;
  const unloadButton = $("#unloadButton");
  if (unloadButton) unloadButton.onclick = toggleLoad;
  const powerButton = $("#powerButton");
  if (powerButton) powerButton.onclick = toggleLoad;

  log("info", "app.start", {
    variant: state.variant,
    history: "fresh session",
    base_messages: state.chats.base.length,
    finetuned_messages: state.chats.finetuned.length,
  });
  void bootApp();
});
