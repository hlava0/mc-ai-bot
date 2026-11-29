(() => {
  "use strict";

  const MAX_HISTORY_FRAMES = 180;
  const MAX_LOG_ENTRIES = 200;

  const state = {
    bots: [],
    selectedBotId: null,
    activeTab: "telemetry",
    telemetryHistory: new Map(), // bot_id -> TelemetryFrame[]
    decisionLogs: new Map(),     // bot_id -> TelemetryFrame[]
    trainingProgress: new Map(), // bot_id -> TrainingProgress
    checkpointsByBot: new Map(), // bot_id -> { active_checkpoint, checkpoints }
    rulesByBot: new Map(),       // bot_id -> TacticalRuleSet
    mindsByBot: new Map(),       // bot_id -> BotMind
    knowledgeDocs: [],
    ws: null,
    wsReconnectDelay: 1000,
    wsTimer: null,
    chartRafPending: false,
  };

  // ---------- Utilities ----------

  function $(id) {
    return document.getElementById(id);
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatRuleset(ruleset) {
    return ruleset === "era1_8" ? "1.8" : ruleset === "era1_9_plus" ? "1.9+" : String(ruleset || "--");
  }

  function formatBytes(bytes) {
    const n = Number(bytes);
    if (!Number.isFinite(n) || n < 0) return "--";
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
    return `${(n / (1024 * 1024)).toFixed(2)} MB`;
  }

  function formatNum(value, decimals = 1, fallback = "--") {
    const n = Number(value);
    return Number.isFinite(n) ? n.toFixed(decimals) : fallback;
  }

  function clamp(val, min, max) {
    return Math.min(max, Math.max(min, val));
  }

  function getSelectedBot() {
    if (!state.selectedBotId) return null;
    return state.bots.find((b) => b.profile.bot_id === state.selectedBotId) || null;
  }

  // ---------- Toast Notifications ----------

  function showToast(type, title, message, durationMs = 4500) {
    const container = $("toast-container");
    if (!container) return;

    const toast = document.createElement("div");
    toast.className = `toast toast-${type}`;
    toast.innerHTML = `
      <div>
        <div class="toast-title">${escapeHtml(title)}</div>
        <div class="toast-body">${escapeHtml(message)}</div>
      </div>
      <button type="button" class="toast-close" aria-label="Dismiss notification">&times;</button>
    `;

    const dismiss = () => {
      if (toast.parentNode) toast.parentNode.removeChild(toast);
    };

    toast.querySelector(".toast-close").addEventListener("click", dismiss);
    container.appendChild(toast);

    while (container.children.length > 6) {
      container.removeChild(container.firstChild);
    }

    if (durationMs > 0) {
      setTimeout(dismiss, durationMs);
    }
  }

  // ---------- API Client ----------

  async function apiFetch(path, options = {}) {
    const init = {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    };

    const res = await fetch(path, init);
    const text = await res.text();
    let data = null;
    if (text) {
      try {
        data = JSON.parse(text);
      } catch {
        data = text;
      }
    }

    if (!res.ok) {
      const errMsg =
        (data && typeof data === "object" && (data.error || data.message)) ||
        (typeof data === "string" && data) ||
        `HTTP ${res.status} ${res.statusText}`;
      throw new Error(errMsg);
    }

    return data;
  }

  // ---------- Data Loaders ----------

  async function loadHealth() {
    try {
      const h = await apiFetch("/api/health");
      $("protocol-version").textContent = `v${h.protocol_version || "1.0.0"}`;
      $("engine-binary-hint").textContent = `Engine: ${h.engine_binary || "ready"}`;
    } catch (err) {
      $("engine-binary-hint").textContent = "Engine: unreachable";
      console.error("Health check failed:", err);
    }
  }

  async function loadBots(preserveSelection = true) {
    const list = await apiFetch("/api/bots");
    state.bots = Array.isArray(list) ? list : [];

    for (const bot of state.bots) {
      if (bot.latest_telemetry) {
        const id = bot.profile.bot_id;
        const hist = state.telemetryHistory.get(id) || [];
        if (hist.length === 0 || hist[hist.length - 1].tick !== bot.latest_telemetry.tick) {
          pushTelemetryPoint(id, bot.latest_telemetry);
        }
      }
    }

    const stillExists =
      preserveSelection &&
      state.selectedBotId &&
      state.bots.some((b) => b.profile.bot_id === state.selectedBotId);

    if (!stillExists) {
      state.selectedBotId = state.bots.length > 0 ? state.bots[0].profile.bot_id : null;
    }

    renderFleetSidebar();
    updateTopBarCounts();

    if (state.selectedBotId) {
      await onBotSelected(state.selectedBotId, false);
    } else {
      renderSelectedBotHeader();
      renderTelemetryView();
      renderRulesVisibility();
      renderTrainingVisibility();
      renderMindVisibility();
    }
  }

  async function selectBot(botId) {
    if (!botId) return;
    state.selectedBotId = botId;
    renderFleetSidebar();
    await onBotSelected(botId, true);
  }

  async function onBotSelected(botId, syncSubForms = true) {
    renderSelectedBotHeader();
    renderRulesVisibility();
    renderTrainingVisibility();
    renderMindVisibility();

    const bot = getSelectedBot();
    if (bot && syncSubForms) {
      populateQuickCommandForms(bot);
    } else if (bot) {
      populateQuickCommandForms(bot);
    }

    await Promise.all([
      loadBotTelemetry(botId),
      loadBotRules(botId),
      loadBotCheckpoints(botId),
      loadBotMind(botId),
      loadBotLlmConfig(botId),
    ]);

    renderTelemetryView();
    renderTrainingProgress();
  }

  async function loadBotTelemetry(botId) {
    try {
      const frames = await apiFetch(`/api/bots/${encodeURIComponent(botId)}/telemetry`);
      if (Array.isArray(frames) && frames.length > 0) {
        const trimmed = frames.slice(-MAX_HISTORY_FRAMES);
        state.telemetryHistory.set(botId, trimmed);
        state.decisionLogs.set(botId, trimmed.slice(-MAX_LOG_ENTRIES));
        const bot = state.bots.find((b) => b.profile.bot_id === botId);
        if (bot) {
          bot.latest_telemetry = trimmed[trimmed.length - 1];
        }
      }
    } catch (err) {
      console.error("Failed to fetch telemetry history:", err);
    }
  }

  async function loadBotRules(botId) {
    try {
      const rules = await apiFetch(`/api/bots/${encodeURIComponent(botId)}/rules`);
      if (rules && typeof rules === "object") {
        state.rulesByBot.set(botId, rules);
        if (botId === state.selectedBotId) {
          renderRulesForm(rules);
        }
      }
    } catch (err) {
      showToast("error", "Rules Load Failed", err.message);
    }
  }

  async function loadBotMind(botId) {
    try {
      const mind = await apiFetch(`/api/bots/${encodeURIComponent(botId)}/mind`);
      if (mind && typeof mind === "object") {
        state.mindsByBot.set(botId, mind);
        if (botId === state.selectedBotId) {
          renderMind(mind);
        }
      }
    } catch (err) {
      showToast("error", "Mind Load Failed", err.message);
    }
  }

  async function loadBotLlmConfig(botId) {
    try {
      const cfg = await apiFetch(`/api/bots/${encodeURIComponent(botId)}/llm`);
      if (cfg && typeof cfg === "object" && botId === state.selectedBotId) {
        if (cfg.provider) $("llm-provider").value = cfg.provider;
        if (cfg.model) $("llm-model").value = cfg.model;
        if (cfg.thinking_level) $("llm-thinking-level").value = cfg.thinking_level;
        $("llm-api-url").value = cfg.api_url || "";
        $("llm-api-key").value = cfg.api_key || "";
      }
    } catch (_) {
      // Ignore if bot-manager lacks persisted llm config yet
    }
  }

  async function loadBotCheckpoints(botId) {
    try {
      const res = await apiFetch(`/api/bots/${encodeURIComponent(botId)}/checkpoints`);
      if (res && typeof res === "object") {
        state.checkpointsByBot.set(botId, res);
        const bot = state.bots.find((b) => b.profile.bot_id === botId);
        if (bot && res.active_checkpoint !== undefined) {
          bot.active_checkpoint = res.active_checkpoint;
        }
        if (botId === state.selectedBotId) {
          renderCheckpointsTable();
        }
      }
    } catch (err) {
      showToast("error", "Checkpoints Load Failed", err.message);
    }
  }

  async function loadKnowledge() {
    try {
      const docs = await apiFetch("/api/knowledge");
      state.knowledgeDocs = Array.isArray(docs) ? docs : [];
      renderKnowledgeTable();
    } catch (err) {
      showToast("error", "Knowledge Load Failed", err.message);
    }
  }

  function pushTelemetryPoint(botId, frame) {
    const hist = state.telemetryHistory.get(botId) || [];
    hist.push(frame);
    if (hist.length > MAX_HISTORY_FRAMES) {
      hist.splice(0, hist.length - MAX_HISTORY_FRAMES);
    }
    state.telemetryHistory.set(botId, hist);

    const logs = state.decisionLogs.get(botId) || [];
    logs.push(frame);
    if (logs.length > MAX_LOG_ENTRIES) {
      logs.splice(0, logs.length - MAX_LOG_ENTRIES);
    }
    state.decisionLogs.set(botId, logs);
  }

  // ---------- WebSocket Stream ----------

  function connectWebSocket() {
    if (state.ws && (state.ws.readyState === WebSocket.OPEN || state.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    setWsBadge("connecting", "WS: CONNECTING");

    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${location.host}/ws/ui`);
    state.ws = ws;

    ws.onopen = () => {
      state.wsReconnectDelay = 1000;
      setWsBadge("connected", "WS: LIVE");
    };

    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        handleWsEvent(msg);
      } catch (err) {
        console.warn("Malformed WS frame:", err);
      }
    };

    ws.onerror = () => {
      setWsBadge("offline", "WS: ERROR");
    };

    ws.onclose = () => {
      setWsBadge("reconnecting", "WS: RECONNECTING");
      if (state.wsTimer) clearTimeout(state.wsTimer);
      state.wsTimer = setTimeout(() => {
        state.wsReconnectDelay = Math.min(state.wsReconnectDelay * 1.6, 10000);
        connectWebSocket();
      }, state.wsReconnectDelay);
    };
  }

  function setWsBadge(mode, label) {
    const dot = $("ws-status-dot");
    const text = $("ws-status-text");
    text.textContent = label;
    dot.className = "pulse-dot " + (
      mode === "connected" ? "dot-emerald" : mode === "offline" ? "dot-rose" : "dot-amber"
    );
  }

  function handleWsEvent(msg) {
    if (!msg || typeof msg !== "object") return;
    const { event, bot_id, data } = msg;
    const bot = state.bots.find((b) => b.profile.bot_id === bot_id);

    switch (event) {
      case "telemetry": {
        if (!data) break;
        if (bot) {
          bot.latest_telemetry = data;
          if (data.state) bot.state = data.state;
          if (data.active_onnx_version) bot.active_checkpoint = data.active_onnx_version;
        }
        pushTelemetryPoint(bot_id, data);
        updateSidebarCardLive(bot_id);
        if (bot_id === state.selectedBotId) {
          renderSelectedBotHeader();
          renderTelemetryKpis(data);
          appendDecisionLogEntry(data);
          scheduleChartDraw();
        }
        break;
      }

      case "state_changed": {
        const nextState = data && typeof data === "object" ? data.state : data;
        if (bot && nextState) {
          bot.state = nextState;
          updateSidebarCardLive(bot_id);
        }
        if (bot_id === state.selectedBotId) {
          renderSelectedBotHeader();
        }
        updateTopBarCounts();
        if (nextState === "error" && data && data.reason) {
          showToast("error", `Bot ${bot ? bot.profile.name : bot_id} Error`, data.reason);
        }
        break;
      }

      case "bot_connected": {
        if (bot) {
          bot.connected = true;
          if (data && typeof data.pid === "number") bot.pid = data.pid;
        }
        updateTopBarCounts();
        renderFleetSidebar();
        showToast("info", "Bot Connected", `${bot ? bot.profile.name : bot_id} joined control plane`);
        break;
      }

      case "bot_disconnected": {
        if (bot) {
          bot.connected = false;
          bot.pid = null;
        }
        updateTopBarCounts();
        renderFleetSidebar();
        showToast("warning", "Bot Disconnected", `${bot ? bot.profile.name : bot_id} disconnected`);
        break;
      }

      case "training_progress": {
        if (!data) break;
        state.trainingProgress.set(bot_id, data);
        if (bot_id === state.selectedBotId) {
          renderTrainingProgress();
        }
        if (data.completed) {
          if (data.error) {
            showToast("error", "RL Training Failed", data.error);
          } else {
            const ver = data.produced_checkpoint ? data.produced_checkpoint.version : "complete";
            showToast(
              "success",
              "RL Training Completed",
              `${String(data.algorithm || "").toUpperCase()} finished · Checkpoint ${ver}`
            );
          }
          if (bot_id === state.selectedBotId) {
            loadBotCheckpoints(bot_id);
          }
          loadBots(true).catch(() => {});
        }
        break;
      }

      case "checkpoint_swapped": {
        if (!data) break;
        if (bot && data.active_version) {
          bot.active_checkpoint = data.active_version;
        }
        if (bot_id === state.selectedBotId) {
          loadBotCheckpoints(bot_id);
          renderSelectedBotHeader();
        }
        showToast(
          "success",
          "Checkpoint Hot-Swapped",
          `${data.previous_version} → ${data.active_version} (${data.swap_latency_us} µs, zero_disconnect=${Boolean(data.zero_disconnect)})`
        );
        break;
      }

      case "chat_reply": {
        if (!data) break;
        if (bot_id === state.selectedBotId) {
          const log = $("chat-reply-log");
          if (log) {
            const empty = log.querySelector(".empty-inline");
            if (empty) empty.remove();
            const row = document.createElement("div");
            row.className = "log-line";
            row.innerHTML = `<span class="badge badge-cyan">${escapeHtml(data.backend || "local-fast")} ${escapeHtml(String(data.latency_ms ?? 0))}ms</span> <strong>${escapeHtml(data.sender || "Owner")}:</strong> ${escapeHtml(data.user_message || "")} → <span class="text-emerald">${escapeHtml(data.bot_reply || "")}</span> <span class="muted">[${escapeHtml(data.directive || "")}]</span>`;
            log.appendChild(row);
            while (log.children.length > 40) log.removeChild(log.firstChild);
            log.scrollTop = log.scrollHeight;
            $("chat-brain-backend").textContent = `${data.backend || "local-fast"} · ${data.latency_ms ?? 0}ms`;
          }
        }
        break;
      }

      case "command_ack": {
        if (!data) break;
        showToast(
          data.ok ? "success" : "error",
          data.ok ? "Command Acknowledged" : "Command Rejected",
          data.message || `Command ${data.command_id || ""}`
        );
        break;
      }

      case "knowledge_updated": {
        loadKnowledge();
        showToast("info", "Knowledge Updated", "Strategy index synchronized");
        break;
      }

      case "mind_updated": {
        if (!data || typeof data !== "object") break;
        state.mindsByBot.set(bot_id, data);
        if (bot_id === state.selectedBotId) {
          renderMind(data);
        }
        break;
      }

      default:
        break;
    }
  }

  // ---------- Rendering: Top Bar & Sidebar ----------

  function updateTopBarCounts() {
    const total = state.bots.length;
    const active = state.bots.filter(
      (b) => b.connected || ["playing", "connecting", "in_lobby", "in_queue", "starting"].includes(b.state)
    ).length;
    $("active-bots-count").textContent = `${active} / ${total} Active`;
  }

  function renderFleetSidebar() {
    const listEl = $("fleet-list");
    if (state.bots.length === 0) {
      listEl.innerHTML = `
        <div class="empty-inline">
          No bot profiles registered.<br>
          Click <strong>+ New Bot Profile</strong> to create one.
        </div>
      `;
      return;
    }

    listEl.innerHTML = state.bots
      .map((bot) => {
        const p = bot.profile;
        const selected = p.bot_id === state.selectedBotId;
        const tel = bot.latest_telemetry;
        const hpStr = tel ? `HP ${formatNum(tel.hp, 1)}` : "HP --";
        const cpsStr = tel ? `CPS ${formatNum(tel.cps, 1)}` : "CPS --";
        const rulesetLabel = formatRuleset(p.combat_ruleset);
        const pidLabel = bot.pid != null ? `PID ${bot.pid}` : p.simulation_mode ? "SIM" : "OFFLINE";

        return `
          <div class="bot-card ${selected ? "selected" : ""}" data-bot-id="${escapeHtml(p.bot_id)}" role="listitem" tabindex="0">
            <div class="bot-card-top">
              <div class="bot-card-name">
                <span class="conn-dot ${bot.connected ? "conn-on" : "conn-off"}" title="${bot.connected ? "Connected" : "Disconnected"}"></span>
                <span>${escapeHtml(p.name)}</span>
              </div>
              <span class="state-pill state-${escapeHtml(bot.state)}" data-role="state-pill">${escapeHtml(bot.state)}</span>
            </div>

            <div class="bot-card-sub mono">
              <span>${escapeHtml(p.auth_username)} · ${escapeHtml(p.server_host)}:${escapeHtml(p.server_port)}</span>
              <span>${escapeHtml(pidLabel)}</span>
            </div>

            <div class="bot-card-badges">
              <span class="mini-badge hp" data-role="hp-badge">${escapeHtml(hpStr)}</span>
              <span class="mini-badge cps" data-role="cps-badge">${escapeHtml(cpsStr)}</span>
              <span class="mini-badge">${escapeHtml(rulesetLabel)}</span>
              <span class="mini-badge">${escapeHtml(p.mc_version)}</span>
            </div>

            <div class="bot-card-actions">
              <button type="button" class="btn btn-secondary btn-xs" data-bot-action="spawn" data-bot-id="${escapeHtml(p.bot_id)}">Spawn</button>
              <button type="button" class="btn btn-emerald btn-xs" data-bot-action="start" data-bot-id="${escapeHtml(p.bot_id)}">Start</button>
              <button type="button" class="btn btn-amber btn-xs" data-bot-action="pause" data-bot-id="${escapeHtml(p.bot_id)}">Pause</button>
              <button type="button" class="btn btn-rose btn-xs" data-bot-action="stop" data-bot-id="${escapeHtml(p.bot_id)}">Stop</button>
              <button type="button" class="btn btn-ghost btn-xs" data-bot-action="delete" data-bot-id="${escapeHtml(p.bot_id)}" title="Delete profile">Del</button>
            </div>
          </div>
        `;
      })
      .join("");
  }

  function updateSidebarCardLive(botId) {
    const bot = state.bots.find((b) => b.profile.bot_id === botId);
    if (!bot) return;
    const card = $("fleet-list").querySelector(`.bot-card[data-bot-id="${CSS.escape(botId)}"]`);
    if (!card) return;

    const pill = card.querySelector('[data-role="state-pill"]');
    if (pill) {
      pill.textContent = bot.state;
      pill.className = `state-pill state-${bot.state}`;
    }
    const tel = bot.latest_telemetry;
    if (tel) {
      const hpBadge = card.querySelector('[data-role="hp-badge"]');
      const cpsBadge = card.querySelector('[data-role="cps-badge"]');
      if (hpBadge) hpBadge.textContent = `HP ${formatNum(tel.hp, 1)}`;
      if (cpsBadge) cpsBadge.textContent = `CPS ${formatNum(tel.cps, 1)}`;
    }
  }

  function renderSelectedBotHeader() {
    const bot = getSelectedBot();
    if (!bot) {
      $("sel-bot-name").textContent = "No Bot Selected";
      $("sel-bot-state").textContent = "IDLE";
      $("sel-bot-state").className = "state-pill state-idle";
      $("sel-bot-ruleset").textContent = "--";
      $("sel-bot-sim").classList.add("hidden");
      $("sel-bot-meta").textContent =
        "Create or select a bot profile from the fleet sidebar to inspect live telemetry and overrides.";
      $("sel-pos").textContent = "0.0, 0.0, 0.0";
      $("sel-angles").textContent = "0.0° / 0.0°";
      $("sel-target-dist").textContent = "--";
      $("sel-replay-size").textContent = "0";
      return;
    }

    const p = bot.profile;
    const tel = bot.latest_telemetry;
    $("sel-bot-name").textContent = p.name;
    $("sel-bot-state").textContent = bot.state;
    $("sel-bot-state").className = `state-pill state-${bot.state}`;
    $("sel-bot-ruleset").textContent = `PvP ${formatRuleset(p.combat_ruleset)}`;
    $("sel-bot-sim").classList.toggle("hidden", !p.simulation_mode);

    const ckpt = (tel && tel.active_onnx_version) || bot.active_checkpoint || p.pinned_checkpoint || "default";
    $("sel-bot-meta").textContent =
      `id:${p.bot_id} · user:${p.auth_username} · server:${p.server_host}:${p.server_port} (${p.mc_version}) · ckpt:${ckpt}`;

    if (tel) {
      const pos = Array.isArray(tel.position) ? tel.position : [0, 0, 0];
      $("sel-pos").textContent = `${formatNum(pos[0], 1)}, ${formatNum(pos[1], 1)}, ${formatNum(pos[2], 1)}`;
      $("sel-angles").textContent = `${formatNum(tel.yaw_deg, 1)}° / ${formatNum(tel.pitch_deg, 1)}°`;
      $("sel-target-dist").textContent =
        tel.target_distance != null ? `${formatNum(tel.target_distance, 2)}m` : "none";
      $("sel-replay-size").textContent = String(tel.replay_buffer_size ?? 0);
    }
  }

  function populateQuickCommandForms(bot) {
    const p = bot.profile;
    $("cmd-sim-mode").checked = Boolean(p.simulation_mode);
    $("join-host").value = p.server_host || "127.0.0.1";
    $("join-port").value = p.server_port || 25565;
    $("join-mc-version").value = p.mc_version || "1.20.4";
    $("join-username").value = p.auth_username || p.name;
    $("join-ruleset").value = p.combat_ruleset || "era1_8";
    if (Array.isArray(p.lobby_macros) && p.lobby_macros.length > 0) {
      $("macro-commands").value = p.lobby_macros.join(", ");
    }
  }

  // ---------- Rendering: Tab 1 (Telemetry & Legitimacy) ----------

  function renderTelemetryView() {
    const bot = getSelectedBot();
    const hasBot = Boolean(bot);
    $("telemetry-no-bot").classList.toggle("hidden", hasBot);
    $("telemetry-content").classList.toggle("hidden", !hasBot);
    if (!bot) return;

    const frames = state.telemetryHistory.get(bot.profile.bot_id) || [];
    const latest = bot.latest_telemetry || frames[frames.length - 1] || null;
    renderTelemetryKpis(latest);
    renderDecisionLogAll(bot.profile.bot_id);
    scheduleChartDraw();
  }

  function renderTelemetryKpis(t) {
    if (!t) {
      $("kpi-hp-text").textContent = "0.0 / 20.0";
      $("kpi-hp-bar").style.width = "0%";
      $("kpi-abs-bar").style.width = "0%";
      $("kpi-abs-text").textContent = "+0.0";
      $("kpi-hunger-text").textContent = "0.0 / 20.0";
      $("kpi-hunger-bar").style.width = "0%";
      $("kpi-cps-value").textContent = "0.0";
      $("kpi-cps-var-badge").textContent = "AWAITING";
      $("kpi-cps-var-badge").className = "badge badge-neutral";
      $("kpi-angvel-value").innerHTML = '0.0 <span class="unit">°/s</span>';
      $("kpi-reaction-value").innerHTML = '0 <span class="unit">ms</span>';
      $("kpi-reaction-badge").textContent = "140–220 ms";
      $("kpi-reaction-badge").className = "badge badge-neutral";
      $("kpi-reaction-marker").style.left = "50%";
      $("kpi-accuracy-value").innerHTML = '0.0<span class="unit">%</span>';
      $("kpi-kd-value").textContent = "0.00";
      $("kpi-kd-sub").textContent = "0K / 0D";
      $("kpi-winrate-value").innerHTML = '0.0<span class="unit">%</span>';
      $("kpi-wl-text").textContent = "0W - 0L";
      $("kpi-onnx-version").textContent = "none";
      $("kpi-onnx-path").textContent = "--";
      $("kpi-ruleset-chip").textContent = "--";
      $("chart-ep-reward").textContent = "0.00";
      $("chart-cum-reward").textContent = "0.00";
      renderLegitimacyShield(null);
      return;
    }

    const hp = clamp(Number(t.hp) || 0, 0, 20);
    const abs = clamp(Number(t.absorption) || 0, 0, 16);
    const totalScale = 36;
    $("kpi-hp-text").textContent = `${hp.toFixed(1)} / 20.0`;
    $("kpi-hp-bar").style.width = `${(hp / totalScale) * 100}%`;
    $("kpi-abs-bar").style.width = `${(abs / totalScale) * 100}%`;
    $("kpi-abs-text").textContent = `+${abs.toFixed(1)}`;

    const hunger = clamp(Number(t.hunger) || 0, 0, 20);
    $("kpi-hunger-text").textContent = `${hunger.toFixed(1)} / 20.0`;
    $("kpi-hunger-bar").style.width = `${(hunger / 20) * 100}%`;
    $("kpi-hunger-status").textContent = hunger >= 7 ? "Sprint-ready (>= 7.0)" : "Low hunger — sprint locked";

    const cps = Number(t.cps) || 0;
    $("kpi-cps-value").textContent = cps.toFixed(1);
    const cpsVarOk = t.legitimacy ? Boolean(t.legitimacy.cps_variance_ok) : true;
    $("kpi-cps-var-badge").textContent = cpsVarOk ? "NATURAL VAR" : "FLAT VAR";
    $("kpi-cps-var-badge").className = `badge ${cpsVarOk ? "badge-emerald" : "badge-amber"}`;

    $("kpi-angvel-value").innerHTML = `${formatNum(t.mean_angular_velocity_deg_s, 1)} <span class="unit">°/s</span>`;

    const reactMs = Number(t.reaction_latency_ms) || 0;
    const inHumanBand = reactMs >= 140 && reactMs <= 220;
    $("kpi-reaction-value").innerHTML = `${Math.round(reactMs)} <span class="unit">ms</span>`;
    $("kpi-reaction-badge").textContent = inHumanBand ? "HUMAN BAND" : reactMs < 140 ? "FAST WARN" : "SLOW";
    $("kpi-reaction-badge").className = `badge ${inHumanBand ? "badge-emerald" : reactMs < 140 ? "badge-rose" : "badge-amber"}`;
    const markerPct = clamp(((reactMs - 50) / 250) * 100, 2, 98);
    $("kpi-reaction-marker").style.left = `${markerPct}%`;

    $("kpi-accuracy-value").innerHTML = `${formatNum(t.hit_accuracy_pct, 1)}<span class="unit">%</span>`;
    $("kpi-kd-value").textContent = formatNum(t.kd_ratio, 2);
    $("kpi-kd-sub").textContent = `${t.kills ?? 0}K / ${t.deaths ?? 0}D`;
    $("kpi-winrate-value").innerHTML = `${formatNum(t.win_rate_pct, 1)}<span class="unit">%</span>`;
    $("kpi-wl-text").textContent = `${t.wins ?? 0}W - ${t.losses ?? 0}L`;

    $("kpi-onnx-version").textContent = t.active_onnx_version || "none";
    $("kpi-onnx-path").textContent = t.active_onnx_path || "--";
    $("kpi-onnx-path").title = t.active_onnx_path || "";
    $("kpi-ruleset-chip").textContent = formatRuleset(t.combat_ruleset);

    $("chart-ep-reward").textContent = formatNum(t.episode_reward, 2);
    $("chart-cum-reward").textContent = formatNum(t.cumulative_reward, 2);

    renderLegitimacyShield(t.legitimacy);
  }

  function renderLegitimacyShield(leg) {
    const shield = $("legitimacy-shield");
    const badge = $("shield-status-badge");
    const chkViol = $("chk-violations");
    const chkFov = $("chk-fov");
    const chkLos = $("chk-los");
    const chkReach = $("chk-reach");

    if (!leg) {
      shield.classList.remove("non-compliant");
      badge.textContent = "COMPLIANT";
      badge.className = "badge badge-emerald";
      $("val-violations").textContent = "0";
      $("val-fov").textContent = "--";
      $("val-los").textContent = "--";
      $("val-reach").textContent = "0.00m";
      chkViol.className = "check-pill";
      chkFov.className = "check-pill";
      chkLos.className = "check-pill";
      chkReach.className = "check-pill";
      return;
    }

    const compliant = Boolean(leg.compliant);
    shield.classList.toggle("non-compliant", !compliant);
    badge.textContent = compliant ? "COMPLIANT" : "VIOLATION FLAGGED";
    badge.className = `badge ${compliant ? "badge-emerald" : "badge-rose"}`;

    const violations = Number(leg.violations_blocked) || 0;
    $("val-violations").textContent = String(violations);
    chkViol.className = `check-pill ${violations === 0 ? "check-ok" : "check-warn"}`;

    const fovOk = Boolean(leg.last_target_in_fov);
    $("val-fov").textContent = fovOk ? "IN FOV" : "OUT OF FOV";
    chkFov.className = `check-pill ${fovOk ? "check-ok" : "check-warn"}`;

    const losOk = Boolean(leg.last_target_has_los);
    $("val-los").textContent = losOk ? "CLEAR LOS" : "OCCLUDED";
    chkLos.className = `check-pill ${losOk ? "check-ok" : "check-warn"}`;

    const reach = Number(leg.last_reach_blocks) || 0;
    const reachOk = reach <= 3.0;
    $("val-reach").textContent = `${reach.toFixed(2)}m`;
    chkReach.className = `check-pill ${reachOk ? "check-ok" : "check-fail"}`;
  }

  function buildDecisionLogHtml(frame) {
    const ruleTags = (frame.active_rule_ids || [])
      .map((r) => `<span class="log-tag">${escapeHtml(r)}</span>`)
      .join("");
    const kbTags = (frame.active_knowledge_doc_ids || [])
      .map((k) => `<span class="log-tag log-tag-kb">${escapeHtml(k)}</span>`)
      .join("");

    return `
      <div class="log-entry">
        <div class="log-entry-head">
          <span class="log-tick">#${escapeHtml(String(frame.tick ?? 0).padStart(5, "0"))}</span>
          <span class="log-tactic">${escapeHtml(frame.active_tactic || "IDLE")}</span>
          ${ruleTags}
          ${kbTags}
        </div>
        <div class="log-rationale">${escapeHtml(frame.decision_rationale || "")}</div>
      </div>
    `;
  }

  function renderDecisionLogAll(botId) {
    const box = $("decision-log");
    const entries = state.decisionLogs.get(botId) || [];
    if (entries.length === 0) {
      box.innerHTML = '<div class="empty-inline">Waiting for telemetry frames...</div>';
      return;
    }
    box.innerHTML = entries.map(buildDecisionLogHtml).join("");
    if ($("log-autoscroll").checked) {
      box.scrollTop = box.scrollHeight;
    }
  }

  function appendDecisionLogEntry(frame) {
    const box = $("decision-log");
    if (box.querySelector(".empty-inline")) {
      box.innerHTML = "";
    }
    const wrapper = document.createElement("div");
    wrapper.innerHTML = buildDecisionLogHtml(frame);
    if (wrapper.firstElementChild) {
      box.appendChild(wrapper.firstElementChild);
    }
    while (box.children.length > MAX_LOG_ENTRIES) {
      box.removeChild(box.firstChild);
    }
    if ($("log-autoscroll").checked) {
      box.scrollTop = box.scrollHeight;
    }
  }

  // ---------- Native Canvas Charts ----------

  function scheduleChartDraw() {
    if (state.chartRafPending) return;
    state.chartRafPending = true;
    requestAnimationFrame(() => {
      state.chartRafPending = false;
      drawCharts();
    });
  }

  function prepareCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 20 || rect.height < 20) return null;
    const dpr = window.devicePixelRatio || 1;
    const width = Math.floor(rect.width);
    const height = Math.floor(rect.height);
    if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
      canvas.width = width * dpr;
      canvas.height = height * dpr;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, width, height };
  }

  function drawEmptyChart(ctx, width, height, text) {
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#697f9a";
    ctx.font = '12px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, width / 2, height / 2);
  }

  function drawCharts() {
    if (state.activeTab !== "telemetry") return;
    const bot = getSelectedBot();
    const frames = bot ? state.telemetryHistory.get(bot.profile.bot_id) || [] : [];
    drawRewardChart($("canvas-reward"), frames);
    drawHpCpsChart($("canvas-hp-cps"), frames);
  }

  function drawRewardChart(canvas, frames) {
    const setup = prepareCanvas(canvas);
    if (!setup) return;
    const { ctx, width, height } = setup;

    if (frames.length < 2) {
      drawEmptyChart(ctx, width, height, "Awaiting >= 2 telemetry frames for reward curve...");
      return;
    }

    ctx.clearRect(0, 0, width, height);
    const pad = { top: 18, right: 16, bottom: 24, left: 46 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const rewards = frames.map((f) => Number(f.episode_reward) || 0);
    let minY = Math.min(...rewards, 0);
    let maxY = Math.max(...rewards, 1);
    if (Math.abs(maxY - minY) < 0.5) {
      minY -= 0.5;
      maxY += 0.5;
    } else {
      const margin = (maxY - minY) * 0.12;
      minY -= margin;
      maxY += margin;
    }

    const toX = (i) => pad.left + (i / (frames.length - 1)) * plotW;
    const toY = (v) => pad.top + ((maxY - v) / (maxY - minY)) * plotH;

    // Gridlines & Y labels
    ctx.strokeStyle = "#1a2638";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#697f9a";
    ctx.font = "10px ui-monospace, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";

    for (let g = 0; g <= 4; g++) {
      const val = minY + ((maxY - minY) * g) / 4;
      const y = toY(val);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(width - pad.right, y);
      ctx.stroke();
      ctx.fillText(val.toFixed(1), pad.left - 6, y);
    }

    // Zero baseline
    if (minY < 0 && maxY > 0) {
      const zy = toY(0);
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = "#334766";
      ctx.beginPath();
      ctx.moveTo(pad.left, zy);
      ctx.lineTo(width - pad.right, zy);
      ctx.stroke();
      ctx.restore();
    }

    // Area fill
    const grad = ctx.createLinearGradient(0, pad.top, 0, height - pad.bottom);
    grad.addColorStop(0, "rgba(16, 185, 129, 0.30)");
    grad.addColorStop(1, "rgba(16, 185, 129, 0.01)");

    ctx.beginPath();
    rewards.forEach((v, i) => {
      const x = toX(i);
      const y = toY(v);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.lineTo(toX(rewards.length - 1), height - pad.bottom);
    ctx.lineTo(toX(0), height - pad.bottom);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    // Line stroke
    ctx.beginPath();
    rewards.forEach((v, i) => {
      const x = toX(i);
      const y = toY(v);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#10b981";
    ctx.lineWidth = 2;
    ctx.stroke();

    // Latest point dot
    const lastX = toX(rewards.length - 1);
    const lastY = toY(rewards[rewards.length - 1]);
    ctx.beginPath();
    ctx.arc(lastX, lastY, 3.5, 0, Math.PI * 2);
    ctx.fillStyle = "#34d399";
    ctx.fill();

    // X axis tick range
    ctx.fillStyle = "#697f9a";
    ctx.textBaseline = "top";
    ctx.textAlign = "left";
    ctx.fillText(`t#${frames[0].tick}`, pad.left, height - 17);
    ctx.textAlign = "right";
    ctx.fillText(`t#${frames[frames.length - 1].tick}`, width - pad.right, height - 17);
  }

  function drawHpCpsChart(canvas, frames) {
    const setup = prepareCanvas(canvas);
    if (!setup) return;
    const { ctx, width, height } = setup;

    if (frames.length < 2) {
      drawEmptyChart(ctx, width, height, "Awaiting >= 2 telemetry frames for HP / CPS...");
      return;
    }

    ctx.clearRect(0, 0, width, height);
    const pad = { top: 18, right: 40, bottom: 24, left: 38 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const toX = (i) => pad.left + (i / (frames.length - 1)) * plotW;
    const toYHp = (v) => pad.top + ((24 - clamp(v, 0, 24)) / 24) * plotH;
    const toYCps = (v) => pad.top + ((20 - clamp(v, 0, 20)) / 20) * plotH;

    // Gridlines + Dual Y labels
    ctx.strokeStyle = "#1a2638";
    ctx.lineWidth = 1;
    ctx.font = "10px ui-monospace, monospace";
    ctx.textBaseline = "middle";

    for (let g = 0; g <= 4; g++) {
      const frac = g / 4;
      const y = pad.top + frac * plotH;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(width - pad.right, y);
      ctx.stroke();

      const hpTick = 24 - frac * 24;
      const cpsTick = 20 - frac * 20;
      ctx.fillStyle = "#34d399";
      ctx.textAlign = "right";
      ctx.fillText(hpTick.toFixed(0), pad.left - 6, y);

      ctx.fillStyle = "#22d3ee";
      ctx.textAlign = "left";
      ctx.fillText(cpsTick.toFixed(0), width - pad.right + 6, y);
    }

    // HP + Absorption dashed amber line
    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    frames.forEach((f, i) => {
      const x = toX(i);
      const y = toYHp((Number(f.hp) || 0) + (Number(f.absorption) || 0));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.restore();

    // HP emerald line
    ctx.beginPath();
    frames.forEach((f, i) => {
      const x = toX(i);
      const y = toYHp(Number(f.hp) || 0);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#10b981";
    ctx.lineWidth = 2;
    ctx.stroke();

    // CPS cyan line
    ctx.beginPath();
    frames.forEach((f, i) => {
      const x = toX(i);
      const y = toYCps(Number(f.cps) || 0);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#06b6d4";
    ctx.lineWidth = 2;
    ctx.stroke();

    // X axis ticks
    ctx.fillStyle = "#697f9a";
    ctx.textBaseline = "top";
    ctx.textAlign = "left";
    ctx.fillText(`t#${frames[0].tick}`, pad.left, height - 17);
    ctx.textAlign = "right";
    ctx.fillText(`t#${frames[frames.length - 1].tick}`, width - pad.right, height - 17);
  }

  // ---------- Rendering: Tab 2 (Knowledge Library) ----------

  function renderKnowledgeTable() {
    const tbody = $("kb-table-body");
    if (state.knowledgeDocs.length === 0) {
      tbody.innerHTML = '<tr><td colspan="5" class="empty-cell">No strategy documents ingested yet.</td></tr>';
      return;
    }

    tbody.innerHTML = state.knowledgeDocs
      .map((doc) => {
        const tagsHtml = (doc.tags || [])
          .map((tag) => `<span class="tag-pill">${escapeHtml(tag)}</span>`)
          .join("");
        const created = doc.created_at_ms
          ? new Date(doc.created_at_ms).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
          : "--";
        return `
          <tr>
            <td>
              <strong>${escapeHtml(doc.title)}</strong>
              <div class="mono muted" style="font-size: 11px;">${escapeHtml(doc.doc_id)} · ${escapeHtml(created)}</div>
            </td>
            <td class="mono">${escapeHtml(doc.chunk_count)}</td>
            <td><div class="tag-list">${tagsHtml || '<span class="muted">--</span>'}</div></td>
            <td style="max-width: 280px;"><div class="truncate muted" title="${escapeHtml(doc.preview || "")}">${escapeHtml(doc.preview || "")}</div></td>
            <td class="text-right">
              <div class="btn-group">
                <button type="button" class="btn btn-cyan btn-xs" data-kb-action="push" data-doc-id="${escapeHtml(doc.doc_id)}">Push Live</button>
                <button type="button" class="btn btn-rose btn-xs" data-kb-action="delete" data-doc-id="${escapeHtml(doc.doc_id)}">Delete</button>
              </div>
            </td>
          </tr>
        `;
      })
      .join("");
  }

  // ---------- Rendering: Tab 3 (Tactical Rules Editor) ----------

  function renderRulesVisibility() {
    const hasBot = Boolean(getSelectedBot());
    $("rules-no-bot").classList.toggle("hidden", hasBot);
    $("form-tactical-rules").classList.toggle("hidden", !hasBot);
  }

  function renderRulesForm(rules) {
    $("rule-ruleset-id").value = rules.ruleset_id || "default_tactical";
    $("rule-notes").value = rules.notes || "";

    const sp = rules.spacing || {};
    $("rule-optimal-engage").value = sp.optimal_engage_blocks ?? 2.8;
    $("rule-disengage").value = sp.disengage_blocks ?? 5.5;
    $("rule-strafe-switch").value = sp.strafe_switch_distance ?? 3.2;
    $("rule-projectile-min").value = sp.projectile_min_blocks ?? 4.5;
    $("rule-crystal-safe").value = sp.crystal_safe_radius_blocks ?? 4.0;

    const hl = rules.healing || {};
    $("rule-gapple-hp").value = hl.gapple_hp_threshold ?? 12.0;
    $("rule-potion-hp").value = hl.splash_potion_hp_threshold ?? 10.0;
    $("rule-retreat-hp").value = hl.retreat_hp_threshold ?? 7.5;
    $("rule-pearl-hp").value = hl.pearl_escape_hp_threshold ?? 5.0;

    const tg = rules.combat_toggles || {};
    $("toggle-w-tap").checked = Boolean(tg.enable_w_tap);
    $("toggle-s-tap").checked = Boolean(tg.enable_s_tap);
    $("toggle-jump-reset").checked = Boolean(tg.enable_jump_reset);
    $("toggle-sprint-crits").checked = Boolean(tg.enable_sprint_crits);
    $("toggle-shield-axe").checked = Boolean(tg.enable_shield_axe_swap);
    $("toggle-rod-combo").checked = Boolean(tg.enable_rod_combo);
    $("toggle-mlg-water").checked = Boolean(tg.enable_mlg_water);
    $("toggle-speed-bridge").checked = Boolean(tg.enable_speed_bridge);
    $("toggle-crystal-safety").checked = Boolean(tg.enable_crystal_safety);

    renderHotbarRows(Array.isArray(rules.hotbar_priorities) ? rules.hotbar_priorities : []);
    renderOpponentRuleRows(Array.isArray(rules.opponent_rules) ? rules.opponent_rules : []);
  }

  function renderHotbarRows(items) {
    const tbody = $("hotbar-rows");
    if (items.length === 0) {
      tbody.innerHTML = '<tr><td colspan="4" class="empty-cell">No hotbar priorities configured. Click "+ Add Slot" or "Preset 1–9".</td></tr>';
      return;
    }
    tbody.innerHTML = items.map((item) => buildHotbarRowHtml(item)).join("");
  }

  function buildHotbarRowHtml(item = { slot: 1, item_kind: "sword", priority: 100 }) {
    const slotNum = clamp(parseInt(item.slot, 10) || 1, 1, 9);
    const options = [1, 2, 3, 4, 5, 6, 7, 8, 9]
      .map((s) => `<option value="${s}" ${s === slotNum ? "selected" : ""}>Slot ${s}</option>`)
      .join("");
    return `
      <tr class="hotbar-row">
        <td><select class="mono" data-field="slot">${options}</select></td>
        <td><input type="text" list="hotbar-item-suggestions" data-field="item_kind" value="${escapeHtml(item.item_kind || "")}" required></td>
        <td><input type="number" class="mono" data-field="priority" value="${escapeHtml(item.priority ?? 10)}" min="0" max="1000" required></td>
        <td class="text-right"><button type="button" class="btn btn-rose btn-xs" data-remove-row="hotbar">&times;</button></td>
      </tr>
    `;
  }

  function renderOpponentRuleRows(rules) {
    const tbody = $("opponent-rows");
    if (rules.length === 0) {
      tbody.innerHTML = '<tr><td colspan="6" class="empty-cell">No opponent-specific overrides. Click "+ Add Rule".</td></tr>';
      return;
    }
    tbody.innerHTML = rules.map((r) => buildOpponentRowHtml(r)).join("");
  }

  function buildOpponentRowHtml(
    rule = { rule_id: "opp_rule_1", match_tag: "aggressive", preferred_tactic: "s_tap_counter", aggression_bias: 0.0, notes: "" }
  ) {
    return `
      <tr class="opponent-row">
        <td><input type="text" class="mono" data-field="rule_id" value="${escapeHtml(rule.rule_id || "")}" required></td>
        <td><input type="text" class="mono" data-field="match_tag" value="${escapeHtml(rule.match_tag || "")}" required></td>
        <td><input type="text" class="mono" data-field="preferred_tactic" value="${escapeHtml(rule.preferred_tactic || "")}" required></td>
        <td><input type="number" class="mono" step="0.05" min="-2" max="2" data-field="aggression_bias" value="${escapeHtml(rule.aggression_bias ?? 0)}" required></td>
        <td><input type="text" data-field="notes" value="${escapeHtml(rule.notes || "")}"></td>
        <td class="text-right"><button type="button" class="btn btn-rose btn-xs" data-remove-row="opponent">&times;</button></td>
      </tr>
    `;
  }

  function collectRulesFromForm() {
    const hotbar_priorities = Array.from($("hotbar-rows").querySelectorAll("tr.hotbar-row")).map((tr) => ({
      slot: clamp(parseInt(tr.querySelector('[data-field="slot"]').value, 10) || 1, 1, 9),
      item_kind: tr.querySelector('[data-field="item_kind"]').value.trim(),
      priority: Number(tr.querySelector('[data-field="priority"]').value) || 0,
    }));

    const opponent_rules = Array.from($("opponent-rows").querySelectorAll("tr.opponent-row")).map((tr) => ({
      rule_id: tr.querySelector('[data-field="rule_id"]').value.trim(),
      match_tag: tr.querySelector('[data-field="match_tag"]').value.trim(),
      preferred_tactic: tr.querySelector('[data-field="preferred_tactic"]').value.trim(),
      aggression_bias: Number(tr.querySelector('[data-field="aggression_bias"]').value) || 0,
      notes: tr.querySelector('[data-field="notes"]').value.trim(),
    }));

    const notesRaw = $("rule-notes").value.trim();

    return {
      ruleset_id: $("rule-ruleset-id").value.trim() || "default_tactical",
      hotbar_priorities,
      spacing: {
        optimal_engage_blocks: Number($("rule-optimal-engage").value),
        disengage_blocks: Number($("rule-disengage").value),
        strafe_switch_distance: Number($("rule-strafe-switch").value),
        projectile_min_blocks: Number($("rule-projectile-min").value),
        crystal_safe_radius_blocks: Number($("rule-crystal-safe").value),
      },
      healing: {
        gapple_hp_threshold: Number($("rule-gapple-hp").value),
        splash_potion_hp_threshold: Number($("rule-potion-hp").value),
        retreat_hp_threshold: Number($("rule-retreat-hp").value),
        pearl_escape_hp_threshold: Number($("rule-pearl-hp").value),
      },
      opponent_rules,
      combat_toggles: {
        enable_w_tap: $("toggle-w-tap").checked,
        enable_s_tap: $("toggle-s-tap").checked,
        enable_jump_reset: $("toggle-jump-reset").checked,
        enable_sprint_crits: $("toggle-sprint-crits").checked,
        enable_shield_axe_swap: $("toggle-shield-axe").checked,
        enable_rod_combo: $("toggle-rod-combo").checked,
        enable_mlg_water: $("toggle-mlg-water").checked,
        enable_speed_bridge: $("toggle-speed-bridge").checked,
        enable_crystal_safety: $("toggle-crystal-safety").checked,
      },
      notes: notesRaw ? notesRaw : null,
    };
  }

  // ---------- Rendering: Tab 4 (Training & Checkpoints) ----------

  function renderTrainingVisibility() {
    const hasBot = Boolean(getSelectedBot());
    $("training-no-bot").classList.toggle("hidden", hasBot);
    $("training-content").classList.toggle("hidden", !hasBot);
  }

  function renderTrainingProgress() {
    const bot = getSelectedBot();
    if (!bot) return;
    const p = state.trainingProgress.get(bot.profile.bot_id);

    const badge = $("train-status-badge");
    const errBox = $("train-error-box");

    if (!p) {
      $("train-job-meta").textContent = "No active training job";
      badge.textContent = "IDLE";
      badge.className = "badge badge-neutral";
      $("train-epoch-label").textContent = "Epoch 0 / 0";
      $("train-pct-label").textContent = "0%";
      $("train-progress-bar").style.width = "0%";
      $("tm-policy-loss").textContent = "--";
      $("tm-value-loss").textContent = "--";
      $("tm-kl-div").textContent = "--";
      $("tm-ewc-pen").textContent = "--";
      $("tm-mean-reward").textContent = "--";
      errBox.classList.add("hidden");
      return;
    }

    const pct = p.total_epochs > 0 ? clamp(Math.round((p.epoch / p.total_epochs) * 100), 0, 100) : 0;
    $("train-job-meta").textContent = `Job ${p.job_id} · ${String(p.algorithm || "").toUpperCase()}`;
    $("train-epoch-label").textContent = `Epoch ${p.epoch} / ${p.total_epochs}`;
    $("train-pct-label").textContent = `${pct}%`;
    $("train-progress-bar").style.width = `${pct}%`;

    if (p.error) {
      badge.textContent = "ERROR";
      badge.className = "badge badge-rose";
      errBox.textContent = p.error;
      errBox.classList.remove("hidden");
    } else if (p.completed) {
      badge.textContent = "COMPLETED";
      badge.className = "badge badge-emerald";
      errBox.classList.add("hidden");
    } else {
      badge.textContent = "TRAINING";
      badge.className = "badge badge-cyan";
      errBox.classList.add("hidden");
    }

    $("tm-policy-loss").textContent = formatNum(p.policy_loss, 5);
    $("tm-value-loss").textContent = formatNum(p.value_loss, 5);
    $("tm-kl-div").textContent = formatNum(p.kl_divergence, 5);
    $("tm-ewc-pen").textContent = formatNum(p.ewc_penalty, 5);
    $("tm-mean-reward").textContent = formatNum(p.mean_episode_reward, 3);
  }

  function renderCheckpointsTable() {
    const tbody = $("checkpoints-table-body");
    const bot = getSelectedBot();
    if (!bot) {
      tbody.innerHTML = '<tr><td colspan="8" class="empty-cell">Select a bot to view checkpoints.</td></tr>';
      return;
    }

    const data = state.checkpointsByBot.get(bot.profile.bot_id);
    const activeVer = (data && data.active_checkpoint) || bot.active_checkpoint || null;
    const ckpts = (data && Array.isArray(data.checkpoints) && data.checkpoints) || [];

    if (ckpts.length === 0) {
      tbody.innerHTML = '<tr><td colspan="8" class="empty-cell">No .onnx checkpoints found for this bot.</td></tr>';
      return;
    }

    tbody.innerHTML = ckpts
      .map((c) => {
        const isActive = activeVer && c.version === activeVer;
        const shaShort = c.sha256 ? String(c.sha256).slice(0, 12) : "--";
        return `
          <tr>
            <td class="mono">
              <strong>${escapeHtml(c.version)}</strong>
              ${isActive ? '<span class="badge badge-emerald" style="margin-left:6px;">ACTIVE</span>' : ""}
              <div class="muted" style="font-size: 10px;">${escapeHtml(c.onnx_path)}</div>
            </td>
            <td><span class="badge badge-violet">${escapeHtml(String(c.algorithm || "").toUpperCase())}</span></td>
            <td class="mono">${escapeHtml(formatNum(c.mean_reward, 3))}</td>
            <td class="mono">${escapeHtml(formatNum(c.kl_divergence, 4))}</td>
            <td class="mono">${escapeHtml(formatNum(c.ewc_penalty, 4))}</td>
            <td class="mono">${escapeHtml(formatBytes(c.file_size_bytes))}</td>
            <td class="mono" title="${escapeHtml(c.sha256 || "")}">${escapeHtml(shaShort)}</td>
            <td class="text-right">
              <div class="btn-group">
                <button
                  type="button"
                  class="btn btn-emerald btn-xs"
                  data-ckpt-action="promote"
                  data-version="${escapeHtml(c.version)}"
                  data-path="${escapeHtml(c.onnx_path)}"
                  ${isActive ? "disabled" : ""}
                >Promote / Hot-Swap</button>
                <button
                  type="button"
                  class="btn btn-amber btn-xs"
                  data-ckpt-action="rollback"
                  data-version="${escapeHtml(c.version)}"
                  data-path="${escapeHtml(c.onnx_path)}"
                  ${isActive ? "disabled" : ""}
                >Rollback</button>
              </div>
            </td>
          </tr>
        `;
      })
      .join("");
  }

  // ---------- Rendering: Tab 5 (Mind & Character) ----------

  function renderMindVisibility() {
    const hasBot = Boolean(getSelectedBot());
    $("mind-no-bot").classList.toggle("hidden", hasBot);
    $("mind-content").classList.toggle("hidden", !hasBot);
  }

  function setTraitSlider(sliderId, readoutId, value) {
    const clamped = clamp(Number(value) || 0, 0, 1);
    $(sliderId).value = clamped.toFixed(2);
    $(readoutId).textContent = clamped.toFixed(2);
  }

  function renderMind(mind) {
    if (!mind || typeof mind !== "object") return;
    const persona = mind.persona || {};
    const traits = persona.traits || {};
    const memory = mind.memory || {};

    $("mind-codename").value = persona.codename || mind.bot_name || "";
    $("mind-role").value = persona.role || "";
    $("mind-commander").value = persona.commander || "LeapSec";
    $("mind-speech-style").value = persona.speech_style || "";
    $("mind-bio").value = persona.bio || "";

    setTraitSlider("mind-trait-aggression", "mind-trait-aggression-val", traits.aggression ?? 0.55);
    setTraitSlider("mind-trait-caution", "mind-trait-caution-val", traits.caution ?? 0.65);
    setTraitSlider("mind-trait-loyalty", "mind-trait-loyalty-val", traits.loyalty ?? 0.95);
    setTraitSlider("mind-trait-chattiness", "mind-trait-chattiness-val", traits.chattiness ?? 0.7);

    // Remembered facts
    const factsEl = $("mind-facts-list");
    const facts = Array.isArray(memory.remembered_facts) ? memory.remembered_facts : [];
    if (facts.length === 0) {
      factsEl.innerHTML = '<div class="empty-inline">No remembered facts yet.</div>';
    } else {
      factsEl.innerHTML = facts
        .map((fact) => `<span class="memory-chip">${escapeHtml(fact)}</span>`)
        .join("");
    }

    // Personal waypoints
    const wpEl = $("mind-waypoints-list");
    const waypoints =
      memory.personal_waypoints && typeof memory.personal_waypoints === "object"
        ? Object.entries(memory.personal_waypoints)
        : [];
    if (waypoints.length === 0) {
      wpEl.innerHTML = '<div class="empty-inline">No personal waypoints saved.</div>';
    } else {
      wpEl.innerHTML = waypoints
        .map(([name, pos]) => {
          const coords = Array.isArray(pos)
            ? `${formatNum(pos[0], 1)}, ${formatNum(pos[1], 1)}, ${formatNum(pos[2], 1)}`
            : "--";
          return `
            <div class="waypoint-item">
              <span class="waypoint-name">${escapeHtml(name)}</span>
              <span class="waypoint-coords">[${escapeHtml(coords)}]</span>
            </div>
          `;
        })
        .join("");
    }

    // Recent orders & conversation history
    const convoEl = $("mind-convo-log");
    const orders = Array.isArray(memory.recent_orders) ? memory.recent_orders : [];
    const convos = Array.isArray(memory.conversation_history) ? memory.conversation_history : [];
    const timeline = [
      ...orders.map((o) => ({ kind: "order", ts: Number(o.timestamp_ms) || 0, item: o })),
      ...convos.map((c) => ({ kind: "chat", ts: Number(c.timestamp_ms) || 0, item: c })),
    ].sort((a, b) => a.ts - b.ts);

    if (timeline.length === 0) {
      convoEl.innerHTML = '<div class="empty-inline">No recorded orders or conversations yet.</div>';
    } else {
      convoEl.innerHTML = timeline
        .map((entry) => {
          const timeStr = entry.ts
            ? new Date(entry.ts).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })
            : "--:--:--";
          if (entry.kind === "order") {
            const o = entry.item;
            return `
              <div class="log-entry mind-entry-order">
                <div class="log-entry-head">
                  <span class="log-tick">${escapeHtml(timeStr)}</span>
                  <span class="badge badge-amber">ORDER</span>
                  <strong>${escapeHtml(o.sender || "Commander")}</strong>
                  <span class="log-tag">${escapeHtml(o.directive || "")}</span>
                </div>
                <div class="log-rationale">${escapeHtml(o.order || "")}</div>
              </div>
            `;
          }
          const c = entry.item;
          return `
            <div class="log-entry">
              <div class="log-entry-head">
                <span class="log-tick">${escapeHtml(timeStr)}</span>
                <span class="badge badge-cyan">CHAT</span>
                <strong>${escapeHtml(c.sender || "Player")}</strong>
              </div>
              <div class="log-rationale">${escapeHtml(c.user_message || "")} &rarr; <span class="text-emerald">${escapeHtml(c.bot_reply || "")}</span></div>
            </div>
          `;
        })
        .join("");
      convoEl.scrollTop = convoEl.scrollHeight;
    }

    // Player Reputation & Grudge Table
    const repBody = $("mind-reputations-body");
    const reps =
      mind.reputations && typeof mind.reputations === "object"
        ? Object.values(mind.reputations)
        : [];
    if (reps.length === 0) {
      repBody.innerHTML = '<tr><td colspan="8" class="empty-cell">No player reputation entries yet.</td></tr>';
    } else {
      reps.sort((a, b) => {
        if (Boolean(a.is_commander) !== Boolean(b.is_commander)) {
          return a.is_commander ? -1 : 1;
        }
        return (Number(b.trust_score) || 0) - (Number(a.trust_score) || 0);
      });

      repBody.innerHTML = reps
        .map((rep) => {
          const trust = clamp(Number(rep.trust_score) || 0, 0, 1);
          const trustPct = Math.round(trust * 100);
          const isCmd = Boolean(rep.is_commander);
          const isHostile =
            !isCmd &&
            (trust < 0.4 ||
              (Number(rep.times_attacked_us) || 0) > 0 ||
              (Number(rep.times_attacked_leader) || 0) > 0);
          const roleLabel = isCmd ? "COMMANDER" : isHostile ? "HOSTILE" : "NEUTRAL";
          const roleClass = isCmd ? "badge-emerald" : isHostile ? "badge-rose" : "badge-neutral";
          const fillClass = trust >= 0.7 ? "trust-high" : trust >= 0.4 ? "trust-mid" : "trust-low";

          return `
            <tr>
              <td><strong>${escapeHtml(rep.player_name)}</strong></td>
              <td><span class="badge ${roleClass}">${escapeHtml(roleLabel)}</span></td>
              <td>
                <div class="trust-bar-wrap">
                  <div class="trust-bar-track">
                    <div class="trust-bar-fill ${fillClass}" style="width: ${trustPct}%"></div>
                  </div>
                  <span class="mono">${escapeHtml(trust.toFixed(2))}</span>
                </div>
              </td>
              <td class="mono">${escapeHtml(rep.times_attacked_us ?? 0)}</td>
              <td class="mono">${escapeHtml(rep.times_attacked_leader ?? 0)}</td>
              <td class="mono">${escapeHtml(rep.times_geared_us ?? 0)}</td>
              <td class="mono">${escapeHtml(rep.wins_against ?? 0)} / ${escapeHtml(rep.losses_against ?? 0)}</td>
              <td class="muted">${escapeHtml(rep.notes || "--")}</td>
            </tr>
          `;
        })
        .join("");
    }
  }

  function collectMindFromForm() {
    const bot = getSelectedBot();
    const botId = bot ? bot.profile.bot_id : state.selectedBotId || "";
    const existing = state.mindsByBot.get(botId) || {};
    const codename = $("mind-codename").value.trim() || (bot ? bot.profile.name : "Vanguard");

    return {
      bot_id: botId,
      bot_name: existing.bot_name || (bot ? bot.profile.name : codename),
      persona: {
        codename,
        role: $("mind-role").value.trim(),
        commander: $("mind-commander").value.trim() || "LeapSec",
        speech_style: $("mind-speech-style").value.trim(),
        bio: $("mind-bio").value.trim(),
        traits: {
          aggression: clamp(Number($("mind-trait-aggression").value) || 0, 0, 1),
          caution: clamp(Number($("mind-trait-caution").value) || 0, 0, 1),
          loyalty: clamp(Number($("mind-trait-loyalty").value) || 0, 0, 1),
          chattiness: clamp(Number($("mind-trait-chattiness").value) || 0, 0, 1),
        },
      },
      memory: existing.memory || {
        recent_orders: [],
        conversation_history: [],
        remembered_facts: [],
        personal_waypoints: {},
      },
      reputations: existing.reputations || {},
      updated_at_ms: Date.now(),
    };
  }

  // ---------- Actions / Event Handlers ----------

  async function dispatchSpawn(botId) {
    try {
      await apiFetch(`/api/bots/${encodeURIComponent(botId)}/spawn`, { method: "POST" });
      showToast("info", "Spawn Requested", `Spawning bot engine for ${botId}`);
      await loadBots(true);
    } catch (err) {
      showToast("error", "Spawn Failed", err.message);
    }
  }

  async function dispatchCommand(botId, commandBody) {
    try {
      await apiFetch(`/api/bots/${encodeURIComponent(botId)}/command`, {
        method: "POST",
        body: JSON.stringify(commandBody),
      });
      showToast("info", "Command Dispatched", `${commandBody.action} → ${botId}`);
    } catch (err) {
      showToast("error", "Command Failed", err.message);
    }
  }

  async function deleteBot(botId) {
    const bot = state.bots.find((b) => b.profile.bot_id === botId);
    const label = bot ? bot.profile.name : botId;
    if (!window.confirm(`Delete bot profile "${label}"?`)) return;

    try {
      await apiFetch(`/api/bots/${encodeURIComponent(botId)}`, { method: "DELETE" });
      state.telemetryHistory.delete(botId);
      state.decisionLogs.delete(botId);
      state.checkpointsByBot.delete(botId);
      state.rulesByBot.delete(botId);
      state.mindsByBot.delete(botId);
      showToast("success", "Profile Deleted", `Removed ${label}`);
      await loadBots(true);
    } catch (err) {
      showToast("error", "Delete Failed", err.message);
    }
  }

  async function ingestKnowledge(mode) {
    const title = $("kb-title").value.trim();
    const content = $("kb-content").value.trim();
    if (!title || !content) {
      showToast("warning", "Missing Fields", "Provide both a document title and strategy content.");
      return;
    }

    const tags = $("kb-tags")
      .value.split(",")
      .map((s) => s.trim())
      .filter(Boolean);

    let push_to_bot_ids = [];
    if (mode === "selected") {
      if (!state.selectedBotId) {
        showToast("warning", "No Bot Selected", "Select a bot in the fleet sidebar first, or use Push to All Connected.");
        return;
      }
      push_to_bot_ids = [state.selectedBotId];
    } else {
      push_to_bot_ids = state.bots.filter((b) => b.connected).map((b) => b.profile.bot_id);
    }

    try {
      await apiFetch("/api/knowledge", {
        method: "POST",
        body: JSON.stringify({ title, content, tags, push_to_bot_ids }),
      });
      showToast(
        "success",
        "Knowledge Ingested",
        `"${title}" indexed and pushed to ${push_to_bot_ids.length} bot(s)`
      );
      $("kb-title").value = "";
      $("kb-tags").value = "";
      $("kb-content").value = "";
      $("kb-file-name").textContent = "No file selected";
      $("kb-file-input").value = "";
      await loadKnowledge();
    } catch (err) {
      showToast("error", "Ingestion Failed", err.message);
    }
  }

  function openNewBotModal() {
    $("modal-new-bot").classList.remove("hidden");
    $("nb-name").focus();
  }

  function closeNewBotModal() {
    $("modal-new-bot").classList.add("hidden");
  }

  function switchTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tabName}`);
    });
    if (tabName === "telemetry") {
      scheduleChartDraw();
    } else if (tabName === "mind" && state.selectedBotId) {
      loadBotMind(state.selectedBotId);
    }
  }

  function bindEvents() {
    // Tab switching
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    // Top bar & modal triggers
    $("btn-open-new-bot").addEventListener("click", openNewBotModal);
    document.querySelectorAll('[data-action="open-new-bot"]').forEach((el) => {
      el.addEventListener("click", openNewBotModal);
    });
    $("btn-close-new-bot").addEventListener("click", closeNewBotModal);
    $("btn-cancel-new-bot").addEventListener("click", closeNewBotModal);
    $("modal-new-bot").addEventListener("click", (e) => {
      if (e.target === $("modal-new-bot")) closeNewBotModal();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !$("modal-new-bot").classList.contains("hidden")) {
        closeNewBotModal();
      }
    });

    // Create new bot profile
    $("form-new-bot").addEventListener("submit", async (e) => {
      e.preventDefault();
      const macros = $("nb-macros")
        .value.split(/[,\n]/)
        .map((s) => s.trim())
        .filter(Boolean);
      const pinned = $("nb-pinned-ckpt").value.trim();

      const body = {
        name: $("nb-name").value.trim(),
        auth_username: $("nb-username").value.trim(),
        server_host: $("nb-host").value.trim(),
        server_port: parseInt($("nb-port").value, 10) || 25565,
        mc_version: $("nb-mc-version").value.trim(),
        combat_ruleset: $("nb-ruleset").value,
        lobby_macros: macros,
        pinned_checkpoint: pinned || null,
        simulation_mode: $("nb-sim-mode").checked,
        auto_reconnect: $("nb-auto-reconnect").checked,
      };

      try {
        const created = await apiFetch("/api/bots", {
          method: "POST",
          body: JSON.stringify(body),
        });
        const newId =
          (created && created.profile && created.profile.bot_id) ||
          (created && created.bot_id) ||
          null;
        closeNewBotModal();
        $("form-new-bot").reset();
        $("nb-host").value = "127.0.0.1";
        $("nb-port").value = "25565";
        $("nb-mc-version").value = "1.20.4";
        $("nb-sim-mode").checked = true;
        $("nb-auto-reconnect").checked = true;
        showToast("success", "Bot Profile Created", body.name);
        if (newId) state.selectedBotId = newId;
        await loadBots(Boolean(newId));
      } catch (err) {
        showToast("error", "Create Bot Failed", err.message);
      }
    });

    // Refresh fleet
    $("btn-refresh-fleet").addEventListener("click", () => {
      loadBots(true).catch((err) => showToast("error", "Fleet Sync Failed", err.message));
    });

    // Fleet sidebar clicks (selection + quick actions)
    $("fleet-list").addEventListener("click", (e) => {
      const actionBtn = e.target.closest("[data-bot-action]");
      if (actionBtn) {
        e.stopPropagation();
        const botId = actionBtn.dataset.botId;
        const action = actionBtn.dataset.botAction;
        const bot = state.bots.find((b) => b.profile.bot_id === botId);
        if (action === "spawn") dispatchSpawn(botId);
        else if (action === "start") {
          dispatchCommand(botId, {
            action: "start",
            server_address: null,
            simulation_mode: bot ? Boolean(bot.profile.simulation_mode) : true,
          });
        } else if (action === "pause") {
          dispatchCommand(botId, { action: "pause", reason: "user_pause" });
        } else if (action === "stop") {
          dispatchCommand(botId, { action: "stop", graceful: true });
        } else if (action === "delete") {
          deleteBot(botId);
        }
        return;
      }

      const card = e.target.closest(".bot-card");
      if (card && card.dataset.botId) {
        selectBot(card.dataset.botId);
      }
    });

    // Quick lifecycle buttons (Tab 1)
    $("btn-cmd-spawn").addEventListener("click", () => {
      if (state.selectedBotId) dispatchSpawn(state.selectedBotId);
    });
    $("btn-cmd-start").addEventListener("click", () => {
      if (!state.selectedBotId) return;
      dispatchCommand(state.selectedBotId, {
        action: "start",
        server_address: null,
        simulation_mode: $("cmd-sim-mode").checked,
      });
    });
    $("btn-cmd-pause").addEventListener("click", () => {
      if (!state.selectedBotId) return;
      dispatchCommand(state.selectedBotId, { action: "pause", reason: "user_pause" });
    });
    $("btn-cmd-stop").addEventListener("click", () => {
      if (!state.selectedBotId) return;
      dispatchCommand(state.selectedBotId, { action: "stop", graceful: true });
    });

    // Join Server form
    $("form-join-server").addEventListener("submit", (e) => {
      e.preventDefault();
      if (!state.selectedBotId) return;
      dispatchCommand(state.selectedBotId, {
        action: "join_server",
        host: $("join-host").value.trim(),
        port: parseInt($("join-port").value, 10) || 25565,
        mc_version: $("join-mc-version").value.trim(),
        auth_username: $("join-username").value.trim(),
        ruleset: $("join-ruleset").value,
      });
    });

    // Macro preset chips & submit
    document.querySelectorAll("[data-macro-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("macro-commands").value = btn.dataset.macroPreset;
      });
    });
    $("form-run-macro").addEventListener("submit", (e) => {
      e.preventDefault();
      if (!state.selectedBotId) return;
      const commands = $("macro-commands")
        .value.split(/[,\n]/)
        .map((s) => s.trim())
        .filter(Boolean);
      if (commands.length === 0) {
        showToast("warning", "Empty Macro", "Enter at least one command.");
        return;
      }
      dispatchCommand(state.selectedBotId, {
        action: "run_macro",
        macro_name: $("macro-name").value.trim() || "custom_macro",
        commands,
        delay_ms: parseInt($("macro-delay").value, 10) || 500,
      });
    });

    // Clear decision log
    $("btn-clear-log").addEventListener("click", () => {
      if (!state.selectedBotId) return;
      state.decisionLogs.set(state.selectedBotId, []);
      renderDecisionLogAll(state.selectedBotId);
    });

    // AI Chat Command & Fast LLM Config
    document.querySelectorAll("[data-chat-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("chat-message").value = btn.dataset.chatPreset;
      });
    });
    $("form-chat-command").addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!state.selectedBotId) return;
      const message = $("chat-message").value.trim();
      if (!message) return;
      const sender = $("chat-sender").value.trim() || "LeapSec";
      try {
        await apiFetch(`/api/bots/${encodeURIComponent(state.selectedBotId)}/chat`, {
          method: "POST",
          body: JSON.stringify({ sender, message }),
        });
        $("chat-message").value = "";
      } catch (err) {
        showToast("error", "Chat Send Failed", err.message);
      }
    });
    $("form-llm-config").addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!state.selectedBotId) return;
      const apiKeyRaw = $("llm-api-key").value.trim();
      const apiUrlRaw = $("llm-api-url").value.trim();
      const payload = {
        provider: $("llm-provider").value,
        model: $("llm-model").value.trim() || "gemini-4-hydrogen",
        api_key: apiKeyRaw || null,
        api_url: apiUrlRaw || null,
        thinking_level: $("llm-thinking-level").value || "medium",
        thinking_budget: 0,
        max_tokens: 384,
        timeout_ms: 8000,
      };
      try {
        await apiFetch(`/api/bots/${encodeURIComponent(state.selectedBotId)}/llm`, {
          method: "POST",
          body: JSON.stringify(payload),
        });
        showToast("success", "Gemini / LLM Updated", `${payload.provider}:${payload.model} (thinking=${payload.thinking_level})`);
      } catch (err) {
        showToast("error", "LLM Config Failed", err.message);
      }
    });

    // Knowledge file upload
    $("kb-file-input").addEventListener("change", async (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      $("kb-file-name").textContent = file.name;
      try {
        const text = await file.text();
        $("kb-content").value = text;
        if (!$("kb-title").value.trim()) {
          $("kb-title").value = file.name.replace(/\.(md|txt)$/i, "");
        }
      } catch (err) {
        showToast("error", "File Read Failed", err.message);
      }
    });

    $("btn-kb-ingest-selected").addEventListener("click", () => ingestKnowledge("selected"));
    $("btn-kb-ingest-all").addEventListener("click", () => ingestKnowledge("all"));
    $("btn-refresh-knowledge").addEventListener("click", loadKnowledge);

    // Knowledge table actions
    $("kb-table-body").addEventListener("click", async (e) => {
      const btn = e.target.closest("[data-kb-action]");
      if (!btn) return;
      const docId = btn.dataset.docId;
      const action = btn.dataset.kbAction;

      if (action === "push") {
        const botIds = state.selectedBotId
          ? [state.selectedBotId]
          : state.bots.filter((b) => b.connected).map((b) => b.profile.bot_id);
        if (botIds.length === 0) {
          showToast("warning", "No Target Bot", "Select a bot or connect at least one bot first.");
          return;
        }
        try {
          await apiFetch(`/api/knowledge/${encodeURIComponent(docId)}/push`, {
            method: "POST",
            body: JSON.stringify({ bot_ids: botIds }),
          });
          showToast("success", "Knowledge Pushed Live", `Doc ${docId} → ${botIds.length} bot(s)`);
        } catch (err) {
          showToast("error", "Push Failed", err.message);
        }
      } else if (action === "delete") {
        if (!window.confirm(`Delete knowledge document "${docId}"?`)) return;
        try {
          await apiFetch(`/api/knowledge/${encodeURIComponent(docId)}`, { method: "DELETE" });
          showToast("success", "Document Deleted", docId);
          await loadKnowledge();
        } catch (err) {
          showToast("error", "Delete Failed", err.message);
        }
      }
    });

    // Tactical Rules Editor
    $("btn-reload-rules").addEventListener("click", () => {
      if (state.selectedBotId) loadBotRules(state.selectedBotId);
    });

    $("btn-init-hotbar").addEventListener("click", () => {
      const preset = [
        { slot: 1, item_kind: "sword", priority: 100 },
        { slot: 2, item_kind: "fishing_rod", priority: 90 },
        { slot: 3, item_kind: "axe", priority: 85 },
        { slot: 4, item_kind: "bow", priority: 80 },
        { slot: 5, item_kind: "ender_pearl", priority: 75 },
        { slot: 6, item_kind: "water_bucket", priority: 70 },
        { slot: 7, item_kind: "blocks", priority: 65 },
        { slot: 8, item_kind: "golden_apple", priority: 95 },
        { slot: 9, item_kind: "splash_potion", priority: 92 },
      ];
      renderHotbarRows(preset);
    });

    $("btn-add-hotbar").addEventListener("click", () => {
      const tbody = $("hotbar-rows");
      if (tbody.querySelector(".empty-cell")) tbody.innerHTML = "";
      const nextSlot = Math.min(9, tbody.querySelectorAll("tr.hotbar-row").length + 1);
      tbody.insertAdjacentHTML(
        "beforeend",
        buildHotbarRowHtml({ slot: nextSlot, item_kind: "sword", priority: 50 })
      );
    });

    $("btn-add-opponent-rule").addEventListener("click", () => {
      const tbody = $("opponent-rows");
      if (tbody.querySelector(".empty-cell")) tbody.innerHTML = "";
      const idx = tbody.querySelectorAll("tr.opponent-row").length + 1;
      tbody.insertAdjacentHTML(
        "beforeend",
        buildOpponentRowHtml({
          rule_id: `opp_rule_${idx}`,
          match_tag: "strafe_heavy",
          preferred_tactic: "rod_w_tap",
          aggression_bias: 0.25,
          notes: "",
        })
      );
    });

    $("form-tactical-rules").addEventListener("click", (e) => {
      const rmBtn = e.target.closest("[data-remove-row]");
      if (!rmBtn) return;
      const tr = rmBtn.closest("tr");
      const kind = rmBtn.dataset.removeRow;
      if (tr) tr.remove();
      if (kind === "hotbar" && $("hotbar-rows").children.length === 0) renderHotbarRows([]);
      if (kind === "opponent" && $("opponent-rows").children.length === 0) renderOpponentRuleRows([]);
    });

    $("form-tactical-rules").addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!state.selectedBotId) return;
      const payload = collectRulesFromForm();
      try {
        await apiFetch(`/api/bots/${encodeURIComponent(state.selectedBotId)}/rules`, {
          method: "PUT",
          body: JSON.stringify(payload),
        });
        state.rulesByBot.set(state.selectedBotId, payload);
        showToast("success", "Live Tactical Override Pushed", `Ruleset "${payload.ruleset_id}" active`);
      } catch (err) {
        showToast("error", "Rules Push Failed", err.message);
      }
    });

    // RL Training Trigger
    $("form-trigger-training").addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!state.selectedBotId) return;
      const tag = $("train-tag").value.trim();
      const body = {
        algorithm: $("train-algorithm").value,
        epochs: parseInt($("train-epochs").value, 10) || 4,
        batch_size: parseInt($("train-batch-size").value, 10) || 32,
        kl_beta: Number($("train-kl-beta").value),
        ewc_lambda: Number($("train-ewc-lambda").value),
        learning_rate: Number($("train-lr").value),
        checkpoint_tag: tag || null,
        auto_promote: $("train-auto-promote").checked,
      };
      try {
        await apiFetch(`/api/bots/${encodeURIComponent(state.selectedBotId)}/train`, {
          method: "POST",
          body: JSON.stringify(body),
        });
        showToast(
          "info",
          "RL Training Triggered",
          `${body.algorithm.toUpperCase()} (${body.epochs} epochs, batch ${body.batch_size})`
        );
      } catch (err) {
        showToast("error", "Training Trigger Failed", err.message);
      }
    });

    $("btn-refresh-checkpoints").addEventListener("click", () => {
      if (state.selectedBotId) loadBotCheckpoints(state.selectedBotId);
    });

    // Checkpoint Promote / Rollback
    $("checkpoints-table-body").addEventListener("click", async (e) => {
      const btn = e.target.closest("[data-ckpt-action]");
      if (!btn || !state.selectedBotId) return;
      const rollback = btn.dataset.ckptAction === "rollback";
      const version = btn.dataset.version;
      const onnx_path = btn.dataset.path;

      try {
        await apiFetch(`/api/bots/${encodeURIComponent(state.selectedBotId)}/checkpoints/promote`, {
          method: "POST",
          body: JSON.stringify({ version, onnx_path, rollback }),
        });
        showToast(
          "success",
          rollback ? "Checkpoint Rollback Sent" : "Checkpoint Promotion Sent",
          `Target policy: ${version}`
        );
        await loadBotCheckpoints(state.selectedBotId);
      } catch (err) {
        showToast("error", "Checkpoint Swap Failed", err.message);
      }
    });

    // Mind & Character (Tab 5)
    [
      ["mind-trait-aggression", "mind-trait-aggression-val"],
      ["mind-trait-caution", "mind-trait-caution-val"],
      ["mind-trait-loyalty", "mind-trait-loyalty-val"],
      ["mind-trait-chattiness", "mind-trait-chattiness-val"],
    ].forEach(([sliderId, readoutId]) => {
      $(sliderId).addEventListener("input", (e) => {
        $(readoutId).textContent = Number(e.target.value).toFixed(2);
      });
    });

    $("btn-refresh-mind").addEventListener("click", () => {
      if (state.selectedBotId) loadBotMind(state.selectedBotId);
    });

    $("form-mind-persona").addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!state.selectedBotId) return;
      const payload = collectMindFromForm();
      try {
        const res = await apiFetch(`/api/bots/${encodeURIComponent(state.selectedBotId)}/mind`, {
          method: "PUT",
          body: JSON.stringify(payload),
        });
        const updated = (res && res.mind) || payload;
        state.mindsByBot.set(state.selectedBotId, updated);
        renderMind(updated);
        showToast(
          "success",
          res && res.pushed_live ? "Mind Saved & Pushed Live" : "Mind Saved to DB",
          `${updated.persona.codename} · Commander: ${updated.persona.commander}`
        );
      } catch (err) {
        showToast("error", "Mind Save Failed", err.message);
      }
    });

    $("form-mind-fact").addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!state.selectedBotId) return;
      const fact = $("mind-new-fact").value.trim();
      if (!fact) return;
      try {
        const res = await apiFetch(`/api/bots/${encodeURIComponent(state.selectedBotId)}/mind/fact`, {
          method: "POST",
          body: JSON.stringify({ fact }),
        });
        const updated = res && res.mind;
        if (updated) {
          state.mindsByBot.set(state.selectedBotId, updated);
          renderMind(updated);
        }
        $("mind-new-fact").value = "";
        showToast("success", "Fact Remembered", fact);
      } catch (err) {
        showToast("error", "Fact Save Failed", err.message);
      }
    });

    // Responsive canvas redraw
    if (typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(() => scheduleChartDraw());
      ro.observe($("canvas-reward"));
      ro.observe($("canvas-hp-cps"));
    } else {
      window.addEventListener("resize", scheduleChartDraw);
    }
  }

  // ---------- Bootstrap ----------

  async function init() {
    bindEvents();
    connectWebSocket();
    await Promise.all([loadHealth(), loadBots(false), loadKnowledge()]);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
