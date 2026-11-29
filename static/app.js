/* ==========================================================================
   Traversal Visualizer — Application Logic & Keyboard Shortcuts (Obsidian UI)
   ========================================================================== */

// ---------------------------------------------------------------------------
// Obsidian Canvas Palette
// ---------------------------------------------------------------------------
const CANVAS_THEME = {
  // Obsidian: Neutral matte basalt-to-sandstone studio palette (step contrast visible without bright heatmap glare)
  elevation: [
    { top: "#1d1f21", left: "#141517", right: "#0e0f10" }, // 0
    { top: "#2b2e2f", left: "#1e2021", right: "#151718" }, // 1
    { top: "#3b3e3b", left: "#292b29", right: "#1d1f1d" }, // 2
    { top: "#4d5046", left: "#363831", right: "#262822" }, // 3
    { top: "#626250", left: "#454538", right: "#313127" }, // 4
    { top: "#79745a", left: "#56523f", right: "#3d3a2c" }, // 5
    { top: "#928766", left: "#696149", right: "#4b4534" }, // 6
    { top: "#ab9c75", left: "#7c7053", right: "#59503b" }, // 7
    { top: "#c2b086", left: "#8e8061", right: "#665c45" }, // 8
    { top: "#d4c39a", left: "#9d8f70", right: "#726750" }, // 9
    { top: "#e3d5b2", left: "#aa9f84", right: "#7c745f" }, // 10+
  ],
  gridStroke: "rgba(234, 231, 223, 0.19)",
  gridStrokeAnalytics: "rgba(255, 255, 255, 0.25)",
  pillarStroke: "rgba(0, 0, 0, 0.42)",
  contourStroke: "rgba(255, 255, 255, 0.18)",
  coordColor: "rgba(186, 181, 169, 0.78)",
  heightLabelColor: "rgba(240, 237, 228, 0.78)",
  heightLabelColorDark: "rgba(22, 22, 20, 0.80)",
  stageBg: "#121210",
  fontSans: '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif',
  fontMono: 'ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace',
  finishZone: {
    idleFill: "rgba(38, 38, 34, 0.68)",
    activeFill: "rgba(212, 163, 72, 0.28)",
    p1Stroke: "rgba(100, 161, 217, 0.50)",
    p2Stroke: "rgba(217, 115, 106, 0.50)",
    activeStroke: "#d4a348",
    idleText: "#a5a095",
    activeText: "#eab85c",
  },
  overlays: {
    lastMoveFill: "rgba(168, 153, 214, 0.22)",
    lastMoveStroke: "#a899d6",
    legalTurnFill: "rgba(105, 176, 130, 0.24)",
    legalTurnStroke: "#69b082",
    legalPreviewFill: "rgba(100, 161, 217, 0.22)",
    legalPreviewStroke: "#64a1d9",
    captureFill: "rgba(212, 163, 72, 0.30)",
    captureStroke: "#d4a348",
    vanguardFill: "rgba(212, 138, 44, 0.32)",
    vanguardStroke: "#d48a2c",
    vanguardCapFill: "rgba(217, 108, 60, 0.36)",
    vanguardCapStroke: "#e07b4f",
    blockedFill: "rgba(220, 109, 100, 0.24)",
    blockedStroke: "#dc6d64",
    blockedVanguardFill: "rgba(220, 109, 100, 0.32)",
    blockedVanguardStroke: "#e85d54",
    forbiddenCombatFill: "rgba(220, 109, 100, 0.16)",
    forbiddenCombatStroke: "rgba(220, 109, 100, 0.42)",
    forbiddenFriendlyFill: "rgba(143, 139, 128, 0.14)",
    forbiddenFriendlyStroke: "rgba(143, 139, 128, 0.38)",
    forbiddenEnemyFill: "rgba(212, 138, 44, 0.13)",
    forbiddenEnemyStroke: "rgba(212, 138, 44, 0.35)",
    forbiddenPathFill: "rgba(143, 139, 128, 0.13)",
    forbiddenPathStroke: "rgba(143, 139, 128, 0.35)",
    hoverFill: "rgba(240, 237, 228, 0.16)",
    hoverStroke: "#f0ede4",
    dotTurn: "#69b082",
    dotPreview: "#64a1d9",
    dotVanguard: "#d48a2c",
    dotSpecial: "#a899d6",
    dotForbiddenFill: "rgba(143, 139, 128, 0.28)",
    dotForbiddenStroke: "rgba(143, 139, 128, 0.55)",
    badgeAccent: "#e08e45",
    analyticsText: "#f0ede4",
    analyticsOutline: "rgba(16, 16, 14, 0.92)",
  },
  pieces: {
    p1: { base: "#366c9c", lit: "#5a96cc", dark: "#244c70", top: "#86b9e6", rim: "#64a1d9" },
    p2: { base: "#9e3b34", lit: "#c75850", dark: "#732621", top: "#e08982", rim: "#d9736a" },
    selectedHaloFill: "rgba(212, 163, 72, 0.28)",
    selectedRim: "#d4a348",
    ridgeColor: "#f0ede4",
    labelFill: "#ffffff",
    labelStroke: "rgba(12, 12, 10, 0.85)",
  },
  arrows: {
    highlight: "#d4a348",
    primary: "rgba(212, 163, 72, 0.90)",
    secondary: "rgba(100, 161, 217, 0.72)",
  },
  finishPath: {
    p1Line: "#64a1d9",
    p2Line: "#d9736a",
    badgeBg: "#1a1a18",
    badgeText: "#f0ede4",
    finishBg: "#d4a348",
    finishStroke: "#a87e2d",
    finishText: "#161614",
    costBg: "rgba(24, 24, 22, 0.92)",
    costStroke: "rgba(240, 237, 228, 0.25)",
  },
};

function getCanvasTheme() {
  return CANVAS_THEME;
}

const HIGH_CONTRAST_ELEVATION = [
  { top: "#131722", left: "#0c0f17", right: "#080a10", darkText: false }, // 0
  { top: "#17415e", left: "#102e42", right: "#0a1f2e", darkText: false }, // 1
  { top: "#12737c", left: "#0c5259", right: "#08383d", darkText: false }, // 2
  { top: "#2ea365", left: "#21784a", right: "#175434", darkText: false }, // 3
  { top: "#8dc738", left: "#699628", right: "#4a6b1b", darkText: true },  // 4
  { top: "#ebd834", left: "#b5a624", right: "#827718", darkText: true },  // 5
  { top: "#f59227", left: "#bd6e1a", right: "#874e11", darkText: true },  // 6
  { top: "#d65694", left: "#a33d6f", right: "#73294d", darkText: false }, // 7
  { top: "#f2b3d6", left: "#bd88a5", right: "#8a6177", darkText: true },  // 8
  { top: "#d6edf7", left: "#a3b8c2", right: "#73838a", darkText: true },  // 9
  { top: "#fafaf5", left: "#c7c7c0", right: "#94948e", darkText: true },  // 10+
];

// ---------------------------------------------------------------------------
// Optional Keyboard Shortcuts Display & Centralized Shortcuts Registry
// ---------------------------------------------------------------------------
const SHORTCUT_GROUPS = [
  {
    title: "Camera & View",
    items: [
      { keys: ["1", "2", "3"], desc: "Canvas mode: Play / Rotate / Translate" },
      { keys: ["Q", "["], desc: "Rotate 45° CCW (hold button to spin)" },
      { keys: ["E", "]"], desc: "Rotate 45° CW (hold button to spin)" },
      { keys: ["O"], desc: "Toggle slow anti-clockwise orbit" },
      { keys: ["C"], desc: "Start / stop 30fps full-window video recording" },
      { keys: ["F"], desc: "Flip perspective 180°" },
      { keys: ["V"], desc: "Toggle 3D / 2D board projection" },
      { keys: ["T"], desc: "Toggle High Contrast terrain elevation mode" },
      { keys: ["R"], desc: "Reset camera angle, zoom, and pan" },
    ],
  },
  {
    title: "Play & Analysis",
    items: [
      { keys: ["H"], desc: "Run MCTS analysis / hint" },
      { keys: ["P"], desc: "Toggle shortest finish path overlay" },
      { keys: ["S"], desc: "Toggle Simulation sandbox mode" },
      { keys: ["A"], desc: "Toggle Neural Spatial Analytics" },
      { keys: ["G"], desc: "Return to Game view" },
    ],
  },
  {
    title: "Timeline & Replay",
    items: [
      { keys: ["←"], desc: "Step backward 1 ply" },
      { keys: ["→"], desc: "Step forward 1 ply" },
      { keys: ["Home"], desc: "Jump to initial setup (Ply 0)" },
      { keys: ["End"], desc: "Jump to latest ply" },
    ],
  },
  {
    title: "Board & Interface",
    items: [
      { keys: ["Left-Drag"], desc: "Translate board when not on a piece (or Translate mode)" },
      { keys: ["Ctrl + Drag"], desc: "Rotate 3D camera freely (or Right-Drag / Rotate mode)" },
      { keys: ["Wheel"], desc: "Zoom board in / out" },
      { keys: ["Dbl-Click"], desc: "Reset camera angle, zoom, and pan" },
      { keys: ["Right-Click"], desc: "Select piece for inspection" },
      { keys: ["Shift + Click"], desc: "Inspect square without moving" },
      { keys: ["M"], desc: "Mute / unmute move audio" },
      { keys: ["I"], desc: "Show / hide live FPS counter (hidden in video)" },
      { keys: ["K"], desc: "Show / hide inline keycap hints" },
      { keys: ["?"], desc: "Open this shortcuts reference" },
      { keys: ["Esc"], desc: "Close open modal or exit Analytics" },
    ],
  },
];

function safeStorageGet(store, key, fallback = null) {
  try {
    return store ? store.getItem(key) : fallback;
  } catch (_) {
    return fallback;
  }
}

function safeStorageSet(store, key, value) {
  try {
    if (store) store.setItem(key, value);
  } catch (_) {}
}

let showShortcutHints = safeStorageGet(typeof localStorage !== "undefined" ? localStorage : null, "traversal_show_shortcuts") === "1";

function setShortcutHintsVisible(visible) {
  showShortcutHints = Boolean(visible);
  document.body.classList.toggle("show-shortcuts", showShortcutHints);
  safeStorageSet(typeof localStorage !== "undefined" ? localStorage : null, "traversal_show_shortcuts", showShortcutHints ? "1" : "0");

  const headerBtn = document.getElementById("toggleShortcutsHintsBtn");
  if (headerBtn) {
    headerBtn.classList.toggle("active-toggle", showShortcutHints);
    headerBtn.setAttribute("aria-pressed", showShortcutHints ? "true" : "false");
  }

  const modalCb = document.getElementById("modalShortcutsHintsToggle");
  if (modalCb) {
    modalCb.checked = showShortcutHints;
  }

  // Trigger redraw since bottom bar height changes slightly when mouse bar toggles
  invalidateCanvasSize();
  requestAnimationFrame(() => drawBoard());
}

function renderShortcutsModalContent() {
  const grid = document.getElementById("shortcutsGrid");
  if (!grid) return;
  grid.innerHTML = "";
  for (const grp of SHORTCUT_GROUPS) {
    const card = document.createElement("div");
    card.className = "shortcut-group";
    const rowsHtml = grp.items
      .map((item) => {
        const keyCaps = item.keys
          .map((k) => `<span class="kbd-cap">${escapeHtml(k)}</span>`)
          .join('<span class="shortcut-sep">/</span>');
        return `
          <div class="shortcut-row">
            <span class="shortcut-desc">${escapeHtml(item.desc)}</span>
            <span class="shortcut-keys">${keyCaps}</span>
          </div>
        `;
      })
      .join("");
    card.innerHTML = `
      <div class="shortcut-group-title">${escapeHtml(grp.title)}</div>
      ${rowsHtml}
    `;
    grid.appendChild(card);
  }
}

function openShortcutsModal() {
  const modal = document.getElementById("shortcutsModal");
  if (!modal) return;
  const cb = document.getElementById("modalShortcutsHintsToggle");
  if (cb) cb.checked = showShortcutHints;
  modal.classList.add("open");
}

function closeShortcutsModal() {
  const modal = document.getElementById("shortcutsModal");
  if (modal) modal.classList.remove("open");
}

function toggleShortcutsModal() {
  const modal = document.getElementById("shortcutsModal");
  if (!modal) return;
  if (modal.classList.contains("open")) closeShortcutsModal();
  else openShortcutsModal();
}

function isAnyModalOpen() {
  return ["eloModal", "importModal", "shortcutsModal", "timeControlModal", "gameOverModal"].some((id) => {
    const el = document.getElementById(id);
    return el && el.classList.contains("open");
  });
}

// ---------------------------------------------------------------------------
// Global UI State & Continuous 3D Camera Parameters
// ---------------------------------------------------------------------------
const DEFAULT_YAW = 45;
const DEFAULT_PITCH = 38;
const MIN_PITCH = 18;
const MAX_PITCH = 90;
const DEFAULT_ZOOM = 1.0;
const AUTO_ORBIT_DEG_PER_SEC = 10.8;
const RECORD_FPS = 30;
const RECORD_FRAME_MS = 1000 / RECORD_FPS;
const RECORD_BITRATE_BPS = 12_000_000;
const RECORD_MAX_DIM = 1920;

let appState = null;
let selectedPlayer = null;    // 0 (P1) or 1 (P2)
let selectedPieceIdx = null;  // 0..5
let hoveredCell = null;       // { r, c } or { finishPlayer: 0|1 }
let hoveredCandidate = null;  // candidate move object from table

let cameraYaw = DEFAULT_YAW;        // degrees [0, 360): 0=S, 45=SW, 90=W, 135=NW, 180=N, 225=NE, 270=E, 315=SE
let cameraPitch = DEFAULT_PITCH;    // degrees [18, 90]: 90 = pure top-down 2D orthographic
let last3DPitch = DEFAULT_PITCH;
let last3DYaw = DEFAULT_YAW;
let yawChangedIn2D = false;
let interactionMode = "select";     // "select" | "rotate" | "pan"

let viewMode = "3d";                // derived: "3d" | "2d"
let viewpointIndex = 1;             // derived nearest 45° slot 0..7
let flipBoard = false;              // derived: true when North-facing
let showAiArrows = true;
let highContrastTerrain = safeStorageGet(typeof localStorage !== "undefined" ? localStorage : null, "traversal_high_contrast_terrain") === "1";
let elevScale = 12;
let isBusy = false;
let autoPlayActive = false;
let autoPlayTimer = null;
let autoOrbitActive = false;
let autoOrbitRaf = null;
let isRecordingVideo = false;
let isStartingRecording = false;
let recordingSourceMode = null; // "window" | "canvas" | null
let mediaRecorder = null;
let recordStream = null;
let recordedChunks = [];
let recordStartTime = 0;
let recordTimerId = null;
let recordKeepAliveRaf = null;
let recordTargetW = 0;
let recordTargetH = 0;
let recordLogicalW = 0;
let recordLogicalH = 0;
let recordSelectedExt = "webm";
let cachedCanvasW = 0;
let cachedCanvasH = 0;
let lastBoardDrawTime = 0;
let showFpsCounter = safeStorageGet(typeof localStorage !== "undefined" ? localStorage : null, "traversal_show_fps") === "1";
let fpsFrameTimestamps = [];
let fpsRenderMsEma = 0;
let fpsHasRenderSample = false;
let fpsUpdateTimerId = null;
let fpsLastRecordedTime = 0;
const DEFAULT_DOC_TITLE = typeof document !== "undefined" ? document.title : "Traversal";
let showPieceFinishPath = false;

// 1v1 Clocks, Time Control Modal, Winner Modal & Full-Game Review state
let clockSyncedAtPerfMs = performance.now();
let clockTickerId = null;
let clockFlagCheckPly = -1;
let timeControlModalMode = "create_friend"; // "create_friend" | "configure_room" | "configure_local"
let selectedTimePresetId = "blitz_5_0";

let lastShownGameOverMatchId = null;
let gameOverModalTimer = null;

let gameReviewData = null;
let gameReviewMatchId = null;
let gameReviewLoading = false;
let winCurveHoverPly = null;
let winCurveDragging = false;
let reviewHighlightBestMove = null;

function getSelectedPieceInfo() {
  if (!appState || selectedPlayer === null || selectedPieceIdx === null) return null;
  const byPlayer = appState.inspector.players_pieces;
  if (byPlayer && byPlayer[selectedPlayer]) {
    const pInfo = byPlayer[selectedPlayer][selectedPieceIdx];
    return pInfo && pInfo.status === 0 ? pInfo : null;
  }
  if (selectedPlayer === appState.current_player) {
    const pInfo = appState.inspector.current_player_pieces[selectedPieceIdx];
    return pInfo && pInfo.status === 0 ? pInfo : null;
  }
  return null;
}

// ---------------------------------------------------------------------------
// DOM Elements
// ---------------------------------------------------------------------------
const canvas = document.getElementById("boardCanvas");
const ctx = canvas.getContext("2d", { alpha: false }) || canvas.getContext("2d");

const PIECE_SHORT = ["E0", "E1", "V0", "V1", "S0", "S1"];
const PIECE_ROLE_DESC = {
  0: "Explorer (M=5, S=1, 1pt) — Pentagon base, 1-point dome. Special: 1-sq diagonal step or 2-sq orthogonal leap.",
  1: "Vanguard (M=4, S=2, 2pts) — Diamond base, summit ridge. Special: +1 Charge Attack Bonus when d=4.",
  2: "Sentinel (M=3, S=3, 3pts) — Triangle base, prism summit. Special: Instant Victory if 1st piece to finish.",
};

// ---------------------------------------------------------------------------
// API Helpers, Multi-Room Session & Real-Time WebSocket Sync
// ---------------------------------------------------------------------------
let multiRoomEnabled = false;
let publicMode = false;
let activeRoomId = null;
let roomClientToken = null;
let roomWs = null;
let roomWsPingTimer = null;
let roomWsReconnectTimer = null;
let roomWsBannerTimer = null;
let roomWsBackoffMs = 1000;
let roomWsClosingIntentionally = false;
let roomWsGen = 0;
let lastObservedPly = -1;

function clearConnectionBannerTimer() {
  if (roomWsBannerTimer) {
    clearTimeout(roomWsBannerTimer);
    roomWsBannerTimer = null;
  }
}

function setConnectionBanner(visible, text = "Connecting to server...") {
  clearConnectionBannerTimer();
  const el = document.getElementById("connectionBanner");
  const txt = document.getElementById("connectionBannerText");
  if (!el) return;
  if (txt) txt.textContent = text;
  el.style.display = visible ? "flex" : "none";
}

function resolveApiEndpoint(endpoint) {
  if (!multiRoomEnabled || !activeRoomId) return endpoint;
  const roomMap = {
    "/api/state": `/api/rooms/${activeRoomId}/state`,
    "/api/new_game": `/api/rooms/${activeRoomId}/new_game`,
    "/api/settings": `/api/rooms/${activeRoomId}/settings`,
    "/api/move": `/api/rooms/${activeRoomId}/move`,
    "/api/ai_move": `/api/rooms/${activeRoomId}/ai_move`,
    "/api/analyze": `/api/rooms/${activeRoomId}/analyze`,
    "/api/jump": `/api/rooms/${activeRoomId}/jump`,
    "/api/simulation/start": `/api/rooms/${activeRoomId}/simulation/start`,
    "/api/simulation/reset": `/api/rooms/${activeRoomId}/simulation/reset`,
    "/api/simulation/exit": `/api/rooms/${activeRoomId}/simulation/exit`,
    "/api/analytics": `/api/rooms/${activeRoomId}/analytics`,
    "/api/elo/player_name": `/api/rooms/${activeRoomId}/player_name`,
    "/api/time_control": `/api/rooms/${activeRoomId}/time_control`,
    "/api/game_review": `/api/rooms/${activeRoomId}/game_review`,
    "/api/branch/move": `/api/rooms/${activeRoomId}/branch/move`,
    "/api/branch/ai_move": `/api/rooms/${activeRoomId}/branch/ai_move`,
    "/api/branch/select": `/api/rooms/${activeRoomId}/branch/select`,
    "/api/branch/delete": `/api/rooms/${activeRoomId}/branch/delete`,
  };
  return roomMap[endpoint] || endpoint;
}

function buildApiHeaders(extra = {}) {
  const headers = { "Content-Type": "application/json", ...extra };
  if (roomClientToken) {
    headers["X-Client-Token"] = roomClientToken;
  }
  return headers;
}

async function apiPost(endpoint, payload = {}) {
  const target = resolveApiEndpoint(endpoint);
  const res = await fetch(target, {
    method: "POST",
    headers: buildApiHeaders(),
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ error: res.statusText }));
    throw new Error(err.detail || err.error || "Request failed");
  }
  return await res.json();
}

function getRoomInviteUrl(roomId = activeRoomId) {
  if (!roomId) return window.location.href;
  const u = new URL(window.location.href);
  u.searchParams.set("room", roomId);
  return u.toString();
}

function updateRoomUrlParam(roomId) {
  try {
    const u = new URL(window.location.href);
    if (roomId) u.searchParams.set("room", roomId);
    else u.searchParams.delete("room");
    window.history.replaceState(null, "", u.toString());
  } catch (_) {}
}

function closeRoomWebSocket() {
  roomWsClosingIntentionally = true;
  roomWsGen++;
  if (roomWsPingTimer) {
    clearInterval(roomWsPingTimer);
    roomWsPingTimer = null;
  }
  if (roomWsReconnectTimer) {
    clearTimeout(roomWsReconnectTimer);
    roomWsReconnectTimer = null;
  }
  clearConnectionBannerTimer();
  if (roomWs) {
    const oldWs = roomWs;
    roomWs = null;
    try {
      oldWs.onopen = null;
      oldWs.onmessage = null;
      oldWs.onclose = null;
      oldWs.onerror = null;
      oldWs.close();
    } catch (_) {}
  }
}

function applyIncomingRoomState(nextState) {
  if (!nextState) return;
  const prevPly = lastObservedPly;
  const nextPly = typeof nextState.ply_count === "number" ? nextState.ply_count : prevPly;
  const isNewMove = prevPly >= 0 && nextPly > prevPly && nextState.last_move;
  lastObservedPly = nextPly;
  appState = nextState;
  if (gameReviewMatchId && appState.match_id && appState.match_id !== gameReviewMatchId) {
    resetGameReviewState();
  }
  syncClockFromState();
  if (isNewMove) {
    playChessMoveSound(appState.last_move);
  }
  populateAgentDropdowns();
  syncControlsFromState();
  autoSelectDefaultPiece();
  renderAll();
  maybeTriggerGameOverModal();
  scheduleAiIfNeeded();
}

function connectRoomWebSocket() {
  if (!multiRoomEnabled || !activeRoomId || typeof WebSocket === "undefined") return;
  closeRoomWebSocket();
  roomWsClosingIntentionally = false;
  const myGen = ++roomWsGen;

  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const tokQ = roomClientToken ? `?token=${encodeURIComponent(roomClientToken)}` : "";
  const wsUrl = `${proto}//${window.location.host}/ws/${activeRoomId}${tokQ}`;

  const ws = new WebSocket(wsUrl);
  roomWs = ws;

  ws.onopen = () => {
    if (myGen !== roomWsGen || roomWs !== ws) return;
    roomWsBackoffMs = 1000;
    setConnectionBanner(false);
    if (roomWsPingTimer) clearInterval(roomWsPingTimer);
    roomWsPingTimer = setInterval(() => {
      if (myGen === roomWsGen && roomWs === ws && ws.readyState === WebSocket.OPEN) {
        try {
          ws.send(JSON.stringify({ type: "ping" }));
        } catch (_) {}
      }
    }, 15000);
  };

  ws.onmessage = (event) => {
    if (myGen !== roomWsGen || roomWs !== ws) return;
    try {
      const msg = JSON.parse(event.data);
      if (msg.type === "ping") {
        if (ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: "pong" }));
        }
      } else if (msg.type === "state" && msg.state) {
        applyIncomingRoomState(msg.state);
      } else if (msg.type === "presence" && msg.room && appState) {
        appState.room = { ...(appState.room || {}), ...msg.room };
        renderFriendRoomBanner();
        renderStatusBanner();
      }
    } catch (_) {}
  };

  ws.onerror = () => {
    if (myGen !== roomWsGen || roomWs !== ws) return;
  };

  ws.onclose = (event) => {
    if (myGen !== roomWsGen || roomWs !== ws) return;
    roomWs = null;
    if (roomWsPingTimer) {
      clearInterval(roomWsPingTimer);
      roomWsPingTimer = null;
    }
    if (roomWsClosingIntentionally) return;
    if (event && event.code === 4404) {
      setConnectionBanner(true, "Room expired or not found — start a new match or 1v1 room.");
      return;
    }
    clearConnectionBannerTimer();
    roomWsBannerTimer = setTimeout(() => {
      if (!roomWsClosingIntentionally && (!roomWs || roomWs.readyState !== WebSocket.OPEN)) {
        setConnectionBanner(true, "Connection lost — reconnecting to room...");
      }
    }, 1200);
    const wait = roomWsBackoffMs;
    roomWsBackoffMs = Math.min(8000, roomWsBackoffMs * 2);
    roomWsReconnectTimer = setTimeout(() => {
      if (myGen === roomWsGen && !roomWsClosingIntentionally) {
        connectRoomWebSocket();
      }
    }, wait);
  };
}

function reconnectRoomWebSocketIfNeeded() {
  if (!multiRoomEnabled || !activeRoomId || roomWsClosingIntentionally) return;
  if (!roomWs || roomWs.readyState === WebSocket.CLOSED) {
    roomWsBackoffMs = 1000;
    connectRoomWebSocket();
  }
}

if (typeof window !== "undefined") {
  window.addEventListener("online", reconnectRoomWebSocketIfNeeded);
}
if (typeof document !== "undefined") {
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") {
      reconnectRoomWebSocketIfNeeded();
    }
  });
}

function applyOnlineModeUi(cfg) {
  const friendBtn = document.getElementById("createFriendRoomBtn");
  if (friendBtn) friendBtn.style.display = multiRoomEnabled ? "inline-flex" : "none";

  const impBtn = document.getElementById("openImportModalBtn");
  const eloBtn = document.getElementById("openLeaderboardBtn");
  if (publicMode) {
    if (impBtn) impBtn.style.display = "none";
    if (eloBtn) {
      eloBtn.style.display = "none";
      const grp = eloBtn.closest(".header-group");
      if (grp) {
        grp.style.display = "none";
        if (grp.nextElementSibling && grp.nextElementSibling.classList.contains("header-divider")) {
          grp.nextElementSibling.style.display = "none";
        }
      }
    }
  }

  const maxSims = (cfg && cfg.max_sims) ? cfg.max_sims : 256;
  const p1S = document.getElementById("p1SimsInput");
  const p2S = document.getElementById("p2SimsInput");
  if (publicMode && p1S) p1S.max = String(maxSims);
  if (publicMode && p2S) p2S.max = String(maxSims);
}

async function joinOrCreateSoloRoom(savedName) {
  const sStore = typeof sessionStorage !== "undefined" ? sessionStorage : null;
  const savedRoom = safeStorageGet(sStore, "traversal_solo_room_id");
  const savedTok = safeStorageGet(sStore, "traversal_solo_token");
  if (savedRoom && savedTok) {
    try {
      const res = await fetch(`/api/rooms/${savedRoom}/state`, {
        headers: { "X-Client-Token": savedTok },
      });
      if (res.ok) {
        activeRoomId = savedRoom;
        roomClientToken = savedTok;
        appState = await res.json();
        return;
      }
    } catch (_) {}
  }
  const created = await apiPost("/api/rooms", {
    mode: "solo",
    terrain_mode: document.getElementById("terrainSelect") ? document.getElementById("terrainSelect").value : "random",
    player_name: savedName || "Player",
  });
  activeRoomId = created.room_id;
  roomClientToken = created.client_token;
  appState = created.state;
  safeStorageSet(sStore, "traversal_solo_room_id", activeRoomId);
  safeStorageSet(sStore, "traversal_solo_token", roomClientToken);
}

async function joinFriendRoom(roomCode, savedName) {
  const lStore = typeof localStorage !== "undefined" ? localStorage : null;
  const sStore = typeof sessionStorage !== "undefined" ? sessionStorage : null;
  const tokKey = `traversal_room_tok_${roomCode}`;
  const existingTok = safeStorageGet(sStore, tokKey) || safeStorageGet(lStore, tokKey);
  const res = await fetch(`/api/rooms/${encodeURIComponent(roomCode)}/join`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      client_token: existingTok || null,
      player_name: savedName || null,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Room not found or expired" }));
    throw new Error(err.detail || err.error || "Failed to join room");
  }
  const joined = await res.json();
  activeRoomId = joined.room_id;
  roomClientToken = joined.client_token;
  appState = joined.state;
  safeStorageSet(sStore, tokKey, roomClientToken);
  safeStorageSet(lStore, tokKey, roomClientToken);
  if (joined.seat === 1) {
    setViewpoint(4, false);
  }
}

async function fetchInitialState() {
  const lStore = typeof localStorage !== "undefined" ? localStorage : null;
  const savedName = safeStorageGet(lStore, "traversal_player_name");
  let configData = null;

  for (let attempt = 0; attempt < 6; attempt++) {
    try {
      const cfgRes = await fetch("/api/config", { cache: "no-store" });
      if (cfgRes.status === 404) {
        configData = null;
        setConnectionBanner(false);
        break;
      }
      if (cfgRes.ok) {
        configData = await cfgRes.json();
        setConnectionBanner(false);
        break;
      }
      throw new Error(`HTTP ${cfgRes.status}`);
    } catch (_) {
      setConnectionBanner(
        true,
        attempt === 0
          ? "Connecting to Traversal server (free tier may take ~15s to wake)..."
          : `Waking Traversal server (attempt ${attempt + 1}/6)...`
      );
      await new Promise((r) => setTimeout(r, 2000));
    }
  }

  if (configData && configData.multi_room) {
    multiRoomEnabled = true;
    publicMode = Boolean(configData.public_mode);
    applyOnlineModeUi(configData);

    const urlRoom = new URLSearchParams(window.location.search).get("room");
    if (urlRoom) {
      try {
        await joinFriendRoom(urlRoom.trim().toLowerCase(), savedName);
      } catch (err) {
        setConnectionBanner(true, `Room "${urlRoom}" expired or not found — starting a Solo match.`);
        updateRoomUrlParam(null);
        await joinOrCreateSoloRoom(savedName);
        setTimeout(() => setConnectionBanner(false), 3500);
      }
    } else {
      await joinOrCreateSoloRoom(savedName);
    }

    lastObservedPly = appState ? appState.ply_count : 0;
    if (appState && (appState.done || appState.match_done) && appState.match_id) {
      lastShownGameOverMatchId = appState.match_id;
    }
    syncClockFromState();
    populateAgentDropdowns();
    syncControlsFromState();
    syncCameraUi();
    autoSelectDefaultPiece();
    renderAll();
    connectRoomWebSocket();
    scheduleAiIfNeeded();
    if (!publicMode) {
      initEloSystem();
      initImportSystem();
    }
    return;
  }

  // Classic single-session visualizer.py fallback
  multiRoomEnabled = false;
  publicMode = false;
  applyOnlineModeUi(null);
  if (savedName) {
    try {
      await apiPost("/api/elo/player_name", { name: savedName });
    } catch (_) {}
  }
  const res = await fetch("/api/state");
  appState = await res.json();
  lastObservedPly = appState.ply_count;
  if (appState && (appState.done || appState.match_done) && appState.match_id) {
    lastShownGameOverMatchId = appState.match_id;
  }
  syncClockFromState();
  populateAgentDropdowns();
  syncControlsFromState();
  syncCameraUi();
  autoSelectDefaultPiece();
  renderAll();
  scheduleAiIfNeeded();
  initEloSystem();
  initImportSystem();
}

function setBusy(flag) {
  isBusy = flag;
  const sp = document.getElementById("aiSpinner");
  if (flag) sp.classList.add("visible");
  else sp.classList.remove("visible");
  document.getElementById("newGameBtn").disabled = flag;
  const matchDone = Boolean(appState && (appState.match_done || appState.done));
  const isFriendLive = Boolean(appState && appState.room && appState.room.mode === "friend" && !matchDone);
  const inReviewBranch = shouldMoveIntoAnalysisBranch();
  document.getElementById("analyzeBtn").disabled = flag || isFriendLive || Boolean(appState && appState.done);
  const stepBtn = document.getElementById("stepAiBtn");
  if (stepBtn) {
    stepBtn.disabled = flag || isFriendLive || Boolean(appState && appState.done);
    stepBtn.textContent = inReviewBranch ? "AI Reply (Branch)" : "Play AI Move";
  }
  const revBtn = document.getElementById("gameReviewBtn");
  if (revBtn) {
    revBtn.disabled = flag || gameReviewLoading || isFriendLive || !appState || appState.max_cursor < 1;
  }
}

// ---------------------------------------------------------------------------
// Tactile Chess Sound Effects (Web Audio API)
// ---------------------------------------------------------------------------
let audioCtx = null;
let soundEnabled = safeStorageGet(typeof localStorage !== "undefined" ? localStorage : null, "traversal_sound_enabled") !== "0";

function getAudioContext() {
  if (!audioCtx) {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (AudioContextClass) {
      audioCtx = new AudioContextClass();
    }
  }
  if (audioCtx && audioCtx.state === "suspended") {
    audioCtx.resume().catch(() => {});
  }
  return audioCtx;
}

window.addEventListener("pointerdown", () => {
  if (audioCtx && audioCtx.state === "suspended") {
    audioCtx.resume().catch(() => {});
  }
}, { passive: true });

function playChessMoveSound(lastMove) {
  if (!soundEnabled) return;
  try {
    const aCtx = getAudioContext();
    if (!aCtx) return;
    const now = aCtx.currentTime;
    const isCapture = Boolean(lastMove && lastMove.captured);

    if (isCapture) {
      playChessCaptureSound(aCtx, now);
    } else {
      playChessStandardMoveSound(aCtx, now);
    }
  } catch (err) {
    console.warn("Audio playback error:", err);
  }
}

function playChessStandardMoveSound(aCtx, t) {
  const bufferSize = Math.floor(aCtx.sampleRate * 0.012);
  const buffer = aCtx.createBuffer(1, bufferSize, aCtx.sampleRate);
  const data = buffer.getChannelData(0);
  for (let i = 0; i < bufferSize; i++) {
    data[i] = (Math.random() * 2 - 1) * Math.exp(-i / (bufferSize * 0.25));
  }
  const noise = aCtx.createBufferSource();
  noise.buffer = buffer;

  const filter = aCtx.createBiquadFilter();
  filter.type = "bandpass";
  filter.frequency.setValueAtTime(3200, t);
  filter.Q.setValueAtTime(1.8, t);

  const noiseGain = aCtx.createGain();
  noiseGain.gain.setValueAtTime(0.35, t);
  noiseGain.gain.exponentialRampToValueAtTime(0.0001, t + 0.014);

  noise.connect(filter);
  filter.connect(noiseGain);
  noiseGain.connect(aCtx.destination);
  noise.start(t);
  noise.stop(t + 0.016);

  const osc = aCtx.createOscillator();
  const oscGain = aCtx.createGain();
  osc.type = "sine";
  osc.frequency.setValueAtTime(360, t);
  osc.frequency.exponentialRampToValueAtTime(120, t + 0.045);

  oscGain.gain.setValueAtTime(0.45, t);
  oscGain.gain.exponentialRampToValueAtTime(0.0001, t + 0.065);

  osc.connect(oscGain);
  oscGain.connect(aCtx.destination);
  osc.start(t);
  osc.stop(t + 0.07);

  const subOsc = aCtx.createOscillator();
  const subGain = aCtx.createGain();
  subOsc.type = "triangle";
  subOsc.frequency.setValueAtTime(120, t);
  subOsc.frequency.exponentialRampToValueAtTime(65, t + 0.04);

  subGain.gain.setValueAtTime(0.25, t);
  subGain.gain.exponentialRampToValueAtTime(0.0001, t + 0.05);

  subOsc.connect(subGain);
  subGain.connect(aCtx.destination);
  subOsc.start(t);
  subOsc.stop(t + 0.055);
}

function playChessCaptureSound(aCtx, t) {
  _playSubImpact(aCtx, t, 420, 160, 3800, 0.45);
  _playSubImpact(aCtx, t + 0.014, 280, 110, 2400, 0.38);
}

function _playSubImpact(aCtx, t, startFreq, endFreq, noiseFilterFreq, vol) {
  const bufferSize = Math.floor(aCtx.sampleRate * 0.014);
  const buffer = aCtx.createBuffer(1, bufferSize, aCtx.sampleRate);
  const data = buffer.getChannelData(0);
  for (let i = 0; i < bufferSize; i++) {
    data[i] = (Math.random() * 2 - 1) * Math.exp(-i / (bufferSize * 0.22));
  }
  const noise = aCtx.createBufferSource();
  noise.buffer = buffer;

  const filter = aCtx.createBiquadFilter();
  filter.type = "bandpass";
  filter.frequency.setValueAtTime(noiseFilterFreq, t);
  filter.Q.setValueAtTime(2.0, t);

  const noiseGain = aCtx.createGain();
  noiseGain.gain.setValueAtTime(vol * 0.75, t);
  noiseGain.gain.exponentialRampToValueAtTime(0.0001, t + 0.015);

  noise.connect(filter);
  filter.connect(noiseGain);
  noiseGain.connect(aCtx.destination);
  noise.start(t);
  noise.stop(t + 0.018);

  const osc = aCtx.createOscillator();
  const oscGain = aCtx.createGain();
  osc.type = "sine";
  osc.frequency.setValueAtTime(startFreq, t);
  osc.frequency.exponentialRampToValueAtTime(endFreq, t + 0.045);

  oscGain.gain.setValueAtTime(vol, t);
  oscGain.gain.exponentialRampToValueAtTime(0.0001, t + 0.06);

  osc.connect(oscGain);
  oscGain.connect(aCtx.destination);
  osc.start(t);
  osc.stop(t + 0.065);
}

function updateSoundButtonState() {
  const btn = document.getElementById("toggleSoundBtn");
  if (!btn) return;
  btn.classList.toggle("active-toggle", soundEnabled);
  const label = btn.querySelector(".btn-label");
  if (label) {
    label.textContent = soundEnabled ? "Sound" : "Muted";
  }
  btn.title = soundEnabled ? "Move sounds: ON [M]" : "Move sounds: MUTED [M]";
}

// ---------------------------------------------------------------------------
// Controls Synchronization
// ---------------------------------------------------------------------------
function populateAgentDropdowns() {
  if (!appState || !appState.available_agents) return;
  const p1Sel = document.getElementById("p1AgentSelect");
  const p2Sel = document.getElementById("p2AgentSelect");
  if (!p1Sel || !p2Sel) return;

  const p1Val = p1Sel.value || (appState.settings && appState.settings.p1_agent);
  const p2Val = p2Sel.value || (appState.settings && appState.settings.p2_agent);

  p1Sel.innerHTML = "";
  p2Sel.innerHTML = "";

  const agents = appState.available_agents.filter((ag) => {
    if (!ag || ag.id === "human") return true;
    if (ag.kind === "heuristic") return true;
    if (ag.is_best !== undefined) return !!ag.is_best;
    const baseId = (ag.base_id || ag.id.split(":")[0] || "").toLowerCase().replace(/\\/g, "/");
    const filename = baseId.split("/").pop();
    return filename === "best.pt";
  });

  for (const ag of agents) {
    const o1 = document.createElement("option");
    o1.value = ag.id;
    o1.textContent = ag.label;
    p1Sel.appendChild(o1);

    const o2 = document.createElement("option");
    o2.value = ag.id;
    o2.textContent = ag.label;
    p2Sel.appendChild(o2);
  }

  if (p1Val && !agents.some((a) => a.id === p1Val)) {
    const cur = appState.available_agents.find((a) => a.id === p1Val);
    if (cur) {
      const o1 = document.createElement("option");
      o1.value = cur.id;
      o1.textContent = cur.label;
      p1Sel.appendChild(o1);
    }
  }
  if (p2Val && !agents.some((a) => a.id === p2Val)) {
    const cur = appState.available_agents.find((a) => a.id === p2Val);
    if (cur) {
      const o2 = document.createElement("option");
      o2.value = cur.id;
      o2.textContent = cur.label;
      p2Sel.appendChild(o2);
    }
  }

  if (p1Val) p1Sel.value = p1Val;
  if (p2Val) p2Sel.value = p2Val;
}

function syncControlsFromState() {
  if (!appState) return;
  const s = appState.settings;
  document.getElementById("deviceBadge").textContent = s.device.toUpperCase();
  document.getElementById("p1AgentSelect").value = s.p1_agent;
  document.getElementById("p2AgentSelect").value = s.p2_agent;
  document.getElementById("p1SimsInput").value = s.p1_sims;
  document.getElementById("p2SimsInput").value = s.p2_sims;
  document.getElementById("terrainSelect").value = s.terrain_mode;
}

function hasHumanPlayer() {
  if (!appState || !appState.settings) return false;
  return (
    appState.settings.p1_agent === "human" ||
    appState.settings.p2_agent === "human"
  );
}

function isCurrentPlayerHuman() {
  if (!appState || appState.done || !appState.settings) return false;
  const agent =
    appState.current_player === 0
      ? appState.settings.p1_agent
      : appState.settings.p2_agent;
  return agent === "human";
}

function autoSelectDefaultPiece() {
  if (!appState) {
    selectedPlayer = null;
    selectedPieceIdx = null;
    return;
  }
  if (appState.done) {
    const curInfo = getSelectedPieceInfo();
    if (!curInfo) {
      selectedPlayer = null;
      selectedPieceIdx = null;
    }
    return;
  }
  selectedPlayer = appState.current_player;
  const pieces = appState.inspector.players_pieces
    ? appState.inspector.players_pieces[selectedPlayer]
    : appState.inspector.current_player_pieces;
  if (
    selectedPieceIdx !== null &&
    pieces[selectedPieceIdx] &&
    pieces[selectedPieceIdx].status === 0
  ) {
    return;
  }
  const firstActive = pieces.find(
    (p) => p.status === 0 && (p.legal_moves.length > 0 || p.can_finish)
  );
  selectedPieceIdx = firstActive ? firstActive.piece_idx : null;
}

// ---------------------------------------------------------------------------
// Auto-Play & AI Turn Triggering
// ---------------------------------------------------------------------------
function isFriendMode() {
  return Boolean(appState && appState.room && appState.room.mode === "friend");
}

function isInAnalysisBranch() {
  return Boolean(appState && appState.branch && appState.branch.active);
}

function shouldMoveIntoAnalysisBranch() {
  if (!appState) return false;
  if (appState.simulation_mode && appState.simulation_mode.active) return false;
  if (isInAnalysisBranch()) return true;
  if (appState.match_done || appState.done) return true;
  if (gameReviewData && gameReviewMatchId === appState.match_id) return true;
  if (appState.cursor < appState.max_cursor) return true;
  return false;
}

function canLocalUserActInRoom() {
  if (!appState || appState.done) return false;
  if (isInAnalysisBranch()) return true;
  if (isFriendMode() && appState.match_done) return true;
  if (!isFriendMode()) return true;
  return appState.room.seat === appState.current_player;
}

function scheduleAiIfNeeded() {
  if (autoPlayTimer) {
    clearTimeout(autoPlayTimer);
    autoPlayTimer = null;
  }
  if (!appState || appState.done || isBusy || isFriendMode()) {
    if (appState && appState.done && autoPlayActive) {
      toggleAutoPlay(false);
    }
    return;
  }

  if ((appState.simulation_mode && appState.simulation_mode.active) || isInAnalysisBranch()) {
    return;
  }

  if (appState.cursor < appState.max_cursor) {
    if (autoPlayActive) {
      const delay = parseInt(document.getElementById("autoSpeedSelect").value, 10) || 600;
      autoPlayTimer = setTimeout(async () => {
        appState = await apiPost("/api/jump", { cursor: appState.cursor + 1 });
        playChessMoveSound(appState.last_move);
        autoSelectDefaultPiece();
        renderAll();
        scheduleAiIfNeeded();
      }, delay);
    }
    return;
  }

  const curAgent =
    appState.current_player === 0
      ? appState.settings.p1_agent
      : appState.settings.p2_agent;
  const otherAgent =
    appState.current_player === 0
      ? appState.settings.p2_agent
      : appState.settings.p1_agent;

  const bothAi = curAgent !== "human" && otherAgent !== "human";

  if (curAgent !== "human" && (!bothAi || autoPlayActive)) {
    const delay = bothAi
      ? parseInt(document.getElementById("autoSpeedSelect").value, 10) || 600
      : 180;
    autoPlayTimer = setTimeout(() => {
      triggerAiMove();
    }, delay);
  }
}

function toggleAutoPlay(forceState) {
  autoPlayActive = forceState !== undefined ? forceState : !autoPlayActive;
  const btn = document.getElementById("autoPlayBtn");
  const label = btn ? btn.querySelector(".btn-label") : null;
  if (autoPlayActive) {
    if (label) label.textContent = "⏸ Pause";
    else if (btn) btn.textContent = "⏸ Pause";
    if (btn) btn.classList.add("active-toggle");
    scheduleAiIfNeeded();
  } else {
    if (label) label.textContent = "▶ Auto";
    else if (btn) btn.textContent = "▶ Auto";
    if (btn) btn.classList.remove("active-toggle");
    if (autoPlayTimer) {
      clearTimeout(autoPlayTimer);
      autoPlayTimer = null;
    }
  }
}

async function executeBranchMove(action, source = "user", opts = {}) {
  if (isBusy || !appState) return;
  reviewHighlightBestMove = null;
  try {
    setBusy(true);
    const payload = { action, source, ...opts };
    const nextState = await apiPost("/api/branch/move", payload);
    appState = nextState;
    playChessMoveSound(appState.last_move);
    autoSelectDefaultPiece();
    renderAll();
  } catch (err) {
    alert(err.message);
  } finally {
    setBusy(false);
    renderAll();
  }
}

async function triggerBranchAiMove() {
  if (isBusy || !appState || appState.done) return;
  reviewHighlightBestMove = null;
  try {
    setBusy(true);
    renderStatusBanner();
    const nextState = await apiPost("/api/branch/ai_move", {});
    appState = nextState;
    playChessMoveSound(appState.last_move);
    autoSelectDefaultPiece();
    renderAll();
  } catch (err) {
    alert("Branch AI move failed: " + err.message);
  } finally {
    setBusy(false);
    renderAll();
  }
}

async function selectAnalysisBranch(branchId, branchCursor = null, mainlineCursor = null) {
  if (isBusy || isScrubbing || !appState) return;
  toggleAutoPlay(false);
  reviewHighlightBestMove = null;
  isScrubbing = true;
  try {
    appState = await apiPost("/api/branch/select", {
      branch_id: branchId,
      branch_cursor: branchCursor,
      mainline_cursor: mainlineCursor,
    });
    autoSelectDefaultPiece();
    renderAll();
  } catch (err) {
    console.error(err);
  } finally {
    isScrubbing = false;
  }
}

async function deleteAnalysisBranch(branchId = null) {
  if (isBusy || isScrubbing || !appState) return;
  toggleAutoPlay(false);
  reviewHighlightBestMove = null;
  isScrubbing = true;
  try {
    appState = await apiPost("/api/branch/delete", { branch_id: branchId });
    autoSelectDefaultPiece();
    renderAll();
  } catch (err) {
    console.error(err);
  } finally {
    isScrubbing = false;
  }
}

async function triggerAiMove() {
  if (isBusy || !appState || appState.done) return;
  if (shouldMoveIntoAnalysisBranch()) {
    await triggerBranchAiMove();
    return;
  }
  if (isFriendMode()) return;
  reviewHighlightBestMove = null;
  try {
    setBusy(true);
    renderStatusBanner();
    const nextState = await apiPost("/api/ai_move", {});
    applyIncomingRoomState(nextState);
  } catch (err) {
    console.error(err);
  } finally {
    setBusy(false);
    renderAll();
    scheduleAiIfNeeded();
  }
}

async function executeHumanAction(action) {
  if (isBusy || !appState || appState.done) return;
  if (shouldMoveIntoAnalysisBranch()) {
    await executeBranchMove(action, "user");
    return;
  }
  if (!canLocalUserActInRoom()) return;
  reviewHighlightBestMove = null;
  try {
    setBusy(true);
    const nextState = await apiPost("/api/move", { action });
    applyIncomingRoomState(nextState);
  } catch (err) {
    alert(err.message);
  } finally {
    setBusy(false);
    renderAll();
    scheduleAiIfNeeded();
  }
}

// ---------------------------------------------------------------------------
// UI Panels Rendering
// ---------------------------------------------------------------------------
function renderFriendRoomBanner() {
  const banner = document.getElementById("friendRoomBanner");
  const codeEl = document.getElementById("friendRoomCode");
  const roleEl = document.getElementById("friendRoleBadge");
  const timeBadgeEl = document.getElementById("friendTimeBadge");
  const presEl = document.getElementById("friendPresenceBadge");
  const swapSeatsBtn = document.getElementById("friendSwapSeatsBtn");
  const changeTimeBtn = document.getElementById("friendChangeTimeBtn");
  const p1Sel = document.getElementById("p1AgentSelect");
  const p2Sel = document.getElementById("p2AgentSelect");
  const p1Sims = document.getElementById("p1SimsInput");
  const p2Sims = document.getElementById("p2SimsInput");
  const swapSidesBtn = document.getElementById("swapSidesBtn");
  const newGameBtn = document.getElementById("newGameBtn");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const reviewBtn = document.getElementById("gameReviewBtn");
  const simBtn = document.getElementById("toggleSimulationBtn");
  const analViewBtn = document.getElementById("viewModeAnalyticsBtn");

  const stepBtn = document.getElementById("stepAiBtn");
  const inReviewBranch = shouldMoveIntoAnalysisBranch();

  if (!appState || !isFriendMode()) {
    if (banner) banner.style.display = "none";
    [p1Sel, p2Sel, p1Sims, p2Sims, swapSidesBtn].forEach((el) => {
      if (el) el.disabled = false;
    });
    if (simBtn) simBtn.disabled = false;
    if (analViewBtn) analViewBtn.disabled = false;
    if (analyzeBtn) analyzeBtn.disabled = isBusy || Boolean(appState && appState.done);
    if (stepBtn) {
      stepBtn.disabled = isBusy || Boolean(appState && appState.done);
      stepBtn.textContent = inReviewBranch ? "AI Reply (Branch)" : "Play AI Move";
    }
    if (reviewBtn) reviewBtn.disabled = isBusy || gameReviewLoading || !appState || appState.max_cursor < 1;
    return;
  }

  const r = appState.room;
  if (banner) banner.style.display = "flex";
  if (codeEl) codeEl.textContent = r.room_id;

  if (timeBadgeEl) {
    const clk = appState.clock;
    timeBadgeEl.textContent = clk && clk.enabled ? clk.label : "Unlimited";
  }

  if (roleEl) {
    if (r.seat === 0) {
      roleEl.textContent = "You: Player 1 (Blue)";
      roleEl.style.color = "var(--p1-color)";
    } else if (r.seat === 1) {
      roleEl.textContent = "You: Player 2 (Red)";
      roleEl.style.color = "var(--p2-color)";
    } else {
      roleEl.textContent = "Spectator (View Only)";
      roleEl.style.color = "var(--text-muted)";
    }
  }

  if (presEl) {
    const specSuffix = r.spectators > 0 ? ` · ${r.spectators} watching` : "";
    if (r.seat === 0) {
      if (r.p2_connected) presEl.textContent = `Opponent connected (${r.p2_name})${specSuffix}`;
      else if (r.p2_claimed) presEl.textContent = `Opponent reconnecting...${specSuffix}`;
      else presEl.textContent = `Share invite link for friend to join${specSuffix}`;
    } else if (r.seat === 1) {
      if (r.p1_connected) presEl.textContent = `Host connected (${r.p1_name})${specSuffix}`;
      else presEl.textContent = `Host reconnecting...${specSuffix}`;
    } else {
      presEl.textContent = `P1 ${r.p1_connected ? "online" : "offline"} · P2 ${r.p2_connected ? "online" : "offline"}${specSuffix}`;
    }
  }

  const isPlayer = r.seat === 0 || r.seat === 1;
  if (swapSeatsBtn) swapSeatsBtn.disabled = !isPlayer || isBusy;
  if (changeTimeBtn) changeTimeBtn.disabled = !isPlayer || isBusy;
  if (newGameBtn) newGameBtn.disabled = !isPlayer || isBusy;
  [p1Sel, p2Sel, p1Sims, p2Sims, swapSidesBtn].forEach((el) => {
    if (el) el.disabled = true;
  });

  const matchDone = Boolean(appState.match_done || appState.done);
  const lockPostGameTools = !matchDone;
  if (analyzeBtn) analyzeBtn.disabled = isBusy || appState.done || lockPostGameTools;
  if (stepBtn) {
    stepBtn.disabled = isBusy || appState.done || lockPostGameTools;
    stepBtn.textContent = inReviewBranch ? "AI Reply (Branch)" : "Play AI Move";
  }
  if (reviewBtn) reviewBtn.disabled = isBusy || gameReviewLoading || lockPostGameTools || appState.max_cursor < 1;
  if (simBtn) simBtn.disabled = lockPostGameTools;
  if (analViewBtn) analViewBtn.disabled = lockPostGameTools;
}

function renderAnalysisBranchBanner() {
  const banner = document.getElementById("analysisBranchBanner");
  if (!banner) return;
  const br = appState && appState.branch;
  if (br && br.active) {
    banner.style.display = "flex";
    const anchorEl = document.getElementById("branchAnchorPly");
    const countEl = document.getElementById("branchMovesCount");
    const aiBtn = document.getElementById("branchAiMoveBtn");
    const anaBtn = document.getElementById("branchAnalyzeBtn");
    if (anchorEl) anchorEl.textContent = String(br.anchor_ply !== null ? br.anchor_ply : 0);
    if (countEl) countEl.textContent = String(br.branch_cursor || 0);
    if (aiBtn) aiBtn.disabled = isBusy || Boolean(appState.done);
    if (anaBtn) anaBtn.disabled = isBusy || Boolean(appState.done);
  } else {
    banner.style.display = "none";
  }
}

function renderAll() {
  if (!appState) return;
  renderFriendRoomBanner();
  renderClockDisplays();
  renderStatusBanner();
  renderSimulationBanner();
  renderAnalysisBranchBanner();
  renderPlayerCards();
  renderSelectedPiecePanel();
  renderHoverInspector();
  renderAnalysisPanel();
  renderGameReviewPanel();
  renderMoveLog();
  updateHighContrastUi();
  drawBoard();
  const matchDone = Boolean(appState.match_done || appState.done);
  if (analyticsActive && isAnalyticsStale() && !analyticsLoading && (!isFriendMode() || matchDone)) {
    fetchAnalytics();
  }
}

function renderSimulationBanner() {
  const banner = document.getElementById("simulationBanner");
  const toggleBtn = document.getElementById("toggleSimulationBtn");
  if (!banner) return;
  const sim = appState && appState.simulation_mode;
  if (sim && sim.active) {
    banner.style.display = "flex";
    if (toggleBtn) toggleBtn.classList.add("sim-active");
    const plyEl = document.getElementById("simStartPly");
    const countEl = document.getElementById("simPliesCount");
    if (plyEl) plyEl.textContent = sim.sim_start_ply !== null ? sim.sim_start_ply : 0;
    if (countEl) countEl.textContent = sim.sim_plies_count !== null ? sim.sim_plies_count : 0;

    const stepAiBtn = document.getElementById("simStepAiBtn");
    if (stepAiBtn) {
      stepAiBtn.disabled = isBusy || (appState && appState.done);
      const curAgent = appState.current_player === 0 ? appState.settings.p1_agent : appState.settings.p2_agent;
      stepAiBtn.title = curAgent === "human"
        ? `Optionally force an AI move for Player ${appState.current_player + 1}`
        : `Optionally play AI move for Player ${appState.current_player + 1} (${curAgent})`;
    }
  } else {
    banner.style.display = "none";
    if (toggleBtn) toggleBtn.classList.remove("sim-active");
  }
}

function renderStatusBanner() {
  const dot = document.getElementById("turnDot");
  const txt = document.getElementById("statusText");
  document.getElementById("plyCounter").textContent = `${appState.ply_count} / 200`;
  document.getElementById("finishedCounter").textContent = `${appState.total_pieces_finished} / 2`;
  document.getElementById("terrainModeLabel").textContent = appState.terrain_mode;

  const alertBanner = document.getElementById("eloAlertBanner");
  const summaryBtn = document.getElementById("openGameOverBtn");
  const matchDone = Boolean(appState && (appState.match_done || appState.done));
  if (summaryBtn) {
    summaryBtn.style.display = matchDone ? "inline-flex" : "none";
  }

  if (appState.done) {
    const reasonMap = {
      sentinel_instant_win: "Sentinel Instant Victory",
      two_piece_finish: "Two-Piece Finish Score Comparison",
      elimination: "Opponent Eliminated",
      no_legal_moves: "Opponent Has No Legal Moves",
      ply_limit: "200-Ply Limit Tiebreaker",
      threefold_repetition: "Threefold Repetition Draw",
      timeout: "Time Expired",
    };
    const rText = reasonMap[appState.termination_reason] || appState.termination_reason || "";
    const pNames = getPlayerDisplayNames();
    const branchPrefix = isInAnalysisBranch()
      ? `<span class="badge" style="border-color:var(--accent-secondary); color:var(--accent-secondary); margin-right:5px;">Branch Ended</span>`
      : "";
    if (appState.winner === 0) {
      dot.style.background = isInAnalysisBranch() ? "var(--accent-secondary)" : "var(--p1-color)";
      txt.innerHTML = `${branchPrefix}<span style="color:var(--p1-color); font-weight:700;">${escapeHtml(pNames[0])} Wins</span> — ${escapeHtml(rText)}`;
    } else if (appState.winner === 1) {
      dot.style.background = isInAnalysisBranch() ? "var(--accent-secondary)" : "var(--p2-color)";
      txt.innerHTML = `${branchPrefix}<span style="color:var(--p2-color); font-weight:700;">${escapeHtml(pNames[1])} Wins</span> — ${escapeHtml(rText)}`;
    } else {
      dot.style.background = isInAnalysisBranch() ? "var(--accent-secondary)" : "var(--accent-gold)";
      txt.innerHTML = `${branchPrefix}<span style="color:var(--accent-gold); font-weight:700;">Draw Game</span> — ${escapeHtml(rText)}`;
    }

    if (alertBanner && !isInAnalysisBranch() && appState.elo && appState.elo.last_update) {
      const up = appState.elo.last_update;
      const d1Sign = up.p1_delta >= 0 ? `+${up.p1_delta.toFixed(1)}` : `${up.p1_delta.toFixed(1)}`;
      const d2Sign = up.p2_delta >= 0 ? `+${up.p2_delta.toFixed(1)}` : `${up.p2_delta.toFixed(1)}`;
      alertBanner.innerHTML = `
        <strong>Elo Result:</strong>
        <span style="color:var(--p1-color); font-weight:700;">${escapeHtml(up.p1_name)}</span>
        <span class="tabular">(${d1Sign} → <strong>${up.p1_rating_after.toFixed(1)}</strong>)</span>
        <span class="muted-hint">vs</span>
        <span style="color:var(--p2-color); font-weight:700;">${escapeHtml(up.p2_name)}</span>
        <span class="tabular">(${d2Sign} → <strong>${up.p2_rating_after.toFixed(1)}</strong>)</span>
        <span style="color:var(--accent-gold); font-weight:700;">— Winner: ${escapeHtml(up.winner_name)}</span>
      `;
      alertBanner.style.display = "flex";
    } else if (alertBanner) {
      alertBanner.style.display = "none";
    }
    return;
  }

  if (alertBanner) alertBanner.style.display = "none";

  const p = appState.current_player;
  const agent = p === 0 ? appState.settings.p1_agent : appState.settings.p2_agent;
  const isSim = appState.simulation_mode && appState.simulation_mode.active;
  dot.style.background = isInAnalysisBranch()
    ? "var(--accent-secondary)"
    : (p === 0 ? "var(--p1-color)" : "var(--p2-color)");
  if (isInAnalysisBranch()) {
    const br = appState.branch;
    const names = getPlayerDisplayNames();
    txt.innerHTML = `<strong style="color:var(--accent-secondary);">Analysis Branch</strong> <span class="muted-hint">(from Ply #${br.anchor_ply}, +${br.branch_cursor})</span> — <strong style="color:${p === 0 ? "var(--p1-color)" : "var(--p2-color)"};">${escapeHtml(names[p])}</strong> to move`;
  } else if (appState.match_done) {
    txt.innerHTML = `<strong>Game Replay &middot; Ply ${appState.cursor} / ${appState.max_cursor}</strong> <span class="muted-hint">— Move a piece or click AI Reply to test a branch</span>`;
  } else if (isFriendMode()) {
    const r = appState.room;
    if (r.seat === p) {
      txt.innerHTML = `<strong style="color:${p === 0 ? "var(--p1-color)" : "var(--p2-color)"};">Your Turn (Player ${p + 1})</strong> — Select a piece and move`;
    } else if (r.seat === 0 || r.seat === 1) {
      txt.textContent = `Waiting for opponent (Player ${p + 1}'s turn)...`;
    } else {
      txt.textContent = `Spectating — Player ${p + 1}'s turn`;
    }
  } else if (isBusy) {
    txt.textContent = `Player ${p + 1} (${agent}) thinking...`;
  } else if (isSim && agent !== "human") {
    txt.innerHTML = `Player ${p + 1} (${escapeHtml(agent)}) — <strong style="color:var(--sim-accent);">Simulation: play move or click Step AI</strong>`;
  } else if (agent === "human") {
    txt.textContent = `Player ${p + 1}'s Turn (Human) — Select a piece and destination`;
  } else {
    txt.textContent = `Player ${p + 1}'s Turn (${agent})`;
  }
}

function renderPlayerCards() {
  document.getElementById("p1Score").textContent = `${appState.scores[0]} pts`;
  document.getElementById("p2Score").textContent = `${appState.scores[1]} pts`;

  if (appState.elo) {
    const p1Pill = document.getElementById("p1EloPill");
    const p2Pill = document.getElementById("p2EloPill");
    if (p1Pill) p1Pill.textContent = `${Math.round(appState.elo.p1_rating)} Elo`;
    if (p2Pill) p2Pill.textContent = `${Math.round(appState.elo.p2_rating)} Elo`;

    const hdrBadge = document.getElementById("headerEloBadge");
    if (hdrBadge) {
      const humanRating = appState.settings.p1_agent === "human"
        ? appState.elo.p1_rating
        : (appState.settings.p2_agent === "human" ? appState.elo.p2_rating : null);
      if (humanRating !== null) {
        hdrBadge.textContent = `${Math.round(humanRating)}`;
      }
    }
  }

  const p1Card = document.getElementById("p1Card");
  const p2Card = document.getElementById("p2Card");
  p1Card.classList.toggle("p1-active", !appState.done && appState.current_player === 0);
  p2Card.classList.toggle("p2-active", !appState.done && appState.current_player === 1);

  for (let pl = 0; pl < 2; pl++) {
    const container = document.getElementById(pl === 0 ? "p1Roster" : "p2Roster");
    container.innerHTML = "";
    for (const pc of appState.pieces[pl]) {
      const div = document.createElement("div");
      div.className = "piece-chip";
      if (pc.status === 1) div.classList.add("captured");
      else if (pc.status === 2) div.classList.add("finished");
      else if (pl === selectedPlayer && pc.piece_idx === selectedPieceIdx) {
        div.classList.add("selected");
      }

      const locText =
        pc.status === 0
          ? `(${pc.r},${pc.c})`
          : pc.status === 2
          ? "FIN"
          : "OUT";

      const shapeIcon = pc.type === 0 ? "⬟" : pc.type === 1 ? "◆" : "▲";
      div.innerHTML = `
        <span class="piece-chip-name">
          <span>${shapeIcon}</span>
          <strong>${PIECE_SHORT[pc.piece_idx]}</strong>
        </span>
        <span class="piece-chip-loc">${locText}</span>
      `;

      if (pc.status === 0) {
        div.addEventListener("click", () => {
          if (selectedPlayer === pl && selectedPieceIdx === pc.piece_idx) {
            selectedPlayer = null;
            selectedPieceIdx = null;
          } else {
            selectedPlayer = pl;
            selectedPieceIdx = pc.piece_idx;
          }
          renderAll();
        });
      }
      container.appendChild(div);
    }
  }
}

function renderSelectedPiecePanel() {
  const infoEl = document.getElementById("selectedPieceInfo");
  const finishBtn = document.getElementById("finishMoveBtn");
  const togglePathBtn = document.getElementById("toggleFinishPathBtn");

  const pInfo = getSelectedPieceInfo();
  if (!appState || !pInfo) {
    infoEl.innerHTML =
      '<span class="muted-hint">Click any active piece on the board or in either player\'s roster to inspect destinations, special rules, and combat math.</span>';
    finishBtn.style.display = "none";
    if (togglePathBtn) togglePathBtn.style.display = "none";
    return;
  }

  const h0 = appState.terrain[pInfo.r][pInfo.c];
  const isTurnPiece = !appState.done && selectedPlayer === appState.current_player;
  const ownerColor = selectedPlayer === 0 ? "var(--p1-color)" : "var(--p2-color)";
  const modeBadge = isTurnPiece
    ? `<span class="badge badge-turn-active">Active Turn</span>`
    : `<span class="badge badge-preview">Preview</span>`;

  let finishPreviewHtml = "";
  if (pInfo.can_finish && !isTurnPiece) {
    finishPreviewHtml = `
      <div class="notice-box notice-finish">
        Eligible to finish on P${selectedPlayer + 1}'s turn (+${pInfo.score_val} pt)${pInfo.is_sentinel_instant_win ? " — Sentinel Instant Win" : ""}
      </div>
    `;
  }

  let vanguardNoticeHtml = "";
  if (pInfo.type === 1) {
    const bonusCount = pInfo.legal_moves.filter(
      (m) => m.is_vanguard_bonus || m.d_min === 4
    ).length;
    vanguardNoticeHtml = `
      <div class="notice-box notice-vanguard">
        <strong>Vanguard Charge:</strong> Squares at <em>d=4</em> receive <strong>+1 Attack Strength</strong> (${bonusCount} reachable).
      </div>
    `;
  }

  const forbiddenCount = pInfo.forbidden_moves ? pInfo.forbidden_moves.length : 0;

  let finishPathHtml = "";
  if (showPieceFinishPath && pInfo.finish_path) {
    const fp = pInfo.finish_path;
    const segsHtml = (fp.turn_segments || [])
      .map(
        (s) =>
          `<div class="path-turn-row">
            <span><strong>Turn ${s.turn}:</strong> (${s.from[0]},${s.from[1]}) → (${s.to[0]},${s.to[1]})</span>
            <span style="color:var(--p1-color); font-weight:600;">${s.action === "finish" ? "FINISH" : `cost ${s.cost}/${pInfo.movement}`}</span>
          </div>`
      )
      .join("");

    finishPathHtml = `
      <div class="notice-box notice-path">
        <div class="section-header-row" style="margin-bottom:4px;">
          <strong style="color:var(--p1-color); font-size:11.5px;">Shortest Route to Finish</strong>
          <span class="badge badge-turns">${fp.turns} ${fp.turns === 1 ? "TURN" : "TURNS"}</span>
        </div>
        <div style="font-size:11px; margin-bottom:4px;">
          Total Cost: <strong>${fp.total_cost}</strong> across <strong>${fp.total_steps}</strong> steps (Target r${selectedPlayer === 0 ? 9 : 0})
        </div>
        <div class="path-turn-list">${segsHtml}</div>
      </div>
    `;
  }

  infoEl.innerHTML = `
    <div class="inspector-header">
      <strong style="font-size:12.5px; color:${ownerColor};">
        P${selectedPlayer + 1} ${escapeHtml(pInfo.name)} at (${pInfo.r}, ${pInfo.c})
      </strong>
      <div style="display:flex; gap:5px; align-items:center;">
        ${modeBadge}
        <span class="badge tabular">h=${h0}</span>
      </div>
    </div>
    <div class="inspector-sub">
      ${PIECE_ROLE_DESC[pInfo.type]}
    </div>
    <div class="inspector-counts tabular">
      Destinations: <strong style="color:var(--accent-green);">${pInfo.legal_moves.length} legal</strong>
      ${forbiddenCount > 0 ? ` · <strong class="muted-hint">${forbiddenCount} blocked</strong>` : ""}
      ${pInfo.blocked_attacks.length > 0 ? ` · <strong style="color:var(--danger);">${pInfo.blocked_attacks.length} outmatched</strong>` : ""}
    </div>
    ${vanguardNoticeHtml}
    ${finishPreviewHtml}
    ${finishPathHtml}
  `;

  if (togglePathBtn) {
    if (pInfo && pInfo.status === 0 && pInfo.finish_path) {
      togglePathBtn.style.display = "inline-flex";
      const labelSpan = togglePathBtn.querySelector(".btn-label");
      const text = showPieceFinishPath
        ? "Hide Path to Finish"
        : `Path to Finish (${pInfo.finish_path.turns} Turns)`;
      if (labelSpan) labelSpan.textContent = text;
      else togglePathBtn.textContent = text;
      togglePathBtn.classList.toggle("active-toggle", showPieceFinishPath);
      togglePathBtn.onclick = () => {
        showPieceFinishPath = !showPieceFinishPath;
        renderSelectedPiecePanel();
        drawBoard();
      };
    } else {
      togglePathBtn.style.display = "none";
    }
  }

  if (isTurnPiece && pInfo.can_finish && pInfo.finish_action !== null) {
    finishBtn.style.display = "inline-flex";
    if (pInfo.is_sentinel_instant_win) {
      finishBtn.textContent = `Finish ${pInfo.name} — Sentinel Instant Victory`;
    } else {
      finishBtn.textContent = `Step Off Board to Finish (+${pInfo.score_val} pt)`;
    }
    finishBtn.onclick = () => executeHumanAction(pInfo.finish_action);
  } else {
    finishBtn.style.display = "none";
  }
}

function renderHoverInspector() {
  const box = document.getElementById("hoverInspector");
  if (!appState || !hoveredCell || hoveredCell.r === undefined) {
    box.innerHTML = `<span class="muted-hint">Hover over any board square to inspect its elevation, occupant defense, and exact movement/combat math from the selected piece.</span>`;
    return;
  }

  const { r, c } = hoveredCell;
  const h = appState.terrain[r][c];

  let occInfo = `<span class="muted-hint">Empty Square</span>`;
  for (let pl = 0; pl < 2; pl++) {
    for (const pc of appState.pieces[pl]) {
      if (pc.status === 0 && pc.r === r && pc.c === c) {
        const defGrid = appState.inspector.player_def
          ? appState.inspector.player_def[pl]
          : (pl === appState.current_player ? appState.inspector.my_def : appState.inspector.opp_def);
        const defVal = defGrid ? defGrid[r][c] : "-";
        const color = pl === 0 ? "var(--p1-color)" : "var(--p2-color)";
        occInfo = `<strong style="color:${color};">P${pl + 1} ${escapeHtml(pc.name)}</strong> (Base S=${pc.strength}, Eff. Def=${defVal})`;
      }
    }
  }

  if (analyticsActive && analyticsData) {
    const meta = ANALYTICS_LAYER_META[analyticsLayer];
    const curVal = getAnalyticsValue(r, c, analyticsLayer);
    const curFmt = curVal !== null && curVal !== undefined ? meta.format(curVal) : "-";
    const sVal = getAnalyticsValue(r, c, "val_Sentinel");
    const vVal = getAnalyticsValue(r, c, "val_Vanguard");
    const eVal = getAnalyticsValue(r, c, "val_Explorer");
    const pol = getAnalyticsValue(r, c, "policy_priors");

    box.innerHTML = `
      <div class="inspector-header" style="border-bottom:1px solid var(--border); padding-bottom:4px;">
        <strong>Tile (${r}, ${c}) · h=${h}</strong>
        <span class="badge badge-turn-active">Analytics</span>
      </div>
      <div class="inspector-metric-box">
        <div class="inspector-metric-label">${escapeHtml(meta.title)}</div>
        <div class="inspector-metric-val">${escapeHtml(curFmt)}</div>
      </div>
      <div class="inspector-grid">
        <div>P1 Dijkstra: <strong style="color:var(--accent-green);">${analyticsData.my_dist[r][c].toFixed(1)}</strong></div>
        <div>P2 Dijkstra: <strong style="color:var(--p2-color);">${analyticsData.opp_dist[r][c].toFixed(1)}</strong></div>
        <div>Topo Adv: <strong>${(analyticsData.topo_adv[r][c] > 0 ? "+" : "") + analyticsData.topo_adv[r][c].toFixed(1)}</strong></div>
        <div>L2 Norm: <strong style="color:var(--accent-gold);">${analyticsData.static_l2_norm[r][c].toFixed(1)}</strong></div>
        <div>Sentinel V(s): <strong style="color:${sVal > 0.8 ? "var(--accent-green)" : "var(--text-main)"};">${(sVal > 0 ? "+" : "") + (sVal !== null ? sVal.toFixed(2) : "-")}</strong></div>
        <div>Vanguard V(s): <strong>${(vVal > 0 ? "+" : "") + (vVal !== null ? vVal.toFixed(2) : "-")}</strong></div>
        <div>Explorer V(s): <strong>${(eVal > 0 ? "+" : "") + (eVal !== null ? eVal.toFixed(2) : "-")}</strong></div>
        <div>Move Policy: <strong style="color:var(--p2-color);">${pol > 0.0005 ? (pol * 100).toFixed(1) + "%" : "0%"}</strong></div>
      </div>
      <div class="inspector-footer">Occupant: ${occInfo}</div>
    `;
    return;
  }

  let moveDetailHtml = "";
  const pInfo = getSelectedPieceInfo();
  if (pInfo) {
    const legalMove = pInfo.legal_moves.find((m) => m.r === r && m.c === c);
    const forbiddenMove = pInfo.forbidden_moves
      ? pInfo.forbidden_moves.find((m) => m.r === r && m.c === c)
      : null;
    const blockedMove = pInfo.blocked_attacks.find((m) => m.r === r && m.c === c);
    const m = legalMove || forbiddenMove || blockedMove;

    if (m) {
      const cVal = m.d_min !== null && m.d_min !== undefined ? m.d_min : m.d_unblocked;
      const costText = m.special
        ? `Explorer Special (${m.special.toUpperCase()})`
        : `Dijkstra Cost = ${cVal !== null && cVal !== undefined ? cVal : "?"} / ${pInfo.movement}`;

      const isTurnPiece = !appState.done && selectedPlayer === appState.current_player;
      let statusBadge = "";
      if (legalMove) {
        statusBadge = `<span class="status-legal">${isTurnPiece ? "LEGAL MOVE" : `POSSIBLE P${selectedPlayer + 1} MOVE`}</span>`;
      } else if (forbiddenMove) {
        statusBadge = `<span class="status-forbidden">FORBIDDEN (${escapeHtml(forbiddenMove.forbidden_desc)})</span>`;
      } else {
        statusBadge = `<span class="status-blocked">ILLEGAL ATTACK (Attack &lt; Defense)</span>`;
      }

      moveDetailHtml += `
        <div class="inspector-move-detail">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:6px; flex-wrap:wrap;">
            ${statusBadge}
            <span class="muted-hint tabular" style="font-size:11px;">${escapeHtml(costText)}</span>
          </div>
      `;

      if (showPieceFinishPath && pInfo.finish_path && pInfo.finish_path.turn_segments) {
        const seg = pInfo.finish_path.turn_segments.find(
          (s) => s.path && s.path.some((pt) => pt[0] === r && pt[1] === c)
        );
        if (seg) {
          moveDetailHtml += `
            <div class="notice-box notice-path">
              On Finish Route: Turn ${seg.turn} (${seg.action === "finish" ? "Step off board" : `Waypoint (${seg.to[0]},${seg.to[1]})`})
            </div>
          `;
        }
      }

      if (pInfo.type === 1 && (m.is_vanguard_bonus || m.d_min === 4)) {
        moveDetailHtml += `
          <div class="notice-box notice-vanguard">
            <strong>Vanguard Charge (+1):</strong> Maximum range d=4 adds +1 Attack Strength.
          </div>
        `;
      }

      if (m.combat) {
        const cb = m.combat;
        const hSign = cb.height_mod > 0 ? `+${cb.height_mod}` : `${cb.height_mod}`;
        moveDetailHtml += `
          <div class="formula-grid">
            <div class="formula-card">
              <div class="formula-attack-title">Attack = ${cb.total_attack}</div>
              <div>Base S: ${cb.base_str}</div>
              <div>Height Mod: ${hSign}</div>
              <div class="${cb.vanguard_bonus > 0 ? "formula-vanguard-line" : ""}">Vanguard Charge: +${cb.vanguard_bonus}</div>
              <div>Allied Support: +${cb.ally_support}</div>
            </div>
            <div class="formula-card">
              <div class="formula-def-title">Defense = ${cb.total_defense}</div>
              <div>Defender S: ${cb.def_base}</div>
              <div>Friendly Adj: +${cb.def_support}</div>
              <div class="formula-result" style="color:${cb.can_capture ? "var(--accent-green)" : "var(--danger)"};">
                ${cb.total_attack} ${cb.can_capture ? "≥" : "<"} ${cb.total_defense}
              </div>
            </div>
          </div>
        `;
      }
      moveDetailHtml += `</div>`;
    }
  }

  box.innerHTML = `
    <div class="inspector-header">
      <strong>Square (r=${r}, c=${c})</strong>
      <span class="badge tabular">Height h = ${h}</span>
    </div>
    <div style="margin-top:3px;">Occupant: ${occInfo}</div>
    ${moveDetailHtml}
  `;
}

function renderAnalysisPanel() {
  const metaEl = document.getElementById("analysisMeta");
  const barP1 = document.getElementById("evalBarP1");
  const p1Txt = document.getElementById("evalP1Text");
  const p2Txt = document.getElementById("evalP2Text");
  const rootQEl = document.getElementById("rootQVal");
  const rawValEl = document.getElementById("rawNetVal");
  const tbody = document.getElementById("candidatesBody");

  const an = appState.analysis;
  if (!an) {
    metaEl.textContent = "No search yet";
    barP1.style.width = "50%";
    p1Txt.textContent = "P1: 50.0%";
    p2Txt.textContent = "P2: 50.0%";
    rootQEl.textContent = "—";
    rawValEl.textContent = "—";
    tbody.innerHTML = `
      <tr>
        <td colspan="6" class="muted-hint" style="text-align:center; padding:18px 6px;">
          Click <strong>Analyze / Hint</strong> to run MCTS on this board state.
        </td>
      </tr>
    `;
    return;
  }

  const p1Pct = (an.p1_win_prob * 100).toFixed(1);
  const p2Pct = ((1.0 - an.p1_win_prob) * 100).toFixed(1);
  barP1.style.width = `${p1Pct}%`;
  p1Txt.textContent = `P1: ${p1Pct}%`;
  p2Txt.textContent = `P2: ${p2Pct}%`;

  metaEl.textContent = `${an.checkpoint} (${an.simulations}s, ${an.elapsed_ms}ms)`;
  rootQEl.textContent = (an.root_q >= 0 ? "+" : "") + an.root_q.toFixed(3);
  rawValEl.textContent = (an.raw_value >= 0 ? "+" : "") + an.raw_value.toFixed(3);

  tbody.innerHTML = "";
  an.top_moves.forEach((cand, idx) => {
    const tr = document.createElement("tr");
    tr.className = "cand-row";
    const moveShort = cand.is_finish
      ? `${PIECE_SHORT[cand.piece_idx]} → FINISH`
      : `${PIECE_SHORT[cand.piece_idx]} (${cand.from_r},${cand.from_c})→(${cand.to_r},${cand.to_c})${cand.captured ? "×" : ""}`;

    tr.innerHTML = `
      <td>${idx + 1}</td>
      <td class="${idx === 0 ? "cand-top-move" : "cand-move"}">${moveShort}</td>
      <td>${cand.visits}</td>
      <td>${(cand.policy_share * 100).toFixed(1)}%</td>
      <td>${(cand.prior * 100).toFixed(1)}%</td>
      <td class="${cand.win_prob >= 0.5 ? "cand-win-pos" : "cand-win-neg"}">
        ${(cand.win_prob * 100).toFixed(1)}%
      </td>
    `;

    tr.addEventListener("mouseenter", () => {
      hoveredCandidate = cand;
      drawBoard();
    });
    tr.addEventListener("mouseleave", () => {
      hoveredCandidate = null;
      drawBoard();
    });
    tr.addEventListener("click", () => {
      if (!appState.done && (shouldMoveIntoAnalysisBranch() || (appState.cursor === appState.max_cursor && canLocalUserActInRoom()))) {
        executeHumanAction(cand.action);
      }
    });
    tbody.appendChild(tr);
  });
}

function renderMoveLog() {
  const logEl = document.getElementById("moveLog");
  logEl.innerHTML = "";
  const activeReview =
    gameReviewData &&
    appState &&
    gameReviewData.match_id === appState.match_id &&
    Array.isArray(gameReviewData.curve)
      ? gameReviewData.curve
      : null;

  const brState = appState.branch || {};
  const branchesList = Array.isArray(brState.branches) ? brState.branches : [];
  const inBranch = Boolean(brState.active);

  const modeBadge = document.getElementById("replayModeBadge");
  if (modeBadge) {
    modeBadge.classList.toggle("in-branch", inBranch);
    modeBadge.textContent = inBranch
      ? `Branch (+${brState.branch_cursor}/${brState.branch_max_cursor})`
      : `Mainline (${appState.max_cursor}p)`;
  }

  const clearBrBtn = document.getElementById("clearBranchesBtn");
  if (clearBrBtn) {
    clearBrBtn.style.display = branchesList.length > 0 ? "inline-flex" : "none";
  }

  const branchesByAnchor = new Map();
  branchesList.forEach((b) => {
    const k = b.anchor_ply;
    if (!branchesByAnchor.has(k)) branchesByAnchor.set(k, []);
    branchesByAnchor.get(k).push(b);
  });

  const appendBranchesForAnchor = (anchorPly) => {
    const list = branchesByAnchor.get(anchorPly);
    if (!list || list.length === 0) return;

    list.forEach((b, bIdx) => {
      const grp = document.createElement("div");
      grp.className = "branch-group";

      const hdr = document.createElement("div");
      hdr.className = "branch-group-header";
      const titleSpan = document.createElement("span");
      titleSpan.textContent = `Branch ${bIdx + 1} from #${anchorPly} (${b.moves.length} ${b.moves.length === 1 ? "move" : "moves"})`;
      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "branch-del-btn";
      delBtn.title = "Delete this analysis branch";
      delBtn.innerHTML = "&times;";
      delBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        deleteAnalysisBranch(b.id);
      });
      hdr.appendChild(titleSpan);
      hdr.appendChild(delBtn);
      grp.appendChild(hdr);

      b.moves.forEach((bm, mIdx) => {
        const stepCursor = mIdx + 1;
        const isStepActive = inBranch && brState.active_branch_id === b.id && brState.branch_cursor === stepCursor;
        const row = document.createElement("div");
        row.className = "branch-entry" + (isStepActive ? " active-branch-ply" : "");
        const pColor = bm.player === 0 ? "var(--p1-color)" : "var(--p2-color)";

        let srcClass = "src-user";
        let srcLabel = "You";
        if (bm.source === "ai") {
          srcClass = "src-ai";
          srcLabel = "AI";
        } else if (bm.source === "ai_best") {
          srcClass = "src-ai-best";
          srcLabel = "AI Best";
        }

        const evalTxt =
          typeof bm.eval_win_prob === "number"
            ? `<span class="muted-hint tabular" style="font-size:10px;">${(bm.eval_win_prob * 100).toFixed(0)}%</span>`
            : "";

        row.innerHTML = `
          <span><strong style="color:${pColor};">+${stepCursor}</strong> ${escapeHtml(bm.short_text || bm.text)}</span>
          <span class="log-review-tag">${evalTxt}<span class="branch-src-pill ${srcClass}">${srcLabel}</span></span>
        `;
        row.addEventListener("click", () => selectAnalysisBranch(b.id, stepCursor));
        grp.appendChild(row);
      });

      logEl.appendChild(grp);
    });
  };

  const startDiv = document.createElement("div");
  const isStartActive = !inBranch && appState.cursor === 0;
  startDiv.className =
    "log-entry" +
    (isStartActive ? " active-ply" : "") +
    (branchesByAnchor.has(0) ? " branch-anchor-ply" : "");
  startDiv.innerHTML = `<span>0. Initial Board Setup</span>`;
  startDiv.onclick = async () => {
    toggleAutoPlay(false);
    reviewHighlightBestMove = null;
    appState = await apiPost("/api/jump", { cursor: 0 });
    autoSelectDefaultPiece();
    renderAll();
  };
  logEl.appendChild(startDiv);
  appendBranchesForAnchor(0);

  appState.move_log.forEach((m, idx) => {
    const curIdx = idx + 1;
    const div = document.createElement("div");
    const isMainActive = !inBranch && appState.cursor === curIdx;
    div.className =
      "log-entry" +
      (isMainActive ? " active-ply" : "") +
      (branchesByAnchor.has(curIdx) ? " branch-anchor-ply" : "");
    const pColor = m.player === 0 ? "var(--p1-color)" : "var(--p2-color)";
    let revTagHtml = "";
    const pt = activeReview && activeReview[curIdx] ? activeReview[curIdx] : null;
    if (pt && pt.classification) {
      const clsMeta = REVIEW_CLASS_META[pt.classification] || REVIEW_CLASS_META.good;
      const pct = (pt.p1_win_prob * 100).toFixed(0);
      revTagHtml = `<span class="log-review-tag"><span class="review-cls-badge ${clsMeta.css}">${escapeHtml(clsMeta.short)}</span><span class="muted-hint tabular" style="font-size:10px;">${pct}%</span></span>`;
    }
    div.innerHTML = `
      <span><strong style="color:${pColor};">#${m.ply}</strong> ${escapeHtml(m.text)}</span>
      ${revTagHtml}
    `;
    div.onclick = async () => {
      toggleAutoPlay(false);
      reviewHighlightBestMove = null;
      appState = await apiPost("/api/jump", { cursor: curIdx });
      autoSelectDefaultPiece();
      renderAll();
    };
    logEl.appendChild(div);
    appendBranchesForAnchor(curIdx);
  });

  if (!inBranch) {
    logEl.scrollTop = logEl.scrollHeight;
  } else {
    const activeEl = logEl.querySelector(".active-branch-ply");
    if (activeEl && activeEl.scrollIntoView) {
      activeEl.scrollIntoView({ block: "nearest" });
    }
  }
}

// ---------------------------------------------------------------------------
// Continuous 3D Camera Controller, Animation & Mode Management
// ---------------------------------------------------------------------------
const LIGHT_DIR_XY = { x: -0.96, y: 0.28 };
const _hexRgbCache = new Map();

function clamp(val, min, max) {
  return Math.max(min, Math.min(max, val));
}

function normalizeYaw(deg) {
  return ((deg % 360) + 360) % 360;
}

function hexToRgb(hex) {
  if (_hexRgbCache.has(hex)) return _hexRgbCache.get(hex);
  const clean = String(hex || "").trim();
  let rgb = null;
  if (/^#[0-9a-fA-F]{6}$/.test(clean)) {
    rgb = [
      parseInt(clean.slice(1, 3), 16),
      parseInt(clean.slice(3, 5), 16),
      parseInt(clean.slice(5, 7), 16),
    ];
  } else if (/^#[0-9a-fA-F]{3}$/.test(clean)) {
    rgb = [
      parseInt(clean[1] + clean[1], 16),
      parseInt(clean[2] + clean[2], 16),
      parseInt(clean[3] + clean[3], 16),
    ];
  }
  _hexRgbCache.set(hex, rgb);
  return rgb;
}

function lerpHexColor(hexA, hexB, t) {
  const a = hexToRgb(hexA);
  const b = hexToRgb(hexB);
  if (!a || !b) return t >= 0.5 ? hexB : hexA;
  const k = clamp(t, 0, 1);
  const r = Math.round(a[0] + (b[0] - a[0]) * k);
  const g = Math.round(a[1] + (b[1] - a[1]) * k);
  const bl = Math.round(a[2] + (b[2] - a[2]) * k);
  return `rgb(${r},${g},${bl})`;
}

let drawRafId = null;
function scheduleDraw() {
  if (drawRafId !== null) return;
  drawRafId = requestAnimationFrame(() => {
    drawRafId = null;
    drawBoard();
  });
}

let cameraAnimRaf = null;
function cancelCameraAnimation() {
  if (cameraAnimRaf !== null) {
    cancelAnimationFrame(cameraAnimRaf);
    cameraAnimRaf = null;
  }
}

function updateAutoOrbitButtonUi() {
  const btn = document.getElementById("autoOrbitBtn");
  if (!btn) return;
  btn.classList.toggle("active-toggle", autoOrbitActive);
  btn.setAttribute("aria-pressed", autoOrbitActive ? "true" : "false");
  btn.title = autoOrbitActive
    ? "Stop anti-clockwise board orbit [O]"
    : "Slowly orbit anti-clockwise around the board [O]";
}

function stopAutoOrbit() {
  if (autoOrbitRaf !== null) {
    cancelAnimationFrame(autoOrbitRaf);
    autoOrbitRaf = null;
  }
  if (autoOrbitActive) {
    autoOrbitActive = false;
    updateAutoOrbitButtonUi();
  }
}

function setAutoOrbit(active) {
  const shouldRun = Boolean(active);
  if (!shouldRun) {
    stopAutoOrbit();
    return;
  }
  if (autoOrbitActive) return;

  stopContinuousRotate();
  cancelCameraAnimation();
  autoOrbitActive = true;
  updateAutoOrbitButtonUi();

  let lastOrbitTime = null;
  let winStartTime = null;
  let winFrames = 0;
  let smoothedDt = 1 / 60;

  function orbitStep(now) {
    if (!autoOrbitActive) {
      autoOrbitRaf = null;
      return;
    }
    if (lastOrbitTime === null) {
      lastOrbitTime = now;
      winStartTime = now;
      winFrames = 0;
      autoOrbitRaf = requestAnimationFrame(orbitStep);
      return;
    }

    const rawDt = (now - lastOrbitTime) / 1000;
    lastOrbitTime = now;

    if (rawDt > 0.15 || rawDt < 0) {
      winStartTime = now;
      winFrames = 0;
    } else {
      winFrames += 1;
      const winElapsed = (now - winStartTime) / 1000;
      if (winElapsed >= 0.25 && winFrames >= 4) {
        const measuredDt = clamp(winElapsed / winFrames, 1 / 240, 1 / 15);
        smoothedDt = smoothedDt * 0.85 + measuredDt * 0.15;
        winStartTime = now;
        winFrames = 0;
      } else if (rawDt > 0.004 && winFrames <= 10) {
        const instDt = clamp(rawDt, 1 / 240, 1 / 15);
        smoothedDt = smoothedDt * 0.8 + instDt * 0.2;
      }
    }

    cameraYaw = normalizeYaw(cameraYaw - AUTO_ORBIT_DEG_PER_SEC * smoothedDt);
    if (viewMode === "2d") yawChangedIn2D = true;
    else last3DYaw = cameraYaw;
    syncCameraUi();
    drawBoard();
    autoOrbitRaf = requestAnimationFrame(orbitStep);
  }
  autoOrbitRaf = requestAnimationFrame(orbitStep);
}

function toggleAutoOrbit() {
  setAutoOrbit(!autoOrbitActive);
}

// ---------------------------------------------------------------------------
// Live FPS Monitor (Excluded from Recorded Video)
// ---------------------------------------------------------------------------
function updateFpsReadout() {
  const badge = document.getElementById("fpsOverlayBadge");
  const textEl = document.getElementById("fpsOverlayText") || badge;
  if (!showFpsCounter) {
    if (typeof document !== "undefined" && document.title !== DEFAULT_DOC_TITLE) {
      document.title = DEFAULT_DOC_TITLE;
    }
    return;
  }

  const now = performance.now();
  const cutoff = now - 1000;
  while (fpsFrameTimestamps.length > 0 && fpsFrameTimestamps[0] < cutoff) {
    fpsFrameTimestamps.shift();
  }

  let label = "0 FPS (idle)";
  let stateClass = "";
  if (!fpsHasRenderSample || now - fpsLastRecordedTime > 600) {
    label = fpsHasRenderSample ? `0 FPS · ${fpsRenderMsEma.toFixed(1)} ms (idle)` : "0 FPS (idle)";
  } else if (fpsFrameTimestamps.length >= 2) {
    const span = Math.max(1, fpsFrameTimestamps[fpsFrameTimestamps.length - 1] - fpsFrameTimestamps[0]);
    const fps = Math.round(((fpsFrameTimestamps.length - 1) * 1000) / span);
    label = `${fps} FPS · ${fpsRenderMsEma.toFixed(1)} ms`;
    stateClass = fps >= 25 ? "fps-good" : fps >= 15 ? "fps-mid" : "fps-low";
  } else {
    label = `1 FPS · ${fpsRenderMsEma.toFixed(1)} ms`;
    stateClass = "fps-low";
  }

  if (badge) {
    badge.classList.remove("fps-good", "fps-mid", "fps-low");
    if (stateClass) badge.classList.add(stateClass);
  }

  if (isRecordingVideo) {
    if (typeof document !== "undefined") {
      document.title = `[${label}] ${DEFAULT_DOC_TITLE}`;
    }
  } else {
    if (typeof document !== "undefined" && document.title !== DEFAULT_DOC_TITLE) {
      document.title = DEFAULT_DOC_TITLE;
    }
    if (textEl && textEl.textContent !== label) {
      textEl.textContent = label;
    }
  }
}

function setFpsCounterVisible(visible) {
  showFpsCounter = Boolean(visible);
  safeStorageSet(typeof localStorage !== "undefined" ? localStorage : null, "traversal_show_fps", showFpsCounter ? "1" : "0");
  const btn = document.getElementById("toggleFpsBtn");
  if (btn) {
    btn.classList.toggle("active-toggle", showFpsCounter);
    btn.setAttribute("aria-pressed", showFpsCounter ? "true" : "false");
  }
  const badge = document.getElementById("fpsOverlayBadge");
  const textEl = document.getElementById("fpsOverlayText") || badge;
  if (badge) {
    badge.classList.toggle("visible", showFpsCounter);
  }
  if (fpsUpdateTimerId !== null) {
    clearInterval(fpsUpdateTimerId);
    fpsUpdateTimerId = null;
  }
  if (showFpsCounter) {
    updateFpsReadout();
    fpsUpdateTimerId = setInterval(updateFpsReadout, 250);
  } else {
    fpsFrameTimestamps = [];
    fpsRenderMsEma = 0;
    fpsHasRenderSample = false;
    fpsLastRecordedTime = 0;
    if (badge) badge.classList.remove("fps-good", "fps-mid", "fps-low");
    if (textEl) textEl.textContent = "0 FPS (idle)";
    if (typeof document !== "undefined" && document.title !== DEFAULT_DOC_TITLE) {
      document.title = DEFAULT_DOC_TITLE;
    }
  }
}

function toggleFpsCounter() {
  setFpsCounterVisible(!showFpsCounter);
}

// ---------------------------------------------------------------------------
// 30fps Full-Window & Fallback Board Video Recorder
// ---------------------------------------------------------------------------
function pickRecordingFormat() {
  if (typeof MediaRecorder === "undefined" || typeof MediaRecorder.isTypeSupported !== "function") {
    return { mimeType: "", ext: "webm" };
  }
  const candidates = [
    { mimeType: "video/mp4;codecs=avc1.640028", ext: "mp4" },
    { mimeType: "video/mp4;codecs=avc1.4d4028", ext: "mp4" },
    { mimeType: "video/webm;codecs=vp9", ext: "webm" },
    { mimeType: "video/mp4;codecs=avc1.42E01E", ext: "mp4" },
    { mimeType: "video/mp4", ext: "mp4" },
    { mimeType: "video/webm;codecs=vp8", ext: "webm" },
    { mimeType: "video/webm", ext: "webm" },
  ];
  for (const cand of candidates) {
    try {
      if (MediaRecorder.isTypeSupported(cand.mimeType)) return cand;
    } catch (_) {}
  }
  return { mimeType: "", ext: "webm" };
}

function formatRecordDuration(ms) {
  const totalSec = Math.max(0, Math.floor(ms / 1000));
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `${mins}:${String(secs).padStart(2, "0")}`;
}

function updateRecordButtonUi() {
  const btn = document.getElementById("recordVideoBtn");
  if (!btn) return;
  btn.classList.toggle("recording", isRecordingVideo);
  btn.setAttribute("aria-pressed", isRecordingVideo ? "true" : "false");
  const lbl = btn.querySelector(".btn-label");
  if (isRecordingVideo) {
    const elapsed = formatRecordDuration(performance.now() - recordStartTime);
    if (lbl) lbl.textContent = `Stop ${elapsed}`;
    btn.title = "Stop recording and download video [C]";
  } else {
    if (lbl) lbl.textContent = "Record";
    btn.title = "Record 30fps video of the full game window [C]";
  }
}

function cleanupVideoRecordingState() {
  if (recordKeepAliveRaf !== null) {
    cancelAnimationFrame(recordKeepAliveRaf);
    recordKeepAliveRaf = null;
  }
  if (recordTimerId !== null) {
    clearInterval(recordTimerId);
    recordTimerId = null;
  }
  if (recordStream) {
    try {
      recordStream.getTracks().forEach((t) => t.stop());
    } catch (_) {}
  }
  const wasCanvasMode = recordingSourceMode === "canvas";
  isRecordingVideo = false;
  isStartingRecording = false;
  recordingSourceMode = null;
  mediaRecorder = null;
  recordStream = null;
  recordedChunks = [];
  recordTargetW = 0;
  recordTargetH = 0;
  recordLogicalW = 0;
  recordLogicalH = 0;
  if (typeof document !== "undefined" && document.body) {
    document.body.classList.remove("is-recording-video");
  }
  updateRecordButtonUi();
  if (typeof document !== "undefined" && document.title !== DEFAULT_DOC_TITLE) {
    document.title = DEFAULT_DOC_TITLE;
  }
  if (showFpsCounter) {
    updateFpsReadout();
  }
  if (wasCanvasMode) {
    invalidateCanvasSize();
    scheduleDraw();
  }
}

function beginMediaRecorderSession(stream, filenamePrefix) {
  const fmt = pickRecordingFormat();
  recordSelectedExt = fmt.ext;
  recordedChunks = [];

  try {
    const opts = { videoBitsPerSecond: RECORD_BITRATE_BPS };
    if (fmt.mimeType) opts.mimeType = fmt.mimeType;
    mediaRecorder = new MediaRecorder(stream, opts);
  } catch (_) {
    try {
      mediaRecorder = fmt.mimeType
        ? new MediaRecorder(stream, { mimeType: fmt.mimeType })
        : new MediaRecorder(stream);
    } catch (err2) {
      cleanupVideoRecordingState();
      alert("Failed to initialize video recorder: " + (err2 && err2.message ? err2.message : err2));
      return false;
    }
  }

  mediaRecorder.ondataavailable = (e) => {
    if (e.data && e.data.size > 0) {
      recordedChunks.push(e.data);
    }
  };

  mediaRecorder.onstop = () => {
    const activeExt = recordSelectedExt || "webm";
    const mime =
      (mediaRecorder && mediaRecorder.mimeType) ||
      fmt.mimeType ||
      (activeExt === "mp4" ? "video/mp4" : "video/webm");
    const chunks = recordedChunks.slice();
    cleanupVideoRecordingState();
    if (chunks.length > 0) {
      const blob = new Blob(chunks, { type: mime });
      const url = URL.createObjectURL(blob);
      const now = new Date();
      const pad = (n) => String(n).padStart(2, "0");
      const stamp = `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`;
      const a = document.createElement("a");
      a.href = url;
      a.download = `${filenamePrefix}-${stamp}.${activeExt}`;
      a.style.display = "none";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(() => URL.revokeObjectURL(url), 5000);
    }
  };

  mediaRecorder.onerror = (ev) => {
    console.error("MediaRecorder error:", ev);
    cleanupVideoRecordingState();
    alert("Video recording encountered an error and stopped.");
  };

  recordStartTime = performance.now();
  try {
    mediaRecorder.start(250);
  } catch (err) {
    cleanupVideoRecordingState();
    alert("Failed to start video recording: " + (err && err.message ? err.message : err));
    return false;
  }

  updateRecordButtonUi();
  recordTimerId = setInterval(updateRecordButtonUi, 250);
  return true;
}

function startCanvasOnlyRecording() {
  if (typeof canvas.captureStream !== "function") {
    alert("Video recording is not supported in this browser.");
    return;
  }

  invalidateCanvasSize();
  const { W, H } = measureCanvasLogicalSize();
  if (!W || !H) return;

  const maxScale = Math.min(RECORD_MAX_DIM / Math.max(W, 1), RECORD_MAX_DIM / Math.max(H, 1));
  const recScale = clamp(Math.max(window.devicePixelRatio || 1, 2), 1, Math.max(1, maxScale));
  recordTargetW = Math.max(2, Math.round(W * recScale) & ~1);
  recordTargetH = Math.max(2, Math.round(H * recScale) & ~1);
  recordLogicalW = W;
  recordLogicalH = H;

  canvas.width = recordTargetW;
  canvas.height = recordTargetH;
  recordingSourceMode = "canvas";
  isRecordingVideo = true;
  if (typeof document !== "undefined" && document.body) {
    document.body.classList.add("is-recording-video");
  }
  drawBoard();

  try {
    recordStream = canvas.captureStream(RECORD_FPS);
  } catch (err) {
    cleanupVideoRecordingState();
    alert("Failed to capture board canvas stream: " + (err && err.message ? err.message : err));
    return;
  }

  if (!beginMediaRecorderSession(recordStream, "traversal-board")) {
    return;
  }

  const keepAlive = (now) => {
    if (!isRecordingVideo) {
      recordKeepAliveRaf = null;
      return;
    }
    if (now - lastBoardDrawTime >= RECORD_FRAME_MS - 3) {
      drawBoard();
    }
    recordKeepAliveRaf = requestAnimationFrame(keepAlive);
  };
  recordKeepAliveRaf = requestAnimationFrame(keepAlive);
}

async function startVideoRecording() {
  if (isRecordingVideo || isStartingRecording) return;
  if (typeof MediaRecorder === "undefined") {
    alert("Video recording is not supported in this browser.");
    return;
  }

  if (!navigator.mediaDevices || typeof navigator.mediaDevices.getDisplayMedia !== "function") {
    startCanvasOnlyRecording();
    return;
  }

  isStartingRecording = true;
  let stream = null;
  try {
    const dprCap = Math.min(window.devicePixelRatio || 1, 2);
    const idealW = Math.min(3840, Math.max(640, Math.round(window.innerWidth * dprCap) & ~1));
    const idealH = Math.min(2160, Math.max(480, Math.round(window.innerHeight * dprCap) & ~1));
    stream = await navigator.mediaDevices.getDisplayMedia({
      video: {
        frameRate: { ideal: RECORD_FPS, max: RECORD_FPS },
        width: { ideal: idealW },
        height: { ideal: idealH },
      },
      audio: false,
      preferCurrentTab: true,
      selfBrowserSurface: "include",
      surfaceSwitching: "exclude",
      monitorTypeSurfaces: "exclude",
      systemAudio: "exclude",
    });
  } catch (err) {
    isStartingRecording = false;
    if (err && (err.name === "NotAllowedError" || err.name === "AbortError")) {
      return;
    }
    if (typeof canvas.captureStream === "function") {
      startCanvasOnlyRecording();
      return;
    }
    alert("Failed to capture game window: " + (err && err.message ? err.message : err));
    return;
  }

  isStartingRecording = false;
  if (!stream) return;

  const videoTracks = stream.getVideoTracks ? stream.getVideoTracks() : [];
  const videoTrack = videoTracks[0] || null;
  if (!videoTrack || videoTrack.readyState === "ended") {
    try {
      stream.getTracks().forEach((t) => t.stop());
    } catch (_) {}
    return;
  }
  try {
    if ("contentHint" in videoTrack) {
      videoTrack.contentHint = "detail";
    }
  } catch (_) {}

  recordingSourceMode = "window";
  recordStream = stream;
  isRecordingVideo = true;
  if (typeof document !== "undefined" && document.body) {
    document.body.classList.add("is-recording-video");
  }
  updateRecordButtonUi();
  if (showFpsCounter) {
    updateFpsReadout();
  }

  await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));

  if (!isRecordingVideo || videoTrack.readyState === "ended") {
    cleanupVideoRecordingState();
    return;
  }

  videoTrack.addEventListener("ended", () => {
    if (isRecordingVideo) stopVideoRecording();
  });

  beginMediaRecorderSession(stream, "traversal-window");
}

function stopVideoRecording() {
  if (recordKeepAliveRaf !== null) {
    cancelAnimationFrame(recordKeepAliveRaf);
    recordKeepAliveRaf = null;
  }
  if (recordTimerId !== null) {
    clearInterval(recordTimerId);
    recordTimerId = null;
  }
  if (mediaRecorder && mediaRecorder.state !== "inactive") {
    try {
      mediaRecorder.stop();
    } catch (_) {
      cleanupVideoRecordingState();
    }
  } else {
    cleanupVideoRecordingState();
  }
}

function toggleVideoRecording() {
  if (isStartingRecording) return;
  if (isRecordingVideo) {
    stopVideoRecording();
  } else {
    startVideoRecording();
  }
}

window.addEventListener("beforeunload", () => {
  if (isRecordingVideo) {
    cleanupVideoRecordingState();
  }
});

const _lastCamUi = {
  vpIdx: -1,
  compassMask: -1,
  flipBoard: null,
  viewMode: null,
  pitchRounded: null,
  yawRounded: null,
  zoomPct: null,
};

function syncCameraUi() {
  cameraYaw = normalizeYaw(cameraYaw);
  cameraPitch = clamp(cameraPitch, MIN_PITCH, MAX_PITCH);
  viewpointIndex = Math.round(cameraYaw / 45) % 8;
  flipBoard = viewpointIndex === 3 || viewpointIndex === 4 || viewpointIndex === 5;
  viewMode = cameraPitch >= 88 ? "2d" : "3d";

  if (viewpointIndex !== _lastCamUi.vpIdx) {
    const sel = document.getElementById("viewpointSelect");
    if (sel) sel.value = String(viewpointIndex);
    _lastCamUi.vpIdx = viewpointIndex;
  }

  let compassMask = 0;
  for (let vp = 0; vp < 8; vp++) {
    const diff = Math.min(Math.abs(cameraYaw - vp * 45), 360 - Math.abs(cameraYaw - vp * 45));
    if (diff < 12) compassMask |= 1 << vp;
  }
  if (compassMask !== _lastCamUi.compassMask) {
    document.querySelectorAll(".compass-btn").forEach((btn) => {
      const vp = parseInt(btn.dataset.vp, 10);
      btn.classList.toggle("active-toggle", Boolean(compassMask & (1 << vp)));
    });
    _lastCamUi.compassMask = compassMask;
  }

  if (flipBoard !== _lastCamUi.flipBoard) {
    const flipBtn = document.getElementById("flipBoardBtn");
    if (flipBtn) flipBtn.classList.toggle("active-toggle", flipBoard);
    _lastCamUi.flipBoard = flipBoard;
  }

  if (viewMode !== _lastCamUi.viewMode) {
    const v3d = document.getElementById("view3dBtn");
    const v2d = document.getElementById("view2dBtn");
    if (v3d) v3d.classList.toggle("active-toggle", viewMode === "3d");
    if (v2d) v2d.classList.toggle("active-toggle", viewMode === "2d");

    const elevBar = document.getElementById("elevationControlBar");
    if (elevBar) elevBar.style.display = viewMode === "3d" ? "inline-flex" : "none";
    _lastCamUi.viewMode = viewMode;
  }

  const pitchRounded = Math.round(cameraPitch);
  const yawRounded = Math.round(cameraYaw);

  if (pitchRounded !== _lastCamUi.pitchRounded) {
    const pitchSlider = document.getElementById("pitchSlider");
    if (pitchSlider && document.activeElement !== pitchSlider) {
      pitchSlider.value = String(pitchRounded);
    }
  }

  if (yawRounded !== _lastCamUi.yawRounded || pitchRounded !== _lastCamUi.pitchRounded) {
    const angleBadge = document.getElementById("cameraAngleReadout");
    if (angleBadge) {
      angleBadge.textContent = `${yawRounded}° / ${pitchRounded}°`;
    }
    _lastCamUi.yawRounded = yawRounded;
    _lastCamUi.pitchRounded = pitchRounded;
  }

  updateZoomIndicator();
}

function animateCameraTo({
  yaw = cameraYaw,
  pitch = cameraPitch,
  zoom = zoomLevel,
  panX = panOffsetX,
  panY = panOffsetY,
  durationMs = 260,
}) {
  stopAutoOrbit();
  cancelCameraAnimation();
  const startYaw = cameraYaw;
  const targetYaw = normalizeYaw(yaw);
  const deltaYaw = ((targetYaw - startYaw + 540) % 360) - 180;
  const startPitch = cameraPitch;
  const targetPitch = clamp(pitch, MIN_PITCH, MAX_PITCH);
  const startZoom = zoomLevel;
  const targetZoom = clamp(zoom, MIN_ZOOM, MAX_ZOOM);
  const startPanX = panOffsetX;
  const startPanY = panOffsetY;
  const t0 = performance.now();

  function step(now) {
    const raw = Math.min(1, (now - t0) / Math.max(1, durationMs));
    const ease = 1 - Math.pow(1 - raw, 3);
    cameraYaw = normalizeYaw(startYaw + deltaYaw * ease);
    cameraPitch = startPitch + (targetPitch - startPitch) * ease;
    zoomLevel = Math.round((startZoom + (targetZoom - startZoom) * ease) * 1000) / 1000;
    panOffsetX = startPanX + (panX - startPanX) * ease;
    panOffsetY = startPanY + (panY - startPanY) * ease;
    syncCameraUi();
    drawBoard();
    if (raw < 1) {
      cameraAnimRaf = requestAnimationFrame(step);
    } else {
      cameraYaw = targetYaw;
      cameraPitch = targetPitch;
      zoomLevel = Math.round(targetZoom * 100) / 100;
      panOffsetX = panX;
      panOffsetY = panY;
      cameraAnimRaf = null;
      syncCameraUi();
      drawBoard();
    }
  }
  cameraAnimRaf = requestAnimationFrame(step);
}

function getDefaultZoom() {
  return DEFAULT_ZOOM;
}

function setViewpoint(idx, animate = true) {
  const normIdx = ((idx % 8) + 8) % 8;
  const targetYaw = normIdx * 45;
  if (viewMode === "2d") yawChangedIn2D = true;
  else last3DYaw = targetYaw;

  if (animate) {
    animateCameraTo({ yaw: targetYaw, zoom: DEFAULT_ZOOM, panX: 0, panY: 0 });
  } else {
    stopAutoOrbit();
    cancelCameraAnimation();
    cameraYaw = targetYaw;
    zoomLevel = DEFAULT_ZOOM;
    panOffsetX = 0;
    panOffsetY = 0;
    syncCameraUi();
    drawBoard();
  }
}

function rotateView(delta) {
  const nearestIdx = Math.round(cameraYaw / 45) % 8;
  setViewpoint(nearestIdx + delta, true);
}

function setInteractionMode(mode) {
  interactionMode = mode === "rotate" || mode === "pan" ? mode : "select";
  const btnMap = {
    select: document.getElementById("modeSelectBtn"),
    rotate: document.getElementById("modeRotateBtn"),
    pan: document.getElementById("modePanBtn"),
  };
  for (const [k, btn] of Object.entries(btnMap)) {
    if (btn) btn.classList.toggle("active-toggle", k === interactionMode);
  }
  if (!isDraggingCanvas) {
    canvas.style.cursor = getIdleCanvasCursor(false);
  }
}

function getIdleCanvasCursor(ctrlHeld = false) {
  if (ctrlHeld || interactionMode === "rotate") return "grab";
  if (interactionMode === "pan") return "move";
  return "pointer";
}

// ---------------------------------------------------------------------------
// Board Canvas Renderer & Hit-Testing Setup
// ---------------------------------------------------------------------------
let cellPolygons = [];
let finishZones = [];

function isHighContrastActive() {
  return Boolean(highContrastTerrain && !analyticsActive);
}

function getActiveElevationPalette() {
  return isHighContrastActive() ? HIGH_CONTRAST_ELEVATION : getCanvasTheme().elevation;
}

function updateHighContrastUi() {
  const btn = document.getElementById("toggleHighContrastBtn");
  const activeInPlay = isHighContrastActive();
  if (btn) {
    btn.classList.toggle("active-toggle", highContrastTerrain);
    btn.setAttribute("aria-pressed", highContrastTerrain ? "true" : "false");
    btn.title = highContrastTerrain
      ? "High Contrast terrain elevation mode: ON [T]"
      : "Toggle High Contrast terrain elevation mode [T]";
  }

  const legend = document.getElementById("elevationScaleLegend");
  if (!legend) return;
  if (!activeInPlay) {
    legend.style.display = "none";
    return;
  }

  let minH = 0;
  let maxH = 6;
  if (appState && appState.terrain) {
    const stats = getTerrainStats();
    minH = stats.minH;
    maxH = Math.max(minH + 6, Math.min(minH + 10, stats.maxH));
  }

  const parts = ['<span class="elevation-scale-label">Height</span>'];
  for (let h = minH; h <= maxH; h++) {
    const rel = Math.max(0, Math.min(HIGH_CONTRAST_ELEVATION.length - 1, h - minH));
    const col = HIGH_CONTRAST_ELEVATION[rel];
    const ink = col.darkText ? "#111214" : "#f7f7f5";
    parts.push(
      `<span class="elev-chip" style="background-color:${col.top};color:${ink};" title="Height ${h}">${h}</span>`
    );
  }
  legend.innerHTML = parts.join("");
  legend.style.display = "inline-flex";
}

function setHighContrastTerrain(enabled) {
  highContrastTerrain = Boolean(enabled);
  safeStorageSet(
    typeof localStorage !== "undefined" ? localStorage : null,
    "traversal_high_contrast_terrain",
    highContrastTerrain ? "1" : "0"
  );
  updateHighContrastUi();
  drawBoard();
}

function toggleHighContrastTerrain() {
  setHighContrastTerrain(!highContrastTerrain);
}

function elevationColor(h) {
  const palette = getActiveElevationPalette();
  const idx = Math.max(0, Math.min(palette.length - 1, h));
  return palette[idx];
}

function pointInPoly(px, py, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i].x, yi = poly[i].y;
    const xj = poly[j].x, yj = poly[j].y;
    const intersect = ((yi > py) !== (yj > py)) &&
      (px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-9) + xi);
    if (intersect) inside = !inside;
  }
  return inside;
}

// ---------------------------------------------------------------------------
// Zoom and Pan Board State
// ---------------------------------------------------------------------------
let zoomLevel = DEFAULT_ZOOM;
let panOffsetX = 0;
let panOffsetY = 0;
const MIN_ZOOM = 0.4;
const MAX_ZOOM = 3.0;

let isDraggingCanvas = false;
let dragDeferred = false;
let dragMode = null;          // "pan" | "rotate"
let dragTriggerButton = -1;
let dragStartX = 0;
let dragStartY = 0;
let dragLastX = 0;
let dragLastY = 0;
let dragDistance = 0;
let suppressNextClick = false;
let suppressNextContextMenu = false;

function updateZoomIndicator() {
  const pct = Math.round(zoomLevel * 100);
  if (pct === _lastCamUi.zoomPct) return;
  const el = document.getElementById("zoomResetBtn");
  if (el) {
    el.textContent = `${pct}%`;
    _lastCamUi.zoomPct = pct;
  }
}

function setZoom(newZoom, focusX = null, focusY = null) {
  cancelCameraAnimation();
  const clamped = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, newZoom));
  if (Math.abs(clamped - zoomLevel) < 0.001) return;

  const rect = canvas.getBoundingClientRect();
  const W = rect.width;
  const H = rect.height;

  if (focusX !== null && focusY !== null) {
    const boardX = (focusX - (W / 2 + panOffsetX)) / zoomLevel + W / 2;
    const boardY = (focusY - (H / 2 + panOffsetY)) / zoomLevel + H / 2;

    panOffsetX = focusX - (boardX - W / 2) * clamped - W / 2;
    panOffsetY = focusY - (boardY - H / 2) * clamped - H / 2;
  }

  zoomLevel = Math.round(clamped * 100) / 100;
  updateZoomIndicator();
  scheduleDraw();
}

function zoomIn() {
  setZoom(zoomLevel * 1.2);
}

function zoomOut() {
  setZoom(zoomLevel / 1.2);
}

function resetZoomPan() {
  last3DYaw = DEFAULT_YAW;
  last3DPitch = DEFAULT_PITCH;
  yawChangedIn2D = false;
  animateCameraTo({
    yaw: DEFAULT_YAW,
    pitch: DEFAULT_PITCH,
    zoom: DEFAULT_ZOOM,
    panX: 0,
    panY: 0,
  });
}

function invalidateCanvasSize() {
  cachedCanvasW = 0;
  cachedCanvasH = 0;
}

function measureCanvasLogicalSize() {
  if (cachedCanvasW > 0 && cachedCanvasH > 0) {
    return { W: cachedCanvasW, H: cachedCanvasH };
  }
  const rect = canvas.getBoundingClientRect();
  cachedCanvasW = rect.width;
  cachedCanvasH = rect.height;
  return { W: cachedCanvasW, H: cachedCanvasH };
}

const _legalArr = new Array(100).fill(null);
const _forbiddenArr = new Array(100).fill(null);
const _blockedArr = new Array(100).fill(null);
const _pieceGrid = new Array(100).fill(null);
const _pieceOwnerGrid = new Int8Array(100);
const _sortCells = Array.from({ length: 100 }, (_, i) => ({
  r: (i / 10) | 0,
  c: i % 10,
  sortKey: 0,
}));
const _cellPolyPool = Array.from({ length: 100 }, () => ({
  r: 0,
  c: 0,
  poly: [
    { x: 0, y: 0, persp: 1, depth: 0 },
    { x: 0, y: 0, persp: 1, depth: 0 },
    { x: 0, y: 0, persp: 1, depth: 0 },
    { x: 0, y: 0, persp: 1, depth: 0 },
  ],
  topCenter: { x: 0, y: 0, persp: 1, depth: 0 },
}));
const _cellCenterByIdx = new Array(100).fill(null);
const _b00 = { x: 0, y: 0, persp: 1, depth: 0 };
const _b10 = { x: 0, y: 0, persp: 1, depth: 0 };
const _b11 = { x: 0, y: 0, persp: 1, depth: 0 };
const _b01 = { x: 0, y: 0, persp: 1, depth: 0 };
const _c0 = { x: 0, y: 0, persp: 1, depth: 0 };
const _c1 = { x: 0, y: 0, persp: 1, depth: 0 };

const _heightSpriteCache = new Map();
function getHeightDigitSprite(rawH, isDark, highContrast = false) {
  const key = `${rawH}:${isDark ? 1 : 0}:${highContrast ? 1 : 0}`;
  let sprite = _heightSpriteCache.get(key);
  if (sprite) return sprite;
  const theme = getCanvasTheme();
  sprite = document.createElement("canvas");
  sprite.width = 32;
  sprite.height = 28;
  const sctx = sprite.getContext("2d");
  sctx.scale(2, 2);
  sctx.textAlign = "center";
  sctx.textBaseline = "middle";
  if (highContrast) {
    sctx.font = `700 10.5px ${theme.fontMono}`;
    sctx.strokeStyle = isDark ? "rgba(255, 255, 255, 0.80)" : "rgba(10, 10, 14, 0.88)";
    sctx.lineWidth = 2.4;
    sctx.lineJoin = "round";
    sctx.strokeText(`${rawH}`, 8, 7);
    sctx.fillStyle = isDark ? "#101014" : "#ffffff";
  } else {
    sctx.fillStyle = isDark ? theme.heightLabelColorDark : theme.heightLabelColor;
    sctx.font = `600 9.5px ${theme.fontMono}`;
  }
  sctx.fillText(`${rawH}`, 8, 7);
  _heightSpriteCache.set(key, sprite);
  return sprite;
}

let _wallColorTable = null;
let _wallColorTablePalette = null;
function getWallColors(relH) {
  const palette = getActiveElevationPalette();
  if (!_wallColorTable || _wallColorTablePalette !== palette) {
    const shadeSouth = 0.5 + 0.5 * (-LIGHT_DIR_XY.y);
    const shadeNorth = 0.5 + 0.5 * LIGHT_DIR_XY.y;
    const shadeWest = 0.5 + 0.5 * (-LIGHT_DIR_XY.x);
    const shadeEast = 0.5 + 0.5 * LIGHT_DIR_XY.x;
    _wallColorTable = palette.map((col) => ({
      south: lerpHexColor(col.right, col.left, shadeSouth),
      north: lerpHexColor(col.right, col.left, shadeNorth),
      west: lerpHexColor(col.right, col.left, shadeWest),
      east: lerpHexColor(col.right, col.left, shadeEast),
    }));
    _wallColorTablePalette = palette;
  }
  const idx = Math.max(0, Math.min(_wallColorTable.length - 1, relH));
  return _wallColorTable[idx];
}

function fillCellPoly(poly, color, strokeColor = null, lineW = 1.5) {
  ctx.beginPath();
  ctx.moveTo(poly[0].x, poly[0].y);
  for (let i = 1; i < poly.length; i++) ctx.lineTo(poly[i].x, poly[i].y);
  ctx.closePath();
  if (color) {
    ctx.fillStyle = color;
    ctx.fill();
  }
  if (strokeColor) {
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = lineW;
    ctx.stroke();
  }
}

function drawBoard() {
  if (!appState) return;
  const drawStart = performance.now();
  lastBoardDrawTime = drawStart;

  let W = 0;
  let H = 0;
  let targetW = 0;
  let targetH = 0;

  if (isRecordingVideo && recordingSourceMode === "canvas" && recordLogicalW > 0 && recordLogicalH > 0) {
    W = recordLogicalW;
    H = recordLogicalH;
    targetW = recordTargetW;
    targetH = recordTargetH;
  } else {
    const size = measureCanvasLogicalSize();
    W = size.W;
    H = size.H;
    if (W === 0 || H === 0) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    targetW = Math.max(2, Math.round(W * dpr));
    targetH = Math.max(2, Math.round(H * dpr));
  }

  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }

  ctx.setTransform(targetW / W, 0, 0, targetH / H, 0, 0);

  const theme = getCanvasTheme();
  ctx.fillStyle = theme.stageBg || "#121210";
  ctx.fillRect(0, 0, W, H);

  ctx.save();
  ctx.translate(W / 2 + panOffsetX, H / 2 + panOffsetY);
  ctx.scale(zoomLevel, zoomLevel);
  ctx.translate(-W / 2, -H / 2);

  finishZones.length = 0;

  _legalArr.fill(null);
  _forbiddenArr.fill(null);
  _blockedArr.fill(null);
  _pieceGrid.fill(null);
  _pieceOwnerGrid.fill(-1);

  for (let pl = 0; pl < 2; pl++) {
    const plist = appState.pieces[pl];
    for (let i = 0; i < plist.length; i++) {
      const pc = plist[i];
      if (pc.status === 0 && pc.r >= 0 && pc.r < 10 && pc.c >= 0 && pc.c < 10) {
        const idx = pc.r * 10 + pc.c;
        _pieceGrid[idx] = pc;
        _pieceOwnerGrid[idx] = pl;
      }
    }
  }

  let canFinishSelected = false;
  let finishActionSelected = null;

  const pInfo = getSelectedPieceInfo();
  if (pInfo) {
    for (let i = 0; i < pInfo.legal_moves.length; i++) {
      const m = pInfo.legal_moves[i];
      _legalArr[m.r * 10 + m.c] = m;
    }
    if (pInfo.forbidden_moves) {
      for (let i = 0; i < pInfo.forbidden_moves.length; i++) {
        const f = pInfo.forbidden_moves[i];
        _forbiddenArr[f.r * 10 + f.c] = f;
      }
    }
    for (let i = 0; i < pInfo.blocked_attacks.length; i++) {
      const b = pInfo.blocked_attacks[i];
      _blockedArr[b.r * 10 + b.c] = b;
    }
    canFinishSelected = pInfo.can_finish;
    finishActionSelected = pInfo.finish_action;
  }

  drawBoardContinuous(W, H, pInfo, canFinishSelected, finishActionSelected);

  if (showPieceFinishPath && pInfo && pInfo.finish_path) {
    drawFinishPathOverlay(pInfo.finish_path, selectedPlayer);
  }

  if (showAiArrows && appState.analysis && appState.analysis.top_moves) {
    drawCandidateArrows(appState.analysis.top_moves);
  }
  if (hoveredCandidate) {
    drawCandidateArrows([hoveredCandidate], true);
  }
  if (reviewHighlightBestMove) {
    const bm = reviewHighlightBestMove;
    const fromPt = getCellCenter(bm.from_r, bm.from_c);
    let toPt = null;
    if (bm.is_finish) {
      const fz = finishZones.find((z) => z.player === appState.current_player);
      if (fz) toPt = fz.center;
    } else {
      toPt = getCellCenter(bm.to_r, bm.to_c);
    }
    if (fromPt && toPt) {
      drawArrow(fromPt.x, fromPt.y - 6, toPt.x, toPt.y - 6, 4.6, "#69b082");
    }
  }

  ctx.restore();

  if (showFpsCounter) {
    const drawEnd = performance.now();
    const renderMs = drawEnd - drawStart;
    fpsRenderMsEma = fpsHasRenderSample ? fpsRenderMsEma * 0.8 + renderMs * 0.2 : renderMs;
    fpsHasRenderSample = true;
    fpsLastRecordedTime = drawEnd;
    fpsFrameTimestamps.push(drawEnd);
    if (fpsFrameTimestamps.length > 300) {
      fpsFrameTimestamps = fpsFrameTimestamps.slice(-180);
    }
  }
}

function getCellCenter(r, c) {
  if (r < 0 || r >= 10 || c < 0 || c >= 10) return null;
  return _cellCenterByIdx[r * 10 + c];
}

// ---------------------------------------------------------------------------
// Unified Continuous 3D Camera & Painter's Renderer (All Yaw & Pitch Angles)
// ---------------------------------------------------------------------------
let _terrainStatsCache = { ref: null, stats: { minH: 0, maxH: 0, meanRelH: 2.0 } };

function getTerrainStats() {
  if (!appState || !appState.terrain) {
    return { minH: 0, maxH: 0, meanRelH: 2.0 };
  }
  if (_terrainStatsCache.ref === appState.terrain) {
    return _terrainStatsCache.stats;
  }
  let minH = Infinity;
  let maxH = -Infinity;
  let sum = 0;
  for (let r = 0; r < 10; r++) {
    for (let c = 0; c < 10; c++) {
      const h = appState.terrain[r][c];
      if (h < minH) minH = h;
      if (h > maxH) maxH = h;
      sum += h;
    }
  }
  if (!isFinite(minH)) minH = 0;
  if (!isFinite(maxH)) maxH = 0;
  const stats = {
    minH,
    maxH,
    meanRelH: sum / 100 - minH,
  };
  _terrainStatsCache = { ref: appState.terrain, stats };
  return stats;
}

function createCamera(W, H) {
  const yawRad = (cameraYaw * Math.PI) / 180;
  const pitchRad = (cameraPitch * Math.PI) / 180;
  const sinY = Math.sin(yawRad);
  const cosY = Math.cos(yawRad);
  const sinP = Math.sin(pitchRad);
  const cosP = Math.cos(pitchRad);

  const F = { x: sinY * cosP, y: cosY * cosP, z: -sinP };
  const R = { x: cosY, y: -sinY, z: 0 };
  const U = { x: sinY * sinP, y: cosY * sinP, z: cosP };

  const perspMix = clamp((88 - cameraPitch) / 18, 0, 1);
  const D_CAM = 24.0;
  const k = perspMix / D_CAM;

  const eyeX = k > 1e-5 ? -(cosP * sinY) / k : 0;
  const eyeY = k > 1e-5 ? -(cosP * cosY) / k : 0;
  const eyeZBase = k > 1e-5 ? sinP / k : 0;

  const { minH, meanRelH } = getTerrainStats();

  const isFlatTopDown = cameraPitch >= 89.2;
  const hUnit = isFlatTopDown ? 0 : elevScale * 0.022;
  const baseDrop = isFlatTopDown ? 0 : 0.28;
  const targetZ = meanRelH * hUnit * 0.4;
  const baseScale = Math.min(W / 17.0, H / 16.6);

  function projectInto(wx, wy, wz, out) {
    const dx = wx;
    const dy = wy;
    const dz = wz - targetZ;
    const qx = dx * R.x + dy * R.y;
    const qy = dx * U.x + dy * U.y + dz * U.z;
    const qz = dx * F.x + dy * F.y + dz * F.z;
    const persp = 1.0 / Math.max(0.15, 1.0 + k * qz);
    out.x = W / 2 + qx * baseScale * persp;
    out.y = H / 2 - qy * baseScale * persp;
    out.persp = persp;
    out.depth = qz;
    return out;
  }

  function project(wx, wy, wz = 0) {
    return projectInto(wx, wy, wz, { x: 0, y: 0, persp: 1, depth: 0 });
  }

  return {
    yawRad,
    pitchRad,
    sinY,
    cosY,
    sinP,
    cosP,
    F,
    R,
    U,
    k,
    eyeX,
    eyeY,
    eyeZ: targetZ + eyeZBase,
    minH,
    hUnit,
    baseDrop,
    targetZ,
    baseScale,
    isFlatTopDown,
    project,
    projectInto,
  };
}

function drawWallQuad(pT0, pT1, pB1, pB0, fillColor, strokeColor) {
  ctx.beginPath();
  ctx.moveTo(pT0.x, pT0.y);
  ctx.lineTo(pT1.x, pT1.y);
  ctx.lineTo(pB1.x, pB1.y);
  ctx.lineTo(pB0.x, pB0.y);
  ctx.closePath();
  ctx.fillStyle = fillColor;
  ctx.fill();
  ctx.strokeStyle = strokeColor;
  ctx.lineWidth = 0.75;
  ctx.stroke();
}

function drawBoardContinuous(W, H, pInfo, canFinishSelected, finishActionSelected) {
  const theme = getCanvasTheme();
  const hc = isHighContrastActive();
  const cam = createCamera(W, H);
  const { sinY, cosY, cosP, k, eyeX, eyeY, hUnit, baseDrop, isFlatTopDown, project, projectInto } = cam;
  const terrain = appState.terrain;
  const minH = cam.minH;

  // Classify P1 (beyond Row 9: y in [5.5, 6.25]) & P2 (beyond Row 0: y in [-6.25, -5.5]) finish zones
  const fzDefs = [
    { owner: 0, y0: 5.5, y1: 6.25 },
    { owner: 1, y0: -6.25, y1: -5.5 },
  ].map((def) => {
    const centerProj = project(0, (def.y0 + def.y1) / 2, 0);
    return { ...def, centerProj, isForeground: !isFlatTopDown && centerProj.depth <= 0 };
  });

  // Draw background finish zone(s) first so elevated pillars naturally occlude them
  fzDefs.sort((a, b) => b.centerProj.depth - a.centerProj.depth);
  for (const fz of fzDefs) {
    if (!fz.isForeground) {
      drawFinishZoneContinuous(cam, fz.y0, fz.y1, fz.owner, false, canFinishSelected, finishActionSelected);
    }
  }

  // Exact back-to-front painter's sort over the 10x10 axis-aligned pillar grid
  for (let i = 0; i < 100; i++) {
    const cell = _sortCells[i];
    const cx = cell.c - 4.5;
    const cy = cell.r - 4.5;
    cell.sortKey =
      k > 1e-5
        ? (k * 0.5) * (cx * cx + cy * cy) + cosP * (cx * sinY + cy * cosY)
        : cx * sinY + cy * cosY;
  }
  _sortCells.sort((a, b) => b.sortKey - a.sortKey);

  const is3DPieces = cameraPitch < 85;
  const analyticsMM = (analyticsActive && analyticsData) ? getAnalyticsMinMax(analyticsLayer) : null;
  const analyticsType = analyticsMM ? ANALYTICS_LAYER_META[analyticsLayer].type : null;

  for (let ci = 0; ci < 100; ci++) {
    const cell = _sortCells[ci];
    const r = cell.r;
    const c = cell.c;
    const rawH = terrain[r][c];
    const relH = Math.max(0, rawH - minH);
    const col = elevationColor(relH);
    const x0 = c - 5;
    const x1 = c - 4;
    const y0 = r - 5;
    const y1 = r - 4;
    const topZ = relH * hUnit;
    const botZ = -baseDrop;

    const slot = _cellPolyPool[ci];
    slot.r = r;
    slot.c = c;
    const poly = slot.poly;
    const p00 = projectInto(x0, y0, topZ, poly[0]);
    const p10 = projectInto(x1, y0, topZ, poly[1]);
    const p11 = projectInto(x1, y1, topZ, poly[2]);
    const p01 = projectInto(x0, y1, topZ, poly[3]);

    if (!isFlatTopDown) {
      const showSouth = k > 1e-5 ? eyeY < y0 : cosY > 1e-6;
      const showNorth = k > 1e-5 ? eyeY > y1 : cosY < -1e-6;
      const showWest = k > 1e-5 ? eyeX < x0 : sinY > 1e-6;
      const showEast = k > 1e-5 ? eyeX > x1 : sinY < -1e-6;

      const sRelH = r > 0 ? Math.max(0, terrain[r - 1][c] - minH) : -1;
      const nRelH = r < 9 ? Math.max(0, terrain[r + 1][c] - minH) : -1;
      const wRelH = c > 0 ? Math.max(0, terrain[r][c - 1] - minH) : -1;
      const eRelH = c < 9 ? Math.max(0, terrain[r][c + 1] - minH) : -1;

      const drawSouth = showSouth && relH > sRelH;
      const drawNorth = showNorth && relH > nRelH;
      const drawWest = showWest && relH > wRelH;
      const drawEast = showEast && relH > eRelH;

      if (drawSouth || drawNorth || drawWest || drawEast) {
        const wallCols = getWallColors(relH);
        const wallStroke = hc ? "rgba(0, 0, 0, 0.68)" : theme.pillarStroke;
        const b00 = projectInto(x0, y0, botZ, _b00);
        const b10 = projectInto(x1, y0, botZ, _b10);
        const b11 = projectInto(x1, y1, botZ, _b11);
        const b01 = projectInto(x0, y1, botZ, _b01);

        if (drawSouth) drawWallQuad(p00, p10, b10, b00, wallCols.south, wallStroke);
        if (drawNorth) drawWallQuad(p11, p01, b01, b11, wallCols.north, wallStroke);
        if (drawWest) drawWallQuad(p01, p00, b00, b01, wallCols.west, wallStroke);
        if (drawEast) drawWallQuad(p10, p11, b11, b10, wallCols.east, wallStroke);

        if (relH > 0 && elevScale >= 4) {
          ctx.beginPath();
          let hasContour = false;
          if (drawSouth) {
            for (let step = Math.max(0, sRelH); step < relH; step++) {
              const zStep = step * hUnit;
              const c0 = projectInto(x0, y0, zStep, _c0);
              const c1 = projectInto(x1, y0, zStep, _c1);
              ctx.moveTo(c0.x, c0.y);
              ctx.lineTo(c1.x, c1.y);
              hasContour = true;
            }
          }
          if (drawNorth) {
            for (let step = Math.max(0, nRelH); step < relH; step++) {
              const zStep = step * hUnit;
              const c0 = projectInto(x1, y1, zStep, _c0);
              const c1 = projectInto(x0, y1, zStep, _c1);
              ctx.moveTo(c0.x, c0.y);
              ctx.lineTo(c1.x, c1.y);
              hasContour = true;
            }
          }
          if (drawWest) {
            for (let step = Math.max(0, wRelH); step < relH; step++) {
              const zStep = step * hUnit;
              const c0 = projectInto(x0, y1, zStep, _c0);
              const c1 = projectInto(x0, y0, zStep, _c1);
              ctx.moveTo(c0.x, c0.y);
              ctx.lineTo(c1.x, c1.y);
              hasContour = true;
            }
          }
          if (drawEast) {
            for (let step = Math.max(0, eRelH); step < relH; step++) {
              const zStep = step * hUnit;
              const c0 = projectInto(x1, y0, zStep, _c0);
              const c1 = projectInto(x1, y1, zStep, _c1);
              ctx.moveTo(c0.x, c0.y);
              ctx.lineTo(c1.x, c1.y);
              hasContour = true;
            }
          }
          if (hasContour) {
            ctx.strokeStyle = hc ? "rgba(255, 255, 255, 0.48)" : theme.contourStroke;
            ctx.lineWidth = hc ? 1.05 : 0.7;
            ctx.stroke();
          }
        }
      }
    }

    const topCenter = projectInto(c - 4.5, r - 4.5, topZ, slot.topCenter);
    _cellCenterByIdx[r * 10 + c] = topCenter;

    ctx.beginPath();
    ctx.moveTo(p00.x, p00.y);
    ctx.lineTo(p10.x, p10.y);
    ctx.lineTo(p11.x, p11.y);
    ctx.lineTo(p01.x, p01.y);
    ctx.closePath();

    if (analyticsMM) {
      const aVal = getAnalyticsValue(r, c, analyticsLayer);
      if (aVal !== null && aVal !== undefined) {
        ctx.fillStyle = getAnalyticsColor(aVal, analyticsMM.min, analyticsMM.max, analyticsType);
      } else {
        ctx.fillStyle = col.top;
      }
    } else {
      ctx.fillStyle = col.top;
    }
    ctx.fill();
    ctx.strokeStyle = analyticsActive
      ? theme.gridStrokeAnalytics
      : (hc ? "rgba(10, 10, 14, 0.34)" : theme.gridStroke);
    ctx.lineWidth = 1;
    ctx.stroke();

    if (hc) {
      ctx.beginPath();
      let hasStepEdge = false;
      if (r > 0 && terrain[r - 1][c] < rawH) {
        ctx.moveTo(p00.x, p00.y);
        ctx.lineTo(p10.x, p10.y);
        hasStepEdge = true;
      }
      if (r < 9 && terrain[r + 1][c] < rawH) {
        ctx.moveTo(p11.x, p11.y);
        ctx.lineTo(p01.x, p01.y);
        hasStepEdge = true;
      }
      if (c > 0 && terrain[r][c - 1] < rawH) {
        ctx.moveTo(p01.x, p01.y);
        ctx.lineTo(p00.x, p00.y);
        hasStepEdge = true;
      }
      if (c < 9 && terrain[r][c + 1] < rawH) {
        ctx.moveTo(p10.x, p10.y);
        ctx.lineTo(p11.x, p11.y);
        hasStepEdge = true;
      }
      if (hasStepEdge) {
        ctx.strokeStyle = "rgba(10, 10, 14, 0.82)";
        ctx.lineWidth = isFlatTopDown ? 2.1 : 1.85;
        ctx.stroke();
      }
    }

    const edgeLenX = Math.hypot(p10.x - p00.x, p10.y - p00.y);
    const edgeLenY = Math.hypot(p01.x - p00.x, p01.y - p00.y);
    const tileRad = Math.min(edgeLenX, edgeLenY) * 0.40;
    const screenSpan = ((edgeLenX + edgeLenY) * 0.5) * 0.40;
    const radius = Math.max(tileRad, screenSpan * 0.85);

    decorateCellTop(r, c, poly, topCenter, radius, pInfo, is3DPieces, cam);
  }
  cellPolygons = _cellPolyPool;

  // Draw foreground finish zone(s) after pillars so nearby peaks never obscure them
  for (const fz of fzDefs) {
    if (fz.isForeground) {
      drawFinishZoneContinuous(cam, fz.y0, fz.y1, fz.owner, true, canFinishSelected, finishActionSelected);
    }
  }

  // Coordinate labels along camera-facing edges
  ctx.fillStyle = theme.coordColor;
  const coordFontSize = clamp(cam.baseScale * 0.24, 7.5, 10.5);
  ctx.font = `600 ${coordFontSize.toFixed(1)}px ${theme.fontMono}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";

  const yEdge = cosY >= 0 ? -5.24 : 5.24;
  const xEdge = sinY >= 0 ? -5.36 : 5.36;
  for (let i = 0; i < 10; i++) {
    const posC = projectInto(i - 4.5, yEdge, 0, _c0);
    ctx.fillText(`c${i}`, posC.x, posC.y);

    const posR = projectInto(xEdge, i - 4.5, 0, _c1);
    ctx.fillText(`r${i}`, posR.x, posR.y);
  }
}

function drawFinishZoneContinuous(cam, y0, y1, finishOwnerPlayer, isForeground, canFinishSelected, finishActionSelected) {
  const theme = getCanvasTheme();
  const fzTheme = theme.finishZone;
  const isSelectedOwner = canFinishSelected && selectedPlayer === finishOwnerPlayer;
  const isExecutableFinish =
    isSelectedOwner && !appState.done && appState.current_player === finishOwnerPlayer && finishActionSelected !== null;

  const p0 = cam.project(-5, y0, 0);
  const p1 = cam.project(5, y0, 0);
  const p2 = cam.project(5, y1, 0);
  const p3 = cam.project(-5, y1, 0);
  const poly = [p0, p1, p2, p3];

  const yMid = (y0 + y1) / 2;
  const center = cam.project(0, yMid, 0);
  const leftMid = cam.project(-5, yMid, 0);
  const rightMid = cam.project(5, yMid, 0);

  finishZones.push({
    player: finishOwnerPlayer,
    poly,
    center,
    isForeground,
    action: isExecutableFinish ? finishActionSelected : null,
  });

  ctx.save();
  ctx.beginPath();
  ctx.moveTo(p0.x, p0.y);
  ctx.lineTo(p1.x, p1.y);
  ctx.lineTo(p2.x, p2.y);
  ctx.lineTo(p3.x, p3.y);
  ctx.closePath();
  ctx.fillStyle = isSelectedOwner ? fzTheme.activeFill : fzTheme.idleFill;
  ctx.strokeStyle = isSelectedOwner
    ? fzTheme.activeStroke
    : finishOwnerPlayer === 0
    ? fzTheme.p1Stroke
    : fzTheme.p2Stroke;
  ctx.lineWidth = isSelectedOwner ? 2.2 : 1;
  ctx.fill();
  ctx.stroke();

  const dx = rightMid.x - leftMid.x;
  const dy = rightMid.y - leftMid.y;
  let textAngle = Math.atan2(dy, dx);
  if (textAngle > Math.PI / 2 || textAngle < -Math.PI / 2) {
    textAngle += Math.PI;
  }
  const stripLen = Math.hypot(dx, dy);
  const fontSize = Math.round(clamp(stripLen * 0.028, 8.5, 11) * 2) / 2;

  ctx.translate(center.x, center.y);
  ctx.rotate(textAngle);
  ctx.fillStyle = isSelectedOwner ? fzTheme.activeText : fzTheme.idleText;
  ctx.font = `700 ${fontSize.toFixed(1)}px ${theme.fontSans}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  const label = isExecutableFinish
    ? `CLICK TO FINISH P${finishOwnerPlayer + 1} PIECE`
    : isSelectedOwner
    ? `P${finishOwnerPlayer + 1} PIECE CAN FINISH HERE`
    : `P${finishOwnerPlayer + 1} FINISH ROW ${finishOwnerPlayer === 0 ? 9 : 0}`;
  ctx.fillText(label, 0, 0);
  ctx.restore();
}

// ---------------------------------------------------------------------------
// Cell Top Overlays & Rotating 3D Piece Shape Rendering
// ---------------------------------------------------------------------------
function decorateCellTop(r, c, poly, topCenter, radius, pInfo, is3D = true, cam = null) {
  const theme = getCanvasTheme();
  const ov = theme.overlays;
  const hc = isHighContrastActive();
  const idx = r * 10 + c;
  const isHovered = hoveredCell && hoveredCell.r === r && hoveredCell.c === c;
  const legalMove = _legalArr[idx];
  const forbiddenMove = _forbiddenArr[idx];
  const blockedMove = _blockedArr[idx];
  const lastMove = appState.last_move;
  const isLastFrom = lastMove && lastMove.from_r === r && lastMove.from_c === c;
  const isLastTo = lastMove && !lastMove.is_finish && lastMove.to_r === r && lastMove.to_c === c;
  const isTurnPiece = !appState.done && selectedPlayer === appState.current_player;

  const isVanguard = pInfo && pInfo.type === 1;
  const isVanguardBonus =
    (legalMove && (legalMove.is_vanguard_bonus || (isVanguard && legalMove.d_min === 4))) ||
    (forbiddenMove && (forbiddenMove.is_vanguard_bonus || (isVanguard && (forbiddenMove.d_min === 4 || forbiddenMove.d_unblocked === 4)))) ||
    (blockedMove && (blockedMove.is_vanguard_bonus || (isVanguard && blockedMove.d_min === 4)));

  if (isLastFrom || isLastTo) {
    fillCellPoly(poly, ov.lastMoveFill, ov.lastMoveStroke, 1.6);
  }

  if (legalMove) {
    if (isVanguardBonus) {
      if (legalMove.is_enemy) {
        fillCellPoly(poly, ov.vanguardCapFill, ov.vanguardCapStroke, 2.4);
      } else {
        fillCellPoly(poly, ov.vanguardFill, ov.vanguardStroke, 2.0);
      }
    } else if (legalMove.is_enemy) {
      fillCellPoly(poly, ov.captureFill, ov.captureStroke, 2.0);
    } else if (isTurnPiece) {
      fillCellPoly(poly, ov.legalTurnFill, ov.legalTurnStroke, 1.5);
    } else {
      fillCellPoly(poly, ov.legalPreviewFill, ov.legalPreviewStroke, 1.5);
    }
  } else if (forbiddenMove) {
    if (forbiddenMove.forbidden_reason === "combat_failed" || forbiddenMove.forbidden_reason === "leap_cannot_capture" || forbiddenMove.forbidden_reason === "special_cannot_capture") {
      fillCellPoly(poly, ov.forbiddenCombatFill, ov.forbiddenCombatStroke, 1.3);
    } else if (forbiddenMove.forbidden_reason === "friendly_occupied") {
      fillCellPoly(poly, ov.forbiddenFriendlyFill, ov.forbiddenFriendlyStroke, 1.1);
    } else if (forbiddenMove.forbidden_reason === "enemy_path_blocked") {
      fillCellPoly(poly, ov.forbiddenEnemyFill, ov.forbiddenEnemyStroke, 1.1);
    } else {
      fillCellPoly(poly, ov.forbiddenPathFill, ov.forbiddenPathStroke, 1.1);
    }
  } else if (blockedMove) {
    if (isVanguardBonus) {
      fillCellPoly(poly, ov.blockedVanguardFill, ov.blockedVanguardStroke, 1.8);
    } else {
      fillCellPoly(poly, ov.blockedFill, ov.blockedStroke, 1.5);
    }
  }

  if (isHovered) {
    fillCellPoly(poly, ov.hoverFill, ov.hoverStroke, 2.0);
  }

  const rawH = appState.terrain[r][c];
  const relH = cam ? Math.max(0, rawH - cam.minH) : rawH;
  let anchorCorner = poly[0];
  let bestScore = anchorCorner.x * 0.65 + anchorCorner.y;
  for (let i = 1; i < poly.length; i++) {
    const score = poly[i].x * 0.65 + poly[i].y;
    if (score < bestScore) {
      bestScore = score;
      anchorCorner = poly[i];
    }
  }
  const digitScale = clamp(radius / 17.5, 0.48, 1.0);
  const drawW = 16 * digitScale;
  const drawH = 14 * digitScale;
  const cornerBias = 0.55 + (1 - digitScale) * 0.14;
  const labelX = anchorCorner.x * cornerBias + topCenter.x * (1 - cornerBias);
  const labelY = anchorCorner.y * cornerBias + topCenter.y * (1 - cornerBias);
  const activeCol = elevationColor(relH);
  const useDarkDigit = !analyticsActive && (typeof activeCol.darkText === "boolean" ? activeCol.darkText : relH >= 6);
  const hSprite = getHeightDigitSprite(rawH, useDarkDigit, hc);
  ctx.drawImage(hSprite, labelX - drawW * 0.5, labelY - drawH * 0.5, drawW, drawH);

  const pieceOnSquare = _pieceGrid[idx];
  const ownerPl = _pieceOwnerGrid[idx];

  if (analyticsActive && analyticsData && showAnalyticsValues) {
    const aVal = getAnalyticsValue(r, c, analyticsLayer);
    if (aVal !== null && aVal !== undefined) {
      const meta = ANALYTICS_LAYER_META[analyticsLayer];
      const formatted = meta.format(aVal);
      ctx.save();
      const fontSize = Math.max(9, Math.min(12.5, Math.round(radius * 0.42)));
      ctx.font = `700 ${fontSize}px ${theme.fontMono}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillStyle = ov.analyticsText;
      const yOff = (pieceOnSquare && showAnalyticsPieces) ? -radius * 0.72 : 0;
      ctx.strokeStyle = ov.analyticsOutline;
      ctx.lineWidth = 2.6;
      ctx.strokeText(formatted, topCenter.x, topCenter.y + yOff);
      ctx.fillText(formatted, topCenter.x, topCenter.y + yOff);
      ctx.restore();
    }
  }

  if (pieceOnSquare) {
    if (!analyticsActive || showAnalyticsPieces) {
      drawPieceToken(topCenter.x, topCenter.y, radius, ownerPl, pieceOnSquare, is3D, r, c, relH, cam);
      if (legalMove && isVanguardBonus) {
        ctx.fillStyle = ov.badgeAccent;
        ctx.font = `700 10px ${theme.fontMono}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("+1", topCenter.x + radius * 0.85, topCenter.y - radius * 0.85);
      } else if (forbiddenMove && forbiddenMove.forbidden_reason === "friendly_occupied") {
        ctx.fillStyle = theme.coordColor;
        ctx.font = `700 10px ${theme.fontSans}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("×", topCenter.x + radius * 0.82, topCenter.y - radius * 0.82);
      }
    }
  } else if (legalMove && !analyticsActive) {
    ctx.beginPath();
    const dotRadius = radius * (isVanguardBonus ? 0.34 : hc ? 0.31 : 0.28);
    ctx.arc(topCenter.x, topCenter.y, dotRadius, 0, Math.PI * 2);
    let dotCol = isTurnPiece ? ov.dotTurn : ov.dotPreview;
    if (isVanguardBonus) {
      dotCol = ov.dotVanguard;
    } else if (legalMove.special) {
      dotCol = ov.dotSpecial;
    }
    ctx.fillStyle = dotCol;
    ctx.fill();

    if (isVanguardBonus) {
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.2;
      ctx.stroke();
      ctx.fillStyle = "#ffffff";
      ctx.font = `700 ${Math.max(8, Math.round(radius * 0.34))}px ${theme.fontMono}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("+1", topCenter.x, topCenter.y);
    } else if (hc) {
      ctx.strokeStyle = "rgba(10, 10, 14, 0.90)";
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }
  } else if (forbiddenMove && !analyticsActive) {
    ctx.beginPath();
    const dotRadius = radius * 0.21;
    ctx.arc(topCenter.x, topCenter.y, dotRadius, 0, Math.PI * 2);
    ctx.fillStyle = ov.dotForbiddenFill;
    ctx.fill();
    ctx.strokeStyle = ov.dotForbiddenStroke;
    ctx.lineWidth = 1.0;
    ctx.stroke();
  }

  if (!pieceOnSquare && blockedMove && !analyticsActive) {
    const s = radius * 0.28;
    ctx.beginPath();
    ctx.moveTo(topCenter.x - s, topCenter.y - s);
    ctx.lineTo(topCenter.x + s, topCenter.y + s);
    ctx.moveTo(topCenter.x + s, topCenter.y - s);
    ctx.lineTo(topCenter.x - s, topCenter.y + s);
    if (hc) {
      ctx.strokeStyle = "rgba(10, 10, 14, 0.85)";
      ctx.lineWidth = 3.6;
      ctx.stroke();
    }
    ctx.strokeStyle = ov.blockedStroke;
    ctx.lineWidth = 2.0;
    ctx.stroke();
  }
}

function drawPieceToken(cx, cy, radius, player, pc, is3D = true, r = 0, c = 0, h = 0, cam = null) {
  const isSelected = player === selectedPlayer && pc.piece_idx === selectedPieceIdx;
  if (is3D && cam) {
    drawPieceShape3D(r, c, h, cx, cy, radius, player, pc, isSelected, cam);
  } else {
    drawPieceShape2D(cx, cy, radius, player, pc, isSelected);
  }
}

function drawPieceShape3D(r, c, h, cx, cy, radius, player, pc, isSelected, cam) {
  const theme = getCanvasTheme();
  const pt = theme.pieces;
  const pCol = player === 0 ? pt.p1 : pt.p2;
  const pType = pc.type;
  const rimCol = isSelected ? pt.selectedRim : pCol.rim;

  const wx = c - 4.5;
  const wy = r - 4.5;
  const wz = h * cam.hUnit;
  const pieceH = 0.48;

  let sides = 5;
  let rBase = 0.35;
  let rTop = 0.20;
  let angleOffset = player === 0 ? Math.PI / 2 : -Math.PI / 2;
  if (pType === 2) {
    sides = 3;
    rBase = 0.37;
    rTop = 0.17;
  } else if (pType === 1) {
    sides = 4;
    rBase = 0.37;
    rTop = 0.19;
    angleOffset = 0;
  }

  ctx.save();

  if (isSelected) {
    ctx.beginPath();
    const ringPts = 18;
    for (let i = 0; i < ringPts; i++) {
      const a = (i * 2 * Math.PI) / ringPts;
      const ptH = cam.project(wx + 0.45 * Math.cos(a), wy + 0.45 * Math.sin(a), wz + 0.015);
      if (i === 0) ctx.moveTo(ptH.x, ptH.y);
      else ctx.lineTo(ptH.x, ptH.y);
    }
    ctx.closePath();
    ctx.fillStyle = pt.selectedHaloFill;
    ctx.fill();
    ctx.strokeStyle = pt.selectedRim;
    ctx.lineWidth = 2.2;
    ctx.stroke();
  }

  const baseWorld = [];
  const topWorld = [];
  const baseProj = [];
  const topProj = [];

  for (let i = 0; i < sides; i++) {
    const a = angleOffset + (i * 2 * Math.PI) / sides;
    const cosA = Math.cos(a);
    const sinA = Math.sin(a);
    const bw = { x: wx + rBase * cosA, y: wy + rBase * sinA, z: wz };
    const tw = { x: wx + rTop * cosA, y: wy + rTop * sinA, z: wz + pieceH };
    baseWorld.push(bw);
    topWorld.push(tw);
    baseProj.push(cam.project(bw.x, bw.y, bw.z));
    topProj.push(cam.project(tw.x, tw.y, tw.z));
  }

  // Exact 3D frustum side face culling & smooth directional shading
  const sideFaces = [];
  for (let i = 0; i < sides; i++) {
    const j = (i + 1) % sides;
    const b0 = baseWorld[i];
    const b1 = baseWorld[j];
    const t0 = topWorld[i];

    const v1x = b1.x - b0.x;
    const v1y = b1.y - b0.y;
    const v2x = t0.x - b0.x;
    const v2y = t0.y - b0.y;
    const v2z = pieceH;

    // Outward normal V1 x V2 (base/top rings wind CCW)
    const nx = v1y * v2z;
    const ny = -v1x * v2z;
    const nz = v1x * v2y - v1y * v2x;

    const mx = (b0.x + b1.x + t0.x + topWorld[j].x) * 0.25;
    const my = (b0.y + b1.y + t0.y + topWorld[j].y) * 0.25;
    const mz = wz + pieceH * 0.5;

    const visDot =
      cam.k > 1e-5
        ? (cam.eyeX - mx) * nx + (cam.eyeY - my) * ny + (cam.eyeZ - mz) * nz
        : -(cam.F.x * nx + cam.F.y * ny + cam.F.z * nz);

    if (visDot > 0) {
      const hLen = Math.hypot(nx, ny) || 1;
      const shadeT = 0.5 + 0.5 * ((nx / hLen) * LIGHT_DIR_XY.x + (ny / hLen) * LIGHT_DIR_XY.y);
      const faceDepth = cam.project(mx, my, mz).depth;
      sideFaces.push({ i, j, shadeT, faceDepth });
    }
  }

  sideFaces.sort((a, b) => b.faceDepth - a.faceDepth);
  for (const face of sideFaces) {
    const { i, j, shadeT } = face;
    ctx.beginPath();
    ctx.moveTo(baseProj[i].x, baseProj[i].y);
    ctx.lineTo(baseProj[j].x, baseProj[j].y);
    ctx.lineTo(topProj[j].x, topProj[j].y);
    ctx.lineTo(topProj[i].x, topProj[i].y);
    ctx.closePath();
    ctx.fillStyle = lerpHexColor(pCol.dark, pCol.lit, shadeT);
    ctx.fill();
    ctx.strokeStyle = isHighContrastActive() ? "rgba(0, 0, 0, 0.72)" : theme.pillarStroke;
    ctx.lineWidth = 0.9;
    ctx.stroke();
  }

  // Top cap
  ctx.beginPath();
  ctx.moveTo(topProj[0].x, topProj[0].y);
  for (let i = 1; i < sides; i++) {
    ctx.lineTo(topProj[i].x, topProj[i].y);
  }
  ctx.closePath();
  ctx.fillStyle = pCol.top;
  ctx.fill();
  ctx.strokeStyle = rimCol;
  ctx.lineWidth = isSelected ? 2.2 : 1.2;
  ctx.stroke();

  if (pType === 1) {
    ctx.beginPath();
    ctx.moveTo(topProj[0].x, topProj[0].y);
    ctx.lineTo(topProj[2].x, topProj[2].y);
    ctx.strokeStyle = pt.ridgeColor;
    ctx.lineWidth = 2.0;
    ctx.stroke();
  }

  const topCenterProj = cam.project(wx, wy, wz + pieceH);
  drawPieceLabel(topCenterProj.x, topCenterProj.y, pc.piece_idx, radius);

  ctx.restore();
}

function drawPieceShape2D(cx, cy, radius, player, pc, isSelected) {
  const theme = getCanvasTheme();
  const pt = theme.pieces;
  const pCol = player === 0 ? pt.p1 : pt.p2;
  const pType = pc.type;
  const baseColor = pCol.base;
  const rimColor = pCol.rim;
  const shapeRotRad = (-cameraYaw * Math.PI) / 180 + (player === 1 && pType !== 1 ? Math.PI : 0);

  ctx.save();

  if (isSelected) {
    ctx.beginPath();
    ctx.arc(cx, cy, radius * 1.38, 0, Math.PI * 2);
    ctx.fillStyle = pt.selectedHaloFill;
    ctx.fill();
    ctx.strokeStyle = pt.selectedRim;
    ctx.lineWidth = 2.4;
    ctx.stroke();
  }

  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(shapeRotRad);

  if (pType === 2) {
    ctx.beginPath();
    for (let i = 0; i < 3; i++) {
      const ang = (i * 2 * Math.PI) / 3 - Math.PI / 2;
      const px = radius * 1.05 * Math.cos(ang);
      const py = radius * 1.05 * Math.sin(ang);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fillStyle = baseColor;
    ctx.fill();
    ctx.strokeStyle = isSelected ? pt.selectedRim : rimColor;
    ctx.lineWidth = isSelected ? 2.4 : 1.8;
    ctx.stroke();

    for (let i = 0; i < 3; i++) {
      const ang = (i * 2 * Math.PI) / 3 - Math.PI / 2;
      const px = radius * 0.78 * Math.cos(ang);
      const py = radius * 0.78 * Math.sin(ang);
      ctx.beginPath();
      ctx.arc(px, py, 2.0, 0, Math.PI * 2);
      ctx.fillStyle = pCol.top;
      ctx.fill();
    }
  } else if (pType === 1) {
    ctx.beginPath();
    ctx.moveTo(0, -radius * 0.98);
    ctx.lineTo(radius * 0.88, 0);
    ctx.lineTo(0, radius * 0.98);
    ctx.lineTo(-radius * 0.88, 0);
    ctx.closePath();
    ctx.fillStyle = baseColor;
    ctx.fill();
    ctx.strokeStyle = isSelected ? pt.selectedRim : rimColor;
    ctx.lineWidth = isSelected ? 2.4 : 1.8;
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(-radius * 0.45, 0);
    ctx.lineTo(radius * 0.45, 0);
    ctx.strokeStyle = pCol.top;
    ctx.lineWidth = 2.0;
    ctx.stroke();
  } else {
    ctx.beginPath();
    for (let i = 0; i < 5; i++) {
      const ang = (i * 2 * Math.PI) / 5 - Math.PI / 2;
      const px = radius * 0.95 * Math.cos(ang);
      const py = radius * 0.95 * Math.sin(ang);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fillStyle = baseColor;
    ctx.fill();
    ctx.strokeStyle = isSelected ? pt.selectedRim : rimColor;
    ctx.lineWidth = isSelected ? 2.4 : 1.8;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(0, 0, radius * 0.28, 0, Math.PI * 2);
    ctx.fillStyle = pCol.top;
    ctx.fill();
  }
  ctx.restore();

  const pieceFontSize = Math.max(7.5, Math.min(16, Math.round(radius * 0.65 * 2) / 2));
  ctx.fillStyle = pt.labelFill;
  ctx.font = `800 ${pieceFontSize}px ${theme.fontSans}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(PIECE_SHORT[pc.piece_idx], cx, cy);

  ctx.restore();
}

function drawPieceLabel(cx, cy, pieceIdx, radius) {
  const theme = getCanvasTheme();
  const pt = theme.pieces;
  const pieceFontSize = Math.max(7.5, Math.min(16, Math.round(radius * 0.65 * 2) / 2));
  ctx.save();
  ctx.fillStyle = pt.labelFill;
  ctx.strokeStyle = pt.labelStroke;
  ctx.lineWidth = 2.4;
  ctx.font = `800 ${pieceFontSize}px ${theme.fontSans}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.strokeText(PIECE_SHORT[pieceIdx], cx, cy);
  ctx.fillText(PIECE_SHORT[pieceIdx], cx, cy);
  ctx.restore();
}

function drawCandidateArrows(candidates, isHighlight = false) {
  const arrTheme = getCanvasTheme().arrows;
  const topList = isHighlight ? candidates : candidates.slice(0, 4);
  for (let i = topList.length - 1; i >= 0; i--) {
    const cand = topList[i];
    if (!isHighlight && cand.policy_share < 0.04 && i > 0) continue;

    const fromPt = getCellCenter(cand.from_r, cand.from_c);
    let toPt = null;
    if (cand.is_finish) {
      const fz = finishZones.find((z) => z.player === appState.analysis.perspective_player);
      if (fz) toPt = fz.center;
    } else {
      toPt = getCellCenter(cand.to_r, cand.to_c);
    }
    if (!fromPt || !toPt) continue;

    const weight = isHighlight ? 1.0 : Math.max(0.25, cand.policy_share);
    const lineW = isHighlight ? 4.2 : 2.0 + 4.0 * weight;
    const color = isHighlight
      ? arrTheme.highlight
      : i === 0
      ? arrTheme.primary
      : arrTheme.secondary;

    drawArrow(fromPt.x, fromPt.y - 6, toPt.x, toPt.y - 6, lineW, color);
  }
}

function drawArrow(x1, y1, x2, y2, width, color) {
  const headLen = Math.max(9, width * 2.5);
  const angle = Math.atan2(y2 - y1, x2 - x1);
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = width;
  ctx.lineCap = "round";

  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2 - headLen * 0.6 * Math.cos(angle), y2 - headLen * 0.6 * Math.sin(angle));
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(
    x2 - headLen * Math.cos(angle - Math.PI / 6),
    y2 - headLen * Math.sin(angle - Math.PI / 6)
  );
  ctx.lineTo(
    x2 - headLen * Math.cos(angle + Math.PI / 6),
    y2 - headLen * Math.sin(angle + Math.PI / 6)
  );
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawFinishPathOverlay(finishPath, player) {
  if (!finishPath || !finishPath.path || finishPath.path.length < 2) return;
  const theme = getCanvasTheme();
  const fpTheme = theme.finishPath;
  const path = finishPath.path;
  const isP1 = player === 0;
  const mainCol = isP1 ? fpTheme.p1Line : fpTheme.p2Line;

  ctx.save();

  ctx.beginPath();
  let first = true;
  for (const pt of path) {
    const center = getCellCenter(pt[0], pt[1]);
    if (!center) continue;
    if (first) {
      ctx.moveTo(center.x, center.y);
      first = false;
    } else {
      ctx.lineTo(center.x, center.y);
    }
  }
  ctx.strokeStyle = mainCol;
  ctx.lineWidth = 3.0;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.setLineDash([7, 5]);
  ctx.stroke();
  ctx.setLineDash([]);

  for (let i = 1; i < path.length; i++) {
    const pt = path[i];
    const center = getCellCenter(pt[0], pt[1]);
    if (!center) continue;
    ctx.beginPath();
    ctx.arc(center.x, center.y, 3.5, 0, Math.PI * 2);
    ctx.fillStyle = mainCol;
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1;
    ctx.stroke();
  }

  if (finishPath.turn_segments) {
    for (const seg of finishPath.turn_segments) {
      const toPt = seg.to;
      const center = getCellCenter(toPt[0], toPt[1]);
      if (!center) continue;

      const isFinish = seg.action === "finish";
      const badgeY = center.y - 14;

      ctx.save();
      ctx.beginPath();
      ctx.arc(center.x, badgeY, 11, 0, Math.PI * 2);
      ctx.fillStyle = isFinish ? fpTheme.finishBg : fpTheme.badgeBg;
      ctx.fill();
      ctx.strokeStyle = isFinish ? fpTheme.finishStroke : mainCol;
      ctx.lineWidth = 1.8;
      ctx.stroke();

      ctx.fillStyle = isFinish ? fpTheme.finishText : fpTheme.badgeText;
      ctx.font = `700 9.5px ${theme.fontMono}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(isFinish ? "FIN" : `T${seg.turn}`, center.x, badgeY);

      if (!isFinish) {
        ctx.fillStyle = fpTheme.costBg;
        ctx.beginPath();
        ctx.roundRect(center.x - 14, badgeY + 12, 28, 11, 3);
        ctx.fill();
        ctx.strokeStyle = fpTheme.costStroke;
        ctx.lineWidth = 0.8;
        ctx.stroke();

        ctx.fillStyle = mainCol;
        ctx.font = `700 8px ${theme.fontMono}`;
        ctx.fillText(`c=${seg.cost}`, center.x, badgeY + 17.5);
      }
      ctx.restore();
    }
  }

  ctx.restore();
}

// ---------------------------------------------------------------------------
// Canvas Mouse, Touch & Continuous Camera Interaction
// ---------------------------------------------------------------------------
function hitTestCanvas(clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  const screenX = clientX - rect.left;
  const screenY = clientY - rect.top;

  const W = rect.width;
  const H = rect.height;
  const x = (screenX - (W / 2 + panOffsetX)) / zoomLevel + W / 2;
  const y = (screenY - (H / 2 + panOffsetY)) / zoomLevel + H / 2;

  for (const fz of finishZones) {
    if (fz.isForeground && pointInPoly(x, y, fz.poly)) {
      return { finishZone: fz };
    }
  }

  for (let i = cellPolygons.length - 1; i >= 0; i--) {
    const cell = cellPolygons[i];
    if (pointInPoly(x, y, cell.poly)) {
      return { r: cell.r, c: cell.c };
    }
  }

  for (const fz of finishZones) {
    if (!fz.isForeground && pointInPoly(x, y, fz.poly)) {
      return { finishZone: fz };
    }
  }
  return null;
}

canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  const rect = canvas.getBoundingClientRect();
  const focusX = e.clientX - rect.left;
  const focusY = e.clientY - rect.top;
  const factor = e.deltaY < 0 ? 1.12 : 0.893;
  setZoom(zoomLevel * factor, focusX, focusY);
}, { passive: false });

function isPointerOnActivePiece(clientX, clientY) {
  if (!appState || !appState.pieces) return false;
  const hit = hitTestCanvas(clientX, clientY);
  if (!hit || hit.r === undefined) return false;
  for (let pl = 0; pl < 2; pl++) {
    const found = appState.pieces[pl].find(
      (pc) => pc.status === 0 && pc.r === hit.r && pc.c === hit.c
    );
    if (found) return true;
  }
  return false;
}

canvas.addEventListener("mousedown", (e) => {
  const wantsRotate =
    (e.ctrlKey && e.button === 0) ||
    e.button === 2 ||
    (e.button === 0 && !e.altKey && interactionMode === "rotate");
  const wantsImmediatePan =
    !wantsRotate &&
    ((e.altKey && e.button === 0) ||
      e.button === 1 ||
      (e.button === 0 && interactionMode === "pan"));
  const wantsDeferredPan =
    !wantsRotate &&
    !wantsImmediatePan &&
    e.button === 0 &&
    interactionMode === "select" &&
    !isPointerOnActivePiece(e.clientX, e.clientY);

  if (wantsRotate || wantsImmediatePan || wantsDeferredPan) {
    isDraggingCanvas = true;
    dragDeferred = wantsDeferredPan;
    dragMode = wantsRotate ? "rotate" : "pan";
    dragTriggerButton = e.button;
    dragStartX = e.clientX;
    dragStartY = e.clientY;
    dragLastX = e.clientX;
    dragLastY = e.clientY;
    dragDistance = 0;
    if (!dragDeferred) {
      if (dragMode === "rotate") stopAutoOrbit();
      cancelCameraAnimation();
      canvas.style.cursor = "grabbing";
      e.preventDefault();
    }
  }
});

window.addEventListener("mousemove", (e) => {
  if (!isDraggingCanvas) return;
  dragDistance = Math.hypot(e.clientX - dragStartX, e.clientY - dragStartY);

  if (dragDeferred) {
    if (dragDistance <= 4) return;
    dragDeferred = false;
    cancelCameraAnimation();
    canvas.style.cursor = "grabbing";
  }

  const dx = e.clientX - dragLastX;
  const dy = e.clientY - dragLastY;
  dragLastX = e.clientX;
  dragLastY = e.clientY;

  if (dragMode === "pan") {
    panOffsetX += dx;
    panOffsetY += dy;
    scheduleDraw();
  } else if (dragMode === "rotate") {
    cameraYaw = normalizeYaw(cameraYaw + dx * 0.45);
    cameraPitch = clamp(cameraPitch + dy * 0.35, MIN_PITCH, MAX_PITCH);
    if (cameraPitch < 88) {
      last3DPitch = cameraPitch;
      last3DYaw = cameraYaw;
      yawChangedIn2D = false;
    } else {
      yawChangedIn2D = true;
    }
    syncCameraUi();
    scheduleDraw();
  }
});

window.addEventListener("mouseup", (e) => {
  if (!isDraggingCanvas) return;
  if (dragDistance > 4 && !dragDeferred) {
    if (dragTriggerButton === 0) suppressNextClick = true;
    if (dragTriggerButton === 2) suppressNextContextMenu = true;
  }
  isDraggingCanvas = false;
  dragDeferred = false;
  dragMode = null;
  dragTriggerButton = -1;
  canvas.style.cursor = getIdleCanvasCursor(e.ctrlKey);
});

let activeTouchMode = null; // "single" | "pinch" | null
let touchStartX = 0;
let touchStartY = 0;
let touchLastX = 0;
let touchLastY = 0;
let touchMoved = false;
let pinchLastDist = 0;
let pinchLastMidX = 0;
let pinchLastMidY = 0;

canvas.addEventListener("touchstart", (e) => {
  if (e.touches.length === 1) {
    cancelCameraAnimation();
    activeTouchMode = "single";
    touchStartX = touchLastX = e.touches[0].clientX;
    touchStartY = touchLastY = e.touches[0].clientY;
    touchMoved = false;
  } else if (e.touches.length === 2) {
    e.preventDefault();
    cancelCameraAnimation();
    activeTouchMode = "pinch";
    touchMoved = true;
    const t0 = e.touches[0];
    const t1 = e.touches[1];
    pinchLastDist = Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY);
    pinchLastMidX = (t0.clientX + t1.clientX) * 0.5;
    pinchLastMidY = (t0.clientY + t1.clientY) * 0.5;
  }
}, { passive: false });

canvas.addEventListener("touchmove", (e) => {
  if (activeTouchMode === "single" && e.touches.length === 1) {
    const t = e.touches[0];
    const dx = t.clientX - touchLastX;
    const dy = t.clientY - touchLastY;
    touchLastX = t.clientX;
    touchLastY = t.clientY;
    if (Math.hypot(t.clientX - touchStartX, t.clientY - touchStartY) > 6) {
      touchMoved = true;
    }
    if (touchMoved) {
      e.preventDefault();
      if (interactionMode === "pan") {
        panOffsetX += dx;
        panOffsetY += dy;
        scheduleDraw();
      } else {
        stopAutoOrbit();
        cameraYaw = normalizeYaw(cameraYaw + dx * 0.45);
        cameraPitch = clamp(cameraPitch + dy * 0.35, MIN_PITCH, MAX_PITCH);
        if (cameraPitch < 88) {
          last3DPitch = cameraPitch;
          last3DYaw = cameraYaw;
          yawChangedIn2D = false;
        } else {
          yawChangedIn2D = true;
        }
        syncCameraUi();
        scheduleDraw();
      }
    }
  } else if (activeTouchMode === "pinch" && e.touches.length >= 2) {
    e.preventDefault();
    const t0 = e.touches[0];
    const t1 = e.touches[1];
    const dist = Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY);
    const midX = (t0.clientX + t1.clientX) * 0.5;
    const midY = (t0.clientY + t1.clientY) * 0.5;
    panOffsetX += midX - pinchLastMidX;
    panOffsetY += midY - pinchLastMidY;
    if (pinchLastDist > 10 && dist > 10) {
      const rect = canvas.getBoundingClientRect();
      setZoom(zoomLevel * (dist / pinchLastDist), midX - rect.left, midY - rect.top);
    } else {
      scheduleDraw();
    }
    pinchLastDist = dist;
    pinchLastMidX = midX;
    pinchLastMidY = midY;
  }
}, { passive: false });

function handleTouchEndOrCancel(e) {
  if (e.touches.length === 0) {
    if (touchMoved) {
      suppressNextClick = true;
    }
    activeTouchMode = null;
  } else if (e.touches.length === 1) {
    activeTouchMode = "single";
    touchLastX = e.touches[0].clientX;
    touchLastY = e.touches[0].clientY;
    touchMoved = true;
  }
}

canvas.addEventListener("touchend", handleTouchEndOrCancel);
canvas.addEventListener("touchcancel", handleTouchEndOrCancel);

window.addEventListener("keydown", (e) => {
  if (e.key === "Control" && !isDraggingCanvas) {
    canvas.style.cursor = getIdleCanvasCursor(true);
  }
});

window.addEventListener("keyup", (e) => {
  if (e.key === "Control" && !isDraggingCanvas) {
    canvas.style.cursor = getIdleCanvasCursor(false);
  }
});

canvas.addEventListener("dblclick", () => resetZoomPan());

canvas.addEventListener("mousemove", (e) => {
  if (isDraggingCanvas) return;
  canvas.style.cursor = getIdleCanvasCursor(e.ctrlKey);

  const hit = hitTestCanvas(e.clientX, e.clientY);
  const prevKey = hoveredCell ? `${hoveredCell.r},${hoveredCell.c}` : "";
  const nextKey = hit && hit.r !== undefined ? `${hit.r},${hit.c}` : "";
  hoveredCell = hit;
  if (prevKey !== nextKey) {
    renderHoverInspector();
    scheduleDraw();
  }
});

canvas.addEventListener("mouseleave", () => {
  if (!isDraggingCanvas) {
    hoveredCell = null;
    renderHoverInspector();
    scheduleDraw();
  }
});

canvas.addEventListener("contextmenu", (e) => {
  if (suppressNextContextMenu) {
    suppressNextContextMenu = false;
    e.preventDefault();
    return;
  }
  if (!appState) return;
  const hit = hitTestCanvas(e.clientX, e.clientY);
  if (hit && hit.r !== undefined) {
    for (let pl = 0; pl < 2; pl++) {
      const pc = appState.pieces[pl].find(
        (item) => item.status === 0 && item.r === hit.r && item.c === hit.c
      );
      if (pc) {
        e.preventDefault();
        selectedPlayer = pl;
        selectedPieceIdx = pc.piece_idx;
        renderAll();
        return;
      }
    }
  }
});

canvas.addEventListener("click", (e) => {
  if (!appState || isBusy) return;
  if (suppressNextClick || e.ctrlKey) {
    suppressNextClick = false;
    return;
  }
  if (interactionMode !== "select") {
    return;
  }

  const hit = hitTestCanvas(e.clientX, e.clientY);
  if (!hit) return;

  if (!appState.done && hit.finishZone && hit.finishZone.action !== null && canLocalUserActInRoom()) {
    executeHumanAction(hit.finishZone.action);
    return;
  }

  if (hit.r === undefined) return;
  const { r, c } = hit;

  const curSelectedInfo = getSelectedPieceInfo();
  const isTurnSelection =
    !appState.done &&
    curSelectedInfo &&
    selectedPlayer === appState.current_player;

  let clickedPiece = null;
  let clickedOwner = null;
  for (let pl = 0; pl < 2; pl++) {
    const found = appState.pieces[pl].find(
      (pc) => pc.status === 0 && pc.r === r && pc.c === c
    );
    if (found) {
      clickedPiece = found;
      clickedOwner = pl;
      break;
    }
  }

  if (isTurnSelection && !e.shiftKey && canLocalUserActInRoom()) {
    const legalMove = curSelectedInfo.legal_moves.find(
      (m) => m.r === r && m.c === c
    );
    if (legalMove && legalMove.action !== null) {
      executeHumanAction(legalMove.action);
      return;
    }
  }

  if (clickedPiece !== null) {
    if (
      selectedPlayer === clickedOwner &&
      selectedPieceIdx === clickedPiece.piece_idx
    ) {
      selectedPlayer = null;
      selectedPieceIdx = null;
    } else {
      selectedPlayer = clickedOwner;
      selectedPieceIdx = clickedPiece.piece_idx;
    }
    renderAll();
    return;
  }

  if (curSelectedInfo && curSelectedInfo.forbidden_moves) {
    const forbiddenMove = curSelectedInfo.forbidden_moves.find((m) => m.r === r && m.c === c);
    if (forbiddenMove) {
      hoveredCell = { r, c };
      renderHoverInspector();
      scheduleDraw();
      return;
    }
  }

  selectedPlayer = null;
  selectedPieceIdx = null;
  renderAll();
});

// ---------------------------------------------------------------------------
// Button & Toolbar Event Listeners
// ---------------------------------------------------------------------------
document.getElementById("zoomInBtn").addEventListener("click", () => zoomIn());
document.getElementById("zoomOutBtn").addEventListener("click", () => zoomOut());
document.getElementById("zoomResetBtn").addEventListener("click", () => resetZoomPan());

const modeSelectBtn = document.getElementById("modeSelectBtn");
const modeRotateBtn = document.getElementById("modeRotateBtn");
const modePanBtn = document.getElementById("modePanBtn");
if (modeSelectBtn) modeSelectBtn.addEventListener("click", () => setInteractionMode("select"));
if (modeRotateBtn) modeRotateBtn.addEventListener("click", () => setInteractionMode("rotate"));
if (modePanBtn) modePanBtn.addEventListener("click", () => setInteractionMode("pan"));

const PANEL_LAYOUT_STORAGE_KEY = "traversal_panel_layout_v1";
const COLLAPSED_CARDS_STORAGE_KEY = "traversal_collapsed_cards_v1";

let panelLayout = {
  leftW: null,
  rightW: null,
  leftCollapsed: false,
  rightCollapsed: false,
};

function isMobileDrawerViewport() {
  return window.innerWidth <= 1120;
}

function loadPanelLayout() {
  try {
    const raw = safeStorageGet(typeof localStorage !== "undefined" ? localStorage : null, PANEL_LAYOUT_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === "object") {
        panelLayout.leftW = typeof parsed.leftW === "number" && isFinite(parsed.leftW) ? parsed.leftW : null;
        panelLayout.rightW = typeof parsed.rightW === "number" && isFinite(parsed.rightW) ? parsed.rightW : null;
        panelLayout.leftCollapsed = Boolean(parsed.leftCollapsed);
        panelLayout.rightCollapsed = Boolean(parsed.rightCollapsed);
      }
    }
  } catch (_) {}
}

function savePanelLayout() {
  safeStorageSet(
    typeof localStorage !== "undefined" ? localStorage : null,
    PANEL_LAYOUT_STORAGE_KEY,
    JSON.stringify(panelLayout)
  );
}

function clampPanelWidth(side, requestedW) {
  const minW = side === "left" ? 195 : 205;
  const otherSide = side === "left" ? "right" : "left";
  const otherCollapsed = otherSide === "left" ? panelLayout.leftCollapsed : panelLayout.rightCollapsed;
  let otherW = 0;
  if (!otherCollapsed) {
    const otherCustom = otherSide === "left" ? panelLayout.leftW : panelLayout.rightW;
    if (otherCustom !== null && isFinite(otherCustom)) {
      otherW = otherCustom;
    } else {
      const otherEl = document.getElementById(otherSide === "left" ? "leftSidebar" : "rightSidebar");
      otherW = otherEl ? otherEl.getBoundingClientRect().width : (otherSide === "left" ? 286 : 312);
    }
  }
  const maxForStage = Math.max(minW, (window.innerWidth || 1200) - 340 - otherW - 2);
  const maxW = Math.min(440, maxForStage);
  return Math.round(clamp(requestedW, minW, maxW));
}

function syncPanelToggleButtons() {
  const left = document.getElementById("leftSidebar");
  const right = document.getElementById("rightSidebar");
  const lBtn = document.getElementById("toggleLeftDrawerBtn");
  const rBtn = document.getElementById("toggleRightDrawerBtn");
  const mobile = isMobileDrawerViewport();
  const leftActive = mobile ? Boolean(left && left.classList.contains("drawer-open")) : !panelLayout.leftCollapsed;
  const rightActive = mobile ? Boolean(right && right.classList.contains("drawer-open")) : !panelLayout.rightCollapsed;
  if (lBtn) {
    lBtn.classList.toggle("active-toggle", leftActive);
    lBtn.setAttribute("aria-pressed", leftActive ? "true" : "false");
  }
  if (rBtn) {
    rBtn.classList.toggle("active-toggle", rightActive);
    rBtn.setAttribute("aria-pressed", rightActive ? "true" : "false");
  }
}

function applyDesktopPanelLayout() {
  const workspace = document.getElementById("gameWorkspace");
  document.body.classList.toggle("panel-left-collapsed", panelLayout.leftCollapsed);
  document.body.classList.toggle("panel-right-collapsed", panelLayout.rightCollapsed);

  if (workspace) {
    if (panelLayout.leftW !== null && isFinite(panelLayout.leftW)) {
      const clampedL = clampPanelWidth("left", panelLayout.leftW);
      workspace.style.setProperty("--left-panel-w", `${clampedL}px`);
    } else {
      workspace.style.removeProperty("--left-panel-w");
    }
    if (panelLayout.rightW !== null && isFinite(panelLayout.rightW)) {
      const clampedR = clampPanelWidth("right", panelLayout.rightW);
      workspace.style.setProperty("--right-panel-w", `${clampedR}px`);
    } else {
      workspace.style.removeProperty("--right-panel-w");
    }
  }

  syncPanelToggleButtons();
  invalidateCanvasSize();
  requestAnimationFrame(() => drawBoard());
}

function closeMobileDrawers() {
  const left = document.getElementById("leftSidebar");
  const right = document.getElementById("rightSidebar");
  const backdrop = document.getElementById("mobileDrawerBackdrop");
  if (left) left.classList.remove("drawer-open");
  if (right) right.classList.remove("drawer-open");
  if (backdrop) backdrop.classList.remove("open");
  syncPanelToggleButtons();
}

function toggleMobileDrawer(side) {
  const target = document.getElementById(side === "left" ? "leftSidebar" : "rightSidebar");
  const wasOpen = Boolean(target && target.classList.contains("drawer-open"));
  closeMobileDrawers();
  if (!wasOpen && target) {
    target.classList.add("drawer-open");
    const backdrop = document.getElementById("mobileDrawerBackdrop");
    if (backdrop) backdrop.classList.add("open");
  }
  syncPanelToggleButtons();
}

const leftDrawerBtn = document.getElementById("toggleLeftDrawerBtn");
const rightDrawerBtn = document.getElementById("toggleRightDrawerBtn");
const drawerBackdrop = document.getElementById("mobileDrawerBackdrop");
if (leftDrawerBtn) {
  leftDrawerBtn.addEventListener("click", () => {
    if (isMobileDrawerViewport()) {
      toggleMobileDrawer("left");
    } else {
      panelLayout.leftCollapsed = !panelLayout.leftCollapsed;
      savePanelLayout();
      applyDesktopPanelLayout();
    }
  });
}
if (rightDrawerBtn) {
  rightDrawerBtn.addEventListener("click", () => {
    if (isMobileDrawerViewport()) {
      toggleMobileDrawer("right");
    } else {
      panelLayout.rightCollapsed = !panelLayout.rightCollapsed;
      savePanelLayout();
      applyDesktopPanelLayout();
    }
  });
}
if (drawerBackdrop) drawerBackdrop.addEventListener("click", () => closeMobileDrawers());

function initPanelLayoutControls() {
  loadPanelLayout();
  applyDesktopPanelLayout();

  // Resizable sidebars via vertical drag handles
  document.querySelectorAll(".panel-resize-handle").forEach((handle) => {
    const side = handle.getAttribute("data-resize-panel");
    const sidebarId = side === "left" ? "leftSidebar" : "rightSidebar";
    let dragging = false;
    let startX = 0;
    let startW = 0;

    handle.addEventListener("pointerdown", (e) => {
      if (isMobileDrawerViewport() || e.button !== 0) return;
      const sidebar = document.getElementById(sidebarId);
      if (!sidebar) return;
      dragging = true;
      startX = e.clientX;
      startW = sidebar.getBoundingClientRect().width;
      handle.classList.add("dragging");
      document.body.classList.add("is-resizing-panels");
      try {
        handle.setPointerCapture(e.pointerId);
      } catch (_) {}
      e.preventDefault();
    });

    handle.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const nextW = clampPanelWidth(side, startW + (startX - e.clientX));
      if (side === "left") panelLayout.leftW = nextW;
      else panelLayout.rightW = nextW;
      const workspace = document.getElementById("gameWorkspace");
      if (workspace) {
        workspace.style.setProperty(side === "left" ? "--left-panel-w" : "--right-panel-w", `${nextW}px`);
      }
      invalidateCanvasSize();
      scheduleDraw();
    });

    const endDrag = (e) => {
      if (!dragging) return;
      dragging = false;
      handle.classList.remove("dragging");
      document.body.classList.remove("is-resizing-panels");
      try {
        if (handle.hasPointerCapture(e.pointerId)) handle.releasePointerCapture(e.pointerId);
      } catch (_) {}
      savePanelLayout();
      invalidateCanvasSize();
      requestAnimationFrame(() => drawBoard());
    };

    handle.addEventListener("pointerup", endDrag);
    handle.addEventListener("pointercancel", endDrag);

    handle.addEventListener("dblclick", () => {
      if (side === "left") panelLayout.leftW = null;
      else panelLayout.rightW = null;
      savePanelLayout();
      applyDesktopPanelLayout();
    });
  });

  // Collapsible sidebar cards persisted in localStorage
  let collapsedIds = [];
  try {
    const rawCards = safeStorageGet(typeof localStorage !== "undefined" ? localStorage : null, COLLAPSED_CARDS_STORAGE_KEY);
    if (rawCards) {
      const parsed = JSON.parse(rawCards);
      if (Array.isArray(parsed)) collapsedIds = parsed.filter((id) => typeof id === "string");
    }
  } catch (_) {}

  const collapsedSet = new Set(collapsedIds);
  const persistCards = () => {
    safeStorageSet(
      typeof localStorage !== "undefined" ? localStorage : null,
      COLLAPSED_CARDS_STORAGE_KEY,
      JSON.stringify(Array.from(collapsedSet))
    );
  };

  document.querySelectorAll("[data-collapse-card]").forEach((btn) => {
    const cardId = btn.getAttribute("data-collapse-card");
    const card = cardId ? document.getElementById(cardId) : null;
    if (!card) return;

    const setCardCollapsed = (collapsed) => {
      card.classList.toggle("card-collapsed", collapsed);
      btn.setAttribute("aria-expanded", collapsed ? "false" : "true");
    };

    if (collapsedSet.has(cardId)) {
      setCardCollapsed(true);
    }

    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const nextCollapsed = !card.classList.contains("card-collapsed");
      setCardCollapsed(nextCollapsed);
      if (nextCollapsed) collapsedSet.add(cardId);
      else collapsedSet.delete(cardId);
      persistCards();
    });
  });
}

async function copyTextToClipboard(text) {
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch (_) {}
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
    return ok;
  } catch (_) {
    return false;
  }
}

async function copyFriendInviteLink() {
  const btn = document.getElementById("copyInviteLinkBtn");
  const url = getRoomInviteUrl();
  const ok = await copyTextToClipboard(url);
  if (ok && btn) {
    const prev = btn.textContent;
    btn.textContent = "Copied!";
    setTimeout(() => {
      if (btn.textContent === "Copied!") btn.textContent = prev;
    }, 1800);
  } else if (!ok) {
    window.prompt("Share this 1v1 invite link with your friend:", url);
  }
}

const createFriendBtn = document.getElementById("createFriendRoomBtn");
if (createFriendBtn) {
  createFriendBtn.addEventListener("click", () => {
    if (!multiRoomEnabled || isBusy) return;
    openTimeControlModal("create_friend");
  });
}

const friendChangeTimeBtn = document.getElementById("friendChangeTimeBtn");
if (friendChangeTimeBtn) {
  friendChangeTimeBtn.addEventListener("click", () => {
    if (!multiRoomEnabled || !activeRoomId || isBusy) return;
    openTimeControlModal("configure_room");
  });
}

const openTimeControlBtn = document.getElementById("openTimeControlBtn");
if (openTimeControlBtn) {
  openTimeControlBtn.addEventListener("click", () => {
    if (isBusy) return;
    openTimeControlModal("configure_local");
  });
}

const copyInviteBtn = document.getElementById("copyInviteLinkBtn");
if (copyInviteBtn) copyInviteBtn.addEventListener("click", copyFriendInviteLink);

const friendSwapBtn = document.getElementById("friendSwapSeatsBtn");
if (friendSwapBtn) {
  friendSwapBtn.addEventListener("click", async () => {
    if (!multiRoomEnabled || !activeRoomId || isBusy) return;
    reviewHighlightBestMove = null;
    resetGameReviewState();
    closeGameOverModal();
    setBusy(true);
    try {
      const res = await fetch(`/api/rooms/${activeRoomId}/swap_seats`, {
        method: "POST",
        headers: buildApiHeaders(),
        body: JSON.stringify({ terrain_mode: document.getElementById("terrainSelect").value }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "Swap failed" }));
        throw new Error(err.detail || err.error || "Swap failed");
      }
      const nextState = await res.json();
      lastObservedPly = nextState.ply_count;
      applyIncomingRoomState(nextState);
      if (nextState.room && nextState.room.seat === 1) setViewpoint(4, true);
      else if (nextState.room && nextState.room.seat === 0) setViewpoint(0, true);
    } catch (err) {
      alert(err.message);
    } finally {
      setBusy(false);
      renderAll();
    }
  });
}

const leaveFriendBtn = document.getElementById("leaveFriendRoomBtn");
if (leaveFriendBtn) {
  leaveFriendBtn.addEventListener("click", async () => {
    if (!multiRoomEnabled || isBusy) return;
    reviewHighlightBestMove = null;
    resetGameReviewState();
    closeGameOverModal();
    setBusy(true);
    try {
      closeRoomWebSocket();
      updateRoomUrlParam(null);
      const lStore = typeof localStorage !== "undefined" ? localStorage : null;
      const sStore = typeof sessionStorage !== "undefined" ? sessionStorage : null;
      const savedName = safeStorageGet(lStore, "traversal_player_name");
      const res = await fetch("/api/rooms", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode: "solo",
          terrain_mode: document.getElementById("terrainSelect").value,
          player_name: savedName || "Player",
        }),
      });
      if (!res.ok) throw new Error("Failed to start Solo room");
      const created = await res.json();
      activeRoomId = created.room_id;
      roomClientToken = created.client_token;
      safeStorageSet(sStore, "traversal_solo_room_id", activeRoomId);
      safeStorageSet(sStore, "traversal_solo_token", roomClientToken);
      lastObservedPly = created.state ? created.state.ply_count : 0;
      applyIncomingRoomState(created.state);
      connectRoomWebSocket();
      setViewpoint(1, true);
    } catch (err) {
      alert(err.message);
    } finally {
      setBusy(false);
      renderAll();
    }
  });
}

document.getElementById("newGameBtn").addEventListener("click", async () => {
  toggleAutoPlay(false);
  reviewHighlightBestMove = null;
  resetGameReviewState();
  closeGameOverModal();
  setBusy(true);
  try {
    const nextState = await apiPost("/api/new_game", {
      terrain_mode: document.getElementById("terrainSelect").value,
      p1_agent: document.getElementById("p1AgentSelect").value,
      p2_agent: document.getElementById("p2AgentSelect").value,
      p1_sims: parseInt(document.getElementById("p1SimsInput").value, 10) || 96,
      p2_sims: parseInt(document.getElementById("p2SimsInput").value, 10) || 96,
    });
    analyticsData = null;
    lastObservedPly = nextState.ply_count;
    applyIncomingRoomState(nextState);
  } catch (err) {
    alert(err.message);
  } finally {
    setBusy(false);
    renderAll();
    scheduleAiIfNeeded();
  }
});

document.getElementById("swapSidesBtn").addEventListener("click", async () => {
  toggleAutoPlay(false);
  const p1A = document.getElementById("p1AgentSelect").value;
  const p2A = document.getElementById("p2AgentSelect").value;
  const p1S = parseInt(document.getElementById("p1SimsInput").value, 10) || 96;
  const p2S = parseInt(document.getElementById("p2SimsInput").value, 10) || 96;

  document.getElementById("p1AgentSelect").value = p2A;
  document.getElementById("p2AgentSelect").value = p1A;
  document.getElementById("p1SimsInput").value = p2S;
  document.getElementById("p2SimsInput").value = p1S;

  if (p2A === "human" && p1A !== "human") setViewpoint(0);
  else if (p1A === "human" && p2A !== "human") setViewpoint(4);

  document.getElementById("newGameBtn").click();
});

async function pushSettingsChange() {
  if (!appState) return;
  appState = await apiPost("/api/settings", {
    p1_agent: document.getElementById("p1AgentSelect").value,
    p2_agent: document.getElementById("p2AgentSelect").value,
    p1_sims: parseInt(document.getElementById("p1SimsInput").value, 10) || 96,
    p2_sims: parseInt(document.getElementById("p2SimsInput").value, 10) || 96,
  });
  renderAll();
  scheduleAiIfNeeded();
}

async function onP1AgentChange() {
  if (!appState) return;
  const selVal = document.getElementById("p1AgentSelect").value;
  const ag = appState.available_agents.find((a) => a.id === selVal);
  if (ag && ag.default_sims) {
    document.getElementById("p1SimsInput").value = ag.default_sims;
  }
  await pushSettingsChange();
}

async function onP2AgentChange() {
  if (!appState) return;
  const selVal = document.getElementById("p2AgentSelect").value;
  const ag = appState.available_agents.find((a) => a.id === selVal);
  if (ag && ag.default_sims) {
    document.getElementById("p2SimsInput").value = ag.default_sims;
  }
  await pushSettingsChange();
}

document.getElementById("p1AgentSelect").addEventListener("change", onP1AgentChange);
document.getElementById("p2AgentSelect").addEventListener("change", onP2AgentChange);
document.getElementById("p1SimsInput").addEventListener("change", pushSettingsChange);
document.getElementById("p2SimsInput").addEventListener("change", pushSettingsChange);

function setProjectionMode(mode) {
  if (mode === "2d") {
    if (cameraPitch < 88) {
      last3DPitch = cameraPitch;
      last3DYaw = cameraYaw;
      yawChangedIn2D = false;
    }
    const target2DYaw = flipBoard ? 180 : 0;
    animateCameraTo({ yaw: target2DYaw, pitch: 90, panX: 0, panY: 0, zoom: DEFAULT_ZOOM });
  } else {
    const restoreYaw = yawChangedIn2D ? cameraYaw : last3DYaw;
    const restorePitch = last3DPitch < 85 ? last3DPitch : DEFAULT_PITCH;
    yawChangedIn2D = false;
    animateCameraTo({ yaw: restoreYaw, pitch: restorePitch, panX: 0, panY: 0, zoom: DEFAULT_ZOOM });
  }
}

document.getElementById("view3dBtn").addEventListener("click", () => setProjectionMode("3d"));
document.getElementById("view2dBtn").addEventListener("click", () => setProjectionMode("2d"));

const pitchSliderEl = document.getElementById("pitchSlider");
if (pitchSliderEl) {
  pitchSliderEl.addEventListener("input", (e) => {
    cancelCameraAnimation();
    cameraPitch = clamp(parseFloat(e.target.value) || DEFAULT_PITCH, MIN_PITCH, MAX_PITCH);
    if (cameraPitch < 88) {
      last3DPitch = cameraPitch;
      last3DYaw = cameraYaw;
      yawChangedIn2D = false;
    } else {
      yawChangedIn2D = true;
    }
    syncCameraUi();
    scheduleDraw();
  });
}

document.getElementById("viewpointSelect").addEventListener("change", (e) => {
  setViewpoint(parseInt(e.target.value, 10) || 0);
});

let holdRotateRaf = null;
let holdRotateTimer = null;
let holdRotateActive = false;

function stopContinuousRotate() {
  if (holdRotateTimer !== null) {
    clearTimeout(holdRotateTimer);
    holdRotateTimer = null;
  }
  if (holdRotateRaf !== null) {
    cancelAnimationFrame(holdRotateRaf);
    holdRotateRaf = null;
  }
  const wasSpinning = holdRotateActive;
  holdRotateActive = false;
  return wasSpinning;
}

function bindContinuousRotateButton(btnId, dir) {
  const btn = document.getElementById(btnId);
  if (!btn) return;
  let handledByPointer = false;

  btn.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    handledByPointer = true;
    stopAutoOrbit();
    stopContinuousRotate();
    cancelCameraAnimation();
    holdRotateTimer = setTimeout(() => {
      holdRotateTimer = null;
      holdRotateActive = true;
      let prevTime = performance.now();
      function spin(now) {
        if (!holdRotateActive) return;
        const dt = Math.min(0.05, (now - prevTime) / 1000);
        prevTime = now;
        cameraYaw = normalizeYaw(cameraYaw + dir * 80 * dt);
        if (viewMode === "2d") yawChangedIn2D = true;
        else last3DYaw = cameraYaw;
        syncCameraUi();
        drawBoard();
        holdRotateRaf = requestAnimationFrame(spin);
      }
      holdRotateRaf = requestAnimationFrame(spin);
    }, 160);
  });

  const finishPointer = () => {
    const wasSpinning = stopContinuousRotate();
    if (handledByPointer && !wasSpinning) {
      rotateView(dir);
    }
    handledByPointer = false;
  };

  btn.addEventListener("pointerup", finishPointer);
  btn.addEventListener("pointercancel", () => {
    stopContinuousRotate();
    handledByPointer = false;
  });
  btn.addEventListener("pointerleave", () => {
    if (holdRotateActive) stopContinuousRotate();
    if (holdRotateTimer !== null) {
      clearTimeout(holdRotateTimer);
      holdRotateTimer = null;
    }
    handledByPointer = false;
  });
  btn.addEventListener("click", (e) => {
    if (e.detail === 0) rotateView(dir);
  });
}

bindContinuousRotateButton("rotCcwBtn", -1);
bindContinuousRotateButton("rotCwBtn", 1);
const autoOrbitBtnEl = document.getElementById("autoOrbitBtn");
if (autoOrbitBtnEl) autoOrbitBtnEl.addEventListener("click", toggleAutoOrbit);
const recordVideoBtnEl = document.getElementById("recordVideoBtn");
if (recordVideoBtnEl) recordVideoBtnEl.addEventListener("click", toggleVideoRecording);
document.getElementById("flipBoardBtn").addEventListener("click", () => rotateView(4));

document.querySelectorAll(".compass-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const vp = parseInt(btn.dataset.vp, 10);
    setViewpoint(vp);
  });
});

let isScrubbing = false;

async function jumpToStart() {
  if (isBusy || isScrubbing || !appState) return;
  if (!isInAnalysisBranch() && appState.cursor <= 0) return;
  toggleAutoPlay(false);
  reviewHighlightBestMove = null;
  isScrubbing = true;
  try {
    appState = await apiPost("/api/jump", { cursor: 0 });
    autoSelectDefaultPiece();
    renderAll();
  } catch (err) {
    console.error(err);
  } finally {
    isScrubbing = false;
  }
}

async function jumpToEnd() {
  if (isBusy || isScrubbing || !appState) return;
  if (!isInAnalysisBranch() && appState.cursor >= appState.max_cursor) return;
  toggleAutoPlay(false);
  reviewHighlightBestMove = null;
  isScrubbing = true;
  try {
    appState = await apiPost("/api/jump", { cursor: appState.max_cursor });
    autoSelectDefaultPiece();
    renderAll();
    scheduleAiIfNeeded();
  } catch (err) {
    console.error(err);
  } finally {
    isScrubbing = false;
  }
}

async function stepTimelineBackward() {
  if (isBusy || isScrubbing || !appState) return;
  if (isInAnalysisBranch()) {
    const br = appState.branch;
    await selectAnalysisBranch(br.active_branch_id, br.branch_cursor - 1);
    return;
  }
  if (appState.cursor <= 0) return;
  toggleAutoPlay(false);
  reviewHighlightBestMove = null;
  isScrubbing = true;
  try {
    appState = await apiPost("/api/jump", { cursor: appState.cursor - 1 });
    autoSelectDefaultPiece();
    renderAll();
  } catch (err) {
    console.error(err);
  } finally {
    isScrubbing = false;
  }
}

async function stepTimelineForward() {
  if (isBusy || isScrubbing || !appState) return;
  toggleAutoPlay(false);
  reviewHighlightBestMove = null;
  if (isInAnalysisBranch()) {
    const br = appState.branch;
    if (br.branch_cursor < br.branch_max_cursor) {
      await selectAnalysisBranch(br.active_branch_id, br.branch_cursor + 1);
    }
    return;
  }
  if (appState.cursor < appState.max_cursor) {
    isScrubbing = true;
    try {
      appState = await apiPost("/api/jump", { cursor: appState.cursor + 1 });
      playChessMoveSound(appState.last_move);
      autoSelectDefaultPiece();
      renderAll();
      if (appState.cursor === appState.max_cursor) {
        scheduleAiIfNeeded();
      }
    } catch (err) {
      console.error(err);
    } finally {
      isScrubbing = false;
    }
  } else if (!appState.done && !isCurrentPlayerHuman() && !hasHumanPlayer() && !(appState.simulation_mode && appState.simulation_mode.active)) {
    triggerAiMove();
  }
}

async function runAnalyzeHint() {
  const matchDone = Boolean(appState && (appState.match_done || appState.done));
  if (isBusy || !appState || appState.done || (isFriendMode() && !matchDone)) return;
  try {
    setBusy(true);
    appState = await apiPost("/api/analyze", {});
  } catch (err) {
    alert(err.message);
  } finally {
    setBusy(false);
    renderAll();
  }
}

function toggleSoundMute() {
  soundEnabled = !soundEnabled;
  safeStorageSet(typeof localStorage !== "undefined" ? localStorage : null, "traversal_sound_enabled", soundEnabled ? "1" : "0");
  updateSoundButtonState();
  if (soundEnabled) {
    playChessMoveSound({ captured: false });
  }
}

function toggleFinishPathOverlay() {
  if (selectedPieceIdx === null) {
    const curPieces = appState ? appState.pieces[appState.current_player] : null;
    const firstAct = curPieces ? curPieces.find((p) => p.status === 0) : null;
    if (firstAct) {
      selectedPlayer = appState.current_player;
      selectedPieceIdx = firstAct.piece_idx;
    }
  }
  showPieceFinishPath = !showPieceFinishPath;
  renderSelectedPiecePanel();
  drawBoard();
}

// ---------------------------------------------------------------------------
// Centralized Global Keyboard Shortcut Dispatcher
// ---------------------------------------------------------------------------
function handleGlobalKeydown(e) {
  const target = e.target;
  const inInput =
    target &&
    (target.tagName === "INPUT" ||
      target.tagName === "SELECT" ||
      target.tagName === "TEXTAREA" ||
      target.isContentEditable);

  if (e.key === "Escape") {
    closeMobileDrawers();
    const goModal = document.getElementById("gameOverModal");
    if (goModal && goModal.classList.contains("open")) {
      closeGameOverModal();
      return;
    }
    const tcModal = document.getElementById("timeControlModal");
    if (tcModal && tcModal.classList.contains("open")) {
      closeTimeControlModal();
      return;
    }
    const scModal = document.getElementById("shortcutsModal");
    if (scModal && scModal.classList.contains("open")) {
      closeShortcutsModal();
      return;
    }
    const impModal = document.getElementById("importModal");
    if (impModal && impModal.classList.contains("open")) {
      impModal.classList.remove("open");
      return;
    }
    const eloModal = document.getElementById("eloModal");
    if (eloModal && eloModal.classList.contains("open")) {
      closeEloModal();
      return;
    }
    if (analyticsActive) {
      setAnalyticsMode(false);
    }
    return;
  }

  if (inInput || e.ctrlKey || e.metaKey || e.altKey) {
    return;
  }

  if (e.key === "?") {
    e.preventDefault();
    toggleShortcutsModal();
    return;
  }

  if (isAnyModalOpen()) {
    return;
  }

  const key = e.key;
  const lower = key.toLowerCase();

  if (key === "1") {
    setInteractionMode("select");
  } else if (key === "2") {
    setInteractionMode("rotate");
  } else if (key === "3") {
    setInteractionMode("pan");
  } else if (key === "ArrowLeft") {
    e.preventDefault();
    stepTimelineBackward();
  } else if (key === "ArrowRight") {
    e.preventDefault();
    stepTimelineForward();
  } else if (key === "Home") {
    e.preventDefault();
    jumpToStart();
  } else if (key === "End") {
    e.preventDefault();
    jumpToEnd();
  } else if (lower === "q" || key === "[") {
    rotateView(-1);
  } else if (lower === "e" || key === "]") {
    rotateView(1);
  } else if (lower === "o") {
    toggleAutoOrbit();
  } else if (lower === "c") {
    toggleVideoRecording();
  } else if (lower === "f") {
    rotateView(4);
  } else if (lower === "v") {
    setProjectionMode(viewMode === "3d" ? "2d" : "3d");
  } else if (lower === "t") {
    toggleHighContrastTerrain();
  } else if (lower === "r") {
    resetZoomPan();
  } else if (lower === "p") {
    e.preventDefault();
    toggleFinishPathOverlay();
  } else if (lower === "s") {
    e.preventDefault();
    toggleSimulationMode();
  } else if (lower === "a") {
    setAnalyticsMode(!analyticsActive);
  } else if (lower === "g") {
    setAnalyticsMode(false);
  } else if (lower === "h") {
    runAnalyzeHint();
  } else if (lower === "m") {
    toggleSoundMute();
  } else if (lower === "i") {
    toggleFpsCounter();
  } else if (lower === "k") {
    e.preventDefault();
    setShortcutHintsVisible(!showShortcutHints);
  }
}

window.addEventListener("keydown", handleGlobalKeydown);

// ---------------------------------------------------------------------------
// Simulation Mode Actions
// ---------------------------------------------------------------------------
async function toggleSimulationMode() {
  if (!appState || isBusy) return;
  const matchDone = Boolean(appState.match_done || appState.done);
  if (isFriendMode() && !matchDone) return;
  const sim = appState.simulation_mode;
  if (sim && sim.active) {
    if (confirm("Exit Simulation Mode and discard simulated moves? Click OK to discard, or Cancel to stay in simulation.")) {
      await exitSimulation(false);
    }
  } else {
    await startSimulation();
  }
}

async function startSimulation() {
  if (isBusy) return;
  try {
    setBusy(true);
    if (autoPlayTimer) {
      clearTimeout(autoPlayTimer);
      autoPlayTimer = null;
    }
    toggleAutoPlay(false);
    appState = await apiPost("/api/simulation/start");
    autoSelectDefaultPiece();
    renderAll();
  } catch (err) {
    alert("Failed to start simulation: " + err.message);
  } finally {
    setBusy(false);
  }
}

async function resetSimulation() {
  if (isBusy) return;
  try {
    setBusy(true);
    appState = await apiPost("/api/simulation/reset");
    autoSelectDefaultPiece();
    renderAll();
  } catch (err) {
    alert("Failed to reset simulation: " + err.message);
  } finally {
    setBusy(false);
  }
}

async function exitSimulation(commit = false) {
  if (isBusy) return;
  try {
    setBusy(true);
    appState = await apiPost("/api/simulation/exit", { commit });
    autoSelectDefaultPiece();
    renderAll();
  } catch (err) {
    alert("Failed to exit simulation: " + err.message);
  } finally {
    setBusy(false);
    scheduleAiIfNeeded();
  }
}

const simToggleBtn = document.getElementById("toggleSimulationBtn");
if (simToggleBtn) simToggleBtn.addEventListener("click", () => toggleSimulationMode());

const simStepAi = document.getElementById("simStepAiBtn");
if (simStepAi) simStepAi.addEventListener("click", () => triggerAiMove());

const simUndo = document.getElementById("simUndoBtn");
if (simUndo) simUndo.addEventListener("click", () => stepTimelineBackward());

const simReset = document.getElementById("simResetBtn");
if (simReset) simReset.addEventListener("click", () => resetSimulation());

const simCommit = document.getElementById("simCommitBtn");
if (simCommit) simCommit.addEventListener("click", () => exitSimulation(true));

const simExit = document.getElementById("simExitBtn");
if (simExit) simExit.addEventListener("click", () => exitSimulation(false));

document.getElementById("toggleArrowsBtn").addEventListener("click", () => {
  showAiArrows = !showAiArrows;
  document.getElementById("toggleArrowsBtn").classList.toggle("active-toggle", showAiArrows);
  drawBoard();
});

const highContrastBtn = document.getElementById("toggleHighContrastBtn");
if (highContrastBtn) {
  highContrastBtn.addEventListener("click", toggleHighContrastTerrain);
}

const soundBtn = document.getElementById("toggleSoundBtn");
if (soundBtn) {
  soundBtn.addEventListener("click", toggleSoundMute);
  updateSoundButtonState();
}

const fpsBtn = document.getElementById("toggleFpsBtn");
if (fpsBtn) {
  fpsBtn.addEventListener("click", toggleFpsCounter);
}

document.getElementById("elevScaleSlider").addEventListener("input", (e) => {
  elevScale = parseInt(e.target.value, 10) || 12;
  scheduleDraw();
});

document.getElementById("analyzeBtn").addEventListener("click", runAnalyzeHint);
document.getElementById("stepAiBtn").addEventListener("click", () => triggerAiMove());
document.getElementById("jumpStartBtn").addEventListener("click", jumpToStart);
document.getElementById("stepBackBtn").addEventListener("click", stepTimelineBackward);
document.getElementById("stepFwdBtn").addEventListener("click", stepTimelineForward);
document.getElementById("jumpEndBtn").addEventListener("click", jumpToEnd);
document.getElementById("autoPlayBtn").addEventListener("click", () => toggleAutoPlay());

window.addEventListener("resize", () => {
  if (!isMobileDrawerViewport()) {
    closeMobileDrawers();
    applyDesktopPanelLayout();
  } else {
    syncPanelToggleButtons();
  }
  invalidateCanvasSize();
  scheduleDraw();
});

// Shortcuts Controls
const toggleHintsBtn = document.getElementById("toggleShortcutsHintsBtn");
if (toggleHintsBtn) {
  toggleHintsBtn.addEventListener("click", () => setShortcutHintsVisible(!showShortcutHints));
}

const openShortcutsBtn = document.getElementById("openShortcutsModalBtn");
if (openShortcutsBtn) {
  openShortcutsBtn.addEventListener("click", openShortcutsModal);
}

const closeShortcutsBtn = document.getElementById("closeShortcutsModalBtn");
if (closeShortcutsBtn) {
  closeShortcutsBtn.addEventListener("click", closeShortcutsModal);
}

const shortcutsModalEl = document.getElementById("shortcutsModal");
if (shortcutsModalEl) {
  shortcutsModalEl.addEventListener("click", (e) => {
    if (e.target === shortcutsModalEl) closeShortcutsModal();
  });
}

const modalHintsToggle = document.getElementById("modalShortcutsHintsToggle");
if (modalHintsToggle) {
  modalHintsToggle.addEventListener("change", (e) => {
    setShortcutHintsVisible(e.target.checked);
  });
}

const canvasViewportEl = document.getElementById("canvasViewport");
if (canvasViewportEl && typeof ResizeObserver !== "undefined") {
  new ResizeObserver(() => {
    invalidateCanvasSize();
    drawBoard();
  }).observe(canvasViewportEl);
}

// ---------------------------------------------------------------------------
// Elo Arena & Leaderboard System Logic
// ---------------------------------------------------------------------------
function escapeHtml(str) {
  if (!str) return "";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

// ---------------------------------------------------------------------------
// Online Game Import Modal (traversalgame.com)
// ---------------------------------------------------------------------------
function initImportSystem() {
  const openBtn = document.getElementById("openImportModalBtn");
  const closeBtn = document.getElementById("closeImportModalBtn");
  const modal = document.getElementById("importModal");
  const urlInput = document.getElementById("importGameUrlInput");
  const cookieInput = document.getElementById("importCookieInput");
  const rawJsonInput = document.getElementById("importRawJsonInput");
  const fullGameBtn = document.getElementById("importFullGameBtn");
  const terrainOnlyBtn = document.getElementById("importTerrainOnlyBtn");
  const statusMsg = document.getElementById("importStatusMsg");
  const advDetails = document.getElementById("importAdvancedDetails");
  const curlBadge = document.getElementById("importCurlBadge");
  const cookieWarning = document.getElementById("importCookieWarning");

  const savedUrl = safeStorageGet(typeof localStorage !== "undefined" ? localStorage : null, "traversal_last_import_url");
  if (savedUrl && urlInput) urlInput.value = savedUrl;
  const savedCookie = safeStorageGet(typeof localStorage !== "undefined" ? localStorage : null, "traversal_import_cookie");
  if (savedCookie && cookieInput) cookieInput.value = savedCookie;

  function checkUrlInput() {
    const val = (urlInput ? urlInput.value : "").trim();
    if (curlBadge) {
      curlBadge.style.display = (val.startsWith("curl") || val.includes("curl 'http")) ? "inline-block" : "none";
    }
  }

  function checkCookieInput() {
    if (!cookieWarning || !cookieInput) return;
    const val = cookieInput.value.trim();
    if (val.length > 20 && val.length < 150 && !val.includes(".") && !val.includes("=")) {
      cookieWarning.style.display = "block";
      cookieWarning.innerHTML = "<strong>Notice:</strong> This token appears to be only a signature (~" + val.length + " chars). Full <code>traversal_session</code> tokens start with <code>eyJ...</code> (~320 chars). In <em>Storage &rarr; Cookies</em>, click <code>traversal_session</code> and copy the full value.";
    } else {
      cookieWarning.style.display = "none";
    }
  }

  if (urlInput) {
    urlInput.addEventListener("input", checkUrlInput);
    urlInput.addEventListener("paste", () => setTimeout(checkUrlInput, 20));
  }
  if (cookieInput) {
    cookieInput.addEventListener("input", checkCookieInput);
    cookieInput.addEventListener("paste", () => setTimeout(checkCookieInput, 20));
  }

  checkUrlInput();
  checkCookieInput();

  function openModal() {
    if (!modal) return;
    modal.classList.add("open");
    if (statusMsg) statusMsg.style.display = "none";
    checkUrlInput();
    checkCookieInput();
    setTimeout(() => urlInput && urlInput.focus(), 50);
  }

  function closeModal() {
    if (!modal) return;
    modal.classList.remove("open");
  }

  if (openBtn) openBtn.addEventListener("click", openModal);
  if (closeBtn) closeBtn.addEventListener("click", closeModal);
  if (modal) {
    modal.addEventListener("click", (e) => {
      if (e.target === modal) closeModal();
    });
  }

  async function runImport(mode) {
    const url = (urlInput.value || "").trim();
    const cookie = (cookieInput.value || "").trim();
    const rawJson = (rawJsonInput.value || "").trim();

    if (!url && !rawJson) {
      showStatus("Please enter a game URL, UUID, or paste game JSON.", "error");
      return;
    }

    if (url) safeStorageSet(typeof localStorage !== "undefined" ? localStorage : null, "traversal_last_import_url", url);
    if (cookie) safeStorageSet(typeof localStorage !== "undefined" ? localStorage : null, "traversal_import_cookie", cookie);

    showStatus("Fetching and importing online game...", "info");
    fullGameBtn.disabled = true;
    terrainOnlyBtn.disabled = true;

    try {
      const payload = {
        game_url_or_id: url,
        mode: mode,
        cookie: cookie || null,
        raw_json: rawJson || null,
      };
      appState = await apiPost("/api/import_online_game", payload);
      toggleAutoPlay(false);
      autoSelectDefaultPiece();
      renderAll();

      const info = appState.import_info || {};
      const msg = info.message || `Successfully imported ${mode === "full" ? "full match" : "terrain"}.`;
      showStatus(msg, "success");

      setTimeout(() => {
        closeModal();
      }, 900);
    } catch (err) {
      const errMsg = err.message || "Import failed";
      showStatus(errMsg, "error");
      if (errMsg.includes("requires login") || errMsg.includes("Authentication")) {
        if (advDetails) advDetails.open = true;
      }
    } finally {
      fullGameBtn.disabled = false;
      terrainOnlyBtn.disabled = false;
    }
  }

  function showStatus(text, type) {
    if (!statusMsg) return;
    statusMsg.style.display = "block";
    statusMsg.className = "status-msg " + (
      type === "error" ? "status-msg-error" :
      type === "success" ? "status-msg-success" : "status-msg-info"
    );
    statusMsg.innerHTML = escapeHtml(text).replace(/\n/g, "<br>");
  }

  if (fullGameBtn) fullGameBtn.addEventListener("click", () => runImport("full"));
  if (terrainOnlyBtn) terrainOnlyBtn.addEventListener("click", () => runImport("terrain_only"));
}

let tournamentPollTimer = null;

function initEloSystem() {
  const openBtn = document.getElementById("openLeaderboardBtn");
  const closeBtn = document.getElementById("closeEloModalBtn");
  const modal = document.getElementById("eloModal");

  if (openBtn) openBtn.addEventListener("click", openEloModal);
  if (closeBtn) closeBtn.addEventListener("click", closeEloModal);
  if (modal) {
    modal.addEventListener("click", (e) => {
      if (e.target === modal) closeEloModal();
    });
  }

  document.querySelectorAll(".modal-tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".modal-tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => (p.style.display = "none"));
      btn.classList.add("active");
      const tabId = btn.getAttribute("data-tab");
      const panel = document.getElementById(tabId);
      if (panel) panel.style.display = "block";

      if (tabId === "tabLeaderboard") loadLeaderboard();
      else if (tabId === "tabMatches") loadMatchHistory();
      else if (tabId === "tabTournament") populateTournamentCheckpoints();
    });
  });

  const saveBtn = document.getElementById("savePlayerNameBtn");
  if (saveBtn) saveBtn.addEventListener("click", saveHumanPlayerName);

  const nameInput = document.getElementById("humanPlayerNameInput");
  if (nameInput) {
    nameInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") saveHumanPlayerName();
    });
  }

  const refreshBtn = document.getElementById("refreshLeaderboardBtn");
  if (refreshBtn) refreshBtn.addEventListener("click", loadLeaderboard);

  const resetBtn = document.getElementById("resetRatingsBtn");
  if (resetBtn) resetBtn.addEventListener("click", resetAllRatings);

  const startTournBtn = document.getElementById("startTournamentBtn");
  if (startTournBtn) startTournBtn.addEventListener("click", startTournament);

  const selectAllBtn = document.getElementById("tournSelectAllBtn");
  if (selectAllBtn) {
    selectAllBtn.addEventListener("click", () => {
      const targetId = document.getElementById("tournTargetSelect")?.value || "";
      document.querySelectorAll("#tournCheckpointsList input[type='checkbox']").forEach((cb) => {
        if (cb.value !== targetId) cb.checked = true;
      });
      updateTournamentEstimate();
    });
  }
  const selectNoneBtn = document.getElementById("tournSelectNoneBtn");
  if (selectNoneBtn) {
    selectNoneBtn.addEventListener("click", () => {
      document.querySelectorAll("#tournCheckpointsList input[type='checkbox']").forEach((cb) => (cb.checked = false));
      updateTournamentEstimate();
    });
  }
  const pairsSelect = document.getElementById("tournPairsSelect");
  if (pairsSelect) {
    pairsSelect.addEventListener("change", () => {
      const customInp = document.getElementById("tournCustomPairsInput");
      if (customInp) {
        customInp.style.display = pairsSelect.value === "custom" ? "inline-block" : "none";
      }
      updateTournamentEstimate();
    });
  }
  const customPairsInp = document.getElementById("tournCustomPairsInput");
  if (customPairsInp) {
    customPairsInp.addEventListener("input", updateTournamentEstimate);
  }
  const targetSelect = document.getElementById("tournTargetSelect");
  if (targetSelect) {
    targetSelect.addEventListener("change", onTournamentTargetChange);
  }
}

function openEloModal() {
  const modal = document.getElementById("eloModal");
  if (!modal) return;
  modal.classList.add("open");
  const nameInput = document.getElementById("humanPlayerNameInput");
  if (nameInput && appState && appState.elo) {
    nameInput.value = appState.elo.human_player_name || "Guillaume";
  }
  loadLeaderboard();
  populateTournamentCheckpoints();
  checkTournamentStatus();
}

function closeEloModal() {
  const modal = document.getElementById("eloModal");
  if (modal) modal.classList.remove("open");
}

async function saveHumanPlayerName() {
  const nameInput = document.getElementById("humanPlayerNameInput");
  if (!nameInput) return;
  const newName = nameInput.value.trim() || "Guillaume";
  nameInput.value = newName;
  safeStorageSet(typeof localStorage !== "undefined" ? localStorage : null, "traversal_player_name", newName);

  try {
    appState = await apiPost("/api/elo/player_name", { name: newName });
    populateAgentDropdowns();
    syncControlsFromState();
    renderAll();
    loadLeaderboard();
  } catch (err) {
    alert("Failed to update player name: " + err.message);
  }
}

async function loadLeaderboard() {
  const tbody = document.getElementById("eloLeaderboardBody");
  if (!tbody) return;

  try {
    const res = await fetch("/api/elo/leaderboard");
    const data = await res.json();
    const lb = data.leaderboard || [];

    tbody.innerHTML = "";
    if (lb.length === 0) {
      tbody.innerHTML = '<tr><td colspan="8" class="muted-hint" style="text-align:center; padding:20px;">No players found.</td></tr>';
      return;
    }

    const curUserName = (appState && appState.elo && appState.elo.human_player_name) || "Guillaume";
    let userFound = null;

    for (const p of lb) {
      const isUser = p.id === curUserName || (p.kind === "human" && p.name === curUserName);
      if (isUser) userFound = p;

      const rankBadge = `#${p.rank}`;
      const rankClass = p.rank <= 3 ? "rank-top" : "";

      let kindBadge = "Human";
      if (p.kind === "alphazero") kindBadge = "AlphaZero";
      else if (p.kind === "heuristic") kindBadge = "Heuristic";

      let eloClass = "elo-pill-mid";
      if (p.rating >= 1650) eloClass = "elo-pill-high";
      else if (p.rating >= 1550) eloClass = "elo-pill-gold";
      else if (p.rating < 1450) eloClass = "elo-pill-low";

      const winPct = p.games_played > 0 ? `${(p.win_rate * 100).toFixed(1)}%` : "-";

      const tr = document.createElement("tr");
      if (isUser) tr.className = "user-row";

      tr.innerHTML = `
        <td class="${rankClass}" style="font-weight:700;">${rankBadge}</td>
        <td>
          <strong>${escapeHtml(p.name)}</strong>
          ${isUser ? '<span class="you-tag">YOU</span>' : ""}
        </td>
        <td><span class="kind-tag">${kindBadge}</span></td>
        <td><span class="elo-pill ${eloClass}">${p.rating.toFixed(1)}</span></td>
        <td class="muted-hint">${p.peak_rating.toFixed(1)}</td>
        <td>${p.wins} - ${p.draws} - ${p.losses}</td>
        <td>${winPct}</td>
        <td>${p.games_played}</td>
      `;
      tbody.appendChild(tr);
    }

    if (userFound) {
      document.getElementById("modalUserElo").textContent = userFound.rating.toFixed(1);
      document.getElementById("modalUserPeak").textContent = userFound.peak_rating.toFixed(1);
      document.getElementById("modalUserRecord").textContent = `${userFound.wins} - ${userFound.draws} - ${userFound.losses} (${userFound.win_rate > 0 ? (userFound.win_rate * 100).toFixed(0) + "%" : "0%"})`;
      const hdrBadge = document.getElementById("headerEloBadge");
      if (hdrBadge) hdrBadge.textContent = `${Math.round(userFound.rating)}`;
    }
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="8" style="color:var(--danger); text-align:center; padding:16px;">Failed to load leaderboard: ${escapeHtml(err.message)}</td></tr>`;
  }
}

async function loadMatchHistory() {
  const container = document.getElementById("matchesContainer");
  if (!container) return;

  try {
    const res = await fetch("/api/elo/matches");
    const data = await res.json();
    const matches = data.matches || [];

    container.innerHTML = "";
    if (matches.length === 0) {
      container.innerHTML = '<div class="muted-hint" style="text-align:center; padding:30px;">No matches recorded yet. Play a game against an AlphaZero model or Heuristic agent to see history here.</div>';
      return;
    }

    for (const m of matches) {
      const div = document.createElement("div");
      div.className = "match-card";

      const d1Sign = m.p1_delta >= 0 ? `+${m.p1_delta.toFixed(1)}` : `${m.p1_delta.toFixed(1)}`;
      const d2Sign = m.p2_delta >= 0 ? `+${m.p2_delta.toFixed(1)}` : `${m.p2_delta.toFixed(1)}`;
      const d1Class = m.p1_delta > 0 ? "delta-badge-pos" : (m.p1_delta < 0 ? "delta-badge-neg" : "delta-badge-zero");
      const d2Class = m.p2_delta > 0 ? "delta-badge-pos" : (m.p2_delta < 0 ? "delta-badge-neg" : "delta-badge-zero");

      let winBadge = '<span style="color:var(--accent-gold); font-weight:700;">Draw</span>';
      if (m.winner === 0) {
        winBadge = `<span style="color:var(--p1-color); font-weight:700;">${escapeHtml(m.player1_name || m.player1_id)} Won</span>`;
      } else if (m.winner === 1) {
        winBadge = `<span style="color:var(--p2-color); font-weight:700;">${escapeHtml(m.player2_name || m.player2_id)} Won</span>`;
      }

      const dateStr = m.timestamp ? new Date(m.timestamp).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }) : "";

      div.innerHTML = `
        <div style="flex:1;">
          <div style="display:flex; align-items:center; gap:8px; margin-bottom:4px; flex-wrap:wrap;">
            <span class="muted-hint" style="font-size:11px;">${dateStr}</span>
            <span>${winBadge}</span>
            <span class="badge tabular">${m.ply_count} plies</span>
            <span class="muted-hint" style="font-size:11px;">${escapeHtml(m.termination_reason || "")}</span>
          </div>
          <div style="display:flex; align-items:center; gap:14px; flex-wrap:wrap;">
            <div>
              <span style="color:var(--p1-color); font-weight:700;">P1:</span> ${escapeHtml(m.player1_name || m.player1_id)}
              <span class="${d1Class}" style="margin-left:4px;">(${d1Sign} → ${m.p1_rating_after.toFixed(1)})</span>
            </div>
            <div class="muted-hint">vs</div>
            <div>
              <span style="color:var(--p2-color); font-weight:700;">P2:</span> ${escapeHtml(m.player2_name || m.player2_id)}
              <span class="${d2Class}" style="margin-left:4px;">(${d2Sign} → ${m.p2_rating_after.toFixed(1)})</span>
            </div>
          </div>
        </div>
        <div class="tabular" style="text-align:right; font-weight:700; font-size:13px;">
          ${m.scores ? m.scores[0] + " - " + m.scores[1] : ""}
        </div>
      `;
      container.appendChild(div);
    }
  } catch (err) {
    container.innerHTML = `<div style="color:var(--danger); text-align:center; padding:16px;">Failed to load match history: ${escapeHtml(err.message)}</div>`;
  }
}

function getEffectivePairs() {
  const sel = document.getElementById("tournPairsSelect");
  if (!sel) return 1;
  if (sel.value === "custom") {
    const val = parseInt(document.getElementById("tournCustomPairsInput")?.value, 10);
    return isNaN(val) || val < 1 ? 1 : val;
  }
  return parseInt(sel.value, 10) || 1;
}

function populateTournamentCheckpoints() {
  const container = document.getElementById("tournCheckpointsList");
  const targetSelect = document.getElementById("tournTargetSelect");
  if (!container || !appState || !appState.available_agents) return;

  const models = appState.available_agents.filter((ag) => {
    if (!ag || ag.id === "human") return false;
    if (ag.kind === "heuristic") return true;
    const baseId = (ag.base_id || ag.id.split(":")[0] || "").toLowerCase();
    const filename = baseId.split("/").pop();
    return filename === "best.pt";
  });

  if (targetSelect) {
    const prevTarget = targetSelect.value;
    targetSelect.innerHTML = '<option value="">Round-Robin (All selected models play each other)</option>';
    for (const m of models) {
      const opt = document.createElement("option");
      opt.value = m.id;
      const gp = m.games_played !== undefined ? `${m.games_played} games` : "";
      opt.textContent = `${m.label}${gp ? " — [" + gp + "]" : ""}`;
      targetSelect.appendChild(opt);
    }
    if (prevTarget && Array.from(targetSelect.options).some((o) => o.value === prevTarget)) {
      targetSelect.value = prevTarget;
    }
  }

  renderTournamentCheckpointsList(models);
  updateTournamentModeUI();
}

function renderTournamentCheckpointsList(models) {
  const container = document.getElementById("tournCheckpointsList");
  if (!container) return;

  if (!models && appState && appState.available_agents) {
    models = appState.available_agents.filter((ag) => {
      if (!ag || ag.id === "human") return false;
      if (ag.kind === "heuristic") return true;
      const baseId = (ag.base_id || ag.id.split(":")[0] || "").toLowerCase();
      const filename = baseId.split("/").pop();
      return filename === "best.pt";
    });
  }
  if (!models) return;

  const targetId = document.getElementById("tournTargetSelect")?.value || "";

  const prevChecked = new Set();
  document.querySelectorAll("#tournCheckpointsList input[type='checkbox']").forEach((cb) => {
    if (cb.checked) prevChecked.add(cb.value);
  });
  const hasPriorState = prevChecked.size > 0;

  container.innerHTML = "";

  for (const m of models) {
    const isTarget = Boolean(targetId && m.id === targetId);

    const label = document.createElement("label");
    label.className = "tourn-row" + (isTarget ? " tourn-row-target" : "");

    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.value = m.id;

    if (isTarget) {
      cb.checked = false;
      cb.disabled = true;
      cb.style.opacity = "0.4";
    } else if (hasPriorState) {
      cb.checked = prevChecked.has(m.id);
    } else {
      cb.checked = (m.id.includes("best.pt") && m.variant === "standard") || m.id === "heuristic:standard";
    }
    cb.addEventListener("change", updateTournamentEstimate);

    label.appendChild(cb);

    const nameSpan = document.createElement("span");
    nameSpan.style.flex = "1";
    if (isTarget) {
      nameSpan.innerHTML = `<strong style="color:var(--p1-color);">[TARGET]</strong> ${escapeHtml(m.label)}`;
    } else {
      nameSpan.textContent = m.label;
    }
    label.appendChild(nameSpan);

    if (m.games_played !== undefined) {
      const gamesBadge = document.createElement("span");
      gamesBadge.className = "tourn-games-tag";
      gamesBadge.textContent = `${m.games_played} games`;
      label.appendChild(gamesBadge);
    }

    container.appendChild(label);
  }
  updateTournamentEstimate();
}

function onTournamentTargetChange() {
  renderTournamentCheckpointsList();
  updateTournamentModeUI();
}

function updateTournamentModeUI() {
  const targetSel = document.getElementById("tournTargetSelect");
  const targetId = targetSel ? targetSel.value : "";
  const badge = document.getElementById("tournModeBadge");
  const label = document.getElementById("tournListLabel");
  const btn = document.getElementById("startTournamentBtn");
  const hint = document.getElementById("tournTargetHint");

  if (targetId) {
    if (badge) {
      badge.textContent = "Gauntlet Mode (1 vs Pool)";
      badge.classList.add("gauntlet");
    }
    if (label) label.textContent = "Select Opponents for Target Model to Face:";
    if (btn && !btn.disabled) btn.textContent = "Start Gauntlet";
    if (hint) hint.innerHTML = "Matches are <strong>100% focused</strong> between the target and checked opponents. Opponents do not play each other.";
  } else {
    if (badge) {
      badge.textContent = "Round-Robin Mode";
      badge.classList.remove("gauntlet");
    }
    if (label) label.textContent = "Select Models to Include (Best Only):";
    if (btn && !btn.disabled) btn.textContent = "Start Tournament";
    if (hint) hint.innerHTML = "Choose a specific model to direct 100% of matches to it against the selected opponents below.";
  }
  updateTournamentEstimate();
}

function updateTournamentEstimate() {
  const estimSpan = document.getElementById("tournTotalEstim");
  if (!estimSpan) return;
  const targetSel = document.getElementById("tournTargetSelect");
  const targetId = targetSel ? targetSel.value : "";
  const pairs = getEffectivePairs();

  const checkboxes = document.querySelectorAll("#tournCheckpointsList input[type='checkbox']:checked");
  const selected = Array.from(checkboxes).map((c) => c.value);

  if (targetId) {
    const opponents = selected.filter((id) => id !== targetId);
    const m = opponents.length;
    if (m === 0) {
      estimSpan.textContent = "Select at least 1 opponent for target to face";
      estimSpan.style.color = "var(--text-muted)";
    } else {
      const totalGames = m * pairs * 2;
      estimSpan.textContent = `Target vs ${m} Opponents · ${pairs} pair${pairs > 1 ? "s" : ""} (${totalGames} total games)`;
      estimSpan.style.color = "var(--accent-green)";
    }
  } else {
    const n = selected.length;
    if (n < 2) {
      estimSpan.textContent = `${n} model${n === 1 ? "" : "s"} selected (min. 2 required)`;
      estimSpan.style.color = "var(--text-muted)";
    } else {
      const totalGames = (n * (n - 1) / 2) * pairs * 2;
      estimSpan.textContent = `${n} models · ${pairs} pair${pairs > 1 ? "s" : ""} (${totalGames} total games)`;
      estimSpan.style.color = "var(--accent-gold)";
    }
  }
}

async function startTournament() {
  const targetSel = document.getElementById("tournTargetSelect");
  const targetId = targetSel ? targetSel.value : "";
  const checkboxes = document.querySelectorAll("#tournCheckpointsList input[type='checkbox']:checked");
  let selected = Array.from(checkboxes).map((c) => c.value);

  if (targetId) {
    selected = selected.filter((id) => id !== targetId);
    if (selected.length === 0) {
      alert("Please select at least 1 opponent for the target model to face.");
      return;
    }
    selected.unshift(targetId);
  } else {
    if (selected.length < 2) {
      alert("Please select at least 2 models/agents for the tournament.");
      return;
    }
  }

  const pairs = getEffectivePairs();
  const terrainMode = document.getElementById("tournTerrainSelect")?.value || "random";

  const btn = document.getElementById("startTournamentBtn");
  btn.disabled = true;
  btn.textContent = "Starting...";

  try {
    const res = await apiPost("/api/elo/tournament", {
      checkpoints: selected,
      pairs: pairs,
      terrain_mode: terrainMode,
      target_agent: targetId || null,
    });

    if (res.error) {
      alert("Tournament error: " + res.error);
      btn.disabled = false;
      btn.textContent = targetId ? "Start Gauntlet" : "Start Tournament";
      return;
    }

    checkTournamentStatus();
  } catch (err) {
    alert("Failed to start tournament: " + err.message);
    btn.disabled = false;
    btn.textContent = targetId ? "Start Gauntlet" : "Start Tournament";
  }
}

async function checkTournamentStatus() {
  const pBox = document.getElementById("tournProgressBox");
  const btn = document.getElementById("startTournamentBtn");
  const targetSel = document.getElementById("tournTargetSelect");
  const targetId = targetSel ? targetSel.value : "";
  if (!pBox) return;

  try {
    const res = await fetch("/api/elo/tournament/status");
    const data = await res.json();
    const t = data.tournament || {};

    if (t.running) {
      pBox.style.display = "block";
      if (btn) {
        btn.disabled = true;
        btn.textContent = t.target_agent ? "Gauntlet Running..." : "Tournament Running...";
      }
      const pct = t.total > 0 ? Math.round((t.progress / t.total) * 100) : 0;
      document.getElementById("tournProgressBar").style.width = `${pct}%`;
      document.getElementById("tournProgressText").textContent = `${t.progress} / ${t.total} Games (${pct}%)`;
      document.getElementById("tournCurrentMatchup").textContent = t.current || "Playing matchup...";
      document.getElementById("tournLastResult").textContent = t.last_result ? `Recent: ${t.last_result}` : "";

      if (!tournamentPollTimer) {
        tournamentPollTimer = setTimeout(() => {
          tournamentPollTimer = null;
          checkTournamentStatus();
        }, 1000);
      }
    } else {
      if (btn) {
        btn.disabled = false;
        btn.textContent = targetId ? "Start Gauntlet" : "Start Tournament";
      }
      if (t.progress > 0 && t.progress === t.total) {
        pBox.style.display = "block";
        document.getElementById("tournProgressBar").style.width = "100%";
        document.getElementById("tournProgressText").textContent = `Complete (${t.total}/${t.total})`;
        document.getElementById("tournCurrentMatchup").textContent = "Tournament Finished";
        document.getElementById("tournLastResult").textContent = "Standings updated.";
        loadLeaderboard();
      } else {
        pBox.style.display = "none";
      }
    }
  } catch (_) {}
}

async function resetAllRatings() {
  if (!confirm("Are you sure you want to reset all Elo ratings back to default 1500? This cannot be undone.")) {
    return;
  }
  try {
    await apiPost("/api/elo/reset", {});
    loadLeaderboard();
    loadMatchHistory();
    renderAll();
    alert("All Elo ratings have been reset to 1500.0.");
  } catch (err) {
    alert("Failed to reset ratings: " + err.message);
  }
}

// ---------------------------------------------------------------------------
// Neural Network & Board Analytics System Logic
// ---------------------------------------------------------------------------
let analyticsActive = false;
let analyticsData = null;
let analyticsLayer = "val_Sentinel";
let showAnalyticsPieces = true;
let showAnalyticsValues = true;
let analyticsLoading = false;

const ANALYTICS_LAYER_META = {
  terrain: {
    title: "Terrain Elevation h(r, c)",
    desc: "Base integer terrain height (0 to 6). Orthogonal step cost is |Δh| + 1. High ground gives +1 downhill combat bonus.",
    type: "terrain",
    format: (v) => `${v}`,
  },
  my_dist: {
    title: "P1 Unblocked Dijkstra Cost to Row 9",
    desc: "Minimum movement points required to step off Row 9 across empty terrain. Lower cost is closer to victory.",
    type: "dist",
    format: (v) => `${v.toFixed(0)}`,
  },
  opp_dist: {
    title: "P2 Unblocked Dijkstra Cost to Row 0",
    desc: "Opponent's empty-board Dijkstra cost to Row 0. Lower indicates opponent territorial pressure.",
    type: "dist",
    format: (v) => `${v.toFixed(0)}`,
  },
  topo_adv: {
    title: "Topological Advantage (P2 Dijkstra - P1 Dijkstra)",
    desc: "Spatial distance differential. Positive values (green) favor Player 1; negative values (blue) favor Player 2.",
    type: "bipolar",
    format: (v) => `${v > 0 ? "+" : ""}${v.toFixed(0)}`,
  },
  static_l2_norm: {
    title: "Static Stem Feature L2 Norm (32 latent channels)",
    desc: "Activation magnitude across the 32 static convolutional feature maps. Highlights ridges, choke points, and highways.",
    type: "sequential",
    format: (v) => v.toFixed(1),
  },
  static_pc1: {
    title: "Static Stem Principal Component 1 (PC1)",
    desc: "First principal component of the 32 static feature channels across all tiles. Captures the primary learned terrain topology.",
    type: "bipolar",
    format: (v) => `${v > 0 ? "+" : ""}${v.toFixed(2)}`,
  },
  val_Sentinel: {
    title: "Sentinel Positional Value V(s) ∈ [-1, +1]",
    desc: "Model value head expectation if a Sentinel occupies this square. Surges toward +0.98 near Row 9 due to Sentinel Instant Win.",
    type: "value",
    format: (v) => `${v > 0 ? "+" : ""}${v.toFixed(2)}`,
  },
  val_Vanguard: {
    title: "Vanguard Positional Value V(s) ∈ [-1, +1]",
    desc: "Model value head expectation with Vanguard on this square. Reflects forward progression and attack threat potential.",
    type: "value",
    format: (v) => `${v > 0 ? "+" : ""}${v.toFixed(2)}`,
  },
  val_Explorer: {
    title: "Explorer Positional Value V(s) ∈ [-1, +1]",
    desc: "Model value head expectation with Explorer on this square.",
    type: "value",
    format: (v) => `${v > 0 ? "+" : ""}${v.toFixed(2)}`,
  },
  policy_priors: {
    title: "Move 1 Policy Landing Prior P(move)",
    desc: "Sum of probabilities across all active pieces of moving to this tile on this turn.",
    type: "policy",
    format: (v) => (v > 0.0005 ? `${(v * 100).toFixed(0)}%` : "."),
  },
};

function getAnalyticsValue(r, c, layer) {
  if (!analyticsData) return null;
  if (layer === "terrain") return analyticsData.terrain[r][c];
  if (layer === "my_dist") return analyticsData.my_dist[r][c];
  if (layer === "opp_dist") return analyticsData.opp_dist[r][c];
  if (layer === "topo_adv") return analyticsData.topo_adv[r][c];
  if (layer === "static_l2_norm") return analyticsData.static_l2_norm[r][c];
  if (layer === "static_pc1") return analyticsData.static_pc1[r][c];
  if (layer === "policy_priors") return analyticsData.policy_priors[r][c];
  if (layer.startsWith("val_")) {
    const piece = layer.replace("val_", "");
    if (analyticsData.value_maps && analyticsData.value_maps[piece]) {
      return analyticsData.value_maps[piece][r][c];
    }
  }
  return null;
}

function getAnalyticsMinMax(layer) {
  if (!analyticsData) return { min: 0, max: 1 };
  let min = Infinity, max = -Infinity;
  for (let r = 0; r < 10; r++) {
    for (let c = 0; c < 10; c++) {
      const v = getAnalyticsValue(r, c, layer);
      if (v !== null && v !== undefined) {
        if (v < min) min = v;
        if (v > max) max = v;
      }
    }
  }
  if (!isFinite(min)) min = 0;
  if (!isFinite(max)) max = 1;
  return { min, max };
}

function getAnalyticsColor(val, min, max, type) {
  if (type === "policy") {
    if (val < 0.0005) return "rgb(38, 44, 58)";
    const frac = Math.max(0, Math.min(1, val / 0.22));
    const r = Math.round(38 + (217 - 38) * frac);
    const g = Math.round(44 + (62 - 44) * frac);
    const b = Math.round(58 + (82 - 58) * frac);
    return `rgb(${r}, ${g}, ${b})`;
  }

  if (type === "value") {
    if (val >= 0) {
      const frac = Math.max(0, Math.min(1, val));
      const r = Math.round(44 + (22 - 44) * frac);
      const g = Math.round(52 + (148 - 52) * frac);
      const b = Math.round(64 + (104 - 64) * frac);
      return `rgb(${r}, ${g}, ${b})`;
    } else {
      const frac = Math.max(0, Math.min(1, -val));
      const r = Math.round(44 + (205 - 44) * frac);
      const g = Math.round(52 + (58 - 52) * frac);
      const b = Math.round(64 + (58 - 64) * frac);
      return `rgb(${r}, ${g}, ${b})`;
    }
  }

  if (type === "bipolar") {
    const absMax = Math.max(Math.abs(min), Math.abs(max)) || 1;
    if (val >= 0) {
      const frac = Math.max(0, Math.min(1, val / absMax));
      const r = Math.round(44 + (22 - 44) * frac);
      const g = Math.round(52 + (148 - 52) * frac);
      const b = Math.round(64 + (104 - 64) * frac);
      return `rgb(${r}, ${g}, ${b})`;
    } else {
      const frac = Math.max(0, Math.min(1, -val / absMax));
      const r = Math.round(44 + (44 - 44) * frac);
      const g = Math.round(52 + (116 - 52) * frac);
      const b = Math.round(64 + (196 - 64) * frac);
      return `rgb(${r}, ${g}, ${b})`;
    }
  }

  if (type === "dist") {
    const frac = max === min ? 0.5 : (val - min) / (max - min);
    const r = Math.round(24 + (1 - frac) * 32);
    const g = Math.round(46 + (1 - frac) * 140);
    const b = Math.round(80 + frac * 115);
    return `rgb(${r}, ${g}, ${b})`;
  }

  const frac = max === min ? 0.5 : Math.max(0, Math.min(1, (val - min) / (max - min)));
  const r = Math.round(38 + frac * 185);
  const g = Math.round(56 + frac * 145);
  const b = Math.round(76 + (1 - frac) * 90);
  return `rgb(${r}, ${g}, ${b})`;
}

function updateAnalyticsRibbon() {
  if (!analyticsData) return;
  const meta = ANALYTICS_LAYER_META[analyticsLayer];
  const mm = getAnalyticsMinMax(analyticsLayer);

  const minEl = document.getElementById("legendMinLabel");
  const maxEl = document.getElementById("legendMaxLabel");
  if (minEl) minEl.textContent = `Min: ${meta.format(mm.min)}`;
  if (maxEl) maxEl.textContent = `Max: ${meta.format(mm.max)}`;

  const legGrad = document.getElementById("legendGradientBar");
  if (legGrad) {
    if (meta.type === "value") {
      legGrad.style.background = "linear-gradient(to right, rgb(205, 58, 58), rgb(44, 52, 64), rgb(22, 148, 104))";
    } else if (meta.type === "bipolar") {
      legGrad.style.background = "linear-gradient(to right, rgb(44, 116, 196), rgb(44, 52, 64), rgb(22, 148, 104))";
    } else if (meta.type === "dist") {
      legGrad.style.background = "linear-gradient(to right, rgb(56, 186, 80), rgb(24, 46, 195))";
    } else if (meta.type === "policy") {
      legGrad.style.background = "linear-gradient(to right, rgb(38, 44, 58), rgb(217, 62, 82))";
    } else {
      legGrad.style.background = "linear-gradient(to right, rgb(38, 56, 166), rgb(223, 201, 76))";
    }
  }

  const infoEl = document.getElementById("analyticsLayerInfoText");
  if (infoEl) {
    infoEl.innerHTML = `<strong style="color:var(--accent-green);">${escapeHtml(meta.title)}:</strong> ${escapeHtml(meta.desc)}`;
  }

  const ckptSel = document.getElementById("analyticsModelSelect");
  if (ckptSel && analyticsData.available_checkpoints) {
    if (ckptSel.children.length === 0) {
      analyticsData.available_checkpoints.forEach((pt) => {
        const opt = document.createElement("option");
        opt.value = pt;
        opt.textContent = pt;
        if (pt === analyticsData.checkpoint) opt.selected = true;
        ckptSel.appendChild(opt);
      });
    }
  }
}

function isAnalyticsStale() {
  if (!analyticsData || !appState) return true;
  if (analyticsData.cursor !== appState.cursor) return true;
  if (analyticsData.ply_count !== appState.ply_count) return true;
  if (!analyticsData.terrain || !appState.terrain) return true;
  for (let r = 0; r < 10; r++) {
    for (let c = 0; c < 10; c++) {
      if (analyticsData.terrain[r][c] !== appState.terrain[r][c]) return true;
    }
  }
  return false;
}

async function setAnalyticsMode(active) {
  if (active && isFriendMode() && !appState.done) return;
  analyticsActive = !!active;
  updateHighContrastUi();
  const gameBtn = document.getElementById("viewModeGameBtn");
  const analBtn = document.getElementById("viewModeAnalyticsBtn");
  const ribbon = document.getElementById("analyticsRibbon");

  if (analyticsActive) {
    if (gameBtn) gameBtn.classList.remove("active-toggle");
    if (analBtn) analBtn.classList.add("active-toggle");
    if (ribbon) ribbon.style.display = "flex";

    if (isAnalyticsStale()) {
      await fetchAnalytics();
    } else {
      updateAnalyticsRibbon();
      drawBoard();
      renderHoverInspector();
    }
  } else {
    if (analBtn) analBtn.classList.remove("active-toggle");
    if (gameBtn) gameBtn.classList.add("active-toggle");
    if (ribbon) ribbon.style.display = "none";

    drawBoard();
    renderHoverInspector();
  }
}

async function fetchAnalytics(ckpt) {
  if (analyticsLoading) return;
  analyticsLoading = true;
  const refBtn = document.getElementById("refresh3dAnalyticsBtn");
  const refLabel = refBtn ? refBtn.querySelector(".btn-label") : null;
  if (refLabel) refLabel.textContent = "Loading...";
  else if (refBtn) refBtn.textContent = "Loading...";

  try {
    const payload = ckpt ? { checkpoint: ckpt } : {};
    const data = await apiPost("/api/analytics", payload);
    analyticsData = data;

    updateAnalyticsRibbon();
    drawBoard();
    renderHoverInspector();
  } catch (err) {
    console.error("Failed to load analytics:", err);
    alert("Failed to compute board analytics: " + err.message);
  } finally {
    analyticsLoading = false;
    if (refLabel) refLabel.textContent = "Refresh";
    else if (refBtn) refBtn.textContent = "Refresh";
  }
}

function initAnalyticsSystem() {
  const gameBtn = document.getElementById("viewModeGameBtn");
  const analBtn = document.getElementById("viewModeAnalyticsBtn");

  if (gameBtn) gameBtn.addEventListener("click", () => setAnalyticsMode(false));
  if (analBtn) analBtn.addEventListener("click", () => setAnalyticsMode(true));

  const ckptSel = document.getElementById("analyticsModelSelect");
  if (ckptSel) {
    ckptSel.addEventListener("change", (e) => {
      fetchAnalytics(e.target.value);
    });
  }

  const refBtn = document.getElementById("refresh3dAnalyticsBtn");
  if (refBtn) {
    refBtn.addEventListener("click", () => {
      const ckpt = ckptSel ? ckptSel.value : null;
      fetchAnalytics(ckpt);
    });
  }

  const pBtn = document.getElementById("toggle3dPiecesBtn");
  if (pBtn) {
    pBtn.addEventListener("click", () => {
      showAnalyticsPieces = !showAnalyticsPieces;
      const lbl = pBtn.querySelector(".btn-label");
      const text = showAnalyticsPieces ? "Pieces: ON" : "Pieces: OFF";
      if (lbl) lbl.textContent = text;
      else pBtn.textContent = text;
      pBtn.classList.toggle("active-toggle", showAnalyticsPieces);
      drawBoard();
    });
  }

  const vBtn = document.getElementById("toggle3dValuesBtn");
  if (vBtn) {
    vBtn.addEventListener("click", () => {
      showAnalyticsValues = !showAnalyticsValues;
      const lbl = vBtn.querySelector(".btn-label");
      const text = showAnalyticsValues ? "Values: ON" : "Values: OFF";
      if (lbl) lbl.textContent = text;
      else vBtn.textContent = text;
      vBtn.classList.toggle("active-toggle", showAnalyticsValues);
      drawBoard();
    });
  }

  document.querySelectorAll(".layer-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".layer-pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      analyticsLayer = btn.getAttribute("data-layer");
      updateAnalyticsRibbon();
      drawBoard();
      renderHoverInspector();
    });
  });
}

// ---------------------------------------------------------------------------
// 1v1 Timed Modes, Live Clocks, Winner Modal & Chess.com-Style Game Review
// ---------------------------------------------------------------------------
const REVIEW_CLASS_META = {
  great: { label: "Great Move", short: "Great", css: "cls-great", color: "#5ca8e6" },
  best: { label: "Best Move", short: "Best", css: "cls-best", color: "#69b082" },
  excellent: { label: "Excellent", short: "Excel.", css: "cls-excellent", color: "#8bc37f" },
  good: { label: "Good", short: "Good", css: "cls-good", color: "#9cb398" },
  inaccuracy: { label: "Inaccuracy", short: "Inacc.", css: "cls-inaccuracy", color: "#d4a348" },
  mistake: { label: "Mistake", short: "Mistake", css: "cls-mistake", color: "#d48a2c" },
  blunder: { label: "Blunder", short: "Blunder", css: "cls-blunder", color: "#dc6d64" },
};

const REVIEW_CLASS_ORDER = ["great", "best", "excellent", "good", "inaccuracy", "mistake", "blunder"];

function isLocalHuman1v1() {
  return Boolean(
    appState &&
      !isFriendMode() &&
      appState.settings &&
      appState.settings.p1_agent === "human" &&
      appState.settings.p2_agent === "human"
  );
}

function getPlayerDisplayNames() {
  if (!appState) return ["Player 1", "Player 2"];
  if (isFriendMode() && appState.room) {
    return [
      appState.room.p1_name || "Player 1",
      appState.room.p2_name || "Player 2",
    ];
  }
  const s = appState.settings || {};
  const hName = (appState.elo && appState.elo.human_player_name) || "Human";
  const labelFor = (agId, fallback) => {
    if (agId === "human") return hName;
    if (!agId) return fallback;
    if (agId.includes("heuristic")) return "Heuristic";
    if (agId.includes("train_v8")) return "AlphaZero v8";
    if (agId.includes("train_v6")) return "AlphaZero v6";
    return agId.split(":")[0];
  };
  if (s.p1_agent === "human" && s.p2_agent === "human") {
    return ["Player 1", "Player 2"];
  }
  return [labelFor(s.p1_agent, "Player 1"), labelFor(s.p2_agent, "Player 2")];
}

function formatClockMs(ms) {
  const safeMs = Math.max(0, Math.round(ms));
  if (safeMs < 20_000) {
    const secs = Math.floor(safeMs / 1000);
    const tenths = Math.floor((safeMs % 1000) / 100);
    return `0:${String(secs).padStart(2, "0")}.${tenths}`;
  }
  const totalSec = Math.ceil(safeMs / 1000);
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function getLiveClockRemainingMs(player) {
  if (!appState || !appState.clock || !appState.clock.enabled) return 0;
  const clk = appState.clock;
  let rem = clk.remaining_ms ? clk.remaining_ms[player] : 0;
  if (clk.running && clk.active_player === player) {
    const elapsed = Math.max(0, performance.now() - clockSyncedAtPerfMs);
    rem = Math.max(0, rem - elapsed);
  }
  return rem;
}

function syncClockFromState() {
  clockSyncedAtPerfMs = performance.now();
  if (appState && typeof appState.ply_count === "number" && clockFlagCheckPly !== appState.ply_count) {
    clockFlagCheckPly = -1;
  }
  ensureClockTicker();
}

function ensureClockTicker() {
  const shouldTick = Boolean(appState && appState.clock && appState.clock.enabled && appState.clock.running && !appState.done);
  if (shouldTick && !clockTickerId) {
    clockTickerId = setInterval(() => {
      if (!appState || !appState.clock || !appState.clock.enabled || !appState.clock.running || appState.done) {
        clearInterval(clockTickerId);
        clockTickerId = null;
        renderClockDisplays();
        return;
      }
      renderClockDisplays();
      const activeP = appState.clock.active_player;
      if (activeP !== null && activeP !== undefined) {
        const rem = getLiveClockRemainingMs(activeP);
        if (rem <= 0 && clockFlagCheckPly !== appState.ply_count) {
          clockFlagCheckPly = appState.ply_count;
          if (roomWs && roomWs.readyState === WebSocket.OPEN) {
            try {
              roomWs.send(JSON.stringify({ type: "clock_check" }));
            } catch (_) {}
          } else {
            fetch(resolveApiEndpoint("/api/state"), { headers: buildApiHeaders() })
              .then((r) => (r.ok ? r.json() : null))
              .then((st) => {
                if (st) applyIncomingRoomState(st);
              })
              .catch(() => {});
          }
        }
      }
    }, 100);
  } else if (!shouldTick && clockTickerId) {
    clearInterval(clockTickerId);
    clockTickerId = null;
  }
}

function renderClockDisplays() {
  const clk = appState ? appState.clock : null;
  const enabled = Boolean(clk && clk.enabled);

  const openTimeBtn = document.getElementById("openTimeControlBtn");
  const hdrTimeLbl = document.getElementById("headerTimeLabel");
  if (openTimeBtn) {
    const showHeaderClock = isLocalHuman1v1() || isFriendMode();
    openTimeBtn.style.display = showHeaderClock ? "inline-flex" : "none";
    if (hdrTimeLbl) {
      hdrTimeLbl.textContent = enabled ? clk.label : "Timed Mode";
    }
  }

  const p1Badge = document.getElementById("p1ClockBadge");
  const p2Badge = document.getElementById("p2ClockBadge");
  const strip = document.getElementById("stageClockStrip");
  const stageP1 = document.getElementById("stageP1Clock");
  const stageP2 = document.getElementById("stageP2Clock");
  const stageP1Name = document.getElementById("stageP1ClockName");
  const stageP2Name = document.getElementById("stageP2ClockName");
  const stageMode = document.getElementById("stageClockModeLabel");
  const stageHint = document.getElementById("stageClockHint");

  if (!enabled) {
    if (p1Badge) p1Badge.style.display = "none";
    if (p2Badge) p2Badge.style.display = "none";
    if (strip) strip.style.display = "none";
    return;
  }

  const names = getPlayerDisplayNames();
  const rem0 = getLiveClockRemainingMs(0);
  const rem1 = getLiveClockRemainingMs(1);
  const fmt0 = formatClockMs(rem0);
  const fmt1 = formatClockMs(rem1);

  const applyClockClasses = (el, pl, rem) => {
    if (!el) return;
    el.classList.remove("clock-active-p1", "clock-active-p2", "clock-low", "clock-flagged");
    if (clk.flagged_player === pl || (appState.done && appState.termination_reason === "timeout" && rem <= 0)) {
      el.classList.add("clock-flagged");
    } else if (clk.running && clk.active_player === pl) {
      el.classList.add(pl === 0 ? "clock-active-p1" : "clock-active-p2");
      if (rem < 20_000) el.classList.add("clock-low");
    }
  };

  if (p1Badge) {
    p1Badge.style.display = "inline-block";
    p1Badge.textContent = fmt0;
    applyClockClasses(p1Badge, 0, rem0);
  }
  if (p2Badge) {
    p2Badge.style.display = "inline-block";
    p2Badge.textContent = fmt1;
    applyClockClasses(p2Badge, 1, rem1);
  }

  if (strip) {
    strip.style.display = "flex";
    if (stageP1Name) stageP1Name.textContent = names[0];
    if (stageP2Name) stageP2Name.textContent = names[1];
    if (stageP1) {
      stageP1.textContent = fmt0;
      applyClockClasses(stageP1, 0, rem0);
    }
    if (stageP2) {
      stageP2.textContent = fmt1;
      applyClockClasses(stageP2, 1, rem1);
    }
    if (stageMode) stageMode.textContent = clk.label;
    if (stageHint) {
      if (appState.done && appState.termination_reason === "timeout") {
        stageHint.textContent = "Flagged (Timeout)";
      } else if (appState.done) {
        stageHint.textContent = "Final Clock";
      } else if (clk.waiting_for_opponent) {
        stageHint.textContent = "Waiting for opponent";
      } else if (clk.waiting_for_first_move) {
        stageHint.textContent = "Starts after Move 1";
      } else if (clk.running && clk.active_player !== null) {
        stageHint.textContent = `${names[clk.active_player]} running`;
      } else {
        stageHint.textContent = "Paused";
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 1v1 Time Control Setup Modal
// ---------------------------------------------------------------------------
function updateCustomTimePreview() {
  const minEl = document.getElementById("customMinutesInput");
  const secEl = document.getElementById("customSecondsInput");
  const incEl = document.getElementById("customIncrementInput");
  const prevEl = document.getElementById("customTimePreview");
  const errEl = document.getElementById("customTimeError");
  const confirmBtn = document.getElementById("confirmTimeControlBtn");
  if (!minEl || !secEl || !incEl) return null;

  const mins = parseInt(minEl.value, 10);
  const secs = parseInt(secEl.value, 10);
  const inc = parseInt(incEl.value, 10);

  let errorMsg = "";
  const safeM = Number.isFinite(mins) ? mins : 0;
  const safeS = Number.isFinite(secs) ? secs : 0;
  const safeI = Number.isFinite(inc) ? inc : 0;
  const totalSec = safeM * 60 + safeS;

  if (safeM < 0 || safeM > 180 || safeS < 0 || safeS > 59 || safeI < 0 || safeI > 120) {
    errorMsg = "Use 0–180 min, 0–59 sec, and 0–120s increment.";
  } else if (totalSec < 10) {
    errorMsg = "Total initial time must be at least 10 seconds.";
  }

  if (prevEl) {
    const dispM = Math.floor(Math.max(0, totalSec) / 60);
    const dispS = Math.max(0, totalSec) % 60;
    const baseStr = dispS === 0 ? `${dispM}` : `${dispM}:${String(dispS).padStart(2, "0")}`;
    prevEl.textContent = `Custom ${baseStr}+${Math.max(0, safeI)}`;
  }

  if (selectedTimePresetId === "custom") {
    if (errEl) {
      errEl.textContent = errorMsg;
      errEl.style.display = errorMsg ? "block" : "none";
    }
    if (confirmBtn) confirmBtn.disabled = Boolean(errorMsg);
  } else {
    if (errEl) errEl.style.display = "none";
    if (confirmBtn) confirmBtn.disabled = false;
  }

  if (errorMsg) return null;
  return {
    preset_id: "custom",
    enabled: true,
    initial_ms: totalSec * 1000,
    increment_ms: safeI * 1000,
  };
}

function selectTimePreset(presetId) {
  selectedTimePresetId = presetId || "unlimited";
  document.querySelectorAll("#timePresetGrid .time-preset-btn").forEach((btn) => {
    btn.classList.toggle("selected", btn.getAttribute("data-tc-preset") === selectedTimePresetId);
  });
  const customPanel = document.getElementById("customTimePanel");
  if (customPanel) {
    customPanel.style.display = selectedTimePresetId === "custom" ? "flex" : "none";
  }
  updateCustomTimePreview();
}

function getSelectedTimeControlPayload() {
  if (selectedTimePresetId === "custom") {
    return updateCustomTimePreview();
  }
  return { preset_id: selectedTimePresetId };
}

function openTimeControlModal(mode = "create_friend") {
  timeControlModalMode = mode;
  const modal = document.getElementById("timeControlModal");
  if (!modal) return;

  const titleEl = document.getElementById("timeControlModalTitle");
  const extrasEl = document.getElementById("friendCreateExtras");
  const terrainSel = document.getElementById("friendTerrainSelect");
  const nameInp = document.getElementById("friendPlayerNameInput");
  const noteEl = document.getElementById("timeControlNote");
  const confirmBtn = document.getElementById("confirmTimeControlBtn");

  if (mode === "create_friend") {
    if (titleEl) titleEl.textContent = "1v1 Friend Match Setup";
    if (extrasEl) extrasEl.style.display = "grid";
    if (terrainSel && document.getElementById("terrainSelect")) {
      terrainSel.value = document.getElementById("terrainSelect").value;
    }
    if (nameInp) {
      const savedName = safeStorageGet(typeof localStorage !== "undefined" ? localStorage : null, "traversal_player_name");
      nameInp.value = savedName || "Player 1";
    }
    if (confirmBtn) confirmBtn.textContent = "Create 1v1 Room & Copy Link";
    if (noteEl) noteEl.textContent = "Clocks start after Move 1 once both players have joined.";
    const lastPreset = safeStorageGet(typeof localStorage !== "undefined" ? localStorage : null, "traversal_last_tc_preset");
    selectTimePreset(lastPreset || "blitz_5_0");
  } else {
    if (titleEl) titleEl.textContent = "Match Time Control";
    if (extrasEl) extrasEl.style.display = "none";
    const activeClk = appState && appState.clock ? appState.clock : null;
    if (activeClk && activeClk.preset_id === "custom") {
      const totalSec = Math.max(10, Math.round((activeClk.initial_ms || 300000) / 1000));
      const incSec = Math.max(0, Math.round((activeClk.increment_ms || 0) / 1000));
      const minEl = document.getElementById("customMinutesInput");
      const secEl = document.getElementById("customSecondsInput");
      const incEl = document.getElementById("customIncrementInput");
      if (minEl) minEl.value = String(Math.floor(totalSec / 60));
      if (secEl) secEl.value = String(totalSec % 60);
      if (incEl) incEl.value = String(incSec);
      selectTimePreset("custom");
    } else {
      selectTimePreset((activeClk && activeClk.preset_id) || "unlimited");
    }
    const willRestart = Boolean(appState && (appState.ply_count > 0 || appState.done));
    if (confirmBtn) confirmBtn.textContent = willRestart ? "Apply & Start Fresh Match" : "Apply Time Control";
    if (noteEl) {
      noteEl.textContent = willRestart
        ? "Applying a new time control mid-game or after game end starts a fresh match."
        : "Time control updates immediately before Move 1.";
    }
  }

  modal.classList.add("open");
}

function closeTimeControlModal() {
  const modal = document.getElementById("timeControlModal");
  if (modal) modal.classList.remove("open");
}

async function confirmTimeControlModal() {
  const tcPayload = getSelectedTimeControlPayload();
  if (!tcPayload) return;

  safeStorageSet(typeof localStorage !== "undefined" ? localStorage : null, "traversal_last_tc_preset", selectedTimePresetId);

  if (timeControlModalMode === "create_friend") {
    closeTimeControlModal();
    toggleAutoPlay(false);
    reviewHighlightBestMove = null;
    resetGameReviewState();
    closeGameOverModal();
    setBusy(true);
    try {
      const lStore = typeof localStorage !== "undefined" ? localStorage : null;
      const sStore = typeof sessionStorage !== "undefined" ? sessionStorage : null;
      const nameInp = document.getElementById("friendPlayerNameInput");
      const terrainSel = document.getElementById("friendTerrainSelect");
      const chosenName = (nameInp ? nameInp.value.trim() : "") || "Player 1";
      const chosenTerrain = terrainSel ? terrainSel.value : "random";
      safeStorageSet(lStore, "traversal_player_name", chosenName);
      if (document.getElementById("terrainSelect")) {
        document.getElementById("terrainSelect").value = chosenTerrain;
      }

      const created = await fetch("/api/rooms", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode: "friend",
          terrain_mode: chosenTerrain,
          player_name: chosenName,
          time_control: tcPayload,
        }),
      });
      if (!created.ok) throw new Error("Failed to create 1v1 room");
      const data = await created.json();
      activeRoomId = data.room_id;
      roomClientToken = data.client_token;
      const tokKey = `traversal_room_tok_${activeRoomId}`;
      safeStorageSet(sStore, tokKey, roomClientToken);
      safeStorageSet(lStore, tokKey, roomClientToken);
      updateRoomUrlParam(activeRoomId);
      analyticsData = null;
      setAnalyticsMode(false);
      lastObservedPly = data.state ? data.state.ply_count : 0;
      applyIncomingRoomState(data.state);
      connectRoomWebSocket();
      setViewpoint(0, true);
      await copyFriendInviteLink();
    } catch (err) {
      alert(err.message);
    } finally {
      setBusy(false);
      renderAll();
    }
    return;
  }

  closeTimeControlModal();
  toggleAutoPlay(false);
  reviewHighlightBestMove = null;
  resetGameReviewState();
  closeGameOverModal();
  setBusy(true);
  try {
    const restart = Boolean(appState && (appState.ply_count > 0 || appState.done));
    const nextState = await apiPost("/api/time_control", {
      time_control: tcPayload,
      restart,
    });
    lastObservedPly = nextState.ply_count;
    applyIncomingRoomState(nextState);
  } catch (err) {
    alert(err.message);
  } finally {
    setBusy(false);
    renderAll();
  }
}

function initTimeControlModal() {
  const modal = document.getElementById("timeControlModal");
  const closeBtn = document.getElementById("closeTimeControlModalBtn");
  const cancelBtn = document.getElementById("cancelTimeControlBtn");
  const confirmBtn = document.getElementById("confirmTimeControlBtn");

  if (closeBtn) closeBtn.addEventListener("click", closeTimeControlModal);
  if (cancelBtn) cancelBtn.addEventListener("click", closeTimeControlModal);
  if (confirmBtn) confirmBtn.addEventListener("click", confirmTimeControlModal);
  if (modal) {
    modal.addEventListener("click", (e) => {
      if (e.target === modal) closeTimeControlModal();
    });
  }

  document.querySelectorAll("#timePresetGrid .time-preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      selectTimePreset(btn.getAttribute("data-tc-preset") || "unlimited");
    });
  });

  ["customMinutesInput", "customSecondsInput", "customIncrementInput"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.addEventListener("input", updateCustomTimePreview);
  });
}

// ---------------------------------------------------------------------------
// End-of-Game Winner Modal
// ---------------------------------------------------------------------------
function maybeTriggerGameOverModal() {
  if (!appState || !appState.done || isInAnalysisBranch()) return;
  if (appState.simulation_mode && appState.simulation_mode.active) return;
  const mid = appState.match_id || `ply_${appState.max_cursor}`;
  if (mid === lastShownGameOverMatchId) return;
  lastShownGameOverMatchId = mid;
  if (gameOverModalTimer) clearTimeout(gameOverModalTimer);
  gameOverModalTimer = setTimeout(() => {
    gameOverModalTimer = null;
    if (appState && (appState.match_done || appState.done)) {
      openGameOverModal();
    }
  }, 320);
}

function openGameOverModal() {
  if (!appState) return;
  renderGameOverModal();
  const modal = document.getElementById("gameOverModal");
  if (modal) modal.classList.add("open");
}

function closeGameOverModal() {
  const modal = document.getElementById("gameOverModal");
  if (modal) modal.classList.remove("open");
}

function renderGameOverModal() {
  if (!appState) return;
  const names = getPlayerDisplayNames();
  const winner = appState.match_winner !== undefined ? appState.match_winner : appState.winner;
  const termReason = appState.match_termination_reason || appState.termination_reason;
  const matchScores = appState.match_scores || appState.scores;
  const accent = document.getElementById("gameOverAccentBar");
  const icon = document.getElementById("gameOverIcon");
  const title = document.getElementById("gameOverTitle");
  const sub = document.getElementById("gameOverSubtitle");
  const reasonEl = document.getElementById("gameOverReason");

  const reasonMap = {
    sentinel_instant_win: "by Sentinel Instant Victory",
    two_piece_finish: "by Two-Piece Finish Score Comparison",
    elimination: "by Opponent Elimination",
    no_legal_moves: "by No Legal Moves Remaining",
    ply_limit: "by 200-Ply Limit Tiebreaker",
    threefold_repetition: "by Threefold Repetition",
    timeout: "on Time (Flagged)",
  };
  if (reasonEl) {
    reasonEl.textContent = reasonMap[termReason] || termReason || "";
  }

  if (accent) {
    accent.classList.remove("winner-p1", "winner-p2", "winner-draw");
    if (winner === 0) accent.classList.add("winner-p1");
    else if (winner === 1) accent.classList.add("winner-p2");
    else accent.classList.add("winner-draw");
  }

  if (icon) {
    if (winner === 0) {
      icon.textContent = "P1";
      icon.style.color = "var(--p1-color)";
      icon.style.borderColor = "var(--p1-color)";
    } else if (winner === 1) {
      icon.textContent = "P2";
      icon.style.color = "var(--p2-color)";
      icon.style.borderColor = "var(--p2-color)";
    } else {
      icon.textContent = "=";
      icon.style.color = "var(--accent-gold)";
      icon.style.borderColor = "var(--accent-gold)";
    }
  }

  if (title) {
    if (winner === 0) title.textContent = `${names[0]} Wins`;
    else if (winner === 1) title.textContent = `${names[1]} Wins`;
    else title.textContent = "Draw Game";
  }

  if (sub) {
    if (isFriendMode() && appState.room && (appState.room.seat === 0 || appState.room.seat === 1)) {
      sub.style.display = "inline-block";
      if (winner === appState.room.seat) {
        sub.textContent = "Victory — You Won!";
        sub.style.color = "var(--accent-green)";
        sub.style.borderColor = "var(--accent-green-border, var(--accent-green))";
      } else if (winner === 0 || winner === 1) {
        sub.textContent = "Defeat — Better luck next match";
        sub.style.color = "var(--danger)";
        sub.style.borderColor = "var(--danger-border, var(--danger))";
      } else {
        sub.textContent = "Match Drawn";
        sub.style.color = "var(--accent-gold)";
        sub.style.borderColor = "var(--accent-gold-border, var(--accent-gold))";
      }
    } else {
      sub.style.display = "none";
    }
  }

  const countFin = (pl) => (appState.pieces && appState.pieces[pl] ? appState.pieces[pl].filter((p) => p.status === 2).length : 0);
  const clk = appState.clock;
  const clkSuffix = (pl) => (clk && clk.enabled ? ` · ${formatClockMs(getLiveClockRemainingMs(pl))}` : "");

  const p1Box = document.querySelector(".gameover-player-box.p1");
  const p2Box = document.querySelector(".gameover-player-box.p2");
  if (p1Box) p1Box.classList.toggle("is-winner", winner === 0);
  if (p2Box) p2Box.classList.toggle("is-winner", winner === 1);

  const p1Name = document.getElementById("gameOverP1Name");
  const p2Name = document.getElementById("gameOverP2Name");
  const p1Score = document.getElementById("gameOverP1Score");
  const p2Score = document.getElementById("gameOverP2Score");
  const p1Meta = document.getElementById("gameOverP1Meta");
  const p2Meta = document.getElementById("gameOverP2Meta");

  if (p1Name) p1Name.textContent = names[0];
  if (p2Name) p2Name.textContent = names[1];
  if (p1Score) p1Score.textContent = `${matchScores[0]} pts`;
  if (p2Score) p2Score.textContent = `${matchScores[1]} pts`;
  if (p1Meta) p1Meta.textContent = `${countFin(0)} finished${clkSuffix(0)}`;
  if (p2Meta) p2Meta.textContent = `${countFin(1)} finished${clkSuffix(1)}`;

  const metaStrip = document.getElementById("gameOverMatchMeta");
  if (metaStrip) {
    const tcTxt = clk && clk.enabled ? ` · ${clk.label}` : "";
    metaStrip.textContent = `${appState.max_cursor} plies · Terrain: ${appState.terrain_mode}${tcTxt}`;
  }

  const eloRow = document.getElementById("gameOverEloRow");
  if (eloRow) {
    if (appState.elo && appState.elo.last_update) {
      const up = appState.elo.last_update;
      const d1 = up.p1_delta >= 0 ? `+${up.p1_delta.toFixed(1)}` : up.p1_delta.toFixed(1);
      const d2 = up.p2_delta >= 0 ? `+${up.p2_delta.toFixed(1)}` : up.p2_delta.toFixed(1);
      eloRow.innerHTML = `<strong>Elo:</strong> ${escapeHtml(up.p1_name)} (${d1}) vs ${escapeHtml(up.p2_name)} (${d2})`;
      eloRow.style.display = "block";
    } else {
      eloRow.style.display = "none";
    }
  }

  const isSpec = isFriendMode() && appState.room && appState.room.seat !== 0 && appState.room.seat !== 1;
  const rematchBtn = document.getElementById("gameOverRematchBtn");
  const swapBtn = document.getElementById("gameOverSwapBtn");
  const reviewBtn = document.getElementById("gameOverReviewBtn");
  if (rematchBtn) rematchBtn.style.display = isSpec ? "none" : "inline-flex";
  if (swapBtn) swapBtn.style.display = isSpec ? "none" : "inline-flex";
  if (reviewBtn) reviewBtn.disabled = appState.max_cursor < 1 || gameReviewLoading;
}

function initGameOverModal() {
  const modal = document.getElementById("gameOverModal");
  const closeBtn = document.getElementById("closeGameOverModalBtn");
  const dismissBtn = document.getElementById("gameOverDismissBtn");
  const openBtn = document.getElementById("openGameOverBtn");
  const reviewBtn = document.getElementById("gameOverReviewBtn");
  const rematchBtn = document.getElementById("gameOverRematchBtn");
  const swapBtn = document.getElementById("gameOverSwapBtn");

  if (closeBtn) closeBtn.addEventListener("click", closeGameOverModal);
  if (dismissBtn) dismissBtn.addEventListener("click", closeGameOverModal);
  if (openBtn) openBtn.addEventListener("click", openGameOverModal);
  if (modal) {
    modal.addEventListener("click", (e) => {
      if (e.target === modal) closeGameOverModal();
    });
  }
  if (reviewBtn) {
    reviewBtn.addEventListener("click", () => {
      closeGameOverModal();
      runGameReview();
    });
  }
  if (rematchBtn) {
    rematchBtn.addEventListener("click", () => {
      closeGameOverModal();
      const newBtn = document.getElementById("newGameBtn");
      if (newBtn) newBtn.click();
    });
  }
  if (swapBtn) {
    swapBtn.addEventListener("click", () => {
      closeGameOverModal();
      if (isFriendMode()) {
        const fSwap = document.getElementById("friendSwapSeatsBtn");
        if (fSwap) fSwap.click();
      } else {
        const sSwap = document.getElementById("swapSidesBtn");
        if (sSwap) sSwap.click();
      }
    });
  }
}

// ---------------------------------------------------------------------------
// Chess.com-Style Full-Game Review & Winning Curve
// ---------------------------------------------------------------------------
function resetGameReviewState() {
  gameReviewData = null;
  gameReviewMatchId = null;
  winCurveHoverPly = null;
  reviewHighlightBestMove = null;
  const card = document.getElementById("gameReviewCard");
  if (card) card.style.display = "none";
}

function ensureRightSidebarVisible() {
  if (isMobileDrawerViewport()) {
    const right = document.getElementById("rightSidebar");
    if (right && !right.classList.contains("drawer-open")) {
      toggleMobileDrawer("right");
    }
  } else if (panelLayout.rightCollapsed) {
    panelLayout.rightCollapsed = false;
    savePanelLayout();
    applyDesktopPanelLayout();
  }
  const card = document.getElementById("gameReviewCard");
  if (card && card.classList.contains("card-collapsed")) {
    card.classList.remove("card-collapsed");
    const btn = card.querySelector("[data-collapse-card='gameReviewCard']");
    if (btn) btn.setAttribute("aria-expanded", "true");
  }
}

async function runGameReview() {
  if (!appState || isBusy || gameReviewLoading || appState.max_cursor < 1) return;
  const matchDone = Boolean(appState.match_done || appState.done);
  if (isFriendMode() && !matchDone) {
    alert("Game Review unlocks once the 1v1 match ends.");
    return;
  }

  ensureRightSidebarVisible();
  const card = document.getElementById("gameReviewCard");
  const loadBox = document.getElementById("reviewLoadingBox");
  const contentBox = document.getElementById("reviewContentBox");
  if (card) card.style.display = "flex";
  if (loadBox) loadBox.style.display = "flex";
  if (contentBox) contentBox.style.display = "none";

  gameReviewLoading = true;
  setBusy(true);
  try {
    const review = await apiPost("/api/game_review", {});
    gameReviewData = review;
    gameReviewMatchId = review.match_id || (appState ? appState.match_id : null);

    // Refresh current state so per-ply MCTS analysis cached during review populates the table immediately
    const refreshed = await fetch(resolveApiEndpoint("/api/state"), { headers: buildApiHeaders() })
      .then((r) => (r.ok ? r.json() : null))
      .catch(() => null);
    if (refreshed) appState = refreshed;
  } catch (err) {
    alert("Game Review failed: " + err.message);
    if (!gameReviewData && card) card.style.display = "none";
  } finally {
    gameReviewLoading = false;
    setBusy(false);
    renderAll();
  }
}

async function jumpToPlyFromReview(targetPly) {
  if (!appState || isBusy || isScrubbing) return;
  const clamped = Math.max(0, Math.min(appState.max_cursor, Math.round(targetPly)));
  if (!isInAnalysisBranch() && clamped === appState.cursor) return;
  toggleAutoPlay(false);
  reviewHighlightBestMove = null;
  isScrubbing = true;
  try {
    appState = await apiPost("/api/jump", { cursor: clamped });
    autoSelectDefaultPiece();
    renderAll();
  } catch (err) {
    console.error(err);
  } finally {
    isScrubbing = false;
  }
}

function renderGameReviewPanel() {
  const card = document.getElementById("gameReviewCard");
  if (!card) return;
  if (gameReviewLoading) {
    card.style.display = "flex";
    return;
  }
  if (!gameReviewData || !appState || (gameReviewMatchId && appState.match_id && gameReviewMatchId !== appState.match_id)) {
    card.style.display = "none";
    return;
  }

  card.style.display = "flex";
  const loadBox = document.getElementById("reviewLoadingBox");
  const contentBox = document.getElementById("reviewContentBox");
  if (loadBox) loadBox.style.display = "none";
  if (contentBox) contentBox.style.display = "block";

  const badge = document.getElementById("reviewModelBadge");
  if (badge) {
    badge.textContent = `${gameReviewData.model_label} (${gameReviewData.simulations}s, ${Math.round(gameReviewData.elapsed_ms)}ms)`;
  }

  const names = getPlayerDisplayNames();
  const p1NameEl = document.getElementById("reviewP1Name");
  const p2NameEl = document.getElementById("reviewP2Name");
  const p1AccEl = document.getElementById("reviewP1Acc");
  const p2AccEl = document.getElementById("reviewP2Acc");
  const p1Stats = gameReviewData.players && gameReviewData.players[0];
  const p2Stats = gameReviewData.players && gameReviewData.players[1];

  if (p1NameEl) p1NameEl.textContent = names[0];
  if (p2NameEl) p2NameEl.textContent = names[1];
  if (p1AccEl) p1AccEl.textContent = p1Stats && p1Stats.accuracy !== null ? `${p1Stats.accuracy.toFixed(1)}%` : "—";
  if (p2AccEl) p2AccEl.textContent = p2Stats && p2Stats.accuracy !== null ? `${p2Stats.accuracy.toFixed(1)}%` : "—";

  drawWinCurveCanvas();
  renderReviewMoveCoach();
  renderReviewBreakdown();
}

function drawWinCurveCanvas() {
  const cv = document.getElementById("winCurveCanvas");
  const wrap = document.getElementById("winCurveContainer");
  if (!cv || !wrap || !gameReviewData || !Array.isArray(gameReviewData.curve)) return;

  const rect = wrap.getBoundingClientRect();
  const W = Math.max(120, Math.round(rect.width));
  const H = Math.max(80, Math.round(rect.height));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) {
    cv.width = Math.round(W * dpr);
    cv.height = Math.round(H * dpr);
  }
  const c2 = cv.getContext("2d");
  if (!c2) return;
  c2.setTransform(dpr, 0, 0, dpr, 0, 0);

  const curve = gameReviewData.curve;
  const padL = 8;
  const padR = 8;
  const padT = 8;
  const padB = 8;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const midY = padT + plotH * 0.5;
  const maxPly = Math.max(1, curve.length - 1);

  const xForPly = (ply) => padL + (ply / maxPly) * plotW;
  const yForProb = (prob) => padT + (1.0 - clamp(prob, 0, 1)) * plotH;

  c2.fillStyle = "#171715";
  c2.fillRect(0, 0, W, H);

  // Reference lines (25%, 50%, 75%)
  c2.save();
  c2.strokeStyle = "rgba(255, 255, 255, 0.08)";
  c2.lineWidth = 1;
  c2.setLineDash([3, 3]);
  [0.25, 0.75].forEach((p) => {
    const yy = yForProb(p);
    c2.beginPath();
    c2.moveTo(padL, yy);
    c2.lineTo(W - padR, yy);
    c2.stroke();
  });
  c2.strokeStyle = "rgba(255, 255, 255, 0.22)";
  c2.setLineDash([]);
  c2.beginPath();
  c2.moveTo(padL, midY);
  c2.lineTo(W - padR, midY);
  c2.stroke();
  c2.restore();

  // Build curve points
  const pts = curve.map((pt) => ({
    x: xForPly(pt.ply),
    y: yForProb(pt.p1_win_prob),
    pt,
  }));

  if (pts.length > 0) {
    // Clipped P1 (above 50%) area fill
    c2.save();
    c2.beginPath();
    c2.rect(padL, padT, plotW, midY - padT);
    c2.clip();
    const gradP1 = c2.createLinearGradient(0, padT, 0, midY);
    gradP1.addColorStop(0, "rgba(100, 161, 217, 0.50)");
    gradP1.addColorStop(1, "rgba(100, 161, 217, 0.08)");
    c2.fillStyle = gradP1;
    c2.beginPath();
    c2.moveTo(pts[0].x, midY);
    pts.forEach((p) => c2.lineTo(p.x, p.y));
    c2.lineTo(pts[pts.length - 1].x, midY);
    c2.closePath();
    c2.fill();
    c2.restore();

    // Clipped P2 (below 50%) area fill
    c2.save();
    c2.beginPath();
    c2.rect(padL, midY, plotW, padT + plotH - midY);
    c2.clip();
    const gradP2 = c2.createLinearGradient(0, midY, 0, padT + plotH);
    gradP2.addColorStop(0, "rgba(217, 115, 106, 0.08)");
    gradP2.addColorStop(1, "rgba(217, 115, 106, 0.50)");
    c2.fillStyle = gradP2;
    c2.beginPath();
    c2.moveTo(pts[0].x, midY);
    pts.forEach((p) => c2.lineTo(p.x, p.y));
    c2.lineTo(pts[pts.length - 1].x, midY);
    c2.closePath();
    c2.fill();
    c2.restore();

    // Main curve stroke
    c2.save();
    c2.strokeStyle = "#f0ede4";
    c2.lineWidth = 2;
    c2.lineJoin = "round";
    c2.beginPath();
    pts.forEach((p, idx) => {
      if (idx === 0) c2.moveTo(p.x, p.y);
      else c2.lineTo(p.x, p.y);
    });
    c2.stroke();
    c2.restore();
  }

  // Highlight notable move classifications (great, inaccuracy, mistake, blunder)
  pts.forEach(({ x, y, pt }) => {
    if (!pt.classification) return;
    if (["great", "inaccuracy", "mistake", "blunder"].includes(pt.classification)) {
      const meta = REVIEW_CLASS_META[pt.classification];
      c2.beginPath();
      c2.arc(x, y, pt.classification === "blunder" ? 3.8 : 3.0, 0, Math.PI * 2);
      c2.fillStyle = meta.color;
      c2.fill();
      c2.strokeStyle = "#131312";
      c2.lineWidth = 1;
      c2.stroke();
    }
  });

  // Edge labels
  c2.save();
  c2.font = '600 9.5px ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace';
  c2.fillStyle = "rgba(100, 161, 217, 0.85)";
  c2.fillText("P1 100%", padL + 2, padT + 9);
  c2.fillStyle = "rgba(217, 115, 106, 0.85)";
  c2.fillText("P2 100%", padL + 2, H - padB - 2);
  c2.restore();

  // Hover indicator
  if (winCurveHoverPly !== null && pts[winCurveHoverPly]) {
    const hp = pts[winCurveHoverPly];
    c2.save();
    c2.strokeStyle = "rgba(240, 237, 228, 0.35)";
    c2.lineWidth = 1;
    c2.setLineDash([2, 2]);
    c2.beginPath();
    c2.moveTo(hp.x, padT);
    c2.lineTo(hp.x, padT + plotH);
    c2.stroke();
    c2.restore();
  }

  // Current cursor playhead
  const curPly = appState ? clamp(appState.cursor, 0, curve.length - 1) : 0;
  if (pts[curPly]) {
    const cp = pts[curPly];
    const inBr = isInAnalysisBranch();
    const headCol = inBr ? "#a899d6" : "#d4a348";
    c2.save();
    c2.strokeStyle = headCol;
    c2.lineWidth = 1.5;
    if (inBr) c2.setLineDash([3, 2]);
    c2.beginPath();
    c2.moveTo(cp.x, padT);
    c2.lineTo(cp.x, padT + plotH);
    c2.stroke();
    c2.setLineDash([]);

    c2.beginPath();
    c2.arc(cp.x, cp.y, 4.5, 0, Math.PI * 2);
    c2.fillStyle = headCol;
    c2.fill();
    c2.strokeStyle = "#161614";
    c2.lineWidth = 1.5;
    c2.stroke();
    if (inBr) {
      c2.font = '700 9px ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace';
      c2.fillStyle = "#a899d6";
      c2.fillText(`Branch #${curPly}`, Math.min(W - 62, cp.x + 6), padT + 18);
    }
    c2.restore();
  }
}

function renderReviewMoveCoach() {
  const coach = document.getElementById("reviewMoveCoach");
  const bestBtn = document.getElementById("reviewShowBestBtn");
  const testBestBtn = document.getElementById("reviewTestBestBtn");
  if (!coach || !gameReviewData || !appState) return;

  if (isInAnalysisBranch()) {
    const br = appState.branch;
    const lm = appState.last_move;
    const names = getPlayerDisplayNames();
    const moverName = lm ? (names[lm.player] || `Player ${lm.player + 1}`) : "Analysis";
    const an = appState.analysis;
    const evalLine = an
      ? `Current eval: <strong>P1 ${(an.p1_win_prob * 100).toFixed(1)}%</strong> (${escapeHtml(an.checkpoint)})`
      : `Click <strong>Analyze</strong> or <strong>AI Reply (v8)</strong> to explore deeper.`;
    coach.innerHTML = `
      <div style="display:flex; justify-content:space-between; align-items:center; gap:6px;">
        <span><strong style="color:var(--accent-secondary);">Branch from #${br.anchor_ply} &middot; Step +${br.branch_cursor}</strong></span>
        <span class="branch-src-pill ${lm && lm.source === "ai" ? "src-ai" : lm && lm.source === "ai_best" ? "src-ai-best" : "src-user"}">${lm && lm.source === "ai" ? "AI" : lm && lm.source === "ai_best" ? "AI Best" : "You"}</span>
      </div>
      <div style="margin-top:3px;">${lm ? `${escapeHtml(moverName)}: <strong>${escapeHtml(lm.short_text || lm.text)}</strong>` : "Analysis Variation"}</div>
      <div class="muted-hint" style="margin-top:3px;">${evalLine}</div>
    `;
    if (bestBtn) bestBtn.style.display = "none";
    if (testBestBtn) testBestBtn.style.display = "none";
    return;
  }

  const pt = gameReviewData.curve[appState.cursor];
  if (!pt) {
    coach.innerHTML = `<span class="muted-hint">Click any point on the winning curve to inspect that move.</span>`;
    if (bestBtn) bestBtn.style.display = "none";
    if (testBestBtn) testBestBtn.style.display = "none";
    return;
  }

  const p1Pct = (pt.p1_win_prob * 100).toFixed(1);
  if (pt.ply === 0 || !pt.classification) {
    const startBest = pt.best_move ? escapeHtml(pt.best_move.short_text || pt.best_move.text) : "—";
    coach.innerHTML = `
      <div style="display:flex; justify-content:space-between; align-items:center;">
        <strong>Initial Position</strong>
        <span class="tabular muted-hint">P1: ${p1Pct}%</span>
      </div>
      <div class="muted-hint" style="margin-top:3px;">Best opening move: <strong style="color:var(--accent-green);">${startBest}</strong></div>
    `;
    if (bestBtn) bestBtn.style.display = "none";
    if (testBestBtn) {
      if (pt.best_move) {
        testBestBtn.style.display = "inline-flex";
        testBestBtn.onclick = () => executeBranchMove(pt.best_move.action, "ai_best", { anchor_ply: 0 });
      } else {
        testBestBtn.style.display = "none";
      }
    }
    return;
  }

  const clsMeta = REVIEW_CLASS_META[pt.classification] || REVIEW_CLASS_META.good;
  const names = getPlayerDisplayNames();
  const moverName = names[pt.mover] || `Player ${pt.mover + 1}`;
  const lossPct = (pt.win_prob_loss * 100).toFixed(1);
  const missedBadge = pt.is_missed_win
    ? `<span class="review-cls-badge cls-blunder" style="margin-left:4px;">Missed Win</span>`
    : "";

  let bestLine = "";
  const hasAltBest = !pt.is_best && pt.best_move_before;
  if (hasAltBest) {
    bestLine = `<div style="margin-top:3px;">Best was: <strong style="color:var(--accent-green);">${escapeHtml(pt.best_move_before.short_text || pt.best_move_before.text)}</strong> <span class="muted-hint">(−${lossPct}% win prob)</span></div>`;
  } else {
    bestLine = `<div class="muted-hint" style="margin-top:3px;">Accuracy: <strong style="color:var(--text-main);">${pt.move_accuracy !== null ? pt.move_accuracy.toFixed(1) + "%" : "—"}</strong> · P1 win: <strong>${p1Pct}%</strong></div>`;
  }

  coach.innerHTML = `
    <div style="display:flex; justify-content:space-between; align-items:center; gap:6px; flex-wrap:wrap;">
      <span><strong style="color:${pt.mover === 0 ? "var(--p1-color)" : "var(--p2-color)"};">#${pt.ply} ${escapeHtml(moverName)}</strong></span>
      <span><span class="review-cls-badge ${clsMeta.css}">${escapeHtml(clsMeta.label)}</span>${missedBadge}</span>
    </div>
    <div style="margin-top:3px;">Played: <strong>${escapeHtml(pt.move_short || pt.move_text)}</strong> <span class="muted-hint tabular">(P1: ${p1Pct}%)</span></div>
    ${bestLine}
  `;

  if (bestBtn) {
    if (hasAltBest) {
      bestBtn.style.display = "inline-flex";
      bestBtn.onclick = async () => {
        const targetBest = pt.best_move_before;
        await jumpToPlyFromReview(Math.max(0, pt.ply - 1));
        reviewHighlightBestMove = targetBest;
        drawBoard();
      };
    } else {
      bestBtn.style.display = "none";
    }
  }
  if (testBestBtn) {
    if (hasAltBest) {
      testBestBtn.style.display = "inline-flex";
      testBestBtn.onclick = () =>
        executeBranchMove(pt.best_move_before.action, "ai_best", {
          anchor_ply: Math.max(0, pt.ply - 1),
        });
    } else {
      testBestBtn.style.display = "none";
    }
  }
}

function renderReviewBreakdown() {
  const grid = document.getElementById("reviewBreakdownGrid");
  if (!grid || !gameReviewData || !gameReviewData.players) return;
  const p1c = gameReviewData.players[0].counts || {};
  const p2c = gameReviewData.players[1].counts || {};
  grid.innerHTML = "";

  const jumpNextByClass = (player, cls) => {
    const curve = gameReviewData.curve || [];
    const cur = appState ? appState.cursor : 0;
    const matches = curve.filter((pt) => pt.ply > 0 && pt.mover === player && pt.classification === cls);
    if (!matches.length) return;
    const nextMatch = matches.find((pt) => pt.ply > cur) || matches[0];
    jumpToPlyFromReview(nextMatch.ply);
  };

  REVIEW_CLASS_ORDER.forEach((cls) => {
    const meta = REVIEW_CLASS_META[cls];
    const c1 = p1c[cls] || 0;
    const c2 = p2c[cls] || 0;
    const row = document.createElement("div");
    row.className = "review-bd-row";

    const cell1 = document.createElement("span");
    cell1.className = "review-bd-cell" + (c1 > 0 ? " clickable" : "");
    cell1.textContent = String(c1);
    if (c1 > 0) {
      cell1.title = `Jump to Player 1 ${meta.label}`;
      cell1.addEventListener("click", () => jumpNextByClass(0, cls));
    }

    const lbl = document.createElement("span");
    lbl.className = "review-bd-label";
    lbl.style.color = meta.color;
    lbl.textContent = meta.label;

    const cell2 = document.createElement("span");
    cell2.className = "review-bd-cell" + (c2 > 0 ? " clickable" : "");
    cell2.textContent = String(c2);
    if (c2 > 0) {
      cell2.title = `Jump to Player 2 ${meta.label}`;
      cell2.addEventListener("click", () => jumpNextByClass(1, cls));
    }

    row.appendChild(cell1);
    row.appendChild(lbl);
    row.appendChild(cell2);
    grid.appendChild(row);
  });
}

function initGameReviewUi() {
  const revBtn = document.getElementById("gameReviewBtn");
  const closeBtn = document.getElementById("closeGameReviewBtn");
  if (revBtn) revBtn.addEventListener("click", runGameReview);
  if (closeBtn) {
    closeBtn.addEventListener("click", () => {
      const card = document.getElementById("gameReviewCard");
      if (card) card.style.display = "none";
      reviewHighlightBestMove = null;
      drawBoard();
    });
  }

  const cv = document.getElementById("winCurveCanvas");
  const wrap = document.getElementById("winCurveContainer");
  const tip = document.getElementById("winCurveTooltip");
  if (cv && wrap) {
    const plyFromClientX = (clientX) => {
      if (!gameReviewData || !gameReviewData.curve || gameReviewData.curve.length <= 1) return 0;
      const rect = cv.getBoundingClientRect();
      const padL = 8;
      const padR = 8;
      const plotW = Math.max(1, rect.width - padL - padR);
      const frac = clamp((clientX - rect.left - padL) / plotW, 0, 1);
      return Math.round(frac * (gameReviewData.curve.length - 1));
    };

    const showHover = (ply) => {
      winCurveHoverPly = ply;
      drawWinCurveCanvas();
      if (!tip || !gameReviewData || !gameReviewData.curve[ply]) return;
      const pt = gameReviewData.curve[ply];
      const pct = (pt.p1_win_prob * 100).toFixed(1);
      const clsTxt = pt.classification && REVIEW_CLASS_META[pt.classification]
        ? ` · ${REVIEW_CLASS_META[pt.classification].short}`
        : "";
      tip.innerHTML = `<strong>#${pt.ply}</strong> ${escapeHtml(pt.move_short || "Start")} · P1 <strong>${pct}%</strong>${escapeHtml(clsTxt)}`;
      tip.style.display = "block";
    };

    cv.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || !gameReviewData) return;
      winCurveDragging = true;
      try {
        cv.setPointerCapture(e.pointerId);
      } catch (_) {}
      const ply = plyFromClientX(e.clientX);
      showHover(ply);
      jumpToPlyFromReview(ply);
    });

    cv.addEventListener("pointermove", (e) => {
      if (!gameReviewData) return;
      const ply = plyFromClientX(e.clientX);
      showHover(ply);
      if (winCurveDragging) {
        jumpToPlyFromReview(ply);
      }
    });

    const endHover = (e) => {
      if (winCurveDragging) {
        winCurveDragging = false;
        try {
          if (cv.hasPointerCapture(e.pointerId)) cv.releasePointerCapture(e.pointerId);
        } catch (_) {}
      }
    };
    cv.addEventListener("pointerup", endHover);
    cv.addEventListener("pointercancel", endHover);
    cv.addEventListener("pointerleave", () => {
      winCurveHoverPly = null;
      if (tip) tip.style.display = "none";
      drawWinCurveCanvas();
    });

    if (typeof ResizeObserver !== "undefined") {
      new ResizeObserver(() => {
        if (gameReviewData) drawWinCurveCanvas();
      }).observe(wrap);
    }
  }
}

function initAnalysisBranchesUi() {
  const aiBtn = document.getElementById("branchAiMoveBtn");
  const anaBtn = document.getElementById("branchAnalyzeBtn");
  const undoBtn = document.getElementById("branchUndoBtn");
  const backBtn = document.getElementById("branchReturnMainlineBtn");
  const delBtn = document.getElementById("branchDeleteBtn");
  const clearBtn = document.getElementById("clearBranchesBtn");

  if (aiBtn) aiBtn.addEventListener("click", triggerBranchAiMove);
  if (anaBtn) anaBtn.addEventListener("click", runAnalyzeHint);
  if (undoBtn) {
    undoBtn.addEventListener("click", () => {
      if (!isInAnalysisBranch()) return;
      const br = appState.branch;
      selectAnalysisBranch(br.active_branch_id, br.branch_cursor - 1);
    });
  }
  if (backBtn) {
    backBtn.addEventListener("click", () => {
      const anchor = appState && appState.branch ? appState.branch.anchor_ply : (appState ? appState.cursor : 0);
      selectAnalysisBranch(null, 0, anchor);
    });
  }
  if (delBtn) {
    delBtn.addEventListener("click", () => {
      if (!isInAnalysisBranch()) return;
      deleteAnalysisBranch(appState.branch.active_branch_id);
    });
  }
  if (clearBtn) {
    clearBtn.addEventListener("click", () => deleteAnalysisBranch(null));
  }
}

// ---------------------------------------------------------------------------
// Initialization
// ---------------------------------------------------------------------------
setShortcutHintsVisible(showShortcutHints);
renderShortcutsModalContent();
initPanelLayoutControls();
initTimeControlModal();
initGameOverModal();
initGameReviewUi();
initAnalysisBranchesUi();
setInteractionMode("select");
syncCameraUi();
updateAutoOrbitButtonUi();
updateRecordButtonUi();
setFpsCounterVisible(showFpsCounter);
updateHighContrastUi();
initAnalyticsSystem();
fetchInitialState();
