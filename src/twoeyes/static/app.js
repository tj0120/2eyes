/* ==========================================================================
 * 2eyes · 双目立体视觉工作台 — static frontend logic
 * No dependencies, no build step. Talks only to the fixed HTTP API:
 *   GET  /api/status
 *   GET  /api/measure?u=&v=
 *   POST /api/settings
 *   POST /api/record
 *   GET  /api/snapshot?view=
 * ========================================================================== */
(() => {
  'use strict';

  /* ---------------------------------------------------------------- *
   *  Constants
   * ---------------------------------------------------------------- */

  const POLL_MS = 1000;
  const STREAM_RETRY_MS = 2000;
  const OFFLINE_AFTER = 3;

  /**
   * Legend gradients, ordered NEAR (0 m) → FAR (max_depth_m).
   * The backend paints near targets warm/bright and far targets cool/dark,
   * so each colormap is laid out reversed relative to matplotlib order.
   * The default (turbo) mirrors the CSS fallback in style.css.
   */
  const COLORMAPS = {
    turbo: ['#700403', '#9e0703', '#cd2a0a', '#e55919', '#f38928', '#fbb72a', '#fcde23', '#d3f423', '#92eb34', '#4cd756', '#1cb983', '#1f93a7', '#2c67aa', '#3e3b7a', '#30123b'],
    viridis: ['#fde725', '#bddf26', '#7ad151', '#44bf70', '#22a884', '#21918c', '#2a788e', '#355f8d', '#414487', '#482475', '#440154'],
    plasma: ['#f0f921', '#fdca26', '#fb9f3a', '#ed7953', '#d8576b', '#bd3786', '#9c179e', '#7201a8', '#46039f', '#0d0887'],
    inferno: ['#fcffa4', '#f7d13d', '#fb9b06', '#ed6925', '#cf4446', '#a52c60', '#781c6d', '#4a0c6b', '#1b0c41', '#000004'],
    jet: ['#7f0000', '#ff0000', '#ff7f00', '#ffff00', '#7fff7f', '#00ffff', '#007fff', '#0000ff', '#00007f'],
    magma: ['#fcfdbf', '#feca8d', '#fd9668', '#f1605d', '#cd4071', '#9e2f7f', '#721f81', '#440f76', '#180f3d', '#000004'],
    rainbow: ['#ff0000', '#ff8000', '#ffff00', '#00ff00', '#00ffff', '#0080ff', '#7f00ff'],
    hot: ['#ffffff', '#ffff00', '#ff8000', '#ff0000', '#bf0000', '#000000'],
  };

  const MODE_TEXT = {
    astra: 'Astra 原生深度',
    mono: '单目深度 AI',
    demo: '演示模式',
    calibrated: '已标定',
    uncalibrated: '未标定',
    offline: '离线',
    loading: '连接中',
  };

  const REASON_TEXT = {
    out_of_range: '点击位置超出画面范围，请重新点击',
    no_disparity: '该位置没有有效视差，请换一个纹理丰富的位置',
    too_far: '该位置超出最大测距量程，请尝试更近的目标',
    no_depth_value: '该位置没有有效深度值，请换一个位置或靠近目标',
  };

  const METRIC_IDS = ['mDisparity', 'mDepth', 'mPoint', 'mSamples', 'mPixel'];

  const ELEMENT_IDS = (
    'modePill modeText fpsText resText baselineText snapshotAll ' +
    'offlineBar statusErrorBar statusErrorText ' +
    'leftTitle leftStreamChip leftImg leftView leftHint leftNotice leftNoticeTitle leftNoticeText marker markerLabel ' +
    'rightStreamChip rightImg rightView syncText framesText ' +
    'versionText optBaseline optFocal optMax ' +
    'readout distanceValue distanceUnit lockChip lockText resultState resultStateText ' +
    'mDisparity mDepth mPoint mSamples mPixel ' +
    'colormapSelect maxDepthInput settingsMsg ' +
    'recordBtn recordLabel recordTime recordPathLine recordPathText ' +
    'depthPanel depthStreamChip depthSnapshot depthImg depthView depthOff depthOffSub ' +
    'legend legendBar legendMax toasts srAnnouncer'
  ).split(' ');

  /* ---------------------------------------------------------------- *
   *  Tiny helpers
   * ---------------------------------------------------------------- */

  class ApiError extends Error {
    constructor(message, status = 0) {
      super(message);
      this.name = 'ApiError';
      this.status = status;
    }
  }

  const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
  const clamp = (v, min, max) => Math.min(max, Math.max(min, v));
  const pad2 = (n) => String(n).padStart(2, '0');

  /** Coerce JSON numbers (or numeric strings) to a finite number, else null. */
  function toNumber(v) {
    if (typeof v === 'number') return Number.isFinite(v) ? v : null;
    if (typeof v === 'string' && v.trim() !== '') {
      const n = Number(v);
      return Number.isFinite(n) ? n : null;
    }
    return null;
  }

  /** Fixed-decimal formatting; anything non-numeric becomes an em dash. */
  function fmt(v, digits) {
    const n = toNumber(v);
    return n === null ? '—' : n.toFixed(digits);
  }

  function fmtCount(v) {
    const n = toNumber(v);
    return n === null ? '—' : Math.round(n).toLocaleString('zh-CN');
  }

  function fmtMaxDepth(v) {
    if (!isNum(v)) return '—';
    const oneDp = Math.round(v * 10) / 10;
    const text = Math.abs(v - oneDp) < 1e-9 ? oneDp.toFixed(1) : String(Math.round(v * 100) / 100);
    return `${text} m`;
  }

  function fmtInputNumber(v) {
    return isNum(v) ? String(Math.round(v * 100) / 100) : '';
  }

  function fmtElapsed(ms) {
    const total = Math.max(0, Math.floor(ms / 1000));
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    return h > 0 ? `${h}:${pad2(m)}:${pad2(s)}` : `${pad2(m)}:${pad2(s)}`;
  }

  /* ---------------------------------------------------------------- *
   *  State
   * ---------------------------------------------------------------- */

  const el = {};

  const state = {
    hasStatus: false,
    offline: false,
    version: null,
    source: null,
    mode: null,
    model: null,
    refiner: null,
    calibrated: false,
    depth_enabled: false,
    width: 0,
    height: 0,
    fps: null,
    baseline_m: null,
    focal_px: null,
    max_depth_m: null,
    colormap: 'turbo',
    recording: false,
    record_path: null,
    sync_ms: null,
    frames: null,
    error: null,
  };

  let pollTimer = null;
  let reqSeq = 0;          // monotonically increasing request id
  let appliedSeq = 0;      // newest request whose response has been applied
  let failCount = 0;       // consecutive /api/status failures

  const pendingSettings = new Map();
  let settingsMsgTimer = null;

  let measureInFlight = false;
  let hasMeasured = false; // any measurement attempted since last reset
  let probe = null;        // { u, v } keyboard probe in source pixels
  let lastMarker = null;   // { u, v, mode, label }
  let wasAvailable = null; // tri-state: null / true / false

  let recordStartLocal = null;
  let recordBusy = false;
  let lastSavedPath = null;

  let announceTimer = null;

  /* ---------------------------------------------------------------- *
   *  API helper
   * ---------------------------------------------------------------- */

  async function api(url, { method = 'GET', body = undefined, timeoutMs = 6000 } = {}) {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), timeoutMs);
    let res;
    try {
      res = await fetch(url, {
        method,
        cache: 'no-store',
        credentials: 'same-origin',
        headers: body !== undefined ? { 'Content-Type': 'application/json' } : undefined,
        body: body !== undefined ? JSON.stringify(body) : undefined,
        signal: controller.signal,
      });
    } catch (err) {
      if (err && err.name === 'AbortError') throw new ApiError('请求超时，服务可能正忙', 0);
      throw new ApiError('无法连接 2eyes 服务，请确认服务正在运行', 0);
    } finally {
      window.clearTimeout(timer);
    }

    let raw = '';
    try {
      raw = await res.text();
    } catch (_) {
      raw = '';
    }
    let data = null;
    if (raw) {
      try {
        data = JSON.parse(raw);
      } catch (_) {
        data = null;
      }
    }
    if (!res.ok) {
      const msg = data && typeof data.error === 'string' && data.error.trim()
        ? data.error.trim()
        : `服务返回错误（HTTP ${res.status}）`;
      throw new ApiError(msg, res.status);
    }
    if (data === null) throw new ApiError('服务返回了无法解析的数据', res.status);
    return data;
  }

  /* ---------------------------------------------------------------- *
   *  Screen-reader announcements & toasts
   * ---------------------------------------------------------------- */

  function announce(message) {
    if (!el.srAnnouncer) return;
    window.clearTimeout(announceTimer);
    el.srAnnouncer.textContent = '';
    announceTimer = window.setTimeout(() => {
      el.srAnnouncer.textContent = message;
    }, 60);
  }

  function toast(message, type = 'info') {
    if (!el.toasts) return;
    const node = document.createElement('div');
    node.className = 'toast';
    node.dataset.type = type;
    node.setAttribute('role', type === 'error' ? 'alert' : 'status');

    const mark = document.createElement('span');
    mark.className = 'toast-mark';
    mark.setAttribute('aria-hidden', 'true');

    const text = document.createElement('span');
    text.className = 'toast-text';
    text.textContent = String(message);

    node.append(mark, text);
    el.toasts.appendChild(node);
    while (el.toasts.children.length > 4) el.toasts.firstElementChild.remove();

    const ttl = type === 'error' ? 6000 : 4200;
    window.setTimeout(() => {
      node.classList.add('is-leaving');
      window.setTimeout(() => node.remove(), 280);
    }, ttl);
  }

  /* ---------------------------------------------------------------- *
   *  Header / mode / status rendering
   * ---------------------------------------------------------------- */

  function effectiveCalibrated() {
    return !!state.calibrated && state.mode !== 'uncalibrated';
  }

  /** Orbbec Astra 原生深度 / 单目 AI 深度：只有一路彩色画面 + 深度，界面隐藏右目面板。 */
  function isNativeAstra() {
    return state.source === 'astra' || state.mode === 'astra';
  }

  function isNativeMono() {
    return state.source === 'mono' || state.mode === 'mono';
  }

  function isNativeDepthMode() {
    return isNativeAstra() || isNativeMono();
  }

  function applySourceLayout() {
    const native = isNativeDepthMode();
    const astra = isNativeAstra();
    const mono = isNativeMono();
    document.body.classList.toggle('mode-native', native);
    document.body.classList.toggle('mode-astra', astra);
    document.body.classList.toggle('mode-mono', mono);
    if (el.leftTitle) {
      if (mono) el.leftTitle.innerHTML = '单目深度 <span class="title-dot">·</span> 测距视图';
      else if (astra) el.leftTitle.innerHTML = '彩色画面 <span class="title-dot">·</span> 测距视图';
      else el.leftTitle.innerHTML = '左目 <span class="title-dot">·</span> 测距视图';
      const heading = el.leftTitle.parentElement;
      const micro = heading ? heading.querySelector('.panel-micro') : null;
      if (micro) micro.textContent = mono ? 'RGB / AI MONO DEPTH' : astra ? 'COLOR / REGISTERED' : 'LEFT / RECTIFIED';
    }
    const disparityRow = el.mDisparity ? el.mDisparity.closest('.metric') : null;
    if (disparityRow) disparityRow.hidden = native;
    if (native) {
      if (el.rightImg && el.rightImg.getAttribute('src')) el.rightImg.removeAttribute('src');
      if (el.resultStateText && typeof el.resultStateText.textContent === 'string'
          && el.resultStateText.textContent.indexOf('等待测量') === 0) {
        el.resultStateText.textContent = '等待测量 · 点击彩色画面';
      }
    } else if (el.rightImg && !el.rightImg.getAttribute('src')) {
      el.rightImg.src = `${el.rightImg.dataset.stream || '/stream/right'}?t=${Date.now()}`;
    }
  }

  function measureAvailable() {
    return state.hasStatus && effectiveCalibrated() && !!state.depth_enabled;
  }

  function modeKey() {
    if (state.offline) return 'offline';
    if (!state.hasStatus) return 'loading';
    if (state.source === 'astra' || state.mode === 'astra') return 'astra';
    if (state.source === 'mono' || state.mode === 'mono') return 'mono';
    if (state.source === 'demo' || state.mode === 'demo') return 'demo';
    if (effectiveCalibrated()) return 'calibrated';
    return 'uncalibrated';
  }

  function renderHeader() {
    const key = modeKey();
    el.modePill.dataset.mode = key;
    el.modeText.textContent = MODE_TEXT[key] || MODE_TEXT.loading;

    const live = state.hasStatus && !state.offline;
    el.fpsText.textContent = live && isNum(state.fps) ? `${state.fps.toFixed(1)} FPS` : '— FPS';
    el.resText.textContent = state.hasStatus && state.width > 0 ? `${state.width} × ${state.height}` : '— × —';
    let baselineLabel;
    if (isNativeMono()) {
      baselineLabel = `AI 单目深度 · ${state.model || 'depthpro2'}${state.refiner ? ` + ${state.refiner}` : ''}`;
    } else if (isNativeAstra()) {
      baselineLabel = state.refiner ? `原生深度 · OpenNI2 + ${state.refiner}` : '原生深度 · OpenNI2';
    } else {
      baselineLabel = state.hasStatus && isNum(state.baseline_m)
        ? `基线 ${(state.baseline_m * 1000).toFixed(1)} mm`
        : '基线 —';
    }
    el.baselineText.textContent = baselineLabel;
    applySourceLayout();
  }

  function renderAspect() {
    if (state.width > 0 && state.height > 0) {
      document.documentElement.style.setProperty('--ar', `${state.width} / ${state.height}`);
    }
  }

  function renderStatusError() {
    const msg = state.hasStatus && !state.offline && state.error ? state.error : '';
    el.statusErrorBar.hidden = !msg;
    el.statusErrorText.textContent = msg;
  }

  function renderExtras() {
    el.syncText.textContent = isNum(state.sync_ms) ? `${state.sync_ms.toFixed(1)} ms` : '—';
    el.framesText.textContent = isNum(state.frames) ? fmtCount(state.frames) : '—';
    if (state.version) {
      el.versionText.textContent = `2eyes v${String(state.version).replace(/^v/i, '')}`;
    }
  }

  /* ---------------------------------------------------------------- *
   *  Measurement result UI
   * ---------------------------------------------------------------- */

  function setLockChip(tone, text) {
    el.lockChip.dataset.tone = tone;
    el.lockText.textContent = text;
  }

  function setResultLine(tone, text) {
    el.resultState.dataset.tone = tone;
    el.resultStateText.textContent = text;
  }

  function setBigReadout(valueText, showUnit, tone) {
    el.distanceValue.textContent = valueText;
    el.distanceUnit.hidden = !showUnit;
    el.readout.dataset.tone = tone;
    el.readout.setAttribute('aria-busy', tone === 'loading' ? 'true' : 'false');
  }

  function setMetrics(values) {
    for (const id of METRIC_IDS) {
      const v = values && Object.prototype.hasOwnProperty.call(values, id) ? values[id] : '—';
      el[id].textContent = v;
    }
  }

  function showIdleResult(message) {
    setLockChip('idle', 'STANDBY');
    setBigReadout('— —', false, 'idle');
    setMetrics(null);
    setResultLine('idle', message || '等待测量 · 点击左目画面');
  }

  function showLoadingResult() {
    setLockChip('loading', 'CALC');
    setBigReadout('···', false, 'loading');
    setMetrics({ mDisparity: '…', mDepth: '…', mPoint: '—', mSamples: '…', mPixel: '—' });
    setResultLine('loading', isNativeDepthMode() ? '正在读取深度…' : '正在计算视差…');
  }

  function showValidResult(r) {
    const point = r && typeof r.point === 'object' && r.point ? r.point : {};
    const px = toNumber(point.x);
    const py = toNumber(point.y);
    const u = toNumber(r.u);
    const v = toNumber(r.v);
    const samples = toNumber(r.samples);

    setLockChip('ok', 'LOCKED');
    setBigReadout(fmt(r.distance_m, 2), true, 'ok');
    setMetrics({
      mDisparity: fmt(r.disparity_px, 2),
      mDepth: fmt(r.depth_m, 2),
      mPoint: px !== null && py !== null ? `${px.toFixed(3)} / ${py.toFixed(3)}` : '—',
      mSamples: samples !== null ? String(Math.round(samples)) : '—',
      mPixel: u !== null && v !== null ? `${u.toFixed(1)}, ${v.toFixed(1)}` : '—',
    });
    setResultLine('ok', '测距有效 · 已锁定目标');
  }

  /* ---------------------------------------------------------------- *
   *  Marker overlay (positioned in % of the source resolution)
   * ---------------------------------------------------------------- */

  function placeMarker(u, v, mode, label, animate = true) {
    const uu = toNumber(u);
    const vv = toNumber(v);
    if (uu === null || vv === null || !(state.width > 0) || !(state.height > 0)) return;

    const mx = clamp((uu / state.width) * 100, 0, 100);
    const my = clamp((vv / state.height) * 100, 0, 100);
    lastMarker = { u: uu, v: vv, mode, label: label || '' };

    el.marker.hidden = false;
    el.marker.dataset.state = mode;
    el.marker.style.setProperty('--mx', mx.toFixed(3));
    el.marker.style.setProperty('--my', my.toFixed(3));
    el.marker.classList.toggle('flip-x', mx > 62);
    el.marker.classList.toggle('flip-y', my < 24);
    el.markerLabel.textContent = label || '';
    el.markerLabel.hidden = !label;

    if (animate) {
      el.marker.classList.remove('is-fresh');
      void el.marker.offsetWidth; // restart the pulse
      el.marker.classList.add('is-fresh');
    }
  }

  function hideMarker() {
    el.marker.hidden = true;
    el.marker.classList.remove('is-fresh');
    lastMarker = null;
  }

  function resetMeasurement(message) {
    hasMeasured = false;
    probe = null;
    hideMarker();
    showIdleResult(message);
  }

  /* ---------------------------------------------------------------- *
   *  Calibration / depth availability driven UI
   * ---------------------------------------------------------------- */

  function renderAvailability() {
    const known = state.hasStatus;
    const calibrated = effectiveCalibrated();
    const depthOn = !!state.depth_enabled;
    const available = known && calibrated && depthOn;

    // Notice over the measuring view (uncalibrated, or calibrated without depth)
    const blocked = known && !available;
    el.leftNotice.hidden = !blocked;
    if (blocked) {
      el.leftNoticeTitle.textContent = !calibrated ? '未标定' : '深度不可用';
      el.leftNoticeText.textContent = !calibrated
        ? ' · 深度与测距需先完成双目标定'
        : ' · 测距暂不可用，请检查深度模型或稍后重试';
    }

    // Depth panel overlay + snapshot availability
    const depthOff = known && !depthOn;
    el.depthPanel.classList.toggle('is-depth-off', depthOff);
    el.depthOff.hidden = !depthOff;
    if (depthOff) {
      el.depthOffSub.textContent = !calibrated
        ? '完成双目标定后，这里会显示伪彩色深度图'
        : '深度功能暂未启用，请检查深度模型或稍后重试';
    }
    el.depthSnapshot.disabled = depthOff;
    const depthSnapTitle = depthOff ? '深度图不可用，无法下载深度快照' : '下载深度图快照';
    el.depthSnapshot.title = depthSnapTitle;
    el.depthSnapshot.setAttribute('aria-label', depthSnapTitle);

    if (known && wasAvailable !== available) {
      if (!available) {
        resetMeasurement(!calibrated
          ? '未标定 · 暂不能测距，请先完成双目标定'
          : '深度测距暂不可用，请稍后重试');
      } else if (wasAvailable === false) {
        resetMeasurement('等待测量 · 点击左目画面');
      }
      wasAvailable = available;
    }

    el.leftHint.hidden = !(available && !hasMeasured);
  }

  /* ---------------------------------------------------------------- *
   *  Controls (colormap / max depth / legend / optics)
   * ---------------------------------------------------------------- */

  function renderControls() {
    if (el.colormapSelect.value !== state.colormap) el.colormapSelect.value = state.colormap;

    if (!pendingSettings.has('max_depth_m') && document.activeElement !== el.maxDepthInput) {
      const next = fmtInputNumber(state.max_depth_m);
      if (el.maxDepthInput.value !== next) el.maxDepthInput.value = next;
    }

    const stops = COLORMAPS[state.colormap] || COLORMAPS.turbo;
    el.legendBar.style.background = `linear-gradient(90deg, ${stops.join(', ')})`;

    const maxText = fmtMaxDepth(state.max_depth_m);
    el.legendMax.textContent = maxText;
    el.legend.setAttribute('aria-label', `深度色标：左端为近处 0 米，右端为远处 ${maxText}`);

    el.optBaseline.textContent = isNum(state.baseline_m) ? `${(state.baseline_m * 1000).toFixed(1)} mm` : '—';
    el.optFocal.textContent = isNum(state.focal_px) ? `${state.focal_px.toFixed(1)} px` : '—';
    el.optMax.textContent = isNum(state.max_depth_m) ? fmtMaxDepth(state.max_depth_m) : '—';
  }

  function setControlMsg(text, tone) {
    el.settingsMsg.textContent = text || '';
    el.settingsMsg.dataset.tone = tone || 'idle';
    if (settingsMsgTimer) {
      window.clearTimeout(settingsMsgTimer);
      settingsMsgTimer = null;
    }
    if (tone === 'ok' || tone === 'error') {
      settingsMsgTimer = window.setTimeout(() => {
        settingsMsgTimer = null;
        el.settingsMsg.textContent = '';
        el.settingsMsg.dataset.tone = 'idle';
      }, 3200);
    }
  }

  /* ---------------------------------------------------------------- *
   *  Recording UI
   * ---------------------------------------------------------------- */

  function renderRecordPath(path) {
    const p = typeof path === 'string' && path.trim() ? path.trim() : null;
    el.recordPathLine.hidden = !p;
    if (!p) {
      el.recordPathText.textContent = '';
      el.recordPathText.removeAttribute('title');
      el.recordPathLine.removeAttribute('title');
      return;
    }
    el.recordPathText.textContent = p.length > 46 ? `…${p.slice(-45)}` : p;
    el.recordPathText.title = p;
    el.recordPathLine.title = p;
  }

  function updateRecordClock() {
    if (!recordStartLocal) {
      el.recordTime.textContent = '00:00';
      return;
    }
    el.recordTime.textContent = fmtElapsed(Date.now() - recordStartLocal);
  }

  function updateRecordUI() {
    const rec = !!state.recording;
    el.recordBtn.classList.toggle('is-recording', rec);
    el.recordBtn.setAttribute('aria-pressed', rec ? 'true' : 'false');
    el.recordBtn.setAttribute('aria-label', rec ? '停止录制' : '开始录制');
    el.recordLabel.textContent = rec ? '停止录制' : '开始录制';
    el.recordTime.hidden = !rec;
    el.recordBtn.disabled = recordBusy;
    if (rec) updateRecordClock();
    renderRecordPath(rec ? state.record_path : lastSavedPath);
  }

  /* ---------------------------------------------------------------- *
   *  Status application
   * ---------------------------------------------------------------- */

  function applyStatus(raw) {
    if (!raw || typeof raw !== 'object' || raw.ok === false) return false;
    const prev = { ...state };

    if (typeof raw.version === 'string') state.version = raw.version;
    if (raw.source === 'demo' || raw.source === 'camera' || raw.source === 'astra' || raw.source === 'mono') state.source = raw.source;
    if (raw.mode === 'demo' || raw.mode === 'calibrated' || raw.mode === 'uncalibrated' || raw.mode === 'astra' || raw.mode === 'mono') state.mode = raw.mode;
    state.model = typeof raw.model === 'string' && raw.model.trim() ? raw.model.trim() : null;
    state.refiner = typeof raw.refiner === 'string' && raw.refiner.trim() ? raw.refiner.trim() : null;
    if (typeof raw.calibrated === 'boolean') state.calibrated = raw.calibrated;
    if (typeof raw.depth_enabled === 'boolean') state.depth_enabled = raw.depth_enabled;

    if ('width' in raw || 'height' in raw) {
      const w = toNumber(raw.width);
      const h = toNumber(raw.height);
      if (w !== null && h !== null && w > 0 && h > 0) {
        state.width = Math.round(w);
        state.height = Math.round(h);
      }
    }
    if ('fps' in raw) state.fps = toNumber(raw.fps);
    if ('baseline_m' in raw) state.baseline_m = toNumber(raw.baseline_m);
    if ('focal_px' in raw) state.focal_px = toNumber(raw.focal_px);
    if ('max_depth_m' in raw) {
      const md = toNumber(raw.max_depth_m);
      if (md !== null && md > 0) state.max_depth_m = md;
    }
    if ('colormap' in raw && typeof raw.colormap === 'string' && COLORMAPS[raw.colormap]) {
      state.colormap = raw.colormap;
    }
    if ('sync_ms' in raw) state.sync_ms = toNumber(raw.sync_ms);
    if ('frames' in raw) state.frames = toNumber(raw.frames);
    if ('uptime_s' in raw) state.uptime_s = toNumber(raw.uptime_s);
    if ('error' in raw) state.error = typeof raw.error === 'string' && raw.error.trim() ? raw.error.trim() : null;

    if (!recordBusy) {
      if (typeof raw.recording === 'boolean') {
        state.recording = raw.recording;
        if (raw.recording) {
          if (!recordStartLocal) recordStartLocal = Date.now();
        } else {
          recordStartLocal = null;
        }
      }
      if (raw.record_path === null || typeof raw.record_path === 'string') {
        state.record_path = raw.record_path || null;
      }
    }

    // Keep optimistic values until the settings request settles.
    for (const [key, value] of pendingSettings) state[key] = value;

    state.hasStatus = true;

    renderHeader();
    renderAspect();
    renderAvailability();
    renderControls();
    renderExtras();
    updateRecordUI();
    renderStatusError();

    if (lastMarker && (prev.width !== state.width || prev.height !== state.height)) {
      placeMarker(lastMarker.u, lastMarker.v, lastMarker.mode, lastMarker.label, false);
    }
    return true;
  }

  /* ---------------------------------------------------------------- *
   *  /api/status polling
   * ---------------------------------------------------------------- */

  async function refreshStatus() {
    const seq = ++reqSeq;
    let data;
    try {
      data = await api('/api/status', { timeoutMs: 3500 });
      if (!data || data.ok !== true) {
        throw new ApiError((data && typeof data.error === 'string' && data.error) || '状态接口返回异常', 0);
      }
    } catch (_) {
      if (seq < appliedSeq) return false; // a newer response already won
      failCount += 1;
      if (failCount >= OFFLINE_AFTER && !state.offline) {
        state.offline = true;
        document.body.classList.add('is-offline');
        el.offlineBar.hidden = false;
        renderHeader();
        toast('与服务的连接已中断，正在自动重连…', 'error');
      }
      return false;
    }

    if (seq < appliedSeq) return false;
    appliedSeq = seq;

    const recovering = state.offline || !el.offlineBar.hidden;
    failCount = 0;
    state.offline = false;
    document.body.classList.remove('is-offline');
    el.offlineBar.hidden = true;

    applyStatus(data);
    if (recovering) toast('与服务的连接已恢复', 'success');
    return true;
  }

  async function pollTick() {
    try {
      await refreshStatus();
    } catch (_) {
      /* defensive: polling must never die */
    }
    window.clearTimeout(pollTimer);
    pollTimer = window.setTimeout(pollTick, POLL_MS);
  }

  /* ---------------------------------------------------------------- *
   *  Measuring
   * ---------------------------------------------------------------- */

  function pixelFromEvent(clientX, clientY) {
    if (!(state.width > 0) || !(state.height > 0)) return null;
    const img = el.leftImg;
    const rect = img.getBoundingClientRect();
    if (!(rect.width > 0) || !(rect.height > 0)) return null;

    // The displayed <img> uses object-fit: contain. When source and wrapper
    // aspect ratios agree (the normal case), this equals the bounding rect;
    // otherwise it crops out the letterbox so pixel mapping stays exact.
    let left = rect.left;
    let top = rect.top;
    let w = rect.width;
    let h = rect.height;
    const nw = img.naturalWidth;
    const nh = img.naturalHeight;
    if (nw > 0 && nh > 0) {
      const scale = Math.min(rect.width / nw, rect.height / nh);
      const cw = nw * scale;
      const ch = nh * scale;
      left = rect.left + (rect.width - cw) / 2;
      top = rect.top + (rect.height - ch) / 2;
      w = cw;
      h = ch;
    }
    const rx = clientX - left;
    const ry = clientY - top;
    if (rx < 0 || ry < 0 || rx > w || ry > h) return null;

    const u = clamp((rx / w) * state.width, 0, state.width - 1);
    const v = clamp((ry / h) * state.height, 0, state.height - 1);
    return { u: Math.round(u * 10) / 10, v: Math.round(v * 10) / 10 };
  }

  function showInvalid(label, message, tone) {
    const isError = tone === 'error';
    setLockChip(isError ? 'error' : 'warn', isError ? 'ERROR' : 'NO FIX');
    setBigReadout('— —', false, 'bad');
    setMetrics(null);
    setResultLine(isError ? 'error' : 'warn', message);
    if (lastMarker) {
      placeMarker(lastMarker.u, lastMarker.v, 'invalid', label);
    }
    announce(`测量失败：${message}`);
  }

  async function measureAt(u, v) {
    if (measureInFlight) return;
    if (state.offline) {
      toast('服务离线，正在自动重连，请稍后再试', 'error');
      return;
    }
    if (!state.hasStatus || !(state.width > 0) || !(state.height > 0)) {
      toast('尚未连接到 2eyes 服务，暂时无法测量', 'error');
      return;
    }

    const uu = clamp(toNumber(u) ?? state.width / 2, 0, state.width - 1);
    const vv = clamp(toNumber(v) ?? state.height / 2, 0, state.height - 1);
    probe = { u: uu, v: vv };
    hasMeasured = true;

    if (!effectiveCalibrated() || !state.depth_enabled) {
      const msg = !effectiveCalibrated()
        ? '未完成双目标定，暂不能测距。请先完成双目标定。'
        : '深度测距当前不可用，请稍后重试。';
      placeMarker(uu, vv, 'invalid', '无法测距');
      showInvalid('无法测距', msg, 'warn');
      return;
    }

    measureInFlight = true;
    placeMarker(uu, vv, 'loading', '测量中…');
    showLoadingResult();
    el.leftHint.hidden = true;
    announce('正在测量距离');

    try {
      const data = await api(
        `/api/measure?u=${encodeURIComponent(uu.toFixed(2))}&v=${encodeURIComponent(vv.toFixed(2))}`,
        { timeoutMs: 5000 }
      );
      if (!data || data.ok !== true) {
        throw new ApiError((data && typeof data.error === 'string' && data.error.trim()) || '测量失败，请稍后重试', 0);
      }

      if (!measureAvailable()) {
        placeMarker(uu, vv, 'invalid', '无法测距');
        showInvalid('无法测距', '深度测距已不可用，请稍后重试。', 'warn');
        return;
      }

      if (data.valid === true) {
        showValidResult(data);
        const distText = fmt(data.distance_m, 2);
        placeMarker(uu, vv, 'valid', `${distText} m`);
        announce(`测量完成，距离 ${distText} 米`);
      } else {
        const message = (typeof data.error === 'string' && data.error.trim())
          || REASON_TEXT[data.reason]
          || '该位置没有有效视差，请换一个纹理丰富的位置';
        const invalidLabel = isNativeDepthMode() ? '无有效深度' : '无有效视差';
        placeMarker(uu, vv, 'invalid', invalidLabel);
        showInvalid(invalidLabel, message, 'warn');
      }
    } catch (err) {
      const message = err && err.message ? err.message : '测量请求失败，请稍后重试';
      placeMarker(uu, vv, 'invalid', '测量失败');
      showInvalid('测量失败', message, 'error');
    } finally {
      measureInFlight = false;
    }
  }

  function nudgeProbe(dx, dy) {
    if (!(state.width > 0) || !(state.height > 0)) return;
    const base = probe || { u: Math.round(state.width / 2), v: Math.round(state.height / 2) };
    const stepU = Math.max(1, Math.round(state.width * 0.02));
    const stepV = Math.max(1, Math.round(state.height * 0.02));
    const u = clamp(base.u + dx * stepU, 0, state.width - 1);
    const v = clamp(base.v + dy * stepV, 0, state.height - 1);
    probe = { u, v };
    placeMarker(u, v, 'probe', `${Math.round(u)}, ${Math.round(v)}`);
  }

  /* ---------------------------------------------------------------- *
   *  Settings
   * ---------------------------------------------------------------- */

  async function applySetting(field, value) {
    if (state.offline || !state.hasStatus) {
      toast('服务未连接，设置暂时无法应用', 'error');
      renderControls();
      return;
    }
    if (pendingSettings.size > 0) {
      renderControls();
      return;
    }

    const prev = state[field];
    pendingSettings.set(field, value);
    state[field] = value;
    el.colormapSelect.disabled = true;
    el.maxDepthInput.disabled = true;
    setControlMsg('正在应用…', 'idle');
    renderControls();

    const seq = ++reqSeq;
    try {
      const res = await api('/api/settings', { method: 'POST', body: { [field]: value }, timeoutMs: 6000 });
      if (!res || res.ok !== true) {
        throw new ApiError((res && typeof res.error === 'string' && res.error.trim()) || '设置未生效', 0);
      }
      pendingSettings.delete(field);
      if (seq >= appliedSeq) {
        appliedSeq = seq;
        applyStatus(res);
      }
      setControlMsg('已应用', 'ok');
      announce('设置已应用');
    } catch (err) {
      pendingSettings.delete(field);
      state[field] = prev;
      setControlMsg('应用失败，已恢复原值', 'error');
      toast(`设置失败：${err && err.message ? err.message : '请稍后重试'}`, 'error');
      announce('设置失败，已恢复原值');
    } finally {
      pendingSettings.delete(field);
      el.colormapSelect.disabled = false;
      el.maxDepthInput.disabled = false;
      renderControls();
    }
  }

  /* ---------------------------------------------------------------- *
   *  Recording
   * ---------------------------------------------------------------- */

  async function toggleRecord() {
    if (recordBusy) return;
    if (state.offline || !state.hasStatus) {
      toast('服务未连接，暂时无法控制录制', 'error');
      return;
    }

    const action = state.recording ? 'stop' : 'start';
    recordBusy = true;
    updateRecordUI();
    const seq = ++reqSeq;

    try {
      const res = await api('/api/record', { method: 'POST', body: { action }, timeoutMs: 8000 });
      if (!res || res.ok !== true) {
        throw new ApiError((res && typeof res.error === 'string' && res.error.trim()) || '录制操作失败', 0);
      }
      appliedSeq = Math.max(appliedSeq, seq);

      if (action === 'start') {
        state.recording = true;
        state.record_path = typeof res.path === 'string' && res.path ? res.path : null;
        lastSavedPath = null;
        const elapsed = toNumber(res.elapsed_s);
        recordStartLocal = Date.now() - (elapsed !== null && elapsed > 0 ? elapsed * 1000 : 0);
        setControlMsg('录制已开始', 'ok');
        announce('录制已开始');
        toast('录制已开始', 'success');
      } else {
        state.recording = false;
        recordStartLocal = null;
        const saved = typeof res.path === 'string' && res.path.trim() ? res.path.trim() : null;
        lastSavedPath = saved;
        state.record_path = saved;
        setControlMsg('录制已停止', 'ok');
        if (saved) {
          announce('录制已停止，文件已保存');
          toast('录制已停止，文件已保存', 'success');
        } else {
          announce('录制已停止，但服务未返回保存路径');
          toast('录制已停止，但服务未返回保存路径', 'info');
        }
      }
      updateRecordUI();
      // Reconcile with the server right away; polling keeps going in parallel.
      void refreshStatus();
    } catch (err) {
      const message = err && err.message ? err.message : '请稍后重试';
      const verb = action === 'start' ? '开始' : '停止';
      setControlMsg(`录制${verb}失败`, 'error');
      toast(`录制${verb}失败：${message}`, 'error');
      announce(`录制操作失败：${message}`);
    } finally {
      recordBusy = false;
      updateRecordUI();
    }
  }

  /* ---------------------------------------------------------------- *
   *  Snapshots
   * ---------------------------------------------------------------- */

  function downloadSnapshot(view) {
    if (!['left', 'right', 'depth', 'all'].includes(view)) return;
    if (view === 'depth' && (!state.hasStatus || !state.depth_enabled)) {
      toast('深度图暂不可用，无法下载深度快照', 'error');
      return;
    }
    // Hidden anchor click: lets the server's Content-Disposition name the file
    // without navigating the workbench away.
    const a = document.createElement('a');
    a.href = `/api/snapshot?view=${encodeURIComponent(view)}`;
    a.download = '';
    a.rel = 'noopener';
    a.hidden = true;
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  /* ---------------------------------------------------------------- *
   *  MJPEG stream reconnect (retry every 2 s with cache-busting)
   * ---------------------------------------------------------------- */

  function setupStream(img, viewport, chip) {
    const base = img.dataset.stream || img.getAttribute('src') || '';
    let retryTimer = null;

    const setStalled = (stalled) => {
      img.classList.toggle('is-broken', stalled);
      viewport.classList.toggle('is-stalled', stalled);
      if (chip) chip.hidden = !stalled;
    };

    const scheduleRetry = () => {
      if (img === el.rightImg && isNativeDepthMode()) {
        setStalled(false);
        return;
      }
      setStalled(true);
      if (retryTimer) window.clearTimeout(retryTimer);
      retryTimer = window.setTimeout(() => {
        retryTimer = null;
        img.src = `${base}?t=${Date.now()}`;
      }, STREAM_RETRY_MS);
    };

    img.addEventListener('error', scheduleRetry);
    img.addEventListener('load', () => {
      if (img.naturalWidth > 0) {
        if (retryTimer) {
          window.clearTimeout(retryTimer);
          retryTimer = null;
        }
        setStalled(false);
      }
    });

    // The browser may have failed the initial request before this script ran.
    if (img.complete && img.naturalWidth === 0) scheduleRetry();
  }

  /* ---------------------------------------------------------------- *
   *  Events & init
   * ---------------------------------------------------------------- */

  function cacheElements() {
    for (const id of ELEMENT_IDS) el[id] = document.getElementById(id);
  }

  function bindEvents() {
    el.leftView.addEventListener('click', (ev) => {
      const p = pixelFromEvent(ev.clientX, ev.clientY);
      if (!p) {
        if (!state.hasStatus) toast('尚未连接到 2eyes 服务，暂时无法测量', 'error');
        return;
      }
      probe = p;
      void measureAt(p.u, p.v);
    });

    el.leftView.addEventListener('keydown', (ev) => {
      if (ev.altKey || ev.ctrlKey || ev.metaKey) return;
      let handled = true;
      switch (ev.key) {
        case 'ArrowLeft': nudgeProbe(-1, 0); break;
        case 'ArrowRight': nudgeProbe(1, 0); break;
        case 'ArrowUp': nudgeProbe(0, -1); break;
        case 'ArrowDown': nudgeProbe(0, 1); break;
        case 'Enter':
        case ' ': {
          const p = probe || { u: state.width / 2, v: state.height / 2 };
          void measureAt(p.u, p.v);
          break;
        }
        default: handled = false;
      }
      if (handled) ev.preventDefault();
    });

    document.querySelectorAll('[data-snapshot]').forEach((btn) => {
      btn.addEventListener('click', () => downloadSnapshot(btn.dataset.snapshot || ''));
    });

    el.colormapSelect.addEventListener('change', () => {
      const value = el.colormapSelect.value;
      if (!COLORMAPS[value]) {
        el.colormapSelect.value = state.colormap;
        return;
      }
      if (value === state.colormap) return;
      void applySetting('colormap', value);
    });

    const commitMaxDepth = () => {
      const raw = el.maxDepthInput.value.trim().replace(',', '.');
      const val = Number(raw);
      if (raw === '' || !Number.isFinite(val) || val < 0.5 || val > 20) {
        toast('最大深度需在 0.5 – 20 m 之间', 'error');
        el.maxDepthInput.value = fmtInputNumber(state.max_depth_m);
        return;
      }
      const rounded = Math.round(val * 100) / 100;
      if (isNum(state.max_depth_m) && rounded === state.max_depth_m) {
        el.maxDepthInput.value = fmtInputNumber(state.max_depth_m);
        return;
      }
      void applySetting('max_depth_m', rounded);
    };

    el.maxDepthInput.addEventListener('change', commitMaxDepth);
    el.maxDepthInput.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter') {
        ev.preventDefault();
        el.maxDepthInput.blur(); // fires 'change' when the value differs
      }
    });

    el.recordBtn.addEventListener('click', () => {
      void toggleRecord();
    });
  }

  function init() {
    cacheElements();
    bindEvents();

    setupStream(el.leftImg, el.leftView, el.leftStreamChip);
    setupStream(el.rightImg, el.rightView, el.rightStreamChip);
    setupStream(el.depthImg, el.depthView, el.depthStreamChip);

    el.leftHint.hidden = true;
    showIdleResult('等待测量 · 点击左目画面');
    renderHeader();
    renderControls();

    window.setInterval(() => {
      if (state.recording) updateRecordClock();
    }, 250);

    void pollTick();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init, { once: true });
  } else {
    init();
  }
})();
