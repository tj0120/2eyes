/* 2eyes · 路线测试台 (Route Lab) 前端逻辑：无外部依赖 */
(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const el = {
    statePill: $('statePill'), fpsStat: $('fpsStat'), resStat: $('resStat'), modelStat: $('modelStat'),
    routeGroups: $('routeGroups'), monoInputNote: $('monoInputNote'),
    routeBadge: $('routeBadge'), routeName: $('routeName'), routeDesc: $('routeDesc'), routeReq: $('routeReq'),
    restartBtn: $('restartBtn'),
    stateBanner: $('stateBanner'), stateSpinner: $('stateSpinner'), stateText: $('stateText'),
    leftTitle: $('leftTitle'), leftMicro: $('leftMicro'), leftView: $('leftView'), leftImg: $('leftImg'),
    leftFoot: $('leftFoot'), leftFootRight: $('leftFootRight'), marker: $('marker'), markerLabel: $('markerLabel'),
    noSignal: $('noSignal'), noSignalText: $('noSignalText'),
    measureState: $('measureState'), distanceValue: $('distanceValue'), distanceSub: $('distanceSub'),
    mDepth: $('mDepth'), mDisparity: $('mDisparity'), disparityMetric: $('disparityMetric'),
    mPoint: $('mPoint'), mSamples: $('mSamples'), mPixel: $('mPixel'),
    colormapSelect: $('colormapSelect'), maxDepthInput: $('maxDepthInput'),
    recordBtn: $('recordBtn'), recordTime: $('recordTime'), recordPathLine: $('recordPathLine'),
    recordPathText: $('recordPathText'), controlMsg: $('controlMsg'),
    snapRightBtn: $('snapRightBtn'), rightPanel: $('rightPanel'), rightTitle: $('rightTitle'),
    rightImg: $('rightImg'), rightFoot: $('rightFoot'), rightNoSignal: $('rightNoSignal'),
    depthPanel: $('depthPanel'), depthImg: $('depthImg'), depthNoSignal: $('depthNoSignal'),
    legendMax: $('legendMax'), teleGrid: $('teleGrid'), version: $('version'), toasts: $('toasts'),
  };

  const STREAM_BASE = { left: '/stream/left', right: '/stream/right', depth: '/stream/depth' };
  const STATE_TEXT = { idle: '未选择路线', loading: '加载中', running: '运行中', error: '启动失败' };

  const state = {
    routes: [],
    config: null,
    status: null,
    routeId: null,
    selected: null,
    measuring: false,
    offlineCount: 0,
    recordStartedAt: null,
    lastRecordPath: null,
    recordBusy: false,
    streamRetry: {},
    timers: { poll: null, record: null },
    lastRunKey: '',
    legendMax: 8,
  };

  const fmt = (v, d = 2) => (typeof v === 'number' && Number.isFinite(v) ? v.toFixed(d) : '—');
  function toast(message, kind = 'info') {
    const node = document.createElement('div');
    node.className = 'toast';
    node.dataset.kind = kind;
    node.textContent = message;
    el.toasts.appendChild(node);
    window.setTimeout(() => { node.classList.add('out'); window.setTimeout(() => node.remove(), 260); }, 4200);
  }
  function setMsg(text, tone = '') {
    el.controlMsg.textContent = text || '';
    el.controlMsg.dataset.tone = tone;
  }
  async function api(url, options = {}) {
    const res = await fetch(url, options);
    let data = null;
    try { data = await res.json(); } catch (_) { data = null; }
    return { res, data };
  }
  async function postJson(url, body) {
    return api(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  }

  /* ------------------------------------------------------------------ *
   * 路线列表
   * ------------------------------------------------------------------ */
  async function loadRoutes() {
    try {
      const { res, data } = await api('/api/lab/routes');
      if (!res.ok || !data || data.ok !== true) throw new Error((data && data.error) || `HTTP ${res.status}`);
      state.routes = Array.isArray(data.routes) ? data.routes : [];
      state.config = data.config || null;
      renderRoutes(true);
      if (state.config) {
        const label = { 'astra-color': 'Astra 彩色画面', camera: 'UVC 摄像头', demo: '合成演示画面' }[state.config.mono_input] || state.config.mono_input;
        el.monoInputNote.textContent = `单目输入：${label}`;
        if (!state.status) el.legendMax.textContent = `远 ${Number(state.config.max_depth_m || 8)} m`;
      }
    } catch (err) {
      el.routeGroups.innerHTML = `<div class="side-loading">无法读取路线列表：${escapeHtml(err.message || String(err))}</div>`;
    }
  }

  function escapeHtml(text) {
    return String(text == null ? '' : text).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  function renderRoutes(force = false) {
    const activeNow = state.selected || state.routeId;
    const sig = `${activeNow}|` + state.routes.map((r) => `${r.id}:${r.available ? 1 : 0}`).join(',');
    if (!force && sig === state._routesSig) return;
    state._routesSig = sig;
    const groups = [
      { key: 'single', label: '基础路线' },
      { key: 'combo', label: '技术组合' },
    ];
    const activeId = state.selected || state.routeId;
    let html = '';
    for (const g of groups) {
      const items = state.routes.filter((r) => r.group === g.key);
      if (!items.length) continue;
      html += `<div class="group-title">${g.label}</div>`;
      for (const r of items) {
        const active = r.id === activeId;
        const disabled = !r.available;
        const badge = r.badge ? `<span class="badge" data-kind="${escapeHtml(r.badge)}">${escapeHtml(r.badge)}</span>` : '';
        const reqs = (r.requires || []).map((x) => `<span class="ri-chip">${escapeHtml(x)}</span>`).join('');
        html += `
          <button type="button" class="route-item${active ? ' is-active' : ''}" data-route="${escapeHtml(r.id)}"
            ${disabled ? 'disabled' : ''} aria-pressed="${active}" title="${disabled ? escapeHtml(r.reason || '不可用') : '启动并测试该路线'}">
            <div class="ri-top"><span class="ri-name">${escapeHtml(r.name)}</span>${badge}
              <span class="ri-state">${disabled ? '不可用' : (active ? '当前' : '可用')}</span></div>
            <div class="ri-desc">${escapeHtml(r.description)}</div>
            ${reqs ? `<div class="ri-req">${reqs}</div>` : ''}
            ${disabled && r.reason ? `<div class="ri-reason">${escapeHtml(r.reason)}</div>` : ''}
          </button>`;
      }
    }
    el.routeGroups.innerHTML = html || '<div class="side-loading">没有可用的路线</div>';
  }

  el.routeGroups.addEventListener('click', (ev) => {
    const btn = ev.target.closest('[data-route]');
    if (!btn || btn.disabled) return;
    selectRoute(btn.dataset.route);
  });

  async function selectRoute(routeId, force = false) {
    if (!routeId) return;
    if (!force && state.routeId === routeId && state.status && state.status.state === 'running' && !state.selected) return;
    state.selected = routeId;
    renderRoutes();
    resetReadout();
    clearMarker();
    setMsg('');
    try {
      const { res, data } = await postJson('/api/lab/select', { route: routeId });
      if (!res.ok || !data || data.ok !== true) {
        const msg = (data && data.error) || `启动失败（HTTP ${res.status}）`;
        state.selected = null; renderRoutes(); toast(msg, 'error');
        return;
      }
      applyStatus(data);
    } catch (err) {
      state.selected = null; renderRoutes(); toast(`无法连接测试台服务：${err.message || err}`, 'error');
    }
  }

  el.restartBtn.addEventListener('click', () => {
    const id = state.routeId || state.selected;
    if (id) { selectRoute(id, true); }
  });

  /* ------------------------------------------------------------------ *
   * 状态轮询与渲染
   * ------------------------------------------------------------------ */
  function schedulePoll(delay = 700) {
    if (state.timers.poll) window.clearTimeout(state.timers.poll);
    state.timers.poll = window.setTimeout(refreshStatus, delay);
  }

  async function refreshStatus() {
    try {
      const { res, data } = await api('/api/lab/status');
      if (!res.ok || !data || data.ok !== true) throw new Error((data && data.error) || `HTTP ${res.status}`);
      state.offlineCount = 0;
      applyStatus(data);
      schedulePoll(data.state === 'loading' ? 450 : 800);
    } catch (err) {
      state.offlineCount += 1;
      if (state.offlineCount >= 3) showBanner('error', `无法连接测试台服务：${err.message || err}。请确认 2eyes lab 仍在运行。`);
      schedulePoll(1500);
    }
  }

  function showBanner(kind, text, spinner = false) {
    if (!text) { el.stateBanner.hidden = true; return; }
    el.stateBanner.hidden = false;
    el.stateBanner.dataset.kind = kind || 'info';
    el.stateSpinner.hidden = !spinner;
    el.stateText.textContent = text;
  }

  function setStatePill(key) {
    el.statePill.dataset.state = key;
    el.statePill.textContent = STATE_TEXT[key] || key;
  }

  function applyStatus(st) {
    if (!st || typeof st !== 'object') return;
    const prev = state.status || {};
    state.status = st;
    const routeId = st.route_id || null;
    if (st.state === 'running' || st.state === 'error') {
      if (routeId !== state.routeId) { clearMarker(); resetReadout(); }
      state.routeId = routeId;
    } else if (routeId) {
      state.routeId = routeId;
    }
    if (st.state !== 'loading') state.selected = null;

    const meta = state.routes.find((r) => r.id === (routeId || state.selected));
    if (meta) {
      el.routeBadge.textContent = meta.badge || (meta.group === 'combo' ? '组合' : '路线');
      el.routeBadge.dataset.kind = meta.badge || (meta.group === 'combo' ? '组合' : '');
      el.routeName.textContent = meta.name;
      el.routeDesc.textContent = meta.description;
      el.routeReq.innerHTML = (meta.requires || []).map((x) => `<span class="ri-chip">${escapeHtml(x)}</span>`).join('');
      el.restartBtn.disabled = !(routeId || state.selected) || !meta.available;
    }
    const loading = st.state === 'loading';
    const errored = st.state === 'error' || (st.state === 'running' && !!st.error && !st.width);
    setStatePill(st.state || 'idle');
    renderRoutes();

    const running = st.state === 'running' && !st.error;
    if (st.state === 'idle') {
      showBanner('', '');
    } else if (loading) {
      const ms = typeof st.loading_ms === 'number' ? `（已等待 ${(st.loading_ms / 1000).toFixed(1)} s）` : '';
      showBanner('loading', `正在启动「${meta ? meta.name : routeId}」：加载模型 / 打开设备…${ms}\n首次加载会下载权重（Depth Pro 2-S 约 190 MB，LingBot 约 1.28 GB，Lotus 约 5.2 GB），请稍候。`, true);
    } else if (st.state === 'error') {
      showBanner('error', `路线启动失败：${st.error || '未知错误'}`);
    } else if (st.state === 'running' && st.error) {
      showBanner('error', `路线运行出错：${st.error}`);
    } else if (st.state === 'running' && st.refine_error) {
      showBanner('warn', `预览正常（原始深度），但深度增强出错：${st.refine_error}`);
    } else {
      showBanner('', '');
    }

    // ---- 顶部状态 ----
    el.fpsStat.textContent = running && typeof st.fps === 'number' ? `${st.fps.toFixed(1)} FPS` : '— FPS';
    el.resStat.textContent = st.width > 0 ? `${st.width} × ${st.height}` : '— × —';
    const modelBits = [];
    if (st.model) modelBits.push(st.model);
    if (st.refiner) modelBits.push(`+ ${st.refiner}`);
    el.modelStat.textContent = modelBits.length ? modelBits.join(' ') : (meta ? meta.name : '—');

    // ---- 布局与标题 ----
    const native = !!st.native_depth || st.source === 'astra' || st.source === 'mono';
    const mono = st.source === 'mono' || st.mode === 'mono';
    const astra = st.source === 'astra' || st.mode === 'astra';
    document.body.classList.toggle('native-mode', native);
    el.leftTitle.textContent = mono ? '单目深度 · 测距视图' : astra ? '彩色画面 · 测距视图' : '左目 · 测距视图';
    el.leftMicro.textContent = mono ? 'RGB / AI MONO DEPTH' : astra ? 'COLOR / REGISTERED' : 'LEFT / RECTIFIED';
    el.disparityMetric.hidden = native || !!st.refiner;
    el.snapRightBtn.disabled = !running || native;

    if (st.width > 0 && st.height > 0) {
      const ar = `${st.width} / ${st.height}`;
      document.documentElement.style.setProperty('--ar', ar);
      el.leftView.style.aspectRatio = ar;
    }

    // ---- 视图提示 ----
    const showNoSignal = !running;
    el.noSignal.hidden = !showNoSignal;
    if (showNoSignal) {
      el.noSignalText.textContent = st.state === 'loading' ? '正在加载路线…'
        : st.state === 'error' ? '路线启动失败 — 详见上方错误信息'
        : '请选择左侧一条路线开始测试';
    }
    el.noSignal.style.pointerEvents = showNoSignal ? 'auto' : 'none';
    el.rightNoSignal.hidden = running || native;
    el.depthNoSignal.hidden = running;
    if (!running) el.depthNoSignal.lastElementChild.textContent = '—';
    el.leftView.classList.toggle('clickable', running && !!st.depth_enabled);
    el.leftView.setAttribute('aria-disabled', running && st.depth_enabled ? 'false' : 'true');

    // ---- 控制可用性 ----
    el.colormapSelect.disabled = !running;
    el.maxDepthInput.disabled = !running;
    el.recordBtn.disabled = !running || state.recordBusy;
    document.querySelectorAll('[data-snap]').forEach((btn) => {
      if (btn.dataset.snap === 'right') { btn.disabled = !running || native; return; }
      btn.disabled = !running;
    });

    // ---- 同步控件值 ----
    if (running) {
      if (st.colormap && [...el.colormapSelect.options].some((o) => o.value === st.colormap) && document.activeElement !== el.colormapSelect) {
        el.colormapSelect.value = st.colormap;
      }
      if (typeof st.max_depth_m === 'number' && document.activeElement !== el.maxDepthInput) {
        el.maxDepthInput.value = String(Math.round(st.max_depth_m * 100) / 100);
      }
      if (typeof st.max_depth_m === 'number') {
        state.legendMax = st.max_depth_m;
        el.legendMax.textContent = `远 ${Math.round(st.max_depth_m * 100) / 100} m`;
      }
    }

    // ---- 录像 UI ----
    renderRecordUI(st, running);

    // ---- 页脚与遥测 ----
    el.leftFoot.textContent = running
      ? (st.source === 'astra' ? 'Astra 原生深度（OpenNI2）· 无需标定' : st.source === 'mono' ? '单目 AI 深度 · 米制深度由模型给出' : st.source === 'demo' ? '合成演示场景 · 几何双目 SGBM' : '双 USB 摄像头 · SGBM 立体匹配')
      : '像素坐标基于当前路线输入分辨率';
    el.leftFootRight.textContent = running ? `模式：${st.mode || '—'}` : '';
    el.rightFoot.textContent = running ? `双目同步差：${typeof st.sync_ms === 'number' ? st.sync_ms.toFixed(1) + ' ms' : '—'}` : '—';
    renderTelemetry(st, running);
    // 路线进入运行（首次启动 / 切换 / 从错误恢复）时重新建立 MJPEG 连接，确保画面立即刷新
    if (running && (prev.state !== 'running' || prev.route_id !== st.route_id)) {
      reconnectStreams(native);
    }
    if (st.version) el.version.textContent = `2eyes v${st.version} · 路线测试台`;
    if (st.source && state.lastRunKey !== `${st.route_id}:${st.state}`) state.lastRunKey = `${st.route_id}:${st.state}`;
  }

  function renderTelemetry(st, running) {
    const items = [];
    const add = (k, v, cls = '') => items.push(`<div class="tele-item"><span class="k">${escapeHtml(k)}</span><span class="v ${cls}" title="${escapeHtml(v)}">${escapeHtml(v)}</span></div>`);
    add('路线', st.route_id || '—');
    add('输入源', running ? (st.source || '—') : '—');
    add('模式', running ? (st.mode || '—') : '—');
    add('单目模型', running ? (st.model || '—') : '—');
    add('增强器', st.refiner ? `${st.refiner}${st.refiner_model ? ' · ' + st.refiner_model : ''}` : '—');
    if (st.refiner) {
      add('增强进度', st.refine_async ? `异步 · 已增强 ${st.refined_frames || 0} 帧` : `同步 · ${st.refined_frames || 0} 帧`, (st.refined_frames || 0) > 0 ? 'ok' : '');
      if (st.refine_error) add('增强错误', st.refine_error, 'bad');
    }
    add('采集 FPS', running && typeof st.fps === 'number' ? st.fps.toFixed(2) : '—');
    add('已发布帧', running && typeof st.frames === 'number' ? String(st.frames) : '—');
    add('焦距 fx', st.focal_px != null ? `${Number(st.focal_px).toFixed(1)} px` : '—');
    add('基线', st.baseline_m != null ? `${(st.baseline_m * 1000).toFixed(1)} mm` : (st.native_depth ? '原生深度（无基线）' : '—'));
    add('分辨率', st.width > 0 ? `${st.width} × ${st.height}` : '—');
    add('最大量程', st.max_depth_m != null ? `${st.max_depth_m} m` : '—');
    add('录像', st.recording ? `录制中${st.record_path ? ' · ' + st.record_path : ''}` : '未录制', st.recording ? 'warn' : '');
    if (st.error) add('管线错误', st.error, 'bad');
    el.teleGrid.innerHTML = items.join('');
  }

  /* ------------------------------------------------------------------ *
   * 测量
   * ------------------------------------------------------------------ */
  function setMeasureChip(tone, text) {
    el.measureState.dataset.tone = tone;
    el.measureState.textContent = text;
  }
  function resetReadout() {
    setMeasureChip('idle', '等待');
    el.distanceValue.textContent = '— —';
    el.distanceSub.textContent = state.status && state.status.state === 'running' ? '点击左侧画面测距' : '点击左侧画面测距';
    el.distanceSub.dataset.tone = '';
    [el.mDepth, el.mDisparity, el.mPoint, el.mSamples, el.mPixel].forEach((n) => { n.textContent = '—'; });
  }
  function clearMarker() { el.marker.hidden = true; state.marker = null; }
  function placeMarker(u, v, label, kind) {
    const st = state.status || {};
    const w = st.width || 1, h = st.height || 1;
    el.marker.style.left = `${Math.max(0, Math.min(100, (u / w) * 100))}%`;
    el.marker.style.top = `${Math.max(0, Math.min(100, (v / h) * 100))}%`;
    el.markerLabel.textContent = label;
    el.marker.classList.toggle('is-invalid', kind !== 'valid');
    el.marker.hidden = false;
    state.marker = { u, v };
  }
  function showValid(d) {
    setMeasureChip('ok', '已测距');
    el.distanceValue.textContent = fmt(d.distance_m, 2);
    el.distanceSub.textContent = '测距有效 · 已锁定目标';
    el.distanceSub.dataset.tone = 'ok';
    el.mDepth.textContent = d.depth_m != null ? `${fmt(d.depth_m, 2)} m` : '—';
    el.mDisparity.textContent = d.disparity_px != null ? `${fmt(d.disparity_px, 2)} px` : '—';
    el.mPoint.textContent = d.point ? `${fmt(d.point.x, 3)} / ${fmt(d.point.y, 3)} m` : '—';
    el.mSamples.textContent = typeof d.samples === 'number' ? String(d.samples) : '—';
    el.mPixel.textContent = `${fmt(d.u, 1)}, ${fmt(d.v, 1)}`;
  }
  function showInvalid(message) {
    setMeasureChip('warn', '无有效深度');
    el.distanceValue.textContent = '— —';
    el.distanceSub.textContent = message || '该位置没有有效深度值，请换一个位置或靠近目标';
    el.distanceSub.dataset.tone = 'warn';
    [el.mDepth, el.mDisparity, el.mPoint, el.mSamples, el.mPixel].forEach((n) => { n.textContent = '—'; });
  }

  async function measureAt(u, v) {
    const st = state.status;
    if (!st || st.state !== 'running') { toast('请先选择并等待路线运行', 'error'); return; }
    if (!st.width || !st.height || u < 0 || v < 0 || u >= st.width || v >= st.height) { toast('点击位置超出画面范围', 'error'); return; }
    if (!st.depth_enabled) {
      setMeasureChip('warn', '无深度');
      el.distanceSub.textContent = '该路线当前没有深度图（未标定或已关闭深度）';
      el.distanceSub.dataset.tone = 'warn';
      placeMarker(u, v, '无深度', 'invalid');
      return;
    }
    if (state.measuring) return;
    state.measuring = true;
    setMeasureChip('idle', '计算中');
    el.distanceSub.textContent = '正在读取深度…';
    el.distanceSub.dataset.tone = '';
    try {
      const { res, data } = await api(`/api/measure?u=${encodeURIComponent(u.toFixed(2))}&v=${encodeURIComponent(v.toFixed(2))}`);
      if (!res.ok || !data || data.ok !== true) {
        const msg = (data && data.error) || `测量失败（HTTP ${res.status}）`;
        setMeasureChip('error', '失败');
        el.distanceValue.textContent = '— —';
        el.distanceSub.textContent = msg; el.distanceSub.dataset.tone = 'error';
        placeMarker(u, v, '无结果', 'invalid');
        return;
      }
      if (data.valid === true) {
        showValid(data);
        placeMarker(u, v, `${fmt(data.distance_m, 2)} m`, 'valid');
      } else {
        showInvalid(data.error || '该位置没有有效深度值，请换一个位置或靠近目标');
        placeMarker(u, v, '无有效深度', 'invalid');
      }
    } catch (err) {
      setMeasureChip('error', '失败');
      el.distanceSub.textContent = `测量请求失败：${err.message || err}`; el.distanceSub.dataset.tone = 'error';
    } finally {
      state.measuring = false;
    }
  }

  el.leftView.addEventListener('click', (ev) => {
    const st = state.status;
    if (!st || st.state !== 'running' || !st.width || !st.height) return;
    const rect = el.leftImg.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const u = ((ev.clientX - rect.left) / rect.width) * st.width;
    const v = ((ev.clientY - rect.top) / rect.height) * st.height;
    measureAt(u, v);
  });
  el.leftView.addEventListener('keydown', (ev) => {
    if (ev.key !== 'Enter' && ev.key !== ' ') return;
    const st = state.status;
    if (!st || st.state !== 'running' || !st.width) return;
    ev.preventDefault();
    measureAt(st.width / 2, st.height / 2);
  });

  /* ------------------------------------------------------------------ *
   * 控制：settings / 录像 / 快照
   * ------------------------------------------------------------------ */
  el.colormapSelect.addEventListener('change', async () => {
    const val = el.colormapSelect.value;
    try {
      const { res, data } = await postJson('/api/settings', { colormap: val });
      if (!res.ok || !data || data.ok !== true) throw new Error((data && data.error) || `HTTP ${res.status}`);
      setMsg(`伪彩色映射已切换为 ${val}`, 'ok');
    } catch (err) {
      setMsg(`切换失败：${err.message || err}`, 'error');
      if (state.status && state.status.colormap) el.colormapSelect.value = state.status.colormap;
    }
  });

  el.maxDepthInput.addEventListener('change', async () => {
    const val = Number(el.maxDepthInput.value);
    if (!Number.isFinite(val) || val < 0.5 || val > 50) {
      setMsg('最大深度需在 0.5 ~ 50 米之间', 'error');
      if (state.status && state.status.max_depth_m) el.maxDepthInput.value = String(state.status.max_depth_m);
      return;
    }
    try {
      const { res, data } = await postJson('/api/settings', { max_depth_m: val });
      if (!res.ok || !data || data.ok !== true) throw new Error((data && data.error) || `HTTP ${res.status}`);
      setMsg(`最大深度已设为 ${val} m`, 'ok');
      el.legendMax.textContent = `远 ${val} m`;
    } catch (err) {
      setMsg(`修改失败：${err.message || err}`, 'error');
      if (state.status && state.status.max_depth_m) el.maxDepthInput.value = String(state.status.max_depth_m);
    }
  });

  function renderRecordUI(st, running) {
    const rec = running && !!st.recording;
    el.recordBtn.textContent = rec ? '■ 停止录制' : '● 开始录制';
    el.recordBtn.classList.toggle('is-recording', rec);
    el.recordBtn.disabled = !running || state.recordBusy;
    if (rec && !state.recordStartedAt) state.recordStartedAt = Date.now();
    if (!rec) state.recordStartedAt = null;
    el.recordTime.hidden = !rec;
    if (rec) updateRecordClock();
    const path = state.lastRecordPath || (rec ? st.record_path : null) || st.record_path;
    el.recordPathLine.hidden = !path;
    if (path) { el.recordPathText.textContent = path; el.recordPathText.title = path; }
  }
  function updateRecordClock() {
    if (!state.recordStartedAt) return;
    const s = Math.max(0, Math.floor((Date.now() - state.recordStartedAt) / 1000));
    el.recordTime.textContent = `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
  }
  if (state.recordStartedAt === null) state.timers.record = window.setInterval(() => { if (state.recordStartedAt) updateRecordClock(); }, 250);

  el.recordBtn.addEventListener('click', async () => {
    const st = state.status;
    if (!st || st.state !== 'running' || state.recordBusy) return;
    const action = st.recording ? 'stop' : 'start';
    state.recordBusy = true; el.recordBtn.disabled = true;
    try {
      const { res, data } = await postJson('/api/record', { action });
      if (!res.ok || !data || data.ok !== true) throw new Error((data && data.error) || `HTTP ${res.status}`);
      if (action === 'start') {
        state.recordStartedAt = Date.now(); state.lastRecordPath = data.path || null;
        setMsg(`已开始录制${data.path ? '：' + data.path : ''}`, 'ok');
      } else {
        state.recordStartedAt = null;
        if (data.path) state.lastRecordPath = data.path;
        setMsg(`已停止录制${data.path ? '：' + data.path : ''}`, 'ok');
      }
    } catch (err) {
      setMsg(`录像操作失败：${err.message || err}`, 'error');
      toast(`录像操作失败：${err.message || err}`, 'error');
    } finally {
      state.recordBusy = false;
      if (state.status) renderRecordUI(state.status, state.status.state === 'running' && !state.status.error);
    }
  });

  document.querySelectorAll('[data-snap]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const st = state.status;
      if (!st || st.state !== 'running') { toast('请先选择并等待路线运行', 'error'); return; }
      const view = btn.dataset.snap;
      if (view === 'right' && (st.native_depth || st.source === 'astra' || st.source === 'mono')) { toast('该路线没有第二视角', 'info'); return; }
      window.location.href = `/api/snapshot?view=${encodeURIComponent(view)}`;
    });
  });

  /* ------------------------------------------------------------------ *
   * 图像流重连
   * ------------------------------------------------------------------ */
  function setupStream(img, key) {
    img.addEventListener('error', () => {
      if (state.streamRetry[key]) window.clearTimeout(state.streamRetry[key]);
      state.streamRetry[key] = window.setTimeout(() => {
        img.src = `${STREAM_BASE[key]}?t=${Date.now()}`;
      }, 2000);
    });
  }
  function startStreams() {
    el.leftImg.src = `${STREAM_BASE.left}?t=${Date.now()}`;
    el.rightImg.src = `${STREAM_BASE.right}?t=${Date.now()}`;
    el.depthImg.src = `${STREAM_BASE.depth}?t=${Date.now()}`;
  }
  function reconnectStreams(native) {
    const t = Date.now();
    el.leftImg.src = `${STREAM_BASE.left}?t=${t}`;
    el.depthImg.src = `${STREAM_BASE.depth}?t=${t + 1}`;
    if (!native) el.rightImg.src = `${STREAM_BASE.right}?t=${t + 2}`;
  }

  /* ------------------------------------------------------------------ *
   * 初始化
   * ------------------------------------------------------------------ */
  async function init() {
    setupStream(el.leftImg, 'left');
    setupStream(el.rightImg, 'right');
    setupStream(el.depthImg, 'depth');
    startStreams();
    state.recordStartedAt = null;
    await loadRoutes();
    await refreshStatus();
  }

  init();
})();
