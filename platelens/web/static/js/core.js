// ============================================
// PlateLens 车牌识别系统 - 前端脚本：公共前端库（window.PL）
// @Author : YanQvQ
// @GitHub : https://github.com/YanQvQ
// @Time   : 2026-10-28
// @File   : platelens/web/static/js/core.js
// ============================================

/* ==========================================================================
 * PlateLens 前端核心库（window.PL）
 * --------------------------------------------------------------------------
 * 所有页面脚本共享的工具层，只依赖原生 DOM / fetch，不引入任何构建链，
 * 保证「打开即读、改完即刷」的学习体验。
 *
 * 组成：
 *   $ / $$          DOM 查询
 *   api             fetch 封装：非 2xx 自动抛出后端 message
 *   toast           右下角通知
 *   confirmDialog   原生 <dialog> 确认框，返回 Promise<boolean>
 *   格式化            escapeHTML / fmtMs / fmtTime / pct
 *   组件工厂          confBar / charCard / bindDropzone / setEngineStatus
 *   图表辅助          svgEl（统计页自绘 SVG 用）
 * ========================================================================== */
(() => {
  'use strict';

  /* ---------- DOM ---------- */
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  /* ---------- HTTP ----------
   * Flask 的 ApiError 统一返回 {"message": "..."}，
   * 这里把它转成普通 Error，页面层直接 error.message 展示即可。
   * CSRF：写请求自动附带 meta 里的 token（后端 before_request 强制校验）。 */
  const csrfToken = () =>
    (document.querySelector('meta[name="csrf-token"]') || {}).content || '';

  async function api(url, options = {}) {
    if (!['GET', 'HEAD'].includes((options.method || 'GET').toUpperCase())) {
      options.headers = { 'X-CSRF-Token': csrfToken(), ...(options.headers || {}) };
    }
    let resp;
    try {
      resp = await fetch(url, options);
    } catch {
      throw new Error('网络请求失败，请确认服务是否在运行');
    }
    if (resp.status === 401) {
      // 登录状态失效：跳转登录页（带 next 以便登录后回来）
      const next = encodeURIComponent(location.pathname + location.search);
      location.href = `/login?next=${next}`;
      throw new Error('登录状态已失效，正在跳转登录页…');
    }
    if (!resp.ok) {
      let message = `请求失败（HTTP ${resp.status}）`;
      try {
        const data = await resp.json();
        if (data && data.message) message = data.message;
      } catch { /* 非 JSON 响应，保持默认文案 */ }
      throw new Error(message);
    }
    return resp.json();
  }

  /* ---------- 通知 ---------- */
  function toast(message, type = 'info') {
    const box = $('#toasts');
    if (!box) return;
    const el = document.createElement('div');
    el.className = `toast ${type}`;
    el.textContent = message;
    box.appendChild(el);
    setTimeout(() => {
      el.style.opacity = '0';
      el.style.transition = 'opacity .25s';
      setTimeout(() => el.remove(), 260);
    }, 3200);
  }

  /* ---------- 确认弹窗（原生 <dialog>，无依赖） ---------- */
  let dialogReady = false;
  function confirmDialog(text, title = '确认操作') {
    const dlg = $('#confirm-dialog');
    if (!dlg) return Promise.resolve(window.confirm(text));
    if (!dialogReady) {
      $('#dialog-cancel').addEventListener('click', () => dlg.close('cancel'));
      dialogReady = true;
    }
    $('#dialog-title').textContent = title;
    $('#dialog-text').textContent = text;
    dlg.showModal();
    return new Promise((resolve) => {
      $('#dialog-ok').onclick = () => { dlg.close('ok'); resolve(true); };
      dlg.onclose = () => resolve(dlg.returnValue === 'ok');
    });
  }

  /* ---------- 格式化 ---------- */
  const escapeHTML = (s) => String(s ?? '').replace(/[&<>"']/g, (ch) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  }[ch]));

  function fmtMs(ms) {
    const n = Number(ms) || 0;
    return n >= 1000 ? `${(n / 1000).toFixed(2)} s` : `${n.toFixed(0)} ms`;
  }

  function fmtTime(iso) {
    return String(iso || '').replace('T', ' ').slice(0, 16);
  }

  function pct(v, digits = 1) {
    return `${((Number(v) || 0) * 100).toFixed(digits)}%`;
  }

  /* 车牌类型：引擎按底色判定，前端只负责展示 */
  const PLATE_TYPE_LABELS = {
    fuel: '燃油',
    new_energy: '新能源',
    large: '大型车',
    other: '其他',
  };

  /* 车牌类型徽标；未知类型返回空串，避免渲染空标签 */
  function plateTypeTag(type) {
    const label = PLATE_TYPE_LABELS[type];
    return label ? `<span class="tag type-${escapeHTML(type)}">${label}</span>` : '';
  }

  /* 置信度分档：>=0.8 正常，0.6~0.8 警示，<0.6 低置信 */
  function confLevel(p) {
    const n = Number(p) || 0;
    return n >= 0.8 ? '' : n >= 0.6 ? 'mid' : 'low';
  }

  function confBar(p) {
    const n = Math.min(1, Math.max(0, Number(p) || 0));
    return `<span class="conf-bar ${confLevel(n)}"><i style="width:${(n * 100).toFixed(1)}%"></i></span>`;
  }

  /* ---------- 上传交互 ----------
   * 点击、拖拽、键盘三种入口统一到 input[type=file]，
   * 页面层只关心拿到 File 之后做什么。 */
  function bindDropzone(zone, input, onFile) {
    if (!zone || !input) return;

    zone.addEventListener('click', () => input.click());
    zone.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); }
    });
    input.addEventListener('change', () => {
      const files = Array.from(input.files || []);
      if (files.length) onFile(files);
      input.value = '';
    });
    ['dragenter', 'dragover'].forEach((ev) => zone.addEventListener(ev, (e) => {
      e.preventDefault();
      zone.classList.add('dragover');
    }));
    ['dragleave', 'drop'].forEach((ev) => zone.addEventListener(ev, (e) => {
      e.preventDefault();
      zone.classList.remove('dragover');
    }));
    zone.addEventListener('drop', (e) => {
      const files = Array.from(e.dataTransfer?.files || []);
      if (files.length) onFile(files);
    });
  }

  /* ---------- 引擎状态徽标 ----------
   * 推理成功后前端主动把「待加载」翻转为「在线」，免去刷新页面。 */
  function setEngineStatus(loaded) {
    if (!loaded) return;
    const chip = $('#engine-chip');
    if (chip) {
      chip.classList.remove('is-warn', 'is-error');
      const text = $('#engine-chip-text');
      if (text) text.textContent = '引擎就绪';
    }
    const badge = $('#engine-badge');
    if (badge) {
      badge.classList.add('ok');
      const text = $('#engine-badge-text');
      if (text) text.textContent = '在线';
    }
  }

  /* 引擎预热期间轮询 /api/health，加载完成后自动翻转状态，无需刷新页面 */
  async function watchEngineStatus() {
    const chip = $('#engine-chip');
    if (!chip || chip.dataset.warming !== 'true') return;
    for (let i = 0; i < 60; i += 1) {
      try {
        const res = await fetch('/api/health', {
          credentials: 'same-origin',
          headers: { Accept: 'application/json' },
        });
        if (!res.ok) return;
        const data = await res.json();
        if (data.engine_loaded) {
          setEngineStatus(true);
          return;
        }
        if (!data.weights_ready || !data.engine_warming) return;
      } catch (_) {
        return;
      }
      await new Promise((resolve) => setTimeout(resolve, 2000));
    }
  }

  /* ---------- SVG 构建器（统计页图表用） ----------
   * attrs 直接映射为属性；children 为已构建的节点数组。 */
  function svgEl(tag, attrs = {}, children = []) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    children.forEach((c) => el.appendChild(c));
    return el;
  }

  /* ---------- 前端生成文件下载（批量页导出 CSV 用） ---------- */
  function download(filename, text, mime = 'text/plain') {
    const blob = new Blob([text], { type: `${mime};charset=utf-8` });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  /* ---------- 主题 ----------
   * 首屏由 <head> 内联脚本定好，避免闪白；这里只接管按钮和后续切换。
   * 手动切过之后写 localStorage，不再跟随系统。 */
  function applyTheme(theme) {
    const dark = theme === 'dark';
    document.documentElement.dataset.theme = dark ? 'dark' : 'light';
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.content = dark ? '#0d1017' : '#ffffff';
    const btn = $('#theme-toggle');
    if (!btn) return;
    const label = dark ? '切换到浅色模式' : '切换到深色模式';
    btn.setAttribute('aria-pressed', dark ? 'true' : 'false');
    btn.setAttribute('aria-label', label);
    btn.title = label;
  }

  function initTheme() {
    const btn = $('#theme-toggle');
    if (!btn) return;
    applyTheme(document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light');
    btn.addEventListener('click', () => {
      const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
      try { localStorage.setItem('pl-theme', next); } catch (e) { /* 隐私模式忽略 */ }
      applyTheme(next);
    });
  }

  initTheme();
  watchEngineStatus();

  window.PL = {
    $, $$, api, toast, confirmDialog, escapeHTML,
    fmtMs, fmtTime, pct, confLevel, confBar,
    PLATE_TYPE_LABELS, plateTypeTag,
    bindDropzone, setEngineStatus, svgEl, download,
  };
})();
