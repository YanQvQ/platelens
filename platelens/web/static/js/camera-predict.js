// ============================================
// PlateLens 车牌识别系统 - 前端脚本：摄像头页
// @Author : YanQvQ
// @GitHub : https://github.com/YanQvQ
// @Time   : 2026-10-29
// @File   : platelens/web/static/js/camera-predict.js
// ============================================

/* ==========================================================================
 * 摄像头预测页
 * --------------------------------------------------------------------------
 * 浏览器的 getUserMedia 提供画面，页面按固定间隔把当前帧画到 canvas，
 * 再以 multipart 上传给 /api/camera/frame 做识别；
 * 服务端会话累计命中车牌，停止时 /api/camera/stop 返回本次汇总。
 *
 * 注意：抓帧是一个低频动作（默认每 2 秒一次），因此用 setInterval 而不是
 * requestAnimationFrame —— 我们不逐帧渲染 UI，只按节拍取一张静态图。
 * ========================================================================== */
(() => {
  'use strict';
  const { $, api, toast, escapeHTML, fmtMs, pct, setEngineStatus } = window.PL;

  const video = $('#cam-video');
  const canvas = $('#cam-canvas');
  const stage = $('#cam-stage');
  const placeholder = $('#cam-placeholder');
  const startBtn = $('#start-btn');
  const stopBtn = $('#stop-btn');
  const stateTag = $('#cam-state');
  const totalText = $('#cam-total');
  const log = $('#cam-log');
  const emptyBox = $('#cam-empty');
  const thumbs = $('#cam-thumbs');
  const intervalInput = $('#interval-input');

  let stream = null;
  let timer = null;
  let busy = false;
  let sessionCount = 0;

  startBtn.addEventListener('click', start);
  stopBtn.addEventListener('click', stop);

  async function start() {
    startBtn.disabled = true;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      video.srcObject = stream;
      await video.play().catch(() => {});
      await api('/api/camera/start', { method: 'POST' });

      stage.classList.add('is-live');
      placeholder.hidden = true;
      stopBtn.disabled = false;
      stateTag.textContent = '运行中';
      stateTag.className = 'tag ok';
      sessionCount = 0;
      log.innerHTML = '';
      totalText.textContent = '累计 0 次命中';

      const interval = Math.max(1, Math.min(10, Number(intervalInput.value) || 2)) * 1000;
      timer = setInterval(capture, interval);
      toast('摄像头已开启，每 ' + interval / 1000 + ' 秒抓帧一次', 'ok');
    } catch (err) {
      const reason = err && err.name === 'NotAllowedError'
        ? '摄像头权限被拒绝，请在浏览器地址栏的权限设置中允许后重试'
        : (err.message || '无法开启摄像头');
      toast(reason, 'error');
      startBtn.disabled = false;
      resetUi();
    }
  }

  async function capture() {
    if (busy || !video.videoWidth) return;
    busy = true;
    try {
      canvas.width = Math.min(960, video.videoWidth);
      canvas.height = Math.round(canvas.width * video.videoHeight / video.videoWidth);
      canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);

      const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.85));
      if (!blob) return;
      const body = new FormData();
      body.append('frame', blob, 'frame.jpg');
      const data = await api('/api/camera/frame', { method: 'POST', body });
      setEngineStatus(true);

      if (data.labels.length) {
        sessionCount = data.count || (sessionCount + data.labels.length);
        data.labels.forEach((text, i) => addRow(text, data.confs[i] || 0, (data.types || [])[i] || '', fmtMs(data.ms)));
        totalText.textContent = `累计 ${sessionCount} 次命中`;
        refreshThumbs();
      }
    } catch (err) {
      toast(err.message || '抓帧识别失败', 'error');
    } finally {
      busy = false;
    }
  }

  function addRow(text, conf, plateType, allTime) {
    if (emptyBox && emptyBox.parentNode === log) emptyBox.remove();
    const row = document.createElement('div');
    row.className = 'cam-row';
    row.innerHTML = `
      <b class="mono">${escapeHTML(text)}</b>
      ${window.PL.plateTypeTag(plateType)}
      <span class="tag ${conf >= 0.8 ? 'ok' : conf >= 0.6 ? 'warn' : 'err'}">${pct(conf)}</span>
      <span class="hint mono">${escapeHTML(allTime || '')}</span>`;
    log.prepend(row);
  }

  async function refreshThumbs() {
    try {
      const data = await api('/api/history?page_size=8&source=camera');
      const items = data.items || [];
      if (!items.length) return;
      thumbs.innerHTML = items.map((item) => `
        <figure class="cam-thumb">
          <img src="${item.thumb ? `/media/${item.thumb}` : ''}" alt="抓拍 ${escapeHTML(item.texts.join(' '))}" loading="lazy">
          <figcaption class="mono">${window.PL.plateTypeTag(item.plate_type)}${escapeHTML(item.texts.join(' / ') || '—')}</figcaption>
        </figure>`).join('');
    } catch { /* 缩略图是附加信息，失败不打断识别 */ }
  }

  async function stop() {
    clearInterval(timer);
    timer = null;
    try {
      const data = await api('/api/camera/stop', { method: 'POST' });
      toast(`摄像头已停止，本次命中 ${data.count} 次`, 'ok');
    } catch (err) {
      toast(err.message || '停止失败', 'error');
    }
    resetUi();
  }

  function resetUi() {
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = null;
    video.srcObject = null;
    stage.classList.remove('is-live');
    placeholder.hidden = false;
    startBtn.disabled = false;
    stopBtn.disabled = true;
    stateTag.textContent = '未开启';
    stateTag.className = 'tag';
  }

  // 离开页面时释放摄像头设备，避免指示灯常亮
  window.addEventListener('pagehide', () => {
    if (timer) clearInterval(timer);
    if (stream) stream.getTracks().forEach((t) => t.stop());
  });
})();
