// ============================================
// PlateLens 车牌识别系统 - 前端脚本：视频分析页
// @Author : YanQvQ
// @GitHub : https://github.com/YanQvQ
// @Time   : 2026-10-29
// @File   : platelens/web/static/js/video-predict.js
// ============================================

/* ==========================================================================
 * 视频预测页
 * --------------------------------------------------------------------------
 * POST /api/video 一次请求完成「抽帧 → 识别 → 去重」，
 * 返回每个关键帧的标注图与去重后的车牌列表。
 * 处理时间随视频长度增长，因此按钮在请求期间显示进度态而不是干等。
 * ========================================================================== */
(() => {
  'use strict';
  const { $, api, toast, escapeHTML, fmtMs, pct, confLevel, bindDropzone, setEngineStatus } = window.PL;

  const dropzone = $('#dropzone');
  const input = $('#file-input');
  const runBtn = $('#run-btn');
  const resetBtn = $('#reset-btn');
  const summary = $('#file-summary');
  const resultCard = $('#result-card');
  const resultBody = $('#result-body');
  const resultMeta = $('#result-meta');
  const emptyCard = $('#empty-card');
  const stepInput = $('#step-input');
  const framesInput = $('#frames-input');
  const preview = $('#preview');
  const previewVideo = $('#preview-video');
  const previewName = $('#preview-name');

  let video = null;
  let previewUrl = '';

  function showPreview(file) {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = URL.createObjectURL(file);
    previewVideo.src = previewUrl;
    previewName.textContent = `${file.name} · ${(file.size / 1024 / 1024).toFixed(2)} MB`;
    preview.hidden = false;
  }

  bindDropzone(dropzone, input, (picked) => {
    const file = picked.find((f) => f.type.startsWith('video/'));
    if (!file) { toast('请选择视频文件', 'error'); return; }
    video = file;
    summary.textContent = `${file.name} · ${(file.size / 1024 / 1024).toFixed(2)} MB`;
    runBtn.disabled = false;
    showPreview(file);
  });

  resetBtn.addEventListener('click', () => {
    video = null;
    runBtn.disabled = true;
    summary.textContent = '尚未选择视频';
    resultCard.hidden = true;
    emptyCard.hidden = false;
    if (previewUrl) { URL.revokeObjectURL(previewUrl); previewUrl = ''; }
    previewVideo.removeAttribute('src');
    previewVideo.load();
    preview.hidden = true;
  });

  runBtn.addEventListener('click', async () => {
    if (!video) return;
    runBtn.disabled = true;
    const label = runBtn.textContent;
    runBtn.textContent = '分析中…';
    const started = performance.now();
    try {
      const body = new FormData();
      body.append('video', video);
      body.append('step', stepInput.value);
      body.append('max_frames', framesInput.value);
      const data = await api('/api/video', { method: 'POST', body });

      resultMeta.textContent = `${data.frames.length} 帧 · ${data.unique_count} 个车牌 · 推理 ${fmtMs(data.total_ms)} · 端到端 ${fmtMs(performance.now() - started)}`;
      resultBody.innerHTML = render(data);
      emptyCard.hidden = true;
      resultCard.hidden = false;
      resultCard.classList.add('rise');
      resultCard.scrollIntoView({ behavior: 'smooth', block: 'start' });
      setEngineStatus(true);
      toast(`分析完成，识别到 ${data.unique_count} 个不同车牌`, data.unique_count ? 'ok' : 'error');
    } catch (err) {
      toast(err.message || '视频分析失败', 'error');
    } finally {
      runBtn.disabled = false;
      runBtn.textContent = label;
    }
  });

  function render(data) {
    const meta = data.meta || {};
    const summaryRow = `
      <div class="batch-summary">
        <div class="metric"><span>视频时长</span><b>${Number(meta.duration || 0).toFixed(1)} s</b></div>
        <div class="metric"><span>总帧数</span><b>${meta.frames ?? '—'}</b></div>
        <div class="metric"><span>分析帧数</span><b>${data.frames.length}</b></div>
        <div class="metric"><span>唯一车牌</span><b>${data.unique_count}</b></div>
      </div>`;

    const unique = data.unique.length ? `
      <div class="unique-list">
        ${data.unique.map((u) => `
          <div class="unique-card">
            <b>${escapeHTML(u.text)}</b>
            ${window.PL.plateTypeTag(u.plate_type)}
            <span class="u-meta">出现 ${u.count} 帧 · 首次 ${Number(u.first_time || 0).toFixed(1)} s</span>
            ${window.PL.confBar(u.rec_conf)}
            <span class="u-meta">识别 ${pct(u.rec_conf)} · 检测 ${pct(u.det_conf)}</span>
          </div>`).join('')}
      </div>`
      : '<div class="empty"><b>未识别到车牌</b><p>可以尝试降低置信度阈值，或改用更清晰的视频。</p></div>';

    const frames = data.frames.length ? `
      <div class="filmstrip">
        ${data.frames.map((f) => `
          <div class="frame-chip${f.plates.length ? ' hit' : ''}">
            <img src="${f.annotated}" alt="第 ${f.index} 帧，${Number(f.time || 0).toFixed(1)} 秒" loading="lazy">
            <div class="frame-meta mono">${Number(f.time || 0).toFixed(1)}s · ${f.plates.length} 块</div>
          </div>`).join('')}
      </div>`
      : '';

    return `${summaryRow}
      <div class="card-head" style="padding:0 0 10px"><div class="ch-title"><h2>去重车牌</h2></div></div>
      ${unique}
      <div class="card-head" style="padding:18px 0 10px"><div class="ch-title"><h2>关键帧</h2></div>
        <span class="hint">命中帧以蓝色标注</span></div>
      ${frames}`;
  }
})();
