// ============================================
// PlateLens 车牌识别系统 - 前端脚本：图片识别页
// @Author : YanQvQ
// @GitHub : https://github.com/YanQvQ
// @Time   : 2026-10-29
// @File   : platelens/web/static/js/img-predict.js
// ============================================

/* ==========================================================================
 * 图片预测页：单张 / 批量两种模式共用一套上传与结果渲染
 * --------------------------------------------------------------------------
 * 单张走 /api/recognize，返回标注图 + 每个车牌的裁剪与逐字符置信度，
 * 用来展示「检测 → 矫正 → 识别」流水线；
 * 批量走 /api/batch，单次张数上限由系统设置（batch_max_files）控制，
 * 返回每张的标注缩略图与车牌列表。
 * ========================================================================== */
(() => {
  'use strict';
  const { $, $$, api, toast, escapeHTML, fmtMs, pct, confLevel, confBar, plateTypeTag, bindDropzone, setEngineStatus } = window.PL;

  const dropzone = $('#dropzone');
  const input = $('#file-input');
  const runBtn = $('#run-btn');
  const resetBtn = $('#reset-btn');
  const confInput = $('#conf-input');
  const summary = $('#file-summary');
  const resultCard = $('#result-card');
  const resultBody = $('#result-body');
  const resultMeta = $('#result-meta');
  const resultTitle = $('#result-title');
  const emptyCard = $('#empty-card');
  const modeTag = $('#dz-mode-tag');
  const modeHint = $('#mode-hint');
  const preview = $('#preview');

  const batchMax = Number(dropzone?.dataset.maxBatch) || 24;
  const MODES = {
    single: { multiple: false, max: 1, hint: '单张模式便于逐步看清检测 → 矫正 → 识别。' },
    batch: { multiple: true, max: batchMax, hint: `批量模式一次最多 ${batchMax} 张，完成后给出汇总与逐张结果。` },
  };
  let mode = 'single';
  let files = [];
  let previewUrls = [];

  /* ---------- 模式切换 ---------- */
  function applyMode(next) {
    mode = next;
    input.multiple = MODES[next].multiple;
    modeTag.textContent = next === 'single' ? '单张' : '批量';
    modeHint.textContent = MODES[next].hint;
    $$('.seg button').forEach((btn) => {
      const on = btn.id === `tab-${next}`;
      btn.classList.toggle('cur', on);
      btn.setAttribute('aria-selected', String(on));
    });
    files = [];
    refresh();
  }

  $$('.seg button').forEach((btn) => btn.addEventListener('click', () => {
    applyMode(btn.id === 'tab-batch' ? 'batch' : 'single');
  }));

  /* ---------- 选择文件 ---------- */
  bindDropzone(dropzone, input, (picked) => {
    const limit = MODES[mode].max;
    const images = picked.filter((f) => f.type.startsWith('image/'));
    if (!images.length) { toast('请选择图片文件', 'error'); return; }
    if (images.length > limit) toast(`一次最多 ${limit} 张，已截取前 ${limit} 张`, 'info');
    files = images.slice(0, limit);
    refresh();
  });

  function refresh() {
    const ready = files.length > 0;
    runBtn.disabled = !ready;
    renderPreview();
    if (!ready) {
      summary.textContent = '尚未选择文件';
      return;
    }
    summary.textContent = files.length === 1
      ? `${files[0].name} · ${(files[0].size / 1024 / 1024).toFixed(2)} MB`
      : `已选择 ${files.length} 张图片，合计 ${(files.reduce((s, f) => s + f.size, 0) / 1024 / 1024).toFixed(2)} MB`;
  }

  /* 选择后立刻显示缩略图，避免只有文件名、看不到待识别内容 */
  function renderPreview() {
    previewUrls.forEach((url) => URL.revokeObjectURL(url));
    previewUrls = [];
    if (!files.length) {
      preview.innerHTML = '';
      preview.hidden = true;
      return;
    }
    preview.hidden = false;
    preview.classList.toggle('is-single', files.length === 1);
    preview.innerHTML = files.map((file, index) => {
      const url = URL.createObjectURL(file);
      previewUrls.push(url);
      return `<div class="preview-item">
        <img src="${url}" alt="待识别图片 ${escapeHTML(file.name)}">
        <span class="preview-name" title="${escapeHTML(file.name)}">${escapeHTML(file.name)}</span>
        ${mode === 'batch' ? `<button class="preview-remove" type="button" data-index="${index}" aria-label="移除 ${escapeHTML(file.name)}">×</button>` : ''}
      </div>`;
    }).join('');
  }

  preview.addEventListener('click', (event) => {
    const btn = event.target.closest('.preview-remove');
    if (!btn) return;
    files.splice(Number(btn.dataset.index), 1);
    refresh();
  });

  resetBtn.addEventListener('click', () => {
    files = [];
    refresh();
    resultCard.hidden = true;
    emptyCard.hidden = false;
    toast('已清空当前选择', 'info');
  });

  /* ---------- 执行识别 ---------- */
  runBtn.addEventListener('click', async () => {
    if (!files.length) return;
    runBtn.disabled = true;
    runBtn.dataset.busy = '1';
    const started = performance.now();
    try {
      if (mode === 'single') await runSingle(files[0]);
      else await runBatch(files);
      setEngineStatus(true);
    } catch (err) {
      toast(err.message || '识别失败', 'error');
    } finally {
      delete runBtn.dataset.busy;
      runBtn.disabled = false;
      resultMeta.textContent += resultMeta.textContent ? ` · 端到端 ${fmtMs(performance.now() - started)}` : '';
    }
  });

  async function runSingle(file) {
    const body = new FormData();
    body.append('image', file);
    body.append('conf', confInput.value);
    const data = await api('/api/recognize', { method: 'POST', body });
    resultTitle.textContent = '单张识别结果';
    resultMeta.textContent = `${data.num_plates} 块车牌 · ${fmtMs(data.ms)}`;
    resultBody.innerHTML = renderPipeline(data);
    reveal();
    toast(data.num_plates ? `识别到 ${data.num_plates} 块车牌` : '未检出车牌，可尝试降低阈值', data.num_plates ? 'ok' : 'error');
  }

  async function runBatch(list) {
    const body = new FormData();
    list.forEach((f) => body.append('images', f));
    const data = await api('/api/batch', { method: 'POST', body });
    resultTitle.textContent = '批量识别结果';
    resultMeta.textContent = `${data.count} 张 · 命中 ${data.with_plate} 张 · 平均 ${fmtMs(data.avg_ms)}`;
    resultBody.innerHTML = renderBatch(data);
    reveal();
    toast(`批量完成：${data.count} 张，${data.with_plate} 张检出车牌`, 'ok');
  }

  function reveal() {
    emptyCard.hidden = true;
    resultCard.hidden = false;
    resultCard.classList.add('rise');
    resultCard.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  /* ---------- 结果渲染 ---------- */
  function plateStrip(plates) {
    if (!plates.length) return '<p class="hint">未检出车牌区域</p>';
    return `<div class="plate-strip">${plates.map((p) => `
      <div class="plate-crop">
        ${p.crop ? `<img src="${p.crop}" alt="车牌 ${escapeHTML(p.text)} 的裁剪">` : ''}
        <em class="mono">${escapeHTML(p.text || '—')}</em>
        ${plateTypeTag(p.plate_type)}
        ${p.valid === false ? '<span class="tag err">格式待核</span>' : ''}
        <span class="hint mono">${pct(p.rec_conf)}</span>
      </div>`).join('')}</div>`;
  }

  function charCards(plates) {
    if (!plates.length) return '';
    return `<div class="char-cards">${plates.map((p) => `
      <div class="char-group">
        <div class="char-group-head">
          <b class="mono">${escapeHTML(p.text || '—')}</b>
          ${plateTypeTag(p.plate_type)}
          ${p.valid === false ? '<span class="tag err">格式待核</span>' : ''}
          <span class="hint">识别置信度 ${pct(p.rec_conf)} · 检测 ${pct(p.det_conf)}</span>
        </div>
        <div class="char-row">
          ${(p.chars || []).map((c) => `
            <div class="char-card ${confLevel(c.conf)}">
              <b>${escapeHTML(c.ch)}</b>
              ${confBar(c.conf)}
              <span class="pct">${pct(c.conf, 0)}</span>
            </div>`).join('') || '<span class="hint">未返回字符级置信度</span>'}
        </div>
      </div>`).join('')}</div>`;
  }

  function renderPipeline(data) {
    return `
      <div class="pipeline stagger">
        <div class="pipe-stage">
          <div class="pipe-stage-head"><span class="stage-no">1</span><span class="stage-name">检测</span>
            <span class="stage-hint">${data.num_plates} 个候选框 · 点击查看大图</span></div>
          <div class="pipe-stage-body">
            <div class="det-frame"><a href="${data.annotated}" target="_blank" rel="noopener" title="在新标签页查看标注大图"><img src="${data.annotated}" alt="标注后的识别结果，共 ${data.num_plates} 个候选框"></a></div>
          </div>
        </div>
        <div class="pipe-stage">
          <div class="pipe-stage-head"><span class="stage-no">2</span><span class="stage-name">矫正车牌条</span>
            <span class="stage-hint">按置信度排序</span></div>
          <div class="pipe-stage-body">${plateStrip(data.plates)}</div>
        </div>
        <div class="pipe-stage">
          <div class="pipe-stage-head"><span class="stage-no">3</span><span class="stage-name">逐字符识别</span>
            <span class="stage-hint">CRNN / CTC</span></div>
          <div class="pipe-stage-body">${charCards(data.plates)}</div>
        </div>
      </div>`;
  }

  function renderBatch(data) {
    const summary = `
      <div class="batch-summary">
        <div class="metric"><span>图片数</span><b>${data.count}</b></div>
        <div class="metric"><span>检出车牌</span><b>${data.with_plate}</b></div>
        <div class="metric"><span>总耗时</span><b>${fmtMs(data.total_ms)}</b></div>
        <div class="metric"><span>平均单张</span><b>${fmtMs(data.avg_ms)}</b></div>
      </div>`;
    const rows = data.items.map((item) => {
      if (item.error) {
        return `<tr><td>${escapeHTML(item.filename)}</td><td colspan="5"><span class="tag err">${escapeHTML(item.error)}</span></td></tr>`;
      }
      const plates = item.plates || [];
      const first = plates[0];
      return `<tr>
        <td>
          <div class="row" style="align-items:center;gap:10px">
            <img class="batch-row-crop" src="${item.annotated}" alt="${escapeHTML(item.filename)} 的标注缩略图">
            <span class="mono" style="font-size:12px">${escapeHTML(item.filename)}</span>
          </div>
        </td>
        <td class="mono">${escapeHTML(plates.map((p) => p.text).filter(Boolean).join(' / ') || '—')}</td>
        <td>${first ? (plateTypeTag(first.plate_type) || '<span class="hint">—</span>') : '<span class="hint">—</span>'}</td>
        <td class="mono">${plates.length}</td>
        <td>${first ? `<span class="tag ${confLevel(first.rec_conf) === 'low' ? 'err' : confLevel(first.rec_conf) === 'mid' ? 'warn' : 'ok'}">${pct(first.rec_conf)}</span>` : '<span class="hint">—</span>'}</td>
        <td class="mono">${fmtMs(item.ms)}</td>
      </tr>`;
    }).join('');

    return `${summary}
      <div class="table-wrap">
        <table class="data-table">
          <thead><tr><th>图片</th><th>车牌号</th><th>类型</th><th>车牌数</th><th>置信度</th><th>耗时</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
      <p class="hint" style="margin-top:10px">逐张结果已按「批量识别」写入 <a href="/records/images">图片记录</a>。</p>`;
  }

  /* 直接从 URL 进入批量模式：/detect?mode=batch */
  if (new URLSearchParams(location.search).get('mode') === 'batch') applyMode('batch');
  refresh();
})();
