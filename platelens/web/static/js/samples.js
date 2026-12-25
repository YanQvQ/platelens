// ============================================
// PlateLens 车牌识别系统 - 前端脚本：验证集评测页
// @Author : YanQvQ
// @GitHub : https://github.com/YanQvQ
// @Time   : 2026-10-28
// @File   : platelens/web/static/js/samples.js
// ============================================

/* ==========================================================================
 * 验证集评测页
 * --------------------------------------------------------------------------
 * 抽样：GET /api/samples?n=N —— 随机抽 N 张，返回预测与真值
 * 全量：POST /api/evaluate     —— 跑完整验证集，返回聚合指标
 * 逐字符对齐在前端做：把真值与预测按位置比对，标出插入 / 替换 / 删除。
 * ========================================================================== */
(() => {
  'use strict';
  const { $, api, toast, escapeHTML, fmtMs, pct } = window.PL;

  const runBtn = $('#run-btn');
  const runAllBtn = $('#run-all-btn');
  const numInput = $('#num-input');
  const sourceSelect = $('#source-select');
  const statusEl = $('#run-status');
  const resultCard = $('#result-card');
  const resultBody = $('#result-body');
  const resultMeta = $('#result-meta');
  const emptyCard = $('#empty-card');

  runBtn.addEventListener('click', runSample);
  runAllBtn.addEventListener('click', runAll);

  /** 当前选择的验证集：detect = 街景端到端，rec = 裁剪车牌（31 省）。 */
  function source() {
    return sourceSelect ? sourceSelect.value : 'detect';
  }

  function sourceLabel() {
    return source() === 'rec' ? '裁剪车牌' : '街景图';
  }

  async function runSample() {
    busy(runBtn, true, '抽样中…');
    try {
      const n = Math.max(1, Math.min(12, Number(numInput.value) || 8));
      const data = await api(`/api/samples?n=${n}&source=${source()}`);
      const threshold = source() === 'rec'
        ? ''
        : ` · 阈值 ${Number(data.conf_threshold).toFixed(2)}`;
      resultMeta.textContent = `${sourceLabel()} · ${data.items.length} 张 · 正确 ${data.correct} 张${threshold}`;
      resultBody.innerHTML = renderItems(data.items);
      reveal();
      toast(`评测完成：${data.correct}/${data.items.length} 张完全正确`, 'ok');
    } catch (err) {
      toast(err.message || '评测失败', 'error');
    } finally {
      busy(runBtn, false);
    }
  }

  async function runAll() {
    busy(runAllBtn, true, '全量评估中…');
    statusEl.textContent = '正在遍历验证集，可能需要几十秒';
    try {
      const data = await api('/api/evaluate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ num: 0, source: source() }),
      });
      resultMeta.textContent = `${sourceLabel()} · 全量 ${data.num_images ?? '—'} 张 · 耗时 ${data.elapsed_s}s`;
      resultBody.innerHTML = renderSummary(data);
      reveal();
      toast('全量评估完成', 'ok');
    } catch (err) {
      toast(err.message || '评估失败', 'error');
    } finally {
      busy(runAllBtn, false);
      statusEl.textContent = '';
    }
  }

  function busy(btn, on, label) {
    btn.disabled = on;
    if (on) {
      btn.dataset.label = btn.textContent;
      btn.textContent = label;
    } else if (btn.dataset.label) {
      btn.textContent = btn.dataset.label;
      delete btn.dataset.label;
    }
  }

  function reveal() {
    emptyCard.hidden = true;
    resultCard.hidden = false;
    resultCard.classList.add('rise');
    resultCard.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  function renderSummary(data) {
    if (data.source === 'rec') {
      const cells = [
        ['识别整串准确率', pct(data.plate_exact_acc ?? 0)],
        ['字符准确率', pct(data.char_acc ?? 0)],
        ['覆盖省份', String(Object.keys(data.by_province || {}).length)],
        ['平均耗时', fmtMs(data.avg_ms ?? 0)],
      ];
      const lengths = Object.entries(data.by_length || {})
        .map(([key, acc]) => `${key} ${acc.num} 张 · ${pct(acc.exact_acc)}`)
        .join(' / ');
      const provinces = Object.entries(data.by_province || {})
        .slice(0, 8)
        .map(([key, acc]) => `${key} ${pct(acc.exact_acc)}`)
        .join(' · ');
      return `<div class="batch-summary">${cells.map(([label, value]) => `
        <div class="metric"><span>${label}</span><b>${value}</b></div>`).join('')}
      </div>
      <p class="hint">按长度：${lengths}</p>
      <p class="hint">按省份（前 8）：${provinces}</p>`;
    }

    const cells = [
      ['整串准确率', pct(data.plate_exact_acc ?? 0)],
      ['字符准确率', pct(data.char_acc ?? 0)],
      ['检测召回', pct(data.det_recall_iou50 ?? 0)],
      ['平均耗时', fmtMs(data.avg_ms ?? 0)],
    ];
    return `<div class="batch-summary">${cells.map(([label, value]) => `
      <div class="metric"><span>${label}</span><b>${value}</b></div>`).join('')}
    </div>`;
  }

  function renderItems(items) {
    return `<div class="sample-list">${items.map((item) => `
      <article class="sample-card ${item.correct ? 'pass' : 'fail'}">
        <div class="sample-media"><img src="${item.annotated}" alt="样例 ${escapeHTML(item.name)} 的识别结果" loading="lazy"></div>
        <div class="sample-body">
          <div class="sample-head">
            <span class="tag ${item.correct ? 'ok' : 'err'}">${item.correct ? '完全正确' : '存在差异'}</span>
            <span class="hint mono">${fmtMs(item.ms)}</span>
          </div>
          <div class="plate-align">
            <div class="align-row"><span class="align-label">真值</span><span class="mono">${escapeHTML(item.ground_truth || '—')}</span></div>
            <div class="align-row"><span class="align-label">预测</span><span class="mono">${escapeHTML(item.prediction || '未识别')}</span></div>
          </div>
          ${charAlign(item.ground_truth || '', item.prediction || '')}
        </div>
      </article>`).join('')}</div>`;
  }

  /** 逐字符对齐：相同为中性，不同为替换，长度差为缺失。 */
  function charAlign(truth, pred) {
    const len = Math.max(truth.length, pred.length);
    if (!len) return '';
    let cells = '';
    for (let i = 0; i < len; i += 1) {
      const t = truth[i] || '';
      const p = pred[i] || '';
      const cls = t === p ? 'ok' : (t && p ? 'err' : 'miss');
      cells += `<span class="ch ${cls}" title="真值 ${t || '空'} / 预测 ${p || '空'}">${escapeHTML(p || '·')}</span>`;
    }
    return `<div class="char-align" aria-label="逐字符对比">${cells}</div>`;
  }
})();
