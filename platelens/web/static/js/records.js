// ============================================
// PlateLens 车牌识别系统 - 前端脚本：记录页
// @Author : YanQvQ
// @GitHub : https://github.com/YanQvQ
// @Time   : 2026-10-29
// @File   : platelens/web/static/js/records.js
// ============================================

/* ==========================================================================
 * 记录页通用脚本（图片 / 视频 / 摄像头三页共用）
 * --------------------------------------------------------------------------
 * 列表由服务端首屏渲染，这里只做三件增量的事：
 *   1. 搜索与来源过滤（纯前端过滤，不重新请求）
 *   2. 删除（走 DELETE，成功后就地移除卡片并更新计数）
 *   3. 导出 CSV / 手动刷新
 * ========================================================================== */
(() => {
  'use strict';
  const { $, $$, api, toast, confirmDialog, download, escapeHTML, fmtMs, pct, plateTypeTag } = window.PL;
  const cfg = window.PL_RECORDS || {};
  const list = $('#record-list');
  const countEl = $('#record-count');
  const q = $('#q');
  const sourceBtns = $$('.seg button[data-source]');
  const filterEmpty = $('#rec-filter-empty');

  let activeSource = '';

  function cards() {
    return $$('.rec-card', list);
  }

  function updateCount() {
    const visible = cards().filter((c) => !c.hidden).length;
    if (countEl) countEl.textContent = `共 ${visible} 条`;
    // 服务端本来就没记录时由 .empty 占位，这里只处理“筛选后剩 0 条”
    if (filterEmpty) filterEmpty.hidden = !(cards().length && !visible);
  }

  function applyFilters() {
    const keyword = (q?.value || '').trim().toLowerCase();
    cards().forEach((card) => {
      const matchText = !keyword || card.dataset.search.includes(keyword);
      const matchSource = !activeSource || card.dataset.source === activeSource;
      card.hidden = !(matchText && matchSource);
    });
    updateCount();
  }

  q?.addEventListener('input', applyFilters);
  sourceBtns.forEach((btn) => btn.addEventListener('click', () => {
    activeSource = btn.dataset.source;
    sourceBtns.forEach((b) => b.classList.toggle('cur', b === btn));
    applyFilters();
  }));

  /* ---------- 删除 ---------- */
  list?.addEventListener('click', async (event) => {
    const btn = event.target.closest('.rec-del');
    if (!btn) return;
    const ok = await confirmDialog('删除后无法恢复，确认删除这条记录？', '删除记录');
    if (!ok) return;
    btn.disabled = true;
    try {
      await api(`/api/history/${btn.dataset.id}`, { method: 'DELETE' });
      const card = btn.closest('.rec-card');
      card?.remove();
      updateCount();
      toast('记录已删除', 'ok');
      if (!cards().length) renderEmpty();
    } catch (err) {
      toast(err.message || '删除失败', 'error');
      btn.disabled = false;
    }
  });

  function renderEmpty() {
    list.innerHTML = `<div class="empty rec-empty"><b>没有匹配的记录</b>
      <p>换个关键词，或先去识别一张图片。</p></div>`;
  }

  /* ---------- 详情弹窗 ---------- */
  const detail = $('#rec-detail');
  const detailBody = $('#rec-detail-body');
  const detailTitle = $('#rec-detail-title');

  list?.addEventListener('click', (event) => {
    const btn = event.target.closest('.rec-detail-btn');
    if (!btn) return;
    openDetail(btn.closest('.rec-card'));
  });

  detail?.querySelector('.rec-detail-close')?.addEventListener('click', () => detail.close());
  detail?.addEventListener('click', (event) => {
    if (event.target === detail) detail.close();   // 点击遮罩关闭
  });

  function openDetail(card) {
    if (!card || !detail) return;
    let data;
    try {
      data = JSON.parse(card.dataset.record || '{}');
    } catch (err) {
      toast('这条记录的详情数据已损坏', 'error');
      return;
    }
    const isVideo = data.kind === 'videos';
    const media = isVideo && data.input_url
      ? `<video src="${escapeHTML(data.input_url)}" controls preload="metadata"></video>`
      : data.thumb_url
        ? `<a href="${escapeHTML(data.thumb_url)}" target="_blank" rel="noopener" title="打开标注大图"><img src="${escapeHTML(data.thumb_url)}" alt="标注图"></a>`
        : '<div class="empty"><b>没有可展示的图像</b></div>';
    const links = [
      data.thumb_url && !isVideo ? `<a class="btn sm ghost" href="${escapeHTML(data.thumb_url)}" target="_blank" rel="noopener">查看标注图</a>` : '',
      data.input_url && !isVideo ? `<a class="btn sm ghost" href="${escapeHTML(data.input_url)}" target="_blank" rel="noopener">查看原图</a>` : '',
      data.input_url && isVideo ? `<a class="btn sm ghost" href="${escapeHTML(data.input_url)}" target="_blank" rel="noopener">打开原视频</a>` : '',
    ].filter(Boolean).join('');
    const plates = (data.texts || []).length
      ? data.texts.map((text) => `<b class="mono">${escapeHTML(text)}</b>`).join('')
      : '<span class="hint">未检出车牌</span>';
    const typeTag = plateTypeTag(data.plate_type) || '<span class="hint">—</span>';
    const truth = data.ground_truth
      ? `<tr><td>真值</td><td class="mono">${escapeHTML(data.ground_truth)} · ${data.correct === true ? '正确' : data.correct === false ? '错误' : '—'}</td></tr>`
      : '';

    detailTitle.textContent = (data.texts || [])[0] || '记录详情';
    detailBody.innerHTML = `
      <div class="rec-detail-media">${media}</div>
      <div class="rec-detail-info">
        <div class="rec-plates">${typeTag}${plates}</div>
        <table class="kv-table"><tbody>
          <tr><td>来源</td><td>${escapeHTML(data.source || '—')}</td></tr>
          <tr><td>文件名</td><td class="mono">${escapeHTML(data.filename || '—')}</td></tr>
          <tr><td>识别时间</td><td>${escapeHTML(data.time || '—')}</td></tr>
          <tr><td>车牌数</td><td class="mono">${data.num_plates ?? 0}</td></tr>
          <tr><td>识别置信度</td><td class="mono">${pct(data.conf)}</td></tr>
          <tr><td>检测置信度</td><td class="mono">${pct(data.det_conf)}</td></tr>
          <tr><td>耗时</td><td class="mono">${fmtMs(data.latency_ms)}</td></tr>
          ${truth}
        </tbody></table>
        <div class="rec-detail-actions">${links}</div>
      </div>`;
    detail.showModal();
  }

  /* ---------- 刷新 ---------- */
  $('#reload-btn')?.addEventListener('click', () => location.reload());

  /* ---------- 导出 ---------- */
  $('#export-btn')?.addEventListener('click', () => {
    const rows = cards().filter((c) => !c.hidden).map((card) => ({
      车牌号: $$('.rec-plates b', card).map((b) => b.textContent).join(' | '),
      类型: $('.rec-plates .tag', card)?.textContent.trim() || '',
      来源: card.dataset.source,
      时间: $('.rec-meta span', card)?.textContent || '',
    }));
    if (!rows.length) { toast('当前没有可导出的记录', 'error'); return; }
    const header = Object.keys(rows[0]);
    const csv = [header.join(','), ...rows.map((r) => header.map((h) => `"${String(r[h]).replace(/"/g, '""')}"`).join(','))].join('\n');
    download(`platelens-${cfg.kind}-${new Date().toISOString().slice(0, 10)}.csv`, '\ufeff' + csv, 'text/csv');
    toast(`已导出 ${rows.length} 条记录`, 'ok');
  });
})();
