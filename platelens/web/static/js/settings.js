// ============================================
// PlateLens 车牌识别系统 - 前端脚本：系统设置页
// @Author : YanQvQ
// @GitHub : https://github.com/YanQvQ
// @Time   : 2026-10-28
// @File   : platelens/web/static/js/settings.js
// ============================================

/* ==========================================================================
 * 系统设置页：阈值滑杆实时回显 + 模型文件上传 / 删除
 * --------------------------------------------------------------------------
 * 表单本身是原生 POST（保存后刷新，服务端校验），
 * 只有模型文件的增删走 /api/models，因为它是文件流而不是表单字段。
 * ========================================================================== */
(() => {
  'use strict';
  const { $, api, toast, confirmDialog } = window.PL;

  /* 二级菜单：按钮切换分区；方向键 / Home / End 在分区之间移动 */
  const tabs = Array.from(document.querySelectorAll('.subtab'));
  const panels = Array.from(document.querySelectorAll('.subtab-panel'));
  const selectTab = (name, { focus = false, syncUrl = true } = {}) => {
    const current = tabs.find((tab) => tab.dataset.tab === name) || tabs[0];
    if (!current) return;
    tabs.forEach((tab) => {
      const active = tab === current;
      tab.setAttribute('aria-selected', String(active));
      tab.tabIndex = active ? 0 : -1;
    });
    panels.forEach((panel) => {
      panel.hidden = panel.dataset.panel !== current.dataset.tab;
    });
    if (focus) current.focus();
    if (syncUrl) {
      const url = new URL(location.href);
      if (current.dataset.tab === 'identify') url.searchParams.delete('tab');
      else url.searchParams.set('tab', current.dataset.tab);
      history.replaceState(null, '', url);
    }
  };

  tabs.forEach((tab, index) => {
    tab.addEventListener('click', () => selectTab(tab.dataset.tab));
    tab.addEventListener('keydown', (event) => {
      if (event.key !== 'ArrowRight' && event.key !== 'ArrowLeft' && event.key !== 'Home' && event.key !== 'End') {
        return;
      }
      event.preventDefault();
      let target = tab;
      if (event.key === 'Home') target = tabs[0];
      else if (event.key === 'End') target = tabs[tabs.length - 1];
      else {
        const step = event.key === 'ArrowRight' ? 1 : -1;
        target = tabs[(index + step + tabs.length) % tabs.length];
      }
      selectTab(target.dataset.tab, { focus: true });
    });
  });

  const range = $('#conf_threshold');
  const label = $('#conf-val');

  range?.addEventListener('input', () => {
    label.textContent = Number(range.value).toFixed(2);
    // 页头的阈值徽章同步，避免保存前显示不一致
    const pill = $('#conf-pill');
    if (pill) pill.textContent = Number(range.value).toFixed(2);
  });

  const padRange = $('#pad_ratio');
  const padLabel = $('#pad-val');
  padRange?.addEventListener('input', () => {
    padLabel.textContent = Number(padRange.value).toFixed(2);
  });

  /* 数据集开关是全局配置：切换后立即保存并刷新，避免「开了但没生效」 */
  $('#dataset_enabled')?.addEventListener('change', (event) => {
    const form = event.currentTarget.closest('form');
    if (!form) return;
    if (typeof form.requestSubmit === 'function') form.requestSubmit();
    else form.submit();
  });

  const fileInput = $('#model-file');
  $('#upload-model-btn')?.addEventListener('click', () => fileInput?.click());

  fileInput?.addEventListener('change', async () => {
    const file = fileInput.files?.[0];
    if (!file) return;
    if (!file.name.toLowerCase().endsWith('.pt')) {
      toast('只支持 .pt 权重文件', 'error');
      return;
    }
    const body = new FormData();
    body.append('file', file);
    try {
      await api('/api/models', { method: 'POST', body });
      toast('上传成功，刷新后可见', 'ok');
      location.reload();
    } catch (err) {
      toast(err.message || '上传失败', 'error');
    } finally {
      fileInput.value = '';
    }
  });

  $('#model-list')?.addEventListener('click', async (event) => {
    const btn = event.target.closest('.model-del');
    if (!btn) return;
    const name = btn.dataset.name;
    const ok = await confirmDialog(`删除模型 ${name}？删除后需重新上传才能使用。`, '删除模型');
    if (!ok) return;
    btn.disabled = true;
    try {
      await api(`/api/models/${encodeURIComponent(name)}`, { method: 'DELETE' });
      toast('模型已删除', 'ok');
      location.reload();
    } catch (err) {
      toast(err.message || '删除失败', 'error');
      btn.disabled = false;
    }
  });

  /* 危险操作（如恢复全站默认）先确认再提交 */
  document.querySelectorAll('form [data-confirm]').forEach((btn) => {
    btn.addEventListener('click', async (event) => {
      if (btn.dataset.confirmed === '1') return;
      event.preventDefault();
      const ok = await confirmDialog(btn.dataset.confirm, '确认操作');
      if (!ok) return;
      btn.dataset.confirmed = '1';
      btn.form?.requestSubmit(btn);
    });
  });
})();
