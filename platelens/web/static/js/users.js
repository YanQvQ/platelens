// ============================================
// PlateLens 车牌识别系统 - 前端脚本：用户管理页
// @Author : YanQvQ
// @GitHub : https://github.com/YanQvQ
// @Time   : 2026-10-29
// @File   : platelens/web/static/js/users.js
// ============================================

/* ==========================================================================
 * 用户管理页（仅管理员）
 * --------------------------------------------------------------------------
 * 新增：POST   /api/users
 * 编辑：PATCH  /api/users/<id>    （含角色）
 * 删除：DELETE /api/users/<id>    （不能删自己，后端同样校验）
 * 编辑用原生 <dialog>，打开时焦点进入表单，关闭时回到触发按钮。
 * ========================================================================== */
(() => {
  'use strict';
  const { $, $$, api, toast, confirmDialog } = window.PL;

  const table = $('#user-table');
  const countEl = $('#user-count');
  const search = $('#user-q');
  const dialog = $('#edit-dialog');
  const editForm = $('#edit-form');
  let editingId = null;
  let lastTrigger = null;

  /* ---------- 搜索 ---------- */
  search?.addEventListener('input', () => {
    const keyword = search.value.trim().toLowerCase();
    let visible = 0;
    $$('#user-table tbody tr').forEach((row) => {
      const hit = !keyword || row.dataset.search.includes(keyword);
      row.hidden = !hit;
      if (hit) visible += 1;
    });
    if (countEl) countEl.textContent = `共 ${visible} 个账号`;
  });

  /* ---------- 新增 ---------- */
  $('#create-form')?.addEventListener('submit', async (event) => {
    event.preventDefault();
    const form = event.currentTarget;
    const status = $('#create-status');
    const payload = Object.fromEntries(new FormData(form).entries());

    if (!payload.username || !payload.password) {
      toast('用户名与初始密码必填', 'error');
      return;
    }

    const submit = form.querySelector('button[type="submit"]');
    submit.disabled = true;
    status.textContent = '创建中…';
    try {
      const data = await api('/api/users', { method: 'POST', body: JSON.stringify(payload) });
      toast(`已创建账号 ${data.user.username}`, 'ok');
      form.reset();
      status.textContent = '创建成功，页面刷新中…';
      setTimeout(() => location.reload(), 400);
    } catch (err) {
      status.textContent = '';
      toast(err.message || '创建失败', 'error');
    } finally {
      submit.disabled = false;
    }
  });

  /* ---------- 编辑 ---------- */
  table?.addEventListener('click', (event) => {
    const btn = event.target.closest('.user-edit');
    if (!btn) return;
    editingId = btn.dataset.id;
    lastTrigger = btn;
    $('#edit-name').value = btn.dataset.name || '';
    $('#edit-email').value = btn.dataset.email || '';
    $('#edit-tel').value = btn.dataset.tel || '';
    $('#edit-role').value = btn.dataset.role || 'user';
    dialog.showModal();
    $('#edit-name').focus();
  });

  $('#edit-cancel')?.addEventListener('click', () => dialog.close());

  dialog?.addEventListener('close', () => {
    if (lastTrigger) lastTrigger.focus();
  });

  editForm?.addEventListener('submit', async (event) => {
    event.preventDefault();
    if (!editingId) return;
    const payload = Object.fromEntries(new FormData(editForm).entries());
    try {
      await api(`/api/users/${editingId}`, { method: 'PATCH', body: JSON.stringify(payload) });
      toast('资料已更新', 'ok');
      dialog.close();
      location.reload();
    } catch (err) {
      toast(err.message || '更新失败', 'error');
    }
  });

  /* ---------- 删除 ---------- */
  table?.addEventListener('click', async (event) => {
    const btn = event.target.closest('.user-del');
    if (!btn) return;
    const row = btn.closest('tr');
    const username = row.querySelector('.mono')?.textContent || '该账号';
    const ok = await confirmDialog(`删除账号 ${username}？其识别历史将保留但不再可见。`, '删除账号');
    if (!ok) return;
    btn.disabled = true;
    try {
      await api(`/api/users/${btn.dataset.id}`, { method: 'DELETE' });
      row.remove();
      toast('账号已删除', 'ok');
    } catch (err) {
      toast(err.message || '删除失败', 'error');
      btn.disabled = false;
    }
  });
})();
