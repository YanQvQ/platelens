// ============================================
// PlateLens 车牌识别系统 - 前端脚本：个人中心页
// @Author : YanQvQ
// @GitHub : https://github.com/YanQvQ
// @Time   : 2026-10-29
// @File   : platelens/web/static/js/personal.js
// ============================================

/* ==========================================================================
 * 个人中心：我的资料 / 修改密码
 * --------------------------------------------------------------------------
 * 资料走 PATCH /api/users/<id>（后端只允许 name/sex/email/tel，
 * 普通用户改不了自己的角色）；密码走 POST /api/users/<id>/password。
 * 成功后不刷新整页，只更新页头与侧栏显示的名字。
 * ========================================================================== */
(() => {
  'use strict';
  const { $, api, toast } = window.PL;
  const me = window.PL_ME || {};

  /* ---------- 资料 ---------- */
  $('#profile-form')?.addEventListener('submit', async (event) => {
    event.preventDefault();
    const form = event.currentTarget;
    const status = $('#profile-status');
    const payload = Object.fromEntries(new FormData(form).entries());
    if (payload.email && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(payload.email)) {
      status.textContent = '邮箱格式不正确';
      $('#p-email').focus();
      return;
    }
    const btn = form.querySelector('button[type="submit"]');
    btn.disabled = true;
    status.textContent = '保存中…';
    try {
      await api(`/api/users/${me.id}`, { method: 'PATCH', body: JSON.stringify(payload) });
      status.textContent = '已保存';
      if (payload.name) {
        document.querySelector('.profile-name').textContent = payload.name;
        const chip = document.querySelector('.user-chip b');
        if (chip) chip.textContent = payload.name;
        const avatar = document.querySelectorAll('.user-avatar');
        avatar.forEach((node) => { node.textContent = payload.name.slice(0, 1).toUpperCase(); });
      }
      toast('资料已更新', 'ok');
    } catch (err) {
      status.textContent = '';
      toast(err.message || '保存失败', 'error');
    } finally {
      btn.disabled = false;
    }
  });

  /* ---------- 密码 ---------- */
  $('#password-form')?.addEventListener('submit', async (event) => {
    event.preventDefault();
    const form = event.currentTarget;
    const status = $('#password-status');
    const current = $('#cur-pwd').value;
    const next = $('#new-pwd').value;
    const confirm = $('#new-pwd2').value;

    if (next !== confirm) {
      status.textContent = '两次输入的新密码不一致';
      $('#new-pwd2').focus();
      return;
    }
    if (next.length < 6) {
      status.textContent = '新密码至少 6 位';
      $('#new-pwd').focus();
      return;
    }

    const btn = form.querySelector('button[type="submit"]');
    btn.disabled = true;
    status.textContent = '更新中…';
    try {
      await api(`/api/users/${me.id}/password`, {
        method: 'POST',
        body: JSON.stringify({ current_password: current, new_password: next }),
      });
      form.reset();
      status.textContent = '密码已更新';
      toast('密码已更新', 'ok');
    } catch (err) {
      status.textContent = '';
      toast(err.message || '更新失败', 'error');
    } finally {
      btn.disabled = false;
    }
  });
})();
