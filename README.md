<div align="center" id="top" style="padding-top: 56px; margin: 0 auto 18px;">

<img src="docs/logo.svg" width="72" height="72" alt="PlateLens 徽标">

<div style="margin-top: 18px; font-family: 'SF Mono', 'JetBrains Mono', Consolas, monospace; font-size: .72rem; letter-spacing: .3em; text-transform: uppercase; opacity: .55;">PlateLens · YOLOv8 + CRNN</div>

<h1 style="margin: 14px auto 0; font-family: 'Noto Serif SC', 'Source Han Serif SC', 'Songti SC', SimSun, Georgia, serif; font-size: 2.4rem; font-weight: 600; letter-spacing: -.01em; line-height: 1.2; border: none;">车牌识别系统</h1>

<p style="margin: 14px auto 0; max-width: 520px; font-size: .95rem; line-height: 1.75; opacity: .72; text-align: center;">基于 YOLOv8 检测与 CRNN + CTC 识别的本地多账号车牌识别平台，支持图片、批量、视频、摄像头与 RTSP 实时流，内置登录权限、历史归档与训练评估链路。</p>

<p style="margin-top: 18px; text-align: center;">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-blue" alt="Python"></a>&nbsp;
  <a href="https://flask.palletsprojects.com/"><img src="https://img.shields.io/badge/Flask-3.0%2B-green" alt="Flask"></a>&nbsp;
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c" alt="PyTorch"></a>&nbsp;
  <a href="https://github.com/ultralytics/ultralytics"><img src="https://img.shields.io/badge/YOLOv8-ultralytics-red" alt="YOLOv8"></a>&nbsp;
  <a href="https://opencv.org/"><img src="https://img.shields.io/badge/OpenCV-4.9%2B-green" alt="OpenCV"></a>&nbsp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License"></a>
</p>

<p style="margin-top: 20px; font-family: 'SF Mono', 'JetBrains Mono', Consolas, monospace; font-size: 0.8rem; text-align: center;">
  <span style="display: inline-block; padding: 5px 14px; margin: 0 4px 8px; border: 1px solid rgba(128, 128, 128, 0.4); border-radius: 4px;">图片识别</span>
  <span style="display: inline-block; padding: 5px 14px; margin: 0 4px 8px; border: 1px solid rgba(128, 128, 128, 0.4); border-radius: 4px;">批量识别</span>
  <span style="display: inline-block; padding: 5px 14px; margin: 0 4px 8px; border: 1px solid rgba(128, 128, 128, 0.4); border-radius: 4px;">视频分析</span>
  <span style="display: inline-block; padding: 5px 14px; margin: 0 4px 8px; border: 1px solid rgba(128, 128, 128, 0.4); border-radius: 4px;">摄像头</span>
  <span style="display: inline-block; padding: 5px 14px; margin: 0 4px 8px; border: 1px solid rgba(128, 128, 128, 0.4); border-radius: 4px;">RTSP 实时流</span>
</p>

<div style="margin: 18px auto 0; max-width: 430px; display: flex; align-items: center; gap: 14px; font-family: 'SF Mono', 'JetBrains Mono', Consolas, monospace; font-size: 0.72rem; letter-spacing: 0.14em; opacity: 0.55;">
  <span style="flex: 1; height: 1px; background: rgba(128, 128, 128, 0.3);"></span>
  <span>Flask &middot; SQLite &middot; PyTorch &middot; OpenCV &middot; v1.0.0</span>
  <span style="flex: 1; height: 1px; background: rgba(128, 128, 128, 0.3);"></span>
</div>

</div>

---

## 目录

1. [项目简介](#项目简介)
2. [一分钟启动](#一分钟启动)
3. [界面预览](#界面预览)
4. [账号与权限（重要）](#账号与权限重要)
5. [识别效果](#识别效果)
6. [功能特性](#功能特性)
7. [技术栈](#技术栈)
8. [系统架构](#系统架构)
9. [项目结构](#项目结构)
10. [环境要求](#环境要求)
11. [完整安装步骤](#完整安装步骤)
12. [使用说明](#使用说明)
13. [配置说明](#配置说明)
14. [模型训练](#模型训练)
15. [模型评估](#模型评估)
16. [REST API](#rest-api)
17. [数据库说明](#数据库说明)
18. [测试](#测试)
19. [生产部署](#生产部署)
20. [常见问题](#常见问题)
21. [贡献](#贡献)
22. [许可证](#许可证)

---

## 项目简介

PlateLens 是一个可以在本机或单台服务器上完整运行的车牌识别系统：YOLOv8 负责定位车牌，CRNN + CTC 负责识别字符，外层是一套多账号的 Web 控制台，同时保留从数据准备到模型评估的脚本链路。它要解决的不是「跑一次推理看看效果」，而是把车牌识别交付给多人使用时真正缺的部分补齐——登录、权限、配额、历史归档、统计、审计，以及可复现的训练与评估。

### 为什么做这个项目

车牌识别的模型和论文很多，但能直接拿来用的完整项目很少。常见的问题是：

- 只有一个推理脚本或 notebook，没有界面、账号和历史，换一台机器就要重新搭一遍；
- 训练、评估与线上推理各用一套代码，改完模型无法判断端到端效果变好还是变差；
- 只支持单张图片，视频、摄像头和实时流需要另外拼装；
- 多用户场景下数据没有隔离，任何人都能看到全部识别记录。

PlateLens 把这些环节收进同一个仓库：训练脚本产出权重，Web 服务直接加载同一份权重；页面与 REST API 共用同一套推理引擎和存储；模型指标通过 `/samples` 页面与 `outputs/evaluation.json` 回流，形成可复查的闭环。

### 它实现了什么

- **两阶段识别管线**：YOLOv8 检测 → 按车牌底牌颜色收紧裁剪 → 倾斜旋转 / 四点透视校正 → CRNN + CTC 逐字符识别 → 规则层结构校验 → 省份候选重打分；
- **四种输入形态**：单张图片、批量图片、视频关键帧、摄像头 / RTSP 实时流；
- **可交付的 Web 服务**：11 个业务页面，注册登录、两级角色、按账号隔离的历史与统计、个人参数与管理员配额；
- **可复现的训练链路**：`prepare → detect → rec → evaluate` 四个子命令，数据集不绑定来源；
- **可追溯的运行记录**：识别历史与 CSV / JSON 导出，登录、删改、导出、用户与模型操作的审计日志。

### 适合谁

- 需要一套能演示、能登录、能管理的完整系统来做课程项目、毕业设计或内部工具；
- 有单机或少量 GPU 环境，希望私有化部署、不把图片上传到第三方；
- 想二次开发：识别链路、规则层、页面与接口均按模块拆分，检测 / 识别模型可以直接替换。

### 项目边界

- **不内置数据集**：仓库只提供训练好的权重，`data/` 需要自行准备；`/samples` 评测与重新训练依赖本地数据。
- **不是高并发生产级 ANPR**：默认单 worker + 多线程，推理串行化，适合个人、小团队与单机部署；大规模路侧场景需要独立的调度、存储与模型服务化。
- **单机账号体系**：账号、配额与审计保存在同一个 SQLite 文件中，不提供 SSO、多租户计费或分布式权限。

---

## 一分钟启动

前提：已安装 Python 3.10–3.12，并且 `models/` 下已有训练好的权重。

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 启动
python app.py

# 3. 浏览器打开并注册账号
#    http://127.0.0.1:5000  → 会跳转到 /login
#    首次使用点「注册一个」，第一个注册的账号自动成为管理员
```

启动成功时终端会打印：

```text
==============================================================
  PlateLens 车牌识别系统  v1.0.0
  检测: YOLOv8n   识别: CRNN + CTC
  服务地址: http://127.0.0.1:5000
  模型权重已就绪，后台预热中（数秒后引擎就绪）
==============================================================
```

若看到 `[警告] 未找到模型权重`，说明 `models/` 缺少 `yolo_plate.pt` 或 `crnn_plate.pt`，详见 [完整安装步骤](#完整安装步骤) 与 [模型训练](#模型训练)。

---

## 界面预览

截图取自本机 1440×900 的深色主题实例，识别样例来自 CCPD 验证集；未登录时只有登录 / 注册两个页面可见。

| 登录 | 仪表台 |
| :-- | :-- |
| <img src="docs/screenshots/ui-login.png" width="480" alt="登录页：账号入口与牌面样本"> | <img src="docs/screenshots/ui-dashboard.png" width="480" alt="仪表台：识别量、来源与最近记录"> |
| **登录 / 注册**：左侧展示一张样本车牌与检测、矫正、回码结果 | **仪表台 `/stats`**：累计识别、车辆总数、来源占比与近 14 天趋势 |

| 图片识别 | 系统设置 |
| :-- | :-- |
| <img src="docs/screenshots/ui-result.png" width="480" alt="图片识别结果：检测框、矫正车牌条与逐字符置信度"> | <img src="docs/screenshots/ui-settings.png" width="480" alt="系统设置页：识别参数与设置分区"> |
| **图片识别 `/detect`**：结果依次展开检测、矫正车牌条与逐字符置信度 | **系统设置 `/settings`**：个人识别参数、数据集开关、全站配额与模型权重 |

---

## 账号与权限（重要）

### 系统没有内置账号

数据库 `outputs/platelens.db` 中不存在任何预置用户，也没有「demo / admin / 123456」这类固定账号。账号必须由使用者注册产生：

1. 打开 `http://127.0.0.1:5000`，未登录会被重定向到 `/login`；
2. 点击「还没有账号？注册一个」，进入 `/register`；
3. 填写用户名与密码并提交，注册成功后自动登录并跳转到首页 `/stats`。

**第一个注册的账号自动获得管理员权限（`admin`）**；之后注册的账号默认为普通成员（`user`），需要管理员在 `/admin/users` 页面提升角色。

注册规则：

- 用户名 2–24 个字符，只允许字母、数字、下划线；
- 密码至少 6 位；
- 用户名唯一，重复注册会提示「该用户名已被注册」。

### 当前工作区可能已有旧账号

`outputs/platelens.db` 被 `.gitignore` 忽略，不会随仓库分发。如果你拿到的是某台机器上已经运行过的目录，里面可能已有账号。查看现有账号：

```bash
python -c "import sqlite3; c=sqlite3.connect('outputs/platelens.db'); print(c.execute('SELECT id,username,role,name FROM users').fetchall())"
```

### 忘记密码 / 没有管理员

系统不提供「找回密码」邮件流程，但可以直接改数据库里的密码哈希（`werkzeug` 随 Flask 一起安装）：

```bash
# 把用户名 tester 的密码重置为 newpass123
python -c "import sqlite3; from werkzeug.security import generate_password_hash; c=sqlite3.connect('outputs/platelens.db'); c.execute('UPDATE users SET password_hash=? WHERE username=?', (generate_password_hash('newpass123'), 'tester')); c.commit(); print('done')"
```

把某个已有账号提升为管理员（例如系统里已经没有 admin）：

```bash
python -c "import sqlite3; c=sqlite3.connect('outputs/platelens.db'); c.execute(\"UPDATE users SET role='admin' WHERE username='tester'\"); c.commit(); print('done')"
```

`AuthStore` 启动时也会做兜底：若一个管理员都不存在，会把最早注册的账号提升为 `admin`。

### 想要一个全新实例

停止服务后删除运行期数据，下次启动会自动重建空库（账号、历史、统计全部清空）：

```bash
# Windows PowerShell
Remove-Item outputs/platelens.db, outputs/settings.json -Force -ErrorAction SilentlyContinue
Remove-Item outputs/history -Recurse -Force -ErrorAction SilentlyContinue

# Linux / macOS
rm -f outputs/platelens.db outputs/settings.json && rm -rf outputs/history
```

然后重新访问 `/register`，第一个注册的账号即管理员。

### 权限与数据隔离

- 所有业务页面、`/media/*` 与 `/api/*` 都要求登录：页面未登录跳 `/login`，接口未登录返回 `401`；
- 公开路径只有：`/static/*`（样式与脚本）、`/login`、`/register`、`/api/login`、`/api/register`、`/api/health`；
- 识别历史、统计、个人设置按 `records.user_id` 隔离，账号之间互不可见；
- 多用户改造之前写入的旧记录（`user_id` 为 `NULL`）对所有账号都不可见，相当于从零开始；
- 仅管理员可访问 `/admin/users`，普通成员访问会被重定向回仪表台；
- 所有 `POST / PUT / PATCH / DELETE` 请求需要 CSRF token（页面表单或 `X-CSRF-Token` 头），`/api/login`、`/api/register` 豁免。

---

## 识别效果

| 指标 | 数值 | 说明 |
| --- | --- | --- |
| 检测精确率 Precision | **99.9%** | YOLOv8n，验证集 290 张，IoU 0.5 |
| 检测召回率 Recall @IoU 0.5 | **100%** | YOLOv8n，验证集 290 张全量检出 |
| 检测 mAP@0.5 | **99.5%** | 单类 `plate`，Ultralytics val 口径 |
| 检测 mAP@0.5–0.95 | **86.2%** | 更严格的 IoU 区间 |
| 整牌识别准确率 | **91.7%** | 端到端，7 / 8 位字符全部正确 |
| 字符准确率 | **98.6%** | 基于编辑距离，允许部分字符错 |
| CRNN 单模型验证准确率 | **99.7%** | 1,550 张裁剪车牌验证集 |
| 单图平均耗时 | **15.4 ms** | RTX 4060，检测 + 识别 + 后处理 |

<p align="center">
  <img src="docs/screenshots/recognition-sample.png" width="340" alt="识别结果示例：绿色检测框标注出车牌，标签为 沪C0H143 100%">
</p>

> 识别结果示例：`沪C0H143`，检测置信度 0.87、字符置信度 0.999，绿色框由 `PlateRecognizer.draw()` 绘制。

> 识别模型用规整裁剪与街景裁剪混训，输入为 **64×192** 灰度图。端到端从 **87.9%** 提升到 **91.7%**：先前 48×160 输入下剩余错误集中在低分辨率字符混淆（苏/新、湘/皖 省简称、0/O、6/5），把输入分辨率提高后字符准确率同步从 96.7% 升到 98.6%。早期只用规整裁剪训练因域偏移端到端只有 61.7%，混入街景裁剪后升到 87.9%。

> 模型选择以**独立街景验证集**的准确率为准，而不是干净裁剪验证集：线上输入是检测框裁剪，两块域不一致，用裁剪集挑模型会挑到端到端更差的权重。街景验证集 157 张独立留出，与识别训练集、检测验证集均不相交，该权重在它上面为 **96.2%**。

> 检测模型重训后召回从 **98.3%** 提到了 **100%**（训练分辨率与推理统一到 640，并从旧权重热启动 50 epoch），字符准确率随之从 97.3% 升到 98.6%，但整牌准确率仍为 91.7%——补回来的 5 张都是模糊/倾斜样本，检出后依然读错。

> 检测四项指标为当前 `models/yolo_plate.pt` 在 `data/detect/images/val`（290 张）上的 Ultralytics `val` 口径实测值（`imgsz=640`），复现命令见 [模型评估](#模型评估)。

数据规模：识别训练 **40,488** 张（31 省各 1,200 张真实拍摄，另混入街景裁剪 3,288 张）、验证 **1,550** 张（每省 50，均为规整裁剪）；街景验证 **157** 张（8 个省，独立留出）；检测训练 **2,561** 张、验证 **290** 张；字符集 **65 个字符**（31 省简称 + 24 字母 + 10 数字，`blank=0`，共 66 个输出类别）；车牌长度分布 7 位 24,546 张、8 位（新能源）15,942 张。

车牌类型（燃油 / 新能源 / 大型车 / 其他）按底牌颜色判定：HSV 色相 + 饱和度掩码，8 位车牌号直接判新能源。抽样 240 张裁剪车牌实测：8 位新能源 **120/120**、7 位普通蓝牌 **116/116**，余下 4 张为「学 / 警 / 港」特殊底牌，按黄牌 / 其他归类。

主要错误类型（见 `outputs/evaluation.json` 的 `wrong_examples`）：

- **省份混淆**：鄂 EE0Y06 → 粤 EE0Y06，省简称字形相近；
- **字符混淆**：0/O、D/0、V/W 等低分辨率下难区分的字符；
- **模糊 / 遮挡漏检**：低质量、失焦样本中置信度低于阈值导致未检出；
- **长度截断**：倾斜或压缩导致最后一位被吞掉（皖 A732S1 → 皖 A732S）。

识别结果会依次经过两层后处理。规则层 [rules.py](platelens/rules.py) 去掉分隔符、全角转半角，把序号段里不会出现的 I / O 纠正为 1 / 0，并按「省份简称 + 发牌机关字母 + 5 / 6 位序号」校验结构，API 返回的 `valid` 表示结构是否合法。省份层 [province.py](platelens/province.py) 在 CTC 解码时保留首位 top-k 候选，用本地车牌标签统计的「省份分布 / 第二位字母条件分布」在已知混淆对（鄂 / 粤、湘 / 皖、苏 / 新）之间重打分；只有 CTC 对数概率差不超过 0.7、且重打分明显领先时才替换，避免先验压过模型。先验优先取自 31 省均衡的识别训练标签（`data/rec/labels/train.tsv`），缓存为 `outputs/province_prior.json`；克隆仓库后本地没有标签时，该步骤自动跳过。

---

## 功能特性

### 识别

- **图片识别 `/detect`**：单张与批量两个模式。支持拖拽、文件选择、`Ctrl+V` 粘贴；选择后立即显示待识别图片预览（批量可逐张移除），批量单次上限可在系统设置中调整；输出标注图（可点开大图）、车牌、车牌类型（燃油 / 新能源 / 大型车 / 其他）徽标、检测/识别置信度、耗时；验证集图片自动带出真值并判定对错。
- **视频分析 `/video`**：按 `step` 采样关键帧，按车牌号去重，给出出现次数、首次出现时间、最高置信度、车牌类型与关键帧时间线。
- **摄像头 `/camera`**：调用本机摄像头逐帧抓拍识别，命中车牌实时累计并标注类型，写入摄像头记录。
- **实时流 `POST /api/rtsp`**：提交 `rtsp://` / `rtsps://` 地址后按 `step` 抽帧识别（上限 60 帧、单次最长 60 秒），返回去重车牌、出现次数、首次出现时间与关键帧；接口调用，不写入识别历史。

### 历史记录

- **图片记录 `/records/images`**：单张上传、批量识别、验证集评测三类来源。
- **视频记录 `/records/videos`**：每次视频分析的车牌汇总与原视频。
- **摄像头记录 `/records/cameras`**：摄像头抓拍结果。
- 三页共用一套记录卡：搜索与筛选、详情弹窗（原图 / 原视频、逐项置信度、真值与复核结果）、下载与删除、导出 CSV（含类型列）。

### 总览

- **仪表台 `/stats`（首页）**：累计识别、车牌总数、主要来源、复核准确率，以及趋势、类型构成、最近识别等图表。
- **验证集评测 `/samples`**：街景图（检测 + 识别）与裁剪车牌（仅识别）两套验证集，抽样逐字符对齐，可全量评估并回写 `outputs/evaluation.json`。

### 系统管理

- **用户管理 `/admin/users`**：新增账号、搜索、改密、改角色、删除；仅管理员可见。
- **系统设置 `/settings`**：个人识别参数、视频与批量参数、模型权重管理、数据集摘要；管理员另有数据集开关、账号参数上限与全站默认参数。详见 [使用说明](#使用说明)。

### 个人中心

- **个人中心 `/personal`**：姓名、性别、邮箱、电话，修改密码，以及本人识别总量 / 今日新增 / 车牌数 / 平均耗时。

### 工程能力

- **服务端渲染多页面应用**：每个功能一个独立 URL，可刷新、可收藏、可用浏览器前进/后退；
- **无构建前端**：原生 HTML / CSS / JS，公共能力收敛在 `core.js`（`window.PL`）；
- **表单优先**：设置保存是标准表单 `POST → 302`（PRG），禁用 JavaScript 也能修改参数；删除、清空、导出等操作走 `/api/*` 并在页面上二次确认；
- **后台预热**：启动后由后台线程加载 YOLO / CRNN，推理串行化，避免并发抢显存；
- **错误分层**：页面请求返回 HTML 错误页，接口请求返回 JSON，未知页面返回 404 HTML 而不是 JSON。

---

## 技术栈

### 后端

- **Flask 3.x**：应用工厂 + Blueprint（`pages` / `api`）
- **Jinja2**：服务端模板，`base.html` 继承
- **SQLite（`sqlite3`）**：识别历史、用户账号、审计日志，无 ORM
- **Ultralytics YOLOv8**：车牌检测
- **PyTorch**：CRNN 训练与推理
- **OpenCV**：图像解码、视频关键帧
- **Pillow**：中文标注渲染
- **Werkzeug**：密码哈希（默认 scrypt）与签名会话 cookie

### 前端

- HTML5 + Jinja2，每个功能一个模板
- 原生 CSS（设计令牌 + 组件类，无预处理器）
- 原生 ES6+，按页面拆分脚本，无打包工具
- Fetch API、`<dialog>`、拖拽上传、剪贴板粘贴

### 工程

- `unittest`：覆盖标注、编码、指标、路由与接口，不加载模型
- `argparse`：启动参数与训练 / 评估脚本参数
- JSON：评估结果、数据集摘要、运行设置

---

## 系统架构

```mermaid
flowchart TB
    subgraph CLIENT[浏览器]
        PAGES[11 个服务端渲染页面<br/>Jinja2 + 原生 JS]
        FORM[表单 POST<br/>设置 / 删除 / 清空]
    end

    subgraph WEB[Flask 应用层]
        APP[web/__init__.py<br/>create_app · 访问控制<br/>LazyEngine · Settings]
        P[pages.py<br/>页面路由 + 登录注册]
        A[api.py<br/>REST 接口]
        AU[auth.py<br/>账号 / 会话 / CSRF]
        S[services.py<br/>共享服务 + ApiError + 错误页]
    end

    subgraph CORE[识别与数据层]
        E[engine.py<br/>YOLOv8n 检测 + CRNN/CTC 识别<br/>串行推理 + 端到端评估]
        D[data.py<br/>YOLO 标注 · 字符表 · 数据集]
        U[utils.py<br/>图像读写 · 指标 · 标注 · 视频抽帧]
        ST[(storage.py<br/>SQLite records + audit_logs)]
        FS[outputs<br/>标注图 / 设置 / 评估]
    end

    PAGES --> P
    PAGES --> A
    FORM --> P

    APP --> P
    APP --> A

    P --> AU
    A --> AU
    P --> S
    A --> S

    S --> E
    A --> E
    S --> U
    A --> U
    E --> D
    E --> U
    D --> U

    S --> ST
    S --> FS
    A --> ST
```

**单图识别时序**

```mermaid
sequenceDiagram
    participant U as 浏览器
    participant P as /api/recognize
    participant E as LazyEngine
    participant H as HistoryStore

    U->>P: POST image
    P->>P: decode_image（中文路径安全）
    P->>E: timed_recognize(conf)
    E->>E: YOLO 检测 → 裁剪 → CRNN 解码
    E-->>P: plates + 耗时
    P->>P: draw 标注图 + 保存原图
    P->>H: add_record(user_id)
    P-->>U: plates / annotated / record_id
```

**识别流水线**

<p align="center">
  <img src="docs/pipeline.svg" width="100%" alt="识别流程：输入图像 → YOLOv8n 检测 → 裁剪与外扩 → 透视校正 → CRNN + CTC → 规则后处理">
</p>

> 六个阶段都在本机完成：检测负责找到车牌框，裁剪阶段外扩后收紧，透视阶段把倾斜车牌转正，CRNN 以 64×192 灰度图逐字符解码，最后用规则与省份先验做校验和重打分。

---

## 项目结构

```text
.
├── app.py                          # 启动入口：python app.py [--host] [--port] [--debug]
├── requirements.txt
├── README.md
│
├── platelens/                      # 核心包
│   ├── __init__.py                 # __version__ = "1.0.0"
│   ├── config.py                   # 目录、权重路径、超参数、上传限制
│   ├── utils.py                    # 图片读写、结果结构、指标、CRNN、标注绘制、视频抽帧
│   ├── data.py                     # YOLO 标注读取、字符表 / CTC 解码、识别数据集
│   ├── engine.py                   # 推理引擎（检测 + 识别 + 标注）与端到端评估
│   ├── rules.py                    # 车牌规则层：规范化、I/O 纠正、结构校验
│   ├── province.py                 # 省份候选重打分：混淆对 + 省份 / 字母先验
│   ├── storage.py                  # SQLite：识别历史 + 审计日志
│   └── web/
│       ├── __init__.py             # create_app、LazyEngine、Settings、访问控制
│       ├── pages.py                # 页面路由 + 登录 / 注册 / 会话式认证接口
│       ├── api.py                  # REST API
│       ├── auth.py                 # 用户仓库、会话、CSRF、权限守卫
│       ├── services.py             # 页面与接口共享逻辑、ApiError、错误页
│       ├── templates/
│       │   ├── base.html           # 侧栏 + 页头 + toast + 确认弹窗
│       │   ├── auth_base.html      # 登录 / 注册页外壳
│       │   ├── login.html
│       │   ├── register.html
│       │   ├── stats.html          # 仪表台（首页）
│       │   ├── img_predict.html    # 图片识别（单张 + 批量）
│       │   ├── video_predict.html
│       │   ├── camera_predict.html
│       │   ├── records.html        # 三类记录页共用
│       │   ├── samples.html
│       │   ├── system_settings.html
│       │   ├── user_manage.html
│       │   ├── personal.html
│       │   ├── error.html
│       │   └── partials/icons.html # 导航 SVG 图标宏
│       └── static/
│           ├── style.css           # 设计令牌 + 全部组件样式
│           └── js/
│               ├── core.js         # window.PL：API / toast / 确认 / 拖拽 / 格式化
│               ├── img-predict.js
│               ├── video-predict.js
│               ├── camera-predict.js
│               ├── records.js
│               ├── samples.js
│               ├── settings.js
│               ├── users.js
│               └── personal.js
│
├── scripts/
│   └── cli.py                      # 预处理 / 训练 / 评估（子命令）
│
├── models/                         # yolo_plate.pt、crnn_plate.pt、yolov8n.pt、crnn_history.json
├── data/                           # 本地数据目录（不随仓库分发）：raw/、detect/、rec/、dataset_summary.json
├── outputs/                        # evaluation.json、platelens.db、settings.json、history/、uploads/
└── tests/                          # test_all.py：YOLO 标注 / 字符表 / 指标 / 路由与接口
```

---

## 环境要求

### 硬件

- CPU：最低 4 核，推荐 8 核及以上（纯 CPU 也能推理，速度较慢）
- 内存：最低 8 GB，推荐 16 GB
- GPU：可选，NVIDIA + CUDA 11.8+；有 GPU 时单图约 20 ms
- 磁盘：约 5 GB（依赖与权重，不含数据集）

### 软件

- 操作系统：Windows 10/11、Linux、macOS
- Python：3.10 – 3.12
- 可选：FFmpeg（部分视频容器格式的关键帧读取）
- 浏览器：Chrome / Edge / Firefox 任一较新版本

---

## 完整安装步骤

### 1. 获取代码

```bash
git clone <your-repo-url> platelens
cd platelens
```

### 2. 创建虚拟环境并安装依赖

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

`requirements.txt` 内容：

```text
flask>=3.0
ultralytics>=8.2
torch>=2.2
opencv-python>=4.9
numpy>=1.26
pillow>=10.0
tqdm>=4.66
```

GPU 版 PyTorch 请按官网命令安装对应 CUDA 版本；默认源安装的是 CPU 版或平台默认轮子。

### 3. 准备模型权重与字符表

识别只依赖 `models/` 下的权重（字符表保存在 `crnn_plate.pt` 内）；`data/raw/`、`data/detect/`、`data/rec/` 均被 `.gitignore` 忽略，克隆后 `data/` 下不会有示例图片或标注：

```text
models/yolo_plate.pt      # 检测权重，约 6.0 MB
models/crnn_plate.pt      # 识别权重，约 20.4 MB
models/yolov8n.pt         # 检测训练的初始化权重，约 6.2 MB
models/crnn_history.json  # CRNN 训练曲线（可选，仅展示）
```

`data/rec/charset.json` 由 `scripts/cli.py prepare` 生成，只在训练 / 评估时使用，推理不需要。

- **只做识别**：把训练好的 `.pt` 放进 `models/` 即可启动，字符表随识别权重保存在 checkpoint 中，不需要单独的 `charset.json`；
- **从零训练**：按 [模型训练](#模型训练) 用你自己的数据集执行 `prepare → detect → rec`，会自动生成权重、字符表与 `data/detect/data.yaml`；
- `data/detect/data.yaml`、`data/dataset_summary.json`、`data/detect/images/val` 等只在重新训练或验证集评测时使用，不是启动必需。

缺失权重时启动会打印 `[警告] 未找到模型权重`（或 `weights_ready: false`），识别接口会返回对应错误。

### 4. 启动

```bash
python app.py
```

启动参数：

```bash
python app.py --port 8000      # 换端口
python app.py --host 0.0.0.0   # 局域网可访问（无 HTTPS 时浏览器会禁用摄像头）
python app.py --debug          # 调试模式（模板热重载；生产勿用）
```

### 5. 注册账号并验证

1. 浏览器打开 `http://127.0.0.1:5000` → 跳到 `/login`；
2. 点「注册一个」，注册第一个账号（自动管理员），随后进入 `/stats`；
3. 打开 `/detect` 上传一张车牌图片；若管理员已开启数据集功能且本地备好了验证集，再到 `/samples` 抽样评测。

健康检查（无需登录）：

```bash
curl http://127.0.0.1:5000/api/health
```

```json
{
  "status": "ok",
  "version": "1.0.0",
  "engine_loaded": false,
  "weights_ready": true,
  "val_samples": 0,
  "server_time": "2026-10-30T10:00:00"
}
```

> `val_samples` 是本地验证集图片数，克隆仓库后默认为 `0`；准备好 `data/detect/images/val` 后该值才会变化。

---

## 使用说明

### 页面地图

侧栏共 11 个页面，按六组排列（数据集功能关闭时「分析验证」整组隐藏，实际显示五组）：

- **总览**：`/stats`（首页）
- **识别**：`/detect`、`/video`、`/camera`
- **历史记录**：`/records/images`、`/records/videos`、`/records/cameras`
- **分析验证**：`/samples`（受管理员数据集开关控制，默认隐藏）
- **系统管理**：`/admin/users`（仅管理员）、`/settings`
- **个人中心**：`/personal`

未登录访问任何业务页面都会跳转 `/login`；登录后回到原先要访问的页面。

### 仪表台 `/stats`（首页）

顶部四项：累计识别（含今日新增）、车牌总数（含平均每图）、主要来源、复核准确率。下方图表：近 14 天识别量趋势、来源构成、车牌类型构成、最近识别、识别置信度分布、高频车牌，以及验证集评测得到的模型指标。

### 图片识别 `/detect`

1. 拖拽图片到虚线区，或点击「点击选择文件」，或直接 `Ctrl+V` 粘贴剪贴板图片；选择后下方会立刻显示待识别图片预览；
2. 支持 JPG / PNG / BMP / WEBP，单次请求上限 100 MB；
3. 单张模式：标注图可点击放大，同时给出车牌列表、检测/识别置信度与耗时；
4. 批量模式：单次上限由系统设置的 `batch_max_files` 决定（默认 24 张），按文件生成结果卡，并汇总总张数、有牌张数、平均耗时；
5. 空状态提供「先用验证集样例看看效果」入口，跳转到 `/samples`；「清空」重置。

### 视频分析 `/video`

1. 上传 MP4 / AVI / MOV / MKV / WEBM；
2. 设置采样间隔（帧）与最大关键帧数（4–60）；
3. 结果：去重车牌数、关键帧数、总推理耗时、每个车牌的出现次数与首次时间，以及关键帧时间线。

### 摄像头 `/camera`

1. 在 `localhost` 或 HTTPS 下授权摄像头；
2. 开启会话后逐帧抓拍识别，命中车牌实时累计次数与最高置信度，并写入摄像头记录；
3. 停止会话后可查看本次统计与最近抓拍时间线。

### 三类记录 `/records/images`、`/records/videos`、`/records/cameras`

- 车牌号 / 文件名模糊搜索，来源标签筛选；
- 行内可下载原图、下载标注图、删除单条；「清空」需二次确认；删除会同步清理标注图与原图文件；
- 「导出 CSV」导出当前记录（UTF-8 BOM，Excel 直接打开不乱码）。

### 验证集评测 `/samples`

两套验证集可切换：**街景图**（检测 + 识别端到端，290 张）与**裁剪车牌**（仅识别，1,550 张，31 省各 50 张）。抽样 1–12 张逐字符对齐显示差异，并把每次抽样结果以「验证集评测」来源写入历史；「全量评估」跑完当前所选验证集并回写 `outputs/evaluation.json`。改动模型或阈值后适合做快速回归。

> 验证集**不在仓库内**：需先在本地准备好 `data/detect/images/val`（街景）或 `data/rec/images/val`（裁剪车牌），否则页面可正常打开但抽样与评估会提示没有样本。该页面与接口还受管理员「数据集功能开关」控制，默认关闭；关闭时导航不显示此入口。

### 系统设置 `/settings`

页面分四块：个人参数（所有账号）、数据集与验证集（受管理员开关控制）、管理员设置（仅管理员）、关于。

- **检测与识别**：置信度阈值、检测分辨率、单图车牌数上限、裁剪外扩比例、自动校正倾斜 / 斜拍车牌（先尝试四点透视变换，失败时退回平面旋转）、标注图是否显示置信度、保存识别历史；
- **视频与批量**：视频抽样步长、单视频最多帧数、批量单次上限；
- **模型权重**：权重文件列表与大小 / 更新时间，管理员可上传或删除 `.pt`（预置模型不可删除）；
- **数据集与验证集**：默认关闭，开关行为见下方「管理员设置」；开启后显示数据根目录、训练 / 验证 / 跳过样本数、字符集规模、车牌长度分布，没有摘要时给出本地准备步骤（放数据到 `data/raw/<数据集名>/`，运行 `python scripts/cli.py prepare`）；
- **管理员设置**：数据集功能开关、普通账号参数上限、全站默认参数（可直接逐项编辑保存，也可「将我的当前参数设为全站默认」或「恢复内置默认」）；
- 保存后立即生效；个人参数按账号保存，未改动的键继承全站默认值，超出管理员上限的值会被收紧（见 [配置说明](#配置说明)）。

### 用户管理 `/admin/users`

新增账号（用户名 / 姓名 / 密码 / 邮箱 / 电话）、搜索、改密、改角色、删除。不能删除当前登录账号；普通成员看不到此页。

### 个人中心 `/personal`

维护姓名、性别、邮箱、电话，修改密码，查看本人识别总量、今日新增、车牌数与平均耗时。

---

## 配置说明

### 运行设置（账号个人覆盖 + 全局默认值）

| 键 | 类型 | 默认 | 范围 | 说明 |
| --- | --- | --- | --- | --- |
| `conf_threshold` | float | `0.35` | 0.05 – 0.95 | 检测置信度阈值，越低召回越高、误检越多 |
| `det_imgsz` | int | `640` | 320 – 1280 | YOLO 推理分辨率，越大越易检出小车牌、耗时越高 |
| `max_plates` | int | `8` | 1 – 20 | 单图最多返回的车牌数，超出部分丢弃 |
| `pad_ratio` | float | `0.20` | 0.05 – 0.40 | 检测框外扩比例，再按牌底颜色收紧裁剪 |
| `auto_deskew` | bool | `true` | — | 自动估计倾角并转正裁剪车牌 |
| `draw_conf` | bool | `true` | — | 标注图是否在车牌号后显示置信度 |
| `save_history` | bool | `true` | — | 关闭后识别仍可用，但不写历史、不存标注图 |
| `batch_max_files` | int | `24` | 4 – 48 | 批量识别单次最多可选图片数 |
| `video_step` | int | `15` | 1 – 120 | 视频每隔多少帧取一帧 |
| `video_max_frames` | int | `30` | 4 – 60 | 单次视频最多处理的关键帧数 |

修改方式：`/settings` 页面，或 `POST /api/settings`。设置是**按账号**的：个人覆盖值写入 `users.settings` 列（`outputs/platelens.db`），重启仍生效；未覆盖的键继承全局默认值——全局默认在启动时读取 `outputs/settings.json`（该文件不存在或缺少某个键时，用上表默认值）。

`max_plates`、`batch_max_files`、`video_max_frames` 还会被管理员配额（见下表）收紧：账号保存的更大值在读取时自动降到上限，识别 / 批量 / 视频流程立即按收紧后的值执行。

### 管理员全站设置

由管理员在 `/settings` 的「管理员设置」卡片中维护，与个人默认值一起存入 `outputs/settings.json`：

| 键 | 类型 | 默认 | 范围 | 说明 |
| --- | --- | --- | --- | --- |
| `dataset_enabled` | bool | `false` | — | 数据集功能总开关；关闭时隐藏「验证集评测」导航，`/samples` 只显示说明，`/api/samples`、`/api/evaluate` 返回 403 |
| `cap_max_plates` | int | `20` | 1 – 20 | 普通账号 `max_plates` 的上限 |
| `cap_batch_max_files` | int | `48` | 4 – 48 | 普通账号 `batch_max_files` 的上限 |
| `cap_video_max_frames` | int | `60` | 4 – 60 | 普通账号 `video_max_frames` 的上限 |

管理员还可以直接编辑全站默认参数并保存，或把当前账号的个人参数一键「设为全站默认」，或「恢复内置默认」（同时重置数据集开关与配额）。

### 代码内常量（`platelens/config.py`）

| 常量 | 值 | 说明 |
| --- | --- | --- |
| `DET_IMG_SIZE` | 640 | YOLO 推理分辨率 |
| `REC_IMG_H` / `REC_IMG_W` | 64 / 192 | CRNN 输入尺寸（须与训练一致） |
| `MAX_UPLOAD_BYTES` | 100 MB | 单次请求体上限 |
| `THUMB_MAX_WIDTH` | 420 | 批量 / 视频缩略图宽度 |
| `SAMPLE_MAX_WIDTH` | 560 | 验证集样图展示宽度 |
| `SECRET_KEY_PATH` | `outputs/secret_key` | 会话签名密钥，首次启动自动生成，勿提交仓库 |

> 没有 `.env` 自动加载机制；改路径请直接修改 `config.py` 或传脚本参数。

---

## 模型训练

### 数据集格式

项目不绑定数据集来源，统一使用 **YOLO 格式**：自有采集、公开数据集、开源标注都只需按下面的目录放好即可。

原始数据集（`prepare` 的输入，默认 `data/raw/`）：

```text
data/raw/
├── images/                  # 或已划分的 images/{train,val}/
└── labels/                  # 与图片同名 .txt
```

标签每行 6 列（第 6 列可省略，省略时只用于检测训练）：

```text
class_id x_center y_center w h 车牌号
0 0.500000 0.500000 0.400000 0.200000 皖A12345
```

`prepare` 会按此格式输出：

```text
data/detect/
├── data.yaml
├── val_annotations.json     # 验证集真值（含车牌号）
├── images/{train,val}/
└── labels/{train,val}/      # 与图片同名，5 列归一化框
```

识别数据集为车牌裁剪图 + 标签：

```text
data/rec/
├── charset.json             # 字符表（含 blank=0）
├── train.tsv                # 文件名 \t 车牌号
├── val.tsv
└── images/{train,val}/...
```

### 多省份数据

早期数据以皖牌为主（占比超过 90%），直接训练会让其他省份识别明显偏弱。两个手段：

1. **合并外部数据**：`--raw` 可重复传多个 YOLO 数据集目录；
2. **省份重采样**：`--province-cap` 截断大省，`--province-min` 补齐小省（补出来的行在训练时每次都会走随机增强）。

`charset.json` 固定使用全国 31 省 + 24 字母 + 10 数字（65 字符 / 66 类），不会因某省样本缺失而丢字；`dataset_summary.json` 记录 `province_dist` 与 `province_missing`，缺省省份会在控制台提示。

> **识别训练集以真实拍摄车牌为主**（不使用 GAN 合成图），31 省各 1,200 张训练 + 50 张验证；另从街景数据抽取 3,288 张检测框裁剪车牌混入训练集（皖 1,800、苏 300，其余按配额），用于缓解「干净裁剪 → 街景裁剪」的域偏移。验证集保持纯规整裁剪，避免街景样本泄漏。此外独立留出 157 张街景裁剪作为 `data/rec/street_val/`（与训练集、检测验证集均不相交），训练时用 `--street-val` 指定它，按街景准确率挑选最优权重。外部数据放在 `data/external/<数据集名>/yolo/`（标准 YOLO 目录，标签第 6 列为车牌号；目录不随仓库分发，需自行准备）。

### 从零训练

```bash
# 1. 预处理：读取 YOLO 标注，划分 train/val，生成检测标签与识别裁剪图
#    --raw 可重复传多个数据集目录；--province-* 用于多省份均衡
python scripts/cli.py prepare --val-ratio 0.08 --seed 42 \
  --province-cap 4000 --province-min 300

# 2. 训练检测模型（热启动 + 分辨率与推理对齐）
python scripts/cli.py detect --epochs 50 --imgsz 640 --batch 16 \
  --name plate_detect_v2 --model models/yolo_plate.pt

# 3. 训练识别模型
python scripts/cli.py rec --epochs 30 --batch 128 --lr 1e-3 --workers 4

# 4. 评估：街景端到端 + 识别验证集（31 省裁剪车牌），写入 outputs/evaluation.json
python scripts/cli.py evaluate --num 500 --rec-num 0 --conf 0.35 --demos 6
```

产物：

- `models/yolo_plate.pt`、`models/crnn_plate.pt`、`models/crnn_history.json`
- `data/dataset_summary.json`：训练 / 验证张数、字符集与车牌长度分布
- `outputs/evaluation.json`：端到端指标、识别验证集指标（按省份 / 长度拆分）与错误样例

### 训练建议

- 检测：训练分辨率要和推理一致（这里是 `640`），训练时用 `--model` 热启动比从 COCO 权重从头训收敛更稳；数据少时用 `--fraction` 控制采样比例；
- 识别：`64×192` 兼顾 7 位与 8 位新能源车牌；改尺寸时同步 `config.REC_IMG_H/W`，引擎按 checkpoint 里记录的尺寸自适应；
- 显存不足：调小 `--batch`（检测 24 → 12 → 8；识别 128 → 64 → 32）；
- 类别不均衡：按省份 / 字符统计重采样或引入 focal loss，可改善「鄂 / 粤」这类混淆。

---

## 模型评估

`scripts/cli.py evaluate` 分两部分，结果一起写入 `outputs/evaluation.json`。检测的 Precision / mAP 不在该文件中，用 Ultralytics val 单独评估：

```bash
yolo val model=models/yolo_plate.pt data=data/detect/data.yaml imgsz=640
```

**1. 街景端到端**（`data/detect/images/val`，检测 + 识别）：

- `num_images`：参与评估的图片数
- `det_recall_iou50`：真值框与预测框 IoU ≥ 0.5 视为检出
- `plate_exact_acc`：预测车牌与真值完全一致的比例
- `char_acc`：`1 - 编辑距离 / 真值长度`，按图片平均
- `avg_ms`：单图平均耗时（检测 + 识别 + 后处理）
- `by_province` / `by_length`：按省份、车牌长度拆分的整串 / 字符准确率
- `rec_model_acc`：CRNN 权重自带的验证准确率
- `wrong_examples`：典型错误（文件名、真值、预测、IoU）

**2. 识别验证集**（`rec_eval`，`data/rec/images/val` 的 1,550 张裁剪车牌，只走 CRNN）：

- `plate_exact_acc` / `char_acc` / `avg_ms`：同上的识别指标
- `by_province`：31 省各自的整串 / 字符准确率，样本多的排前面
- `by_length`：`7位` / `8位`（新能源）分别统计
- `wrong_examples`：识别错误样例（文件名、真值、预测、识别置信度）

`--rec-num 0` 表示评估全部 1,550 张；Web 端 `/samples` 页的「裁剪车牌」模式调用同一套逻辑。

**训练与评估曲线**（`runs/plate_detect_v2`，50 epoch，Ultralytics 默认输出）：

<p align="center">
  <img src="docs/figures/det-results.png" width="760" alt="YOLOv8n 检测模型 50 epoch 的损失、Precision、Recall 与 mAP 曲线">
</p>

| 混淆矩阵 | Precision–Recall 曲线 |
| :--: | :--: |
| <img src="docs/figures/det-confusion.png" width="380" alt="检测混淆矩阵：plate 与 background"> | <img src="docs/figures/det-pr-curve.png" width="380" alt="检测 Precision–Recall 曲线"> |

> 曲线来自检测模型重训（640 输入、50 epoch、旧权重热启动）；mAP@0.5 最终 **99.5%**，mAP@0.5–0.95 **86.2%**，与 [识别效果](#识别效果) 表中的实测值一致。`results.png` / `confusion_matrix.png` / `PR_curve.png` 由 `yolo train` 自动写入运行目录。

---

## REST API

- 基础路径：`http://127.0.0.1:5000/api`
- 返回 JSON；出错时返回 `{ "error": "错误信息" }`，HTTP 状态码表示错误类型（400 / 401 / 403 / 404 / 413 / 500）
- 未登录访问业务接口返回 `401`；`/api/health` 与 `/api/login`、`/api/register` 公开
- 写请求需要 CSRF token：表单字段 `csrf_token` 或请求头 `X-CSRF-Token`

### 认证

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/login` | JSON `{username, password}`；成功返回 `{code:0, data:{token, role}}` 并写入会话 cookie |
| POST | `/api/register` | JSON `{username, password}`；首个账号自动管理员 |
| POST | `/api/logout` | 清除会话 |
| GET | `/api/user/me` | 当前登录用户资料 |

### 识别与数据

| 方法 | 路径 | 参数 | 说明 |
| --- | --- | --- | --- |
| GET | `/api/health` | — | 版本、权重与引擎状态、验证集样本数 |
| GET | `/api/config` | — | 当前设置、指标摘要、数据集规模、上传限制、`dataset_enabled` 与管理员配额 |
| GET | `/api/model` | — | 模型结构、参数量、权重文件、训练历史、评估结果 |
| POST | `/api/settings` | JSON：`conf_threshold` / `det_imgsz` / `max_plates` / `pad_ratio` / `auto_deskew` / `draw_conf` / `save_history` / `batch_max_files` / `video_step` / `video_max_frames` | 更新当前账号设置并持久化 |
| POST | `/api/recognize` | form：`image`，可选 `conf` | 单图识别 |
| POST | `/api/batch` | form：`images`（多文件，上限 `batch_max_files`，默认 24） | 批量识别 |
| POST | `/api/video` | form：`video`，可选 `step` / `max_frames` | 视频关键帧识别 |
| POST | `/api/rtsp` | JSON：`url`（`rtsp://` / `rtsps://`），可选 `step` / `max_frames` | RTSP 抽帧识别，返回去重车牌与关键帧，不写历史 |
| GET | `/api/samples` | `n`（默认 6）、`source`（`detect` / `rec`） | 验证集随机样例（含真值）；数据集功能未开启时返回 403 |
| POST | `/api/evaluate` | JSON：`num`（0 = 全量）、`source`（`detect` / `rec`） | 验证集快速评估；数据集功能未开启时返回 403 |
| GET | `/api/history` | `page` / `page_size` / `query` / `source` | 历史分页查询 |
| DELETE | `/api/history/<id>` | — | 删除单条 |
| DELETE | `/api/history` | — | 清空当前账号全部记录 |
| GET | `/api/history/export` | `format=csv\|json` | 导出历史 |
| GET | `/api/stats` | — | 仪表台数据 + 评估指标 |

### 摄像头

| 方法 | 路径 | 参数 | 说明 |
| --- | --- | --- | --- |
| POST | `/api/camera/start` | — | 开启会话并清空累计 |
| POST | `/api/camera/frame` | form：`frame` | 识别单帧，命中则写入记录 |
| POST | `/api/camera/stop` | — | 结束会话，返回累计车牌与次数 |

### 模型文件与用户

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/models` | 列出 `models/` 下的权重文件（登录即可） |
| POST | `/api/models` | 上传 `.pt` 权重（仅管理员） |
| DELETE | `/api/models/<name>` | 删除权重，预置权重不可删（仅管理员） |
| GET | `/api/audit` | 审计日志分页查询，支持 `action` / `user_id` 过滤（仅管理员） |
| GET | `/api/users` | 用户列表（仅管理员） |
| POST | `/api/users` | 新建用户（仅管理员） |
| PATCH | `/api/users/<id>` | 改资料 / 角色（本人或管理员） |
| DELETE | `/api/users/<id>` | 删除用户（仅管理员，不能删自己） |
| POST | `/api/users/<id>/password` | 改密码（本人或管理员） |

### 调用示例

脚本调用需要先登录拿会话 cookie 与 CSRF token：

```bash
# 1. 登录，拿到 token
curl -c cookies.txt -X POST http://127.0.0.1:5000/api/login \
  -H "Content-Type: application/json" \
  -d '{"username":"tester","password":"newpass123"}'
# {"code":0,"message":"登录成功","data":{"token":"<csrf>","role":"admin"}}

# 2. 带 cookie + token 调用识别
curl -b cookies.txt -F "image=@car.jpg" \
  -H "X-CSRF-Token: <csrf>" \
  http://127.0.0.1:5000/api/recognize
```

```json
{
  "filename": "car.jpg",
  "num_plates": 1,
  "plates": [
    {
      "text": "皖A12345",
      "det_conf": 0.96,
      "rec_conf": 0.99,
      "bbox": [x1, y1, x2, y2],
      "plate_type": "fuel",
      "valid": true
    }
  ],
  "ms": 21.4,
  "conf_threshold": 0.35,
  "annotated": "data:image/jpeg;base64,...",
  "record_id": 42,
  "thumb_url": "history/xxxx.jpg"
}
```

---

## 数据库说明

SQLite 文件：`outputs/platelens.db`，包含 `records`、`users`、`audit_logs` 三张表。

### `records`（识别历史）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `id` | INTEGER PK | 自增主键 |
| `created_at` | TEXT | ISO 时间字符串 |
| `source` | TEXT | `upload` / `batch` / `video` / `sample` / `camera` |
| `filename` | TEXT | 原始文件名 |
| `texts` | TEXT | JSON 数组，一张图内所有车牌 |
| `best_text` | TEXT | 置信度最高的车牌 |
| `det_conf` / `rec_conf` | REAL | 检测 / 识别置信度 |
| `latency_ms` | REAL | 推理耗时 |
| `num_plates` | INTEGER | 车牌数量 |
| `plate_type` | TEXT | 车牌类型：`fuel` / `new_energy` / `large` / `other` |
| `thumb` | TEXT | 相对 `outputs/` 的标注图路径 |
| `input_ref` | TEXT | 相对 `outputs/` 的原图 / 原视频路径 |
| `output_ref` | TEXT | 相对 `outputs/` 的结果文件 |
| `ground_truth` | TEXT | 真值（验证集样图才有） |
| `correct` | INTEGER | 1 正确 / 0 错误 / NULL 无真值 |
| `user_id` | INTEGER | 归属账号；`NULL` 表示多用户改造前的旧数据 |

索引：`idx_records_created(created_at DESC)`、`idx_records_text(best_text)`、`idx_records_user(user_id)`。

### `users`（账号）

| 字段 | 说明 |
| --- | --- |
| `id` / `username` / `password_hash` | 主键、唯一用户名、Werkzeug 哈希（不存明文） |
| `settings` | 个人设置 JSON（覆盖全局默认） |
| `name` / `sex` / `email` / `tel` | 个人资料 |
| `role` | `admin` / `user` |
| `created_at` | 注册时间 |

### `audit_logs`（敏感操作审计）

| 字段 | 说明 |
| --- | --- |
| `id` / `created_at` | 自增主键、操作时间 |
| `user_id` / `username` | 操作者；登录失败时 `user_id` 为空，保留尝试的用户名 |
| `action` | 动作：`login` / `login_failed` / `register` / `delete_record` / `clear_history` / `export_history` / `password_change` / `user_create` / `user_role_change` / `user_delete` / `model_upload` / `model_delete` / `admin_settings_update` / `admin_defaults_copy` / `admin_defaults_reset` |
| `target` | 操作对象：记录 ID、用户名、模型文件名等 |
| `detail` | 补充信息，例如导出格式、修改后的角色 |
| `ip` | 请求来源 IP |

索引：`idx_audit_created(created_at DESC)`、`idx_audit_action(action)`。除登录失败外，其余动作都带操作者 `user_id`；查询入口为 `GET /api/audit`（仅管理员）。

---

## 测试

```bash
python -m unittest discover -s tests -v
```

覆盖范围（40 个用例，不加载模型，秒级完成）：

- `test_all.py`：YOLO 标注读取、省份均衡采样、字符编解码与 CTC、IoU / 编辑距离 / 最优框匹配、匿名跳转登录、注册登录流程、11 个页面渲染、旧路径 301 重定向、设置表单 POST、CSRF 校验、用户间历史隔离、历史增删与导出、统计结构、省份候选重打分（混淆对 / CTC 分差 / 先验方向）、未知路径 404、健康检查（公开可访问）、识别缺少文件时的错误。

---

## 生产部署

开发服务器（`python app.py`）已开启 `threaded=True`，个人与小团队够用。对外服务建议：

```bash
pip install waitress
waitress-serve --host 0.0.0.0 --port 5000 --call platelens.web:create_app
```

或 Gunicorn：

```bash
pip install gunicorn
gunicorn "platelens.web:create_app()" --bind 0.0.0.0:5000 --workers 1 --threads 4
```

注意事项：

- **保持单 worker**：模型常驻内存，多进程会重复加载权重并争抢显存；并发靠线程，推理已串行化；
- **反向代理**：Nginx 转发时把 `client_max_body_size` 调到 100m 以上（视频上传）；
- **持久化目录**：`outputs/`（数据库、设置、标注图、`secret_key`）与 `models/` 需要挂载持久卷；
- **HTTPS**：摄像头功能要求安全上下文，局域网访问时请配 HTTPS，否则浏览器不授权摄像头；
- **模型预热**：`python app.py` 启动后会在后台线程自动加载模型，侧栏状态由「引擎预热中」自动变为「引擎就绪」。用 waitress / Gunicorn 等 WSGI 入口时不会自动预热，首个识别请求会多等数秒；显存紧张时可给 `python app.py` 加 `--no-preload`，改为首次识别时加载。

---

## 常见问题

**Q：为什么没有默认账号？怎么登录？**
系统不预置账号。首次打开 `/login` 页面点「注册一个」，第一个注册的账号即管理员。已有旧数据库但忘记原账号密码时，用 [账号与权限](#账号与权限重要) 里的命令查看 / 重置。

**Q：注册时提示「该用户名已被注册」？**
说明数据库里已有同名账号。换个用户名，或按上文命令查看现有账号。

**Q：首次识别很慢，正常吗？**
`python app.py` 启动时已在后台预热，通常数秒后引擎就绪；用 waitress / Gunicorn 启动不会自动预热，首次识别会多等数秒，见 [生产部署](#生产部署)。

**Q：路径里有中文会报错吗？**
不会。OpenCV 原生 `imread/imwrite` 对中文路径不安全，项目统一用 `imdecode/imencode` 封装；视频会先复制到 `outputs/uploads` 再打开。

**Q：阈值怎么调？**
默认 `0.35`。漏检多就调低（0.2–0.3），误检多就调高（0.5–0.7）。设置页保存后立即对已加载引擎生效。

**Q：为什么视频识别只有一部分车牌？**
按 `step` 抽样而非逐帧，车牌只出现一两帧时可能错过。把 `video_step` 调小（如 5）、`max_frames` 调大（如 60）可提高覆盖率，代价是耗时增加。

**Q：摄像头打不开 / 一直转圈？**
浏览器只在 `localhost`、`127.0.0.1` 或 HTTPS 下允许 `getUserMedia`。用 `--host 0.0.0.0` 从别的机器访问时，需要配置 HTTPS 或反向代理。

**Q：CSV 打开乱码？**
导出文件带 UTF-8 BOM，Excel 可直接打开；若仍乱码，请用「数据 → 自文本」并选择 UTF-8。

**Q：接口返回 403「CSRF 校验失败」？**
写请求需要 `X-CSRF-Token`（值来自 `/api/login` 返回的 `token`，或页面里的 `csrf_token` 隐藏域）。GET 请求不需要。

**Q：服务重启后设置还在吗？**
在。个人设置存在 `users.settings`（`outputs/platelens.db`）里，重启后仍然生效；想恢复默认值，在 `/settings` 页面重新保存，或清空该账号的 `settings` 列。

**Q：显存不足 / 训练很慢？**
调小 `--batch`，或用 prepare 的 `--limit` / 训练检测时的 `--fraction` 用小样本先跑通流程；CPU 训练不建议用于正式模型。

**Q：能识别新能源 8 位车牌吗？**
可以。字符集与评估已覆盖 8 位车牌（验证集 599 张样本），当前识别输入为 64×192，可容纳 8 位字符；若改用更窄的输入需重新训练识别模型。

**Q：克隆后 `data/` 是空的，`/samples` 显示没有样本？**
正常。仓库不内置数据集，`data/raw`、`data/detect`、`data/rec` 都需要本地准备。单图 / 批量 / 视频识别不受影响（只依赖 `models/` 权重）；只有验证集评测和重新训练需要数据，按 [模型训练](#模型训练) 准备即可。另外数据集功能默认关闭，需要管理员在 `/settings` 开启后才会出现「验证集评测」入口与相关接口。

**Q：端口 5000 被占用？**
换端口：`python app.py --port 8000`；或先确认占用进程后再启动。

---

## 贡献

欢迎提交 Issue 与 Pull Request。为了让问题可复现、改动可验证，请尽量做到：

- **报告问题**：说明操作系统、Python 版本、是否使用 GPU、复现步骤、期望结果与实际结果；识别错误请附脱敏后的裁剪图或终端日志，不要上传含真实车牌的完整照片。
- **提交代码**：
  1. 从默认分支新建分支，保持改动聚焦，不混入无关格式化；
  2. 运行 `python -m unittest discover -s tests -q`，确保全部用例通过；
  3. 涉及检测 / 识别链路的改动，附上改动前后的 `outputs/evaluation.json` 指标或验证集对比；
  4. 提交 Pull Request，说明动机、方案与验证方式。
- **代码约定**：识别链路按现有分层放置（`engine.py` 推理、`rules.py` 规则、`province.py` 省份候选）；页面与接口共享逻辑放在 `services.py`；`data/`、`models/`、`outputs/` 不提交。
- **数据规范**：不要提交含真实个人信息或未脱敏车牌的数据；新增样本请说明来源与许可。

---

## 许可证

本项目代码采用 **MIT License**，见 [LICENSE](LICENSE)。可以自由使用、修改与分发，包括商业用途，但需保留版权声明与许可声明。

- 仓库不包含数据集；训练数据与第三方权重的许可由各自提供方决定，MIT 不覆盖这部分内容。
- `models/` 中的预训练权重若来自第三方，请同时遵守原始权重的许可条款。

作者：**YanQvQ** · 源码：<https://github.com/YanQvQ/platelens>

Copyright (c) 2026 YanQvQ

