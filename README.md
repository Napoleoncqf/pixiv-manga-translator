# Pixiv 漫画自动下载 + 翻译嵌字

## 工作平台与接续

2026-10-01 确认：**Windows 主端，按需维护**。漫画下载、翻译与嵌字工具集中在 `D:/Projects/manga_translator`，对应仓库为 `Napoleoncqf/pixiv-manga-translator`。

接续入口为本 README 的使用与开发说明；继续任务前记录处理到的作品、有效输出和下一步。本机环境、模型和原始漫画按各自位置维护，不将仓库同步视为输入与依赖的完整迁移。

> 上游 [Saber-Translator](https://github.com/MashiroSaber03/Saber-Translator) 的原 README 见 [`SABER_TRANSLATOR_README.md`](./SABER_TRANSLATOR_README.md)

基于 [Saber-Translator](https://github.com/MashiroSaber03/Saber-Translator) 后端的全自动日漫翻译流水线：
**Pixiv 下载 → 版面分割 → Gemini Vision 翻译 → 分级擦除 → 中文嵌字**

| 功能 | 工具 |
|------|------|
| 一键下载 Pixiv 用户作品 / series | `download_pixiv.py` |
| 批量翻译嵌字 | `translate_manga.py`（跑在 `venv-pipeline`） |
| CTD 检测 + 文字渲染后端 | Saber-Translator `app.py`（跑在 `venv`） |
| 对比原图审查译图 | `audit_translations.py` |

## 核心特性

- **本地版面分割**：[Koharu Layout HighRes](https://huggingface.co/mayocream/koharu-layout-highres)（RF-DETR Seg 2XL，Apache-2.0）一次给出文字 / 音效字 / 气泡 / 分镜的框和掩膜；CTD 只做补召回和笔画级掩膜
- **每页一次 Gemini 调用**：带编号的整页图 + 每个单元的放大图，结构化 JSON 返回原文、译文、类型（对白 / 旁白 / 心声 / 音效 / 标签 / 非日文 / 看不清），同时报告漏检的字
- **分级擦除**：掩膜外一圈像素颜色均匀就纯色填充，有网点、线稿、画面就用 [lama-manga](https://huggingface.co/mayocream/lama-manga) 修复；只改掩膜内的像素
- **跨页上下文**：前 3 页的原文 / 译文、自动积累的术语表、可选的 `series.yaml`（角色、称呼、口癖、固定译法）一起进提示词；文字颜色提示说话人
- **中间结果落盘**：每页 `<页>.json` 记录单元、掩膜、译文；断点续跑不重调 Gemini，手改译文后 `--rerender` 秒级重出图
- **圆润字体 + 原文颜色**：站酷快乐体；文字颜色取自原图笔画；气泡独占时用整个气泡内部排版，字号更大
- **宁可不翻也不错翻**：音效字、角色标签、非日文、看不清的字保留原图；漏检框拿不到可靠掩膜就记"待复核"，不乱擦

## 翻译管线

```
原图 ─┬─→ Koharu 分割（text / onomatopoeia / bubble / panel）
      └─→ Saber 后端 CTD（补召回 + 笔画掩膜）
                    │
                    ↓
     生成翻译单元：归属气泡、气泡内音效按对白、按分镜阅读顺序编号
                    │
                    ↓
   [Gemini] 编号整页图 + 单元放大图 + 术语表 + 前 3 页译文
   → regions（原文/译文/类型）+ missed（漏检框）+ glossary_additions
                    │
                    ↓
     漏检框：匹配整页音效实例 → 局部重跑 Koharu → CTD 掩膜 → 都没有就待复核
                    │
                    ↓
     校验通过立即写 <页>.json（之后的步骤失败也不用重调 Gemini）
                    │
                    ↓
     分级擦除（纯色 / lama-manga）→ Saber 渲染 → <页>_translated.png
```

## 过滤与类型

| 情况 | 处理 |
|------|------|
| Koharu 判为音效且在气泡外 | 不送翻译，保留原图 |
| 气泡内被判成音效（「!」「で?」之类短句） | 按对白送翻译 |
| 同一处既判文字又判音效（装饰标题常见） | 送翻译，由 Gemini 判类型 |
| Gemini 判为 sfx / label / non_japanese / unreadable | 不擦不渲染，保留原图 |
| 原文或译文是跳过词（默认：長女/次女/三女 等角色标签） | 同上 |
| CTD 补召回的极扁横条（宽高比 > 4 且高 < 80） | 丢弃（时间戳、页码） |

## 排版规则

漫画中文约定：**默认竖排**。

| 条件 | 方向 / 处理 |
|------|------|
| 译文含数字、只有一个字、只有 ？！ | 横排 |
| 气泡外的横扁标题（宽 > 高 × 1.3 且高 < 150） | 横排，排版框高度扩一倍 |
| 排版框宽 > 高 × 1.5 | 横排 |
| 其他 | 竖排 |
| 单元独占一个气泡 | 用气泡内部（腐蚀掉尾巴、四周留 12%）当排版框 |
| 背景复杂、走了 LaMa 的字 | 加描边（深色字白边，浅色字黑边） |
| 自动换行处的 ，。！？」…♪ | 不放行/列首，挂到上一行末尾（最多 2 个）；开括号不放行尾 |

## 环境要求

- Python 3.10+（本机 3.13）
- NVIDIA GPU，16GB 显存够用（翻译脚本峰值约 4.2GB + 后端 CTD）；CPU 也能跑但慢
- Windows / Linux / macOS

## 安装

两个虚拟环境：Saber 后端为 PaddleOCR-VL 锁定了 `transformers==4.55`，而 rfdetr 需要 `transformers>=5.1`，装不进同一个环境。

### 1. 后端环境 `venv`

```bash
python -m venv venv
venv/Scripts/python -m pip install -r requirements-gpu.txt
venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
venv/Scripts/python -m pip install python-dotenv
# CPU 版用 requirements-cpu.txt
```

### 2. 翻译脚本环境 `venv-pipeline`

```bash
python -m venv venv-pipeline
venv-pipeline/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
venv-pipeline/Scripts/python -m pip install -r requirements-pipeline.txt
```

### 3. 下载模型（`models/` 不进仓库）

```bash
# CTD（后端用）
mkdir -p models/ctd
curl -L -o models/ctd/comictextdetector.pt \
  https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/comictextdetector.pt

# Koharu Layout HighRes（版面分割）
mkdir -p models/koharu-layout
for f in model.safetensors config.json LICENSE NOTICE; do
  curl -L -o models/koharu-layout/$f https://huggingface.co/mayocream/koharu-layout-highres/resolve/main/$f
done
# 校验：sha256sum models/koharu-layout/model.safetensors
# 应为 03de2f77281974f5084cdd8652ace2b55dc15ac0378aed66654e62537cdda255

# lama-manga（擦除）
mkdir -p models/lama-manga
for f in lama-manga.safetensors config.json; do
  curl -L -o models/lama-manga/$f https://huggingface.co/mayocream/lama-manga/resolve/main/$f
done
```

### 4. 构建前端（可选，仅 Saber Web UI 需要）

```bash
cd vue-frontend && npm install && npm run build && cd ..
```

### 5. 配置 Vertex AI

```bash
cp .env.example .env
# 推荐 ADC：填 VERTEX_PROJECT_ID（或 GOOGLE_CLOUD_PROJECT）、VERTEX_LOCATION，
# 并设置 GOOGLE_APPLICATION_CREDENTIALS；没有项目配置时才回退旧的 VERTEX_API_KEY / GEMINI_API_KEY
```

## 使用流程

### 第一步：启动 Saber-Translator 后端

```bash
# 终端 1：只当检测/渲染后端用（不开浏览器、不预加载 MangaOCR，省显存）
SABER_HEADLESS=1 venv/Scripts/python app.py
# PowerShell： $env:SABER_HEADLESS="1"; venv\Scripts\python app.py
```
后端监听 `http://127.0.0.1:5000`，翻译期间保持运行。想用 Saber 的 Web UI 时去掉 `SABER_HEADLESS`。

### 第二步：下载 Pixiv 作品

首次使用需要授权 Pixiv（一次性，refresh-token 会自动缓存）：

```bash
venv/Scripts/gallery-dl oauth:pixiv
```

跟着提示在浏览器登录授权即可。

支持多种下载粒度：

```bash
# 用数字 ID 下载用户全部作品
python download_pixiv.py 19291125

# 只下载某个 series（自动按 series 归类到子目录）
python download_pixiv.py "https://www.pixiv.net/user/19291125/series/292133"

# 单张作品
python download_pixiv.py "https://www.pixiv.net/artworks/143354025"

# 指定输出根目录
python download_pixiv.py 19291125 my_downloads/
```

目录结构：
```
pixiv_download/
└── pixiv/
    └── <用户ID> <用户名>/
        ├── series_<系列ID><系列标题>/   # series 作品归到子目录
        │   ├── 143354025_p0.jpg
        │   └── ...
        └── <作品ID>_p0.jpg              # 散图放用户根目录
```

### 第三步：批量翻译

```bash
# 终端 2
P=venv-pipeline/Scripts/python
S="pixiv_download/pixiv/19291125 takepoison5/series_292133妹"

$P translate_manga.py "$S"                  # 输出到 $S/translated/
$P translate_manga.py "$S" output/          # 指定输出目录
$P translate_manga.py "$S" --pages '137178529_p0*,1416*'   # 只跑部分页（通配符）
$P translate_manga.py "$S" --force          # 忽略已有结果，重新检测翻译
$P translate_manga.py "$S" --rerender       # 只用 JSON 重新擦除和渲染，不调 Gemini
```

页面按文件名里的数字自然排序（`_p2` 在 `_p10` 前），并按这个顺序翻译，好让后面的页用上前面的译文和术语。

**断点续跑**：每页的 `<页>.json` 记录源图哈希和状态（`no_text` / `translated` / `rendered` / `failed`）。重跑时已出图的页跳过；已翻译但没出图的页只渲染、不调 Gemini；失败的页重跑；源图变了自动重来。

**手改译文**：编辑输出目录里 `<页>.json` 的 `units[].translation`，再跑 `--rerender`。`needs_review` 里是 Gemini 报告了、但没找到可靠掩膜而保留原图的地方，可以对照检查。

### 可选：系列配置 `series.yaml`

放在输入图片目录里：

```yaml
characters:
  - name: 長女          # 日文名或标签
    zh: 大姐            # 中文译名
    call: 姐姐          # 别人怎么称呼她（可选）
    speech: 说话带「〜ですわ」  # 口癖、语气（可选）
    color: "#b5523b"    # 台词文字颜色（可选，提示说话人）
glossary:               # 固定译法（优先于自动术语表）
  ゲーム: 游戏
skip_words: [長女, 次女, 三女]   # 原样保留不翻译的词；不写就用默认的角色标签词
notes: 三姐妹日常，口语化、轻松
```

没有这个文件也能跑：Gemini 每页报告的新术语会存进页 JSON，后面的页自动沿用。

### 审查

```bash
venv-pipeline/Scripts/python audit_translations.py "$S"            # 默认对比 $S/translated
```
审查结果写到 `audit_result.json`；拿不到有效审查结果的图判为不合格。

## 网页上传服务（`webapp/`）

手机上传图片或 PDF，本机排队翻译，再取回译图、PDF 或 ZIP。入口有两个：

- 本机：`http://127.0.0.1:28296/`（不需要登录）
- 网站：`https://isotopebase.com/manga/`（Diary 登录。服务器 `127.0.0.1:18893` 经 SSH 反向隧道连到本机网关 `127.0.0.1:28297`；服务器端部署见 website 仓库 `docs/manga.md`）
- 本机端口要在系统动态端口范围之外（`netsh interface ipv4 show dynamicport tcp`）。这台电脑的动态范围被改成了 1024 起，Hyper-V / WSL 每次开机会在里面随机保留几段（`netsh interface ipv4 show excludedportrange protocol=tcp`），落进去就绑不上（WinError 10013）。2026-12-04 原来的 8296 / 8297 就是这样，改成了 28296 / 28297。

```bash
# 前台跑（开发 / 排错）。会自己拉起 Saber 后端（SABER_HEADLESS=1，只听 127.0.0.1）；
# --no-private 不开网关和隧道，--no-backend 不托管后端
venv-pipeline/Scripts/python -m webapp.app --no-private

# 网站入口：先生成网关凭据（DPAPI 加密存在 ~/.local/share/isotope-maintenance/runtime/manga-private.json）
venv-pipeline/Scripts/python -m webapp.setup_private

# 常驻：注册计划任务 "Isotope Manga Translator"（当前用户登录时启动，经 conhost 隐藏运行）
pwsh -File webapp/Install-MangaTask.ps1
Start-ScheduledTask -TaskName 'Isotope Manga Translator'
```

- 一个任务算一本：多张图按文件名自然排序，PDF 按页序；前几页的译文当后面的上下文。一个 GPU，任务串行。
- 限制：单次 100 MB、200 页，每张图不超过 6000 万像素；PDF 不能带密码。
- PDF 拆页时，整页只有一张正向 JPEG/PNG 的直接取原图，其余按 300dpi 渲染（长边封顶 4000）。
- 结果：`result.zip` 放原尺寸 PNG（没有字或失败的页放原图）；`result.pdf` 用于阅读（JPEG，长边封顶 3000）。
- 备用模型：Gemini 重试用完（断线重连 2 次、整页再试 1 次都不行）时，按 `TRANSLATE_FALLBACK_MODEL` 的顺序改用备用模型翻这一页。备用模型不查漏（框坐标习惯和 Gemini 不同），用了备用的页在缩略图上标"备用"，页 JSON 记 `fallback_model`，想换回 Gemini 就用 CLI `--pages <那几页> --force` 重翻。2026-11-29 用 4 页实测：Kimi-K2.6 译文最接近 Gemini，但一页 2–5 分钟；Qwen3-VL-32B 每页 20–40 秒、最稳，但会认错字；所以 Kimi 在前、Qwen 兜底。
- 取消：当前页翻完就停；"继续翻译 / 重试失败页"只跑没完成的页，已翻译的页靠 `<页>.json` 续跑，不再调 Gemini。服务重启后没跑完的任务自动接着跑。
- 显存：队列空 5 分钟后释放 Koharu / LaMa；每页开始前查本机照片小屋（`127.0.0.1:8292`），它在生图就先等。反过来照片小屋并不知道这边在跑，两边同时跑可能显存不够。
- 数据和日志都在 `webapp-data/`（不进 Git）：`jobs/<任务>/`、`service.log`（超过 20 MB 轮换成 `.1`）、`service-console.log`（Python 起来之前的报错）、`saber-backend.log`、`private-bridge.log`。任务不会自动清理，在页面上删除。
- 任务经 `conhost.exe` 启动 pwsh。系统默认终端是 Windows Terminal 时，直接启动的 pwsh 会弹出一个可见窗口（`-WindowStyle Hidden` 不管用），关掉它服务就被结束；2026-11-29 遇到过，服务启动几秒就死。
- 停止计划任务只结束最外层的 conhost。服务盯着 conhost 和 pwsh（`--parent-pid` 给两次），任一没了就正常关闭；SSH 隧道和 Saber 后端随服务一起结束（Job Object），不留孤儿进程；正在翻的那页下次启动接着跑。
- 服务中途退出后，任务不会自己再起来（计划任务的"失败重启"只管启动失败），要 `Start-ScheduledTask` 或重新登录。`service.log` 会记下收到的控制台事件（Ctrl+C、关窗口等）和当时挂在这个控制台上的进程。

## 配置项 (.env)

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `VERTEX_PROJECT_ID` / `GOOGLE_CLOUD_PROJECT` | — | Vertex 项目（配了就走 ADC） |
| `VERTEX_LOCATION` | `global` | Vertex 区域 |
| `GOOGLE_APPLICATION_CREDENTIALS` | — | 服务账号 JSON 路径 |
| `VERTEX_API_KEY` / `GEMINI_API_KEY` | — | 没有项目配置时的旧 key 回退 |
| `TRANSLATE_MODEL` | `gemini-3.1-pro-preview` | 翻译模型 |
| `TRANSLATE_FALLBACK_MODEL` | 空（不启用） | 备用翻译模型，逗号分隔、按顺序尝试，如 `Pro/moonshotai/Kimi-K2.6,Qwen/Qwen3-VL-32B-Instruct` |
| `TRANSLATE_FALLBACK_TIMEOUT` | `420` | 每个备用模型等多少秒 |
| `LLM_BASE_URL` / `LLM_API_KEY` | — | 备用模型的 OpenAI 兼容接口（硅基流动 `https://api.siliconflow.cn/v1`），直连不走代理 |
| `AUDIT_MODEL` | `gemini-2.5-flash` | 审查模型 |
| `TRANSLATE_FONT` | `src/app/static/fonts/ZhanKuKuaiLeTi.ttf` | 渲染字体 |
| `TRANSLATE_API_BASE` | `http://127.0.0.1:5000/api` | 后端地址 |
| `SABER_HEADLESS` | 空 | 后端设为 `1` 时不开浏览器、不预加载 MangaOCR |

## 项目结构

```
manga_translator/
├── app.py                      # Saber-Translator 后端入口
├── translate_manga.py          # 翻译嵌字主流程（Gemini 调用、单元翻译、排版、续跑）
├── pipeline/                   # 本地处理模块（venv-pipeline）
│   ├── layout.py               # Koharu 版面分割
│   ├── regions.py              # 翻译单元生成、气泡归属、阅读顺序
│   ├── inpaint.py              # 分级擦除（纯色 / lama-manga）
│   ├── masks.py                # 框与掩膜工具、RLE
│   ├── store.py                # 页 JSON 落盘、续跑判定
│   └── context.py              # series.yaml、前文与术语表
├── vertex_auth.py              # Vertex 鉴权（ADC / 旧 key）
├── audit_translations.py       # 对比原图审查译图
├── download_pixiv.py           # Pixiv 下载
├── webapp/                     # 网页上传服务（venv-pipeline）
│   ├── app.py                  # FastAPI 入口：接口、网关校验、启动隧道和后端
│   ├── jobs.py                 # 任务落盘、排队、逐页调用 process_page、出 PDF / ZIP
│   ├── pdf_io.py               # 文件类型识别、PDF 拆页与拼回
│   ├── private_access.py       # DPAPI 凭据、网关入口、SSH 反向隧道
│   ├── backend.py / winjob.py  # 托管 Saber 后端；子进程随服务退出
│   ├── setup_private.py        # 生成凭据、输出 nginx include
│   ├── static/index.html       # 手机网页
│   └── *.ps1                   # 常驻计划任务
├── requirements-pipeline.txt   # venv-pipeline 依赖
├── requirements-gpu.txt / requirements-cpu.txt   # 后端 venv 依赖
├── tests/                      # 单元测试
├── src/                        # Saber-Translator 后端源码（渲染器在 src/core/rendering.py）
├── models/                     # 模型（不进仓库）：ctd/、koharu-layout/、lama-manga/
├── pixiv_download/             # Pixiv 下载输出（gitignore）
└── 3sisters/                   # 测试图片
```

## 开发说明

### 后端接口

| 步骤 | API | 作用 |
|------|-----|------|
| 检测 | `POST /api/parallel/detect` | CTD 框 + `raw_mask`（文字像素掩膜，补召回和笔画级擦除用） |
| 渲染 | `POST /api/parallel/render` | 在擦除后的图上按 `bubble_states` 渲染中文（关掉 OCR 与后端修复） |

### 测试

```bash
venv-pipeline/Scripts/python -m unittest discover tests
```
覆盖：Gemini 响应处理（截断 / 拦截 / HTTP 错误）、结果校验、单元生成与阅读顺序、掩膜 RLE、分级擦除（掩膜外像素不变）、LaMa 非 8 倍数尺寸、续跑判定、上下文只取前序页、漏检处理、排版方向；网页服务（翻译用替身）：队列、PDF 拆页与拼回、取消 / 重试 / 重启续跑、上传校验、网关与写请求校验、文件路径白名单。

## 已知限制

- **一句话被头像、注音拆开**：同一气泡被拆成几个单元时，提示词会要求连读，但排版仍是分块的
- **强风格化艺术字、手写小标签**：Koharu 和 Gemini 都可能认不出，会保留原图（漏检的记进 `needs_review`）
- **Koharu 在彩色网络漫画上**：模型卡说明角色名牌类标签多半漏检；这类本来就保留原图
- **复杂背景上的大面积字**：lama-manga 能补网点和线稿，补大块画面时可能失真（没有接扩散模型）
- **竖排连续标点**：Saber 会把 3 个以上连续的 ？！ 整体旋转；只有 ？！ 的短句已改为横排
- **无对话页**：记为 `no_text`，不产生输出文件（正常行为）

## 致谢

- [Saber-Translator](https://github.com/MashiroSaber03/Saber-Translator) - 漫画翻译后端框架（CTD、渲染器）
- [Koharu Layout HighRes](https://huggingface.co/mayocream/koharu-layout-highres) - 版面分割模型（Apache-2.0）
- [lama-manga](https://huggingface.co/mayocream/lama-manga) / [LaMa](https://github.com/advimman/lama) - 漫画修复模型（MIT）
- [rf-detr](https://github.com/roboflow/rf-detr) / [litelama](https://pypi.org/project/litelama/) - 模型推理实现
- [gallery-dl](https://github.com/mikf/gallery-dl) - Pixiv 下载支持
- [zyddnys/manga-image-translator](https://github.com/zyddnys/manga-image-translator) - CTD 检测模型
- [站酷快乐体](https://www.zcool.com.cn/special/zcoolfonts/) - 免费商用圆润字体
- [Google Gemini](https://ai.google.dev/) - 视觉翻译与场景理解

## 注意事项

- Pixiv 下载需要登录授权，请遵守 Pixiv 使用条款
- 翻译结果仅供个人学习与研究，请勿用于商业用途
