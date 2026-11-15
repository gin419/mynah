# Mynah — 决策记录 / Decision Log

> 本文件记录夜间自主执行期间遇到的问题、所做决策与依据。
> Records problems encountered, decisions made, and rationale during autonomous overnight execution.
> 最高标准:**不引入冲突**(no conflicts with the existing system / no ambiguity that could break things).

日期 / Date: 2026-07-02 (overnight autonomous run)

---

## 0. 项目名 / Project name — `Mynah`(八哥)

- **决策**:工作名定为 **Mynah**(八哥/鹩哥,一种擅长模仿人类多语言语音的鸟),贴合「本地、隐私、多语种(中/英/方言)语音输入」。
- **依据**:短、好念、中英皆宜;八哥「学人说话」的意象贴切。
- **不引入冲突的处理**:名字被收敛为**单一常量**(`src/mynah/__init__.py` 的 `APP_NAME`)+ 目录名,改名成本极低。分发到 PyPI 前需另行核实名称是否被占用(见待办)。
- **候选备选**(供你早上挑选,改名只需替换常量+目录):`Mynah` / `Bailing 百灵` / `Huamei 画眉` / `Sotto`。

---

## 1. 工具链 / Toolchain — uv + Python 3.12

- **问题**:系统默认 `python3` 是 **3.14**(`/opt/homebrew/bin`),而 MLX / pyannote / 相关科学计算包在 3.14 上大概率没有 wheel,会装不上或需编译。
- **决策**:项目**固定 Python 3.12**,用已安装的 **uv 0.5.9** 建隔离虚拟环境;不污染系统 Python,便于分发。
- **验证**:已在 scratchpad 用 `uv venv --python 3.12` + `uv pip install "mlx-qwen3-asr[serve]"` **实测安装成功**(mlx==0.31.2, mlx-metal, mlx-qwen3-asr==0.3.5, fastapi, uvicorn, huggingface-hub==1.21.0 等全部就位,零报错)。
- **依据**:3.12 是 MLX 生态稳定支持版本;uv 安装快、可复现、适合做可分发项目。

---

## 2. 端口 / Ports — 8765(听写)/ 8766(会议)

- **问题**:最初的端口占用检查显示 8765/8766/1234 都在监听——**这是我脚本的误报**(`lsof | tail -1` 恒为退出码 0,`&&` 误触发)。
- **纠正**:干净的 `lsof` 复查确认 **8765 / 8766 / 1234 全部空闲**;LM Studio 当前未运行。
- **决策**:
  - 听写服务(0.6B,低延迟)→ **8765**
  - 会议服务(1.7B,高准确)→ **8766**
  - 均写进配置文件,可改。
- **依据**:遵从上游默认(8765)减少认知负担;第二实例顺延 8766;两者当前均空闲,不冲突。

---

## 3. 双模型 / Dual models — 0.6B 听写 + 1.7B 会议

- **决策**:按你的要求**分开**两个常驻服务实例:
  - 听写:`Qwen/Qwen3-ASR-0.6B`(RTF≈0.08,~1.2GB,追求**低延迟**,0.5s 都不能忍)
  - 会议:`Qwen/Qwen3-ASR-1.7B`(RTF≈0.27,~3.4GB,追求**准确**)
- **依据**:`serve` 一个进程只能加载一个模型(已核实,无法按请求切换),故起两个实例、两个端口。128GB 内存同时常驻二者毫无压力(合计 ~5GB)。
- **可插拔**:模型分配写在配置里,可换 4-bit 量化版(`mlx-community/Qwen3-ASR-*-4bit`)进一步降延迟/占用。

---

## 4. API Key — 自动生成、二端共用

- **决策**:首次运行**自动生成**一个高强度随机 key(`sk-mynah-<hex>`),存入配置文件一次,两个服务实例共用,并在 `mynah status` / 安装向导里打印出来给 VoiceInk / MacWhisper 填。
- **依据**:避免使用文档里的占位 `sk-local-mykey123`(弱、且各处不一致会 401)。自动生成=唯一、无冲突、无需你手填。

---

## 5. 清洗 LLM / Cleanup — 默认 LM Studio,可插拔

- **决策**:清洗做成**可替换组件**(`cleanup/` 抽象)。默认指向你已有的 **LM Studio**(OpenAI 兼容 `http://localhost:1234/v1`),也可切到无界面的 `mlx_lm.server` 或设为 `none`。
- **依据**:你说 LM Studio「有就用、不强制换」。做成一环即可,既不强绑也不排斥;不引入非必要的新常驻进程。

---

## 6. 说话人分离 / Diarization — CLI 专用,复用已有 HF token

- **问题**:分离(`--diarize`)**不支持走 HTTP**(上游明确「offline only」),且依赖 gated 模型 `pyannote/speaker-diarization-community-1`(需在 HF 同意条款)。
- **现状**:本机 `~/.cache/huggingface/token` **已存在**(你已登录 HF),因此分离**很可能可直接用**;若该 gated 模型条款未接受,会在首次运行时报错——这一步**需要你在网页手动同意**(无法代办,已记为待办)。
- **决策**:分离仅走 CLI/会议流水线;`mynah` 提供 `transcribe --diarize` 封装,自动从 HF token 文件读取凭据。

---

## 7. 前端 / Frontends — 保留 VoiceInk + MacWhisper

- **现状**:VoiceInk、MacWhisper、LM Studio **均已安装**(/Applications)。
- **决策**:本项目做**可分发的后端 + 管理层**;VoiceInk(听写)指向 8765,MacWhisper(会议)指向 8766。二者的**应用内配置需你手动点几下**(GUI 无法自动化),项目会给出**精确到字段**的配置说明与 `mynah status` 一键查看。
- **风险**:VoiceInk 对「自定义 OpenAI 端点」的支持是**待验证假设**;安装说明里给出验证方法,若不支持则给替代方案。

---

## 待办 / Needs-you (morning) —— 无法自主完成的项
1. **确认/更名**:是否沿用 `Mynah`,或从候选里选。
2. **HF gated 条款**:若要说话人分离,请在 https://hf.co/pyannote/speaker-diarization-community-1 点「同意条款」(用你已登录的 HF 账号)。
3. **VoiceInk / MacWhisper 应用内填端点**:GUI 手动一步(项目给出逐字段说明)。
4. **LM Studio**:若要清洗,启动其本地服务器并加载一个模型(项目已把端点做成配置)。
5. **PyPI 名称核实**:分发前确认包名未被占用。

---

# 执行阶段:遇到的问题与修复 / Execution phase: problems & fixes

## P1 —— 系统 Python 是 3.14,MLX 装不了(已解决)
- **问题**:默认 `python3` = 3.14,MLX/pyannote 无 wheel。
- **修复**:项目用 `uv venv --python 3.12` 建隔离环境;**已实测**:`mlx-qwen3-asr 0.3.5` + `mlx 0.31.2` 干净安装,`mynah` 命令可用,10 个单元测试全过。

## P2 —— 端口占用「误报」(已澄清)
- 我最初的检测脚本(`lsof | tail -1`)恒返回成功 → 误报 8765/8766/1234 被占。干净复查确认**全部空闲**。已在代码里改用可靠判断。

## P3 —— ⭐ 关键 bug:HTTP 转录 500(已修复)
- **现象**:两个引擎都能起、`/v1/models` 返回 200,但 `POST /v1/audio/transcriptions` **一律 500**:`RuntimeError: There is no Stream(gpu, 1) in current thread`。VoiceInk/MacWhisper 走的正是这个端点,等于整个方案不可用。
- **根因**(已逐层定位):上游 `mlx-qwen3-asr serve` 在**主线程**加载模型,却用 `asyncio.to_thread` 在**工作线程**跑推理;MLX 0.31.x 的 GPU stream 按线程绑定,**首个推理若发生在工作线程**就会在 `generate.py:502 mx.argmax(logits).item()` 抛错。CLI 单线程所以没事。实测:**只要主线程先跑过一次推理**,后续工作线程推理就全部正常。
- **修复**:新增 `mynah/_engine_serve.py` 外壳——复用上游 `create_app`(**不改上游源码**,可分发),只在其 lifespan 里、模型加载后、对外服务前,**在主线程做一次热身推理**。因此引擎「健康」时就已经是真正可用的。**实测**:两个端点现在都稳定返回 200,中英混说转录正确。

## P4 —— 硬崩溃会遗留孤儿引擎、占端口(已修复)
- **现象**:`kill -9` 监管进程后,子引擎因独立会话未被回收,继续占着 8765/8766;launchd 拉起的新监管进程绑不上端口 → 无限重启循环(`restarts=20+`)。违反「不引入冲突」。
- **修复**:①引擎外壳起一个守护线程,发现被 orphan(父进程变为 launchd/pid 1)即自杀;②监管进程启动时先 reap 掉遗留的 `_engine_serve` 进程。**实测**:再做 `kill -9` 崩溃测试,launchd 6 秒内干净拉起,两引擎 `restarts=0`,每端口只有 1 个监听者。

## P5 —— restart 竞态(已修复)
- **现象**:`down` 后立刻 `up`,因监管进程优雅停止两个引擎要数秒,`up` 误判「已在运行」而退出,随后旧进程退出 → 什么都没起来。
- **修复**:`down` 现在**阻塞等待**监管进程真正退出(必要时兜底 SIGKILL)再返回;`restart` = 干净 down + up。**实测**:`mynah restart` 3.6 秒干净循环,两引擎恢复。

## P6 —— 说话人分离(diarization)需要你手动一步(待办)
- `mynah models download --role diarize` 实测返回**门控错误**:你的 HF 账号尚未接受 `pyannote/speaker-diarization-community-1` 条款。错误信息已友好提示。
- 另外分离还需装可选 extra(`mlx-qwen3-asr[diarize]`,会引入 pyannote.audio/torch,较重)。**决策**:分离做成**可选**,今晚不装重依赖、不引入冲突;`--diarize` 会给出清晰的「接受条款 + 装 extra」指引。要用时你点一下条款、装个 extra 即可。

## P7 —— ⭐ MacWhisper 录音超时 = Surge 代理拦截(根因已定位,需你改 Surge)
- **现象**:MacWhisper 配置正确(Base URL `http://127.0.0.1:8766`、模型名对、/v1/models 返回 200),但录音测试**超时**。
- **定位**:引擎日志里**只有 MacWhisper 的 `GET /v1/models`,没有任何 `POST /v1/audio/transcriptions`**;`lsof` 显示 MacWhisper 的请求经由 **Surge(代理,pid 88602)**转发到 :8766(有一条 `Surge→127.0.0.1:8766` 连接)。小 GET 能过,**大的音频 POST 被 Surge 卡住**。用 curl **直连绕过代理**发同一段音频到 :8766,**1.1 秒返回 200、识别正确**——证明引擎本身没问题。
- **根因**:Surge 作系统代理时,MacWhisper(走系统代理的 URLSession)把发往 `127.0.0.1:8766` 的请求也交给了 Surge,而 Surge 未放行本地回环。
- **修复(需你操作)**:在 Surge 里把 `127.0.0.1` 与 `localhost` 加入 **skip-proxy / 绕过** 列表(或 Rules 顶部加 `IP-CIDR,127.0.0.1/32,DIRECT`、`DOMAIN,localhost,DIRECT`);最快验证=临时关掉 Surge 的"设为系统代理"再录一次。

## P8 —— 引擎被卡成"活着但不健康"不自动重启(已修)
- **现象**:排查 P7 时 kill 掉卡住的请求,uvicorn 优雅关闭被卡住的连接拖住 → 引擎进程还活着但不再服务;监管进程只重启"已死"的引擎,于是它一直挂着。
- **修复**:监管进程现在对"连续 ~15 秒探测不健康"的引擎**强制重启**(`si.stop()` 会 SIGKILL 卡死进程再重启)。已提交、已生效。

## P7 更正 & P9 —— MacWhisper 超时的真正根因(已修复)
> ⚠️ 更正:P7 一度归咎于 Surge 代理,**是误判**。`scutil --proxy` 显示系统代理的 ExceptionsList **已包含 127.0.0.1 与 localhost**,MacWhisper(CFNetwork)其实是**直连** 8766,并未经 Surge。

**逐字节抓包结论**(用自建 tap 代理抓到 MacWhisper 原始请求):
- MacWhisper 发的是**完全正常**的请求:`POST /v1/audio/transcriptions`、`Content-Length`、`multipart` 里是 `audio/m4a`、`Connection: keep-alive`、**没有 `Expect: 100-continue`**。
- **直连 uvicorn(:8766)→ 超时**;**经一个透明 TCP 中转 → 立刻 200**。
- 反复用 curl(直连、经 Surge、复用 keep-alive 连接、并发、Expect 开关)**都无法复现**——curl 永远成功。说明这是 **CFNetwork ↔ uvicorn(h11) 的某个底层交互**,curl 太健壮复现不出,但**加一个字节级 TCP 中转必定修好**(中转会向引擎重开一条干净连接)。

**修复(已实现并验证)**:给 Mynah 内置一个轻量 TCP 中转 `mynah/relay.py`。会议实例改为 `relay = true`:引擎躲到内部端口 **18766**,中转在公开端口 **8766** 转发。MacWhisper 仍然连 `http://127.0.0.1:8766`(无需改端口),延迟 +<1ms。已实测:`:8766(relay)→ :18766(engine)`,POST 200、中英混说正确;崩溃自愈、孤儿回收都覆盖 relay 进程。

## P10 —— 现有配置不会自动获得新默认(已处理)
- 你的 `~/.mynah/config.toml` 是加 relay 选项**之前**生成的,所以 relay 默认为关。我已直接在你的配置里给 meeting 实例补上 `relay = true`(**保留了原 API key**),重启生效。新用户 `mynah init` 则自带该默认。

## P11 —— 方案2:会议「分离端点」(已实现并验证)
- **目标**:MacWhisper 用自定义 Provider 时拿不到说话人(OpenAI 格式无说话人字段;MacWhisper 只对本地模型做分离)。做一个服务端分离端点,返回**内嵌〔发言人N〕标签的文字**,让 MacWhisper 直接显示"Qwen3 准确率 + 说话人"。
- **实现**:`src/mynah/diarize_serve.py`——自建 FastAPI,`Session.transcribe(diarize=True)`(Qwen3-ASR 转写 + pyannote 分离,进程内合并),把 `speaker_segments` 合成带标签文字返回。会议实例配置 `diarize=true`(+`relay=true`):引擎在内部 18766、relay 在 8766,MacWhisper 端口不变。
- **踩坑并修复**:①FastAPI 路由若定义在闭包内 + `from __future__ import annotations`,类型注解解析失败(`UploadFile`/`Request` 被当查询参数,报 422)→ 改为**模块级** app/路由 + 顶层 import,并用 `request.form()` 读多部分表单。②diarize 对齐器输出是**逐字带空格**("始 开 始")→ 加 CJK 去空格(只去 CJK 间的空格/制表符,**保留换行**,否则说话人分行会被吃掉)。
- **实测**:真实会议前 120s → HTTP 200,**正确分出 发言人1/2/3**,输出每位一行、中文连读通顺。
- **两点权衡(已告知用户)**:①分离路径较慢(RTF≈0.7,120s→~85–95s;23 分钟会议单请求≈~15 分钟,超长文件 MacWhisper 可能超时——超长会议改用 `mynah transcribe --diarize` CLI,本地进程无客户端超时)。②标签是**文字前缀**,非 MacWhisper 原生彩色头像(那需 MacWhisper 官方支持自定义端点分离)。③`--context` 在 diarize 路径会被回显进结果,故 MacWhisper(不传 context)无此问题;CLI 传 context 时注意。

## ✅ 端到端验证结果(全部实测通过)
- 安装:uv+3.12 干净安装,`mynah --version` OK,10/10 测试通过。
- 模型:0.6B(1.9GB)+ 1.7B(4.7GB)已下载并缓存。
- HTTP 转录(VoiceInk/MacWhisper 同款路径):`:8765` 与 `:8766` 均 **200**,中英混说识别正确。
- **中文全对**;`--context` 热词能把「Mynah」这种专名纠正回来(治错字利器)。
- 常驻:launchd 已装,开机自启;`kill -9` 崩溃 6 秒内自动拉起且无孤儿。
- `doctor`:除「LM Studio 未开(可选清洗)」外全绿。
- 清洗:LM Studio 未开时 `mynah clean` 友好报错、不崩。

## 你早上要做的手动项(共 4 小步,均无法代办)
1. **VoiceInk**:API Endpoint 填 `http://127.0.0.1:8765/v1/audio/transcriptions`,Key 填 `mynah status` 显示的 key。
2. **MacWhisper**:Base URL 填 `http://127.0.0.1:8766`,同一个 Key。
3. (可选清洗)**LM Studio**:开本地服务器 + 载一个模型,把模型名填进 `~/.mynah/config.toml` 的 `[cleanup].model`。
4. (可选分离)接受 pyannote 条款 + `uv pip install 'mlx-qwen3-asr[diarize]'`。

---

## 12. VoiceInk Enhancement 清洗模型选型(2026-07-09)—— 调研完成,集成暂缓

- **问题**:VoiceInk 的 Enhancement 目前用 LM Studio(:1234)+ `qwen2.5-coder-14b-instruct-mlx`。能否改用 Mynah 自己的模型/服务?
- **结论 1 —— Qwen3-ASR 做不了**:纯 ASR(音频→文字),架构不支持 text-in/text-out 改写;模型卡确认仅支持转写/语种识别/时间戳。
- **结论 2 —— 选型 = Qwen3.5-4B**:现用 coder-14B 双重错配(代码特化模型做自然语言润色 + 尺寸过大)。Qwen3.5 系列 2026-02 发布(Apache-2.0,中英能力小模型第一梯队);首选 `mlx-community/Qwen3.5-4B-MLX-4bit`(权重 **3.03GB**,HF API 实查),备选 2B(1.72GB);基线 coder-14B-4bit = 8.31GB。Qwen3.5 小模型原生多模态,纯文本用法正常。
- **结论 3 —— 可由 Mynah 托管**:`cleanup/openai_chat.py` 已与端点解耦,config 预留 `backend="mlxlm"`。实现 = `uv pip install mlx-lm`(**≥0.31.3**;qwen3_5 架构支持 2026-04-12 合并,mlx-lm issue #1136)+ supervisor spawn `mlx_lm.server --model mlx-community/Qwen3.5-4B-MLX-4bit --port 8767`,健康检查 `/v1/models`。注意:`mlx_lm.server` 无鉴权(仅回环,可接受)、模型**常驻**(没有 LM Studio 的 JIT/TTL 空闲自动卸载)、对 Qwen3.5 的 tool-call 解析有已知 bug(清洗不用 tool call,无影响)。
- **实测(M4 Max/128GB,2026-07-08)**:LM Studio 全家桶常驻 ≈**10.4GB** RSS(模型进程 8.86GB + Electron 五进程 ≈1.55GB);Mynah 两个 ASR 引擎合计 ≈2.1GB。换 4B 后常驻可降至 ≈3.5GB(**省 ≈7GB**);解码约 2–3×(带宽推算:14B ≈45–60 tok/s → 4B ≈120–160 tok/s,非实测)。
- **决策 —— 暂缓集成,留在 LM Studio**:GUI 在 **mynah-app**(独立仓库)侧,尚无「模型运行状态/安装」的呈现界面;先做界面、再集成,调测可见性更好。两条路径对 VoiceInk **等价**(同为 OpenAI 兼容端点,切换 = 改 URL + 模型名,零锁定),纯属优先级取舍。
- **过渡期零代码优化(随时可做)**:LM Studio 里把模型换成 Qwen3.5-4B-MLX-4bit → 立省 ~5.8GB、提速 2–3×,且保留 LM Studio 的 JIT/TTL 空闲自动卸载。

---

## 13. 全新账户(中国网络)首跑全灭 —— 后端根因修复(2026-07-19)

- **背景**:首位外部测试者(全新 macOS 账户、中国网络、无 VPN)首跑向导 5 步全失败。29-agent 分诊确认后端侧根因链:`~/.cache/huggingface` 不存在 → `free_disk_bytes` 里 `shutil.disk_usage` 抛 FileNotFoundError → `models list --json`/`doctor --json` 输出 traceback 而非 JSON → App 解析失败 → 向导 Download 按钮变灰、Re-Check 永远过不去;用户接着点 Start → 引擎在 HF_HUB_OFFLINE=1 下因无模型 crash-loop 5 次跳闸。
- **修复(全部落在本仓库)**:①`free_disk_bytes` 向上走到最近存在的祖先目录(无副作用,不 mkdir);②App 面向的 `--json` 命令**永不输出 traceback**——doctor 每项检查独立降级为 FAIL 行,models_report 的 free_gb 安全回退,CLI 兜底输出 `{"error": …}`/FAIL 报告;③supervisor 增加**启动前模型存在门**:模型缺失时角色停在 `failed` + 人话 last_error,不烧重启预算、不跳闸,每 tick 复查,模型下载完成后自动带全新计数器开机(已跳闸的缺模型角色同样经此路径自愈);④`_crash_reason` 跳过 mlx_lm 弃用横幅等噪声行;⑤mlxlm 改用受支持的 `python -m mlx_lm server` 子命令(venv 内 mlx-lm 0.31.3 实测支持);⑥镜像+HF 双双失败时输出**同时点名两者**的合并错误;⑦plist 去掉 `~/.lmstudio/bin` PATH 项,HF_HOME 改从 `cfg.hf_home()`(config 优先)渲染。
- **决策 —— `mynah init` 默认 `[models] source="mirror"`(dl.mynah.ginslife.uk)**:与 App 侧 default-ON 对齐,纯终端下载在中国网络也能走通(CLI 遇 MirrorError 自动回退 HF)。**存量配置不迁移**:用户改过的 `[models]` 保留原值;`ModelsCfg` dataclass 默认值也保持 `official`(缺 [models] 段的旧配置行为不变);要采用新默认用 `mynah init --force` 重渲。
- **回归测试**:`tests/test_fresh_account.py`(不存在的 HF_HOME 下 free_disk_bytes / models_report / run_checks / 两条 `--json` 子进程 + mirror 默认渲染)+ `test_supervisor_breaker.py` 新增模型门 5 例。46/46 通过。

---

## 14. GPL 依赖藏在未发布的 extra 里 —— CI 首跑捞出来的(2026-07-27)

- **怎么发现的**:后端刚补上的 CI 第一次运行就红了。`test_thirdparty_licenses` 报出一个
  **强 copyleft 包:`soynlp 0.0.493`(GPL-3.0)**。这条测试遍历 `importlib.metadata` 里
  **真实安装**的发行包,所以它报什么完全取决于那个环境装了什么 —— 这正是它的价值,也是它
  的脆弱之处。
- **查清楚了 —— 产品没问题**:soynlp 是 `mlx-qwen3-asr[aligner]` 的传递依赖,而
  `scripts/package-backend.sh:81/83` 只装 `--extra diarize`。**aligner 从不进 .pkg**,
  所以 GPL 代码从没被再分发过。开发用的 `.venv` 也正好是 diarize-only,这就是为什么这条
  测试在本地一直是绿的。
- **真正的缺陷在 CI 自己**:我最初写的是 `uv sync --all-extras`,审的是**比实际发布更大**
  的一套依赖。这让两种结果都失去意义 —— 红,是在指控一个用户根本收不到的包;绿,也证明
  不了真正发出去的产物是干净的。许可证清点本来就是一项**再分发**检查,它看到的就必须刚好
  是被再分发的那一套。已改成 `--extra diarize --extra dev`,与 package-backend.sh 对齐。
- **留下的隐患(尚未发生,但会)**:registry 里**已经有 `qwen3-aligner` 模型**
  (`Qwen/Qwen3-ForcedAligner-0.6B`,role="aligner"),只是没有任何 config 实例引用它。
  哪天真把强制对齐功能接上,就得给 pkg 加 `[aligner]` —— **GPL-3.0 会跟着一起进用户机器**。
  届时这不再是误报:一个把解释器和全部依赖打包分发的闭源 .pkg 里塞 GPL 库,是需要法务
  过目的事(强 copyleft 的义务可能超出「附一份声明」,涉及源码可得性与衍生作品的许可)。
  所以现在的判断是「**当下无风险,但这是一道有开关的门**」,不是「这个包无所谓」。
- **对 CI 的约束**:workflow 里的 extras 必须跟 `package-backend.sh` 保持一致,注释里写死了
  这条。真要防住漂移,应该让两边读同一个来源(未做,值得单开一条)。

## 15. 「关闭」和「删除」拆成两件事 —— `mynah models remove`(2026-08-02)

- **问题**:这两件事一直被混在一起,而且都做不到用户以为的效果。`mynah instance disable`
  只是停进程,**权重一个字节都不会从盘上消失**(app 侧 `DictationController.swift`
  的注释写着 weights stay on disk),所以 app 里「省下硬盘空间」那句文案是假的。真想腾出
  硬盘,唯一的路径是 `mynah uninstall --models` —— 五个模型连同运行时家目录一锅端。
- **定案(产品)**:关闭和删除是使用者应有的**两种权利**,要分开。新增
  `mynah models remove <id> [--json] [--force]`,只删一个模型。
- **拒绝删除是刻意的保护**,不是保守。两种拦截各有独立的 error code,app 才能说出人话:
  - `required` —— config 里**已启用**的实例还引用着它。删了,下次开机那个 role 直接
    `failed`,用户完全不知道刚才关掉的是什么。这与 `models list --json` 里的
    `required: true` 是同一个事实,app 本该提前把按钮灰掉,CLI 这层是兜底。
  - `running` —— config 里已经禁用了,但**引擎进程还活着**(实例开关要 `mynah restart`
    才生效,「我关掉了」和「进程没了」是两个时刻)。权重已经 mmap 进内存,删除当场看起来
    是成功的,然后引擎在下一次冷加载时炸掉,**现场没有任何线索指向这次删除**。这种延时
    炸弹正是这道闸门存在的理由。`--force` 可以强过,但人类可读输出里是满屏 `!!` 的警告。
  - 只在 supervisor 活着时才信 state 文件:崩溃留下的陈旧 state 里的 PID 会被系统回收,
    照着它拒绝会把「删不掉」变成一个用户无法自救的死局。
- **安全边界写死并有测试钉住**:`remove` 只允许删 `<hf_home>/hub/models--<…>` —— 必须是
  hub 的**直接子目录**、必须是 huggingface_hub 的仓库目录命名、且不能是符号链接。上一层
  是公共财产:用户自己下的其它模型,还有 `~/.cache/huggingface/token`(他们的 HF 登录)。
  `rmtree` 一旦滑上去一级就是全灭,而「这个 app 把我的 HuggingFace 缓存删了」是不可挽回的
  第一印象。现在的路径公式其实自己跑不出去(`/` 被替换成 `--`,任何 repo id 都构不成
  穿越)—— 正因如此才要把边界**写下来并用测试钉住**:真正的风险是将来有人改
  `_repo_cache_dir`,不是今天的 registry。测试用 monkeypatch 模拟那次改坏,验证守卫拦住
  且缓存根、token、别人的模型目录全都还在。
- **顺手回收暂存 tarball**:镜像下载中断会在缓存目录旁边留下几 GB 的
  `.incomplete.tar.gz`。用户说「腾硬盘」指的也包括那个,否则他删了模型却看不到可用空间变化。
- **app 怎么知道后端支不支持**:`version --json` 新增 `commands` 数组,列出所有面向机器的
  子命令(`"models remove"` 等)。app 只需判断数组里有没有那一条。**老后端(≤0.2.4)根本
  没有这个 key,那个「缺失」本身就是「不支持」的信号** —— app 把它读成可选、缺省当不支持,
  在今天在产的每个后端上都能正确降级。不靠猜 argparse 的退出码:未知子命令是 rc=2 +
  stdout 全空,和任何一个用法错误长得一模一样。
- **没有动 `BACKEND_API`**,这是深思后的选择。它是「这对 app/后端根本不兼容」的**粗粒度
  闸门**(app 侧 `VersionCompat`:`appAPI > backendAPI` 直接判 `.backendTooOld`)。新增子
  命令没有改变任何既有 JSON 形状;如果 app 为了探测一个可选功能就把自己的契约号抬到 2,
  所有还在 0.2.3 的用户会被告知「你的后端太旧了」—— 为一个他们只是暂时没有的功能,对整个
  安装发一次假警报。细粒度的事要用细粒度的机制。
- **`--json` 在 `remove` 上用了 `default=SUPPRESS`,和兄弟子命令不一致,是故意的**:
  argparse 里子解析器的默认值会**覆盖**父解析器已经解析出的值(`models --json list` 真的
  会得到 `json=False`)。在只读命令上这只是别扭;在删除命令上,它意味着**一个破坏性操作
  静默地跑在人类模式**,调用方等着 stdout 上的 JSON,收到的是散文,于是判定「删除失败」——
  而删除已经发生了。两种写法都必须进 JSON 模式,有测试钉住。

## 16. 换个代理配置,后端全灭 —— 回环免代理 + 端口闸门镜像 REUSEADDR(2026-08-09)

- **事故链**:用户把 Surge 换成极简配置(只剩 `GEOIP,CN,DIRECT` + `FINAL,PROXY`),
  mynah 当场熔断。这不是新 bug,是两个**潜伏多月**的 bug 同时曝光:旧 ACL4SSR 配置里的
  LAN/回环 DIRECT 规则一直在替我们兜底,规则一撤,伪装成「健康」的路径塌了。
- **Bug A —— httpx 吃系统代理却不认 macOS 例外表**:launchd 环境没有代理变量,但 CPython
  在 macOS 上 `getproxies()` 会 fallback 到 `_scproxy` 读系统代理,且**只返回代理地址、
  不返回 ExceptionsList**;httpx(`trust_env=True` 默认)拿了就用,也不调 `proxy_bypass()`。
  于是发往 `127.0.0.1:876x` 的健康检查/转写请求被送进 Surge → 远端 VPS 连不回**我们的**
  回环 → 恒定 ~0.6s 的代理 503(与本机引擎死活无关)→ supervisor 把健康引擎当
  unhealthy 反复强杀直至熔断。urllib 路径当天幸存,只因它调 `proxy_bypass()` 而用户系统
  例外表**恰好**含 127.0.0.1 —— 那是用户可改的设置,不是不变量。
- **Bug B —— 端口闸门把 TIME_WAIT 当占用(与代理无关,所有用户可中)**:app 对引擎常年挂
  keep-alive 连接;supervisor 杀引擎后连接对进 TIME_WAIT(macOS 实测 ~30s),而
  `_port_bound()` 的探测**刻意**不带 SO_REUSEADDR、闸门只等 3 秒 → 误报「port still
  bound」。被拦下的启动其实必然成功:uvicorn/asyncio/mlx_lm 的真实 bind 全带
  REUSEADDR,当场就能绑上。这道闸把 Bug A 的杀-重启循环放大成退避+熔断风暴。
- **不变量 1(netutil.py,三处客户端共用)**:**回环目标(127.0.0.0/8、::1、
  localhost/\*.localhost 字面量)绕过一切代理来源** —— httpx 用 `trust_env=False`、
  urllib 用 `ProxyHandler({})` 私有 opener,一个开关同时关掉环境变量与 `_scproxy` 两个
  来源;**非回环目标行为一字节不变**(cleanup endpoint 可配到 LAN 的 LM Studio,必须
  继续认代理)。公网路径(`models/download.py`、`probe-hf`)刻意不经此模块 —— 墙内
  用户靠代理下载,免代理只属于「连自己」的流量。
- **不变量 2(manager._port_bound)**:**探测必须镜像子进程的真实 bind 标志**(全部
  REUSEADDR,已逐一核实运行时源码)—— probe 过 ⇒ 子进程必过,probe 拦 ⇒ 子进程必死。
  通配占位者论证随之重写:REUSEADDR probe 与 0.0.0.0 监听共存是**正确判定**(子进程
  同样共存成功、回环流量优先命中特定 bind、`_listeners_ours()` 本就容忍通配);同一
  特定地址的活监听依然 EADDRINUSE,stale/foreign 甄别原样保留。三种行为 macOS 26 实测。
- **教训**:「在我机器上活着」可能只是**环境在兜底**。两个探测(健康检查的网络路径、
  端口的 bind 语义)都必须和被探测对象走**同一条路**,否则探测的是别的东西 —— 一个在
  探 Surge 的出口,一个在探一条已死连接的余温。

## 17. 一个空文件让听写哑了 39 小时 —— 配置原子写 + 拒绝哑配置 + supervisor 重读(2026-08-18)

- **事故链(每一环都实测确认过)**:supervisor 于 08-18 12:55:25 开机登录时启动,
  `supervise()` 只调一次 `config.load()`,`Supervisor.__init__` 把结果冻成快照。那一刻
  读到的 `~/.mynah/config.toml` 是**空文件** → `load()` 宽容处理 → `api_key=""` +
  回落 `default_instances()`(meeting 是关的)→ 引擎被 `--api-key ""` 起来 →
  上游 `_check_auth` 把空 key 集合当作"拒绝一切"(无 header 401、任何 key 403)→
  app 每次都新读配置拿真 key,所以永远 403,重启 app 无效 → supervisor 的健康探针
  用同一把空 key,也吃 403,判定"活着但卡死",强制重启 ×5 直至熔断 → 一台完全健康的
  引擎被自己的保姆杀到熔断,几千行 403 全是它自己打自己;meeting/:8766 顺带静默消失。
  Enhance/:8767 毫发无伤,只因为 mlxlm 后端根本不传 `--api-key`。
- **空文件从哪来**:`config.toml` 是全仓**唯一**还在用 `p.write_text(...)` 的写入点
  (truncate 到 0 再写),而同仓的 `supervisor/control.py` 早就用 `tmp.replace(p)` 了。
  登录时 app 与 launchd agent 并发启动,supervisor 那一次性的 `load()` 落进了那个
  零字节窗口。窗口只有毫秒级,但它每天登录都开一次,开了 300 天总会中一次。
- **五个修复,对应五个"本该拦住它却帮它藏起来"的层**:
  1. `paths.atomic_write_text()` —— 同目录 mkstemp → fsync → **先 chmod 再 replace**
     (key 不能有哪怕一瞬间是宽权限)。三个写入点全部改用,control.py 复用同一份实现。
     顺带删掉 `cmd_instance` 里"校验失败就写回原文"那句:走到那步文件根本没被改过,
     这个"回滚"本身又是一次 truncate+write —— 纯风险零收益。
  2. `config.ConfigError` —— 空文档 / 缺 `[server].api_key` 直接抛错。**保留**"合法
     `[server]` + 无 `[[instances]]` 回落默认实例集"这条既有宽容度,只堵"整个文档是空的"。
  3. 引擎 fail-fast —— 我们自己的显式检查放在重量级 import 之前,上游私有的
     `_validate_config` 只作为可选加固(私有名随时会改,不能当唯一保障)。
  4. supervisor 按 `(mtime_ns, size, inode)` 重读配置,**stamp 必须早于 read**:
     若 config 在这两步之间被改写,我们手里是旧 stamp 对旧内容,第一个 tick 就会重载;
     反过来(先 load 再 stamp)会把陈旧快照永久盖章 —— 那正是本次事故。
  5. 健康探针区分 401/403 与"没人应答"。
- **"坏配置绝不顶替好配置"是这次修复的灵魂**。重载失败时保留上一份已知良好的内存配置,
  并且**故意不推进 stamp**,于是每个 tick 都重试,文件一修好就自动接上。这条规则让第 2 条
  (拒绝哑配置)从"可能把服务锁死"变成"可能让服务多等 5 秒"。
- ~~**`_supervise` 遇到坏配置故意返回非零**~~:**已于 2026-08-20 推翻,见 §18。**
  当时的理由是:launchd agent 是 `KeepAlive={SuccessfulExit: False}`,约每 10s 重试一次,
  于是登录期的写入竞态变成"自愈重试"。这条推理只看了**进程**,没看**用户**:进程在写
  `run/supervisor.json` 之前就死了,而那是 app 唯一的后台状态来源。"代价是永久损坏时
  一直重试"被写成可接受,实际代价是**用户永远看着转圈,一个字的原因都看不到** ——
  与本节最后那条教训("降级必须留下痕迹")自相矛盾。
- **跨仓契约:不引入新的 `status` 取值(慎重决定)**。`run/supervisor.json` 是 app 读的
  契约。查过 `~/Repo/mynah-app/Sources`(只读):Swift 侧 `SupervisorState.Instance.status`
  是 `let status: String`,**解码**上对未知值宽容;但**行为**上不宽容 ——
  `SetupStatus.conclusiveDictationFailure`(`guard !ready, status == "failed" ||
  status == "stopped"`)、`Preflight.swift:52`、`OnboardingController.swift:168/188`、
  `ModelControl.swift:84` 一律把"既不是 failed 也不是 stopped"读作"还在启动中"。
  引入 `"auth-drift"` 之类的新值,用户会盯着一个永远转的圈,而真正的原因被藏起来 ——
  与本次事故同一种病。所以:状态用既有的 `"failed"`(app 会连同 `last_error` 一起显著
  呈现),原因写进 `last_error`。app 仓一个字节都没有改。
- **`health()` 从 `bool` 改成 `Health` 的取舍**:bool 抹掉了唯一真正重要的区分 ——
  "没应答"(重启能修)与"应答了、拒绝我们"(重启永远修不好,新子进程拿到的是同一把旧
  key)。用带 `__bool__` 的 frozen dataclass 而不是枚举,是为了让所有既有
  `if backend.health(...)` 调用点一字不改;只有做身份比较(`is True`)的三处测试需要跟。
- **教训**:这次事故里没有任何一个组件"崩溃"。每一层都在按自己的设计**优雅降级** ——
  宽容解析、默认值回落、空 key 视作合法、非 200 一律重启 —— 而这些优雅降级叠在一起,
  把"配置没了"这个本该一秒诊断出来的事实,变成了 39 小时的沉默。**降级必须留下痕迹**:
  当一个组件用默认值补上了它没读到的东西时,那件事本身就是要报出来的信息。

## 18. 桌面软件永不放弃,但要退避、要出声 —— 配置坏掉时 supervisor 降级不退出(2026-08-20)

- **§17 第 5 条的直接后果,也是对它的自我推翻**。之前:开机配置坏 → `cmd_supervise`
  捕获 `ConfigError` → 打印 → `return 1` → launchd(`KeepAlive={SuccessfulExit:False}`,
  没设 `ThrottleInterval`,即默认 10 秒下限)拉起 → 又坏 → 又退,无限循环。
  **问题不在循环本身,在于进程每次都死在写 `run/supervisor.json` 之前** —— app 靠读
  这个文件判断后台状态,读不到就一直显示"引擎启动中 —— 马上就好"。于是**配置坏掉时
  用户看到的是永远转圈,零原因**。这与 §17 结尾"降级必须留下痕迹"完全对立,也与
  §17 里否决"新增 status 取值"的理由是同一个:任何让 app 显示不出原因的设计都是错的。
- **改成 Envoy / kubelet 那一派:不退出,起一个空壳**。`supervise()` 在 bootstrap 期
  `load()` 失败时不再 `return 1`,而是 `Supervisor.degraded(exc)` —— 零实例、正常
  monitor 循环、照常持有单例 flock、**照常写 `run/supervisor.json`**,并在里面登记
  真实原因。CLI 立刻受益(`mynah status` 不再没打印一行就 exit 2;`mynah doctor` 多一
  条 `service` 行);诊断包因为是原样拷贝这个文件,也立刻带上原因。
- **为什么不选 systemd 那派("试 N 次就躺平")**。systemd 的 `StartLimitBurst` 是给
  **服务器机群**设计的:一台机器躺平了有监控、有 oncall、有另外九台顶着。桌面软件没有
  这三样中的任何一样 —— 躺平之后没人会来看,用户只知道"听写坏了"。而这里的故障是
  **本质可自愈**的(用户改一下文件就好了),放弃重试等于把一个 5 秒的问题变成永久的。
  同理也不选"指数退避到几小时":退避的价值是保护**被调用方**,而重读一个本地文件既不
  打扰任何人也不耗电,退避只会让恢复变慢。所以选择是**恒定 5 秒重读 + 恒定发声**:
  永不放弃,但每个 tick 只做一次 stat(见下),同一个原因只记一次日志。
- **"退避"退在哪里 —— 三道闸门,都是复用 §17 已有的机制,没有新增轮询**:
  1. 沿用既有 5s tick,不引入更快的循环;
  2. `config_stamp()` 返回 None(文件根本不存在)时**连解析都不做** —— 不存在本身
     就是答案,没什么可重试的,文件一出现 stamp 就不再是 None;
  3. 降级态刻意持有 `_cfg_stamp = None`(而不是坏文件的 stamp)。不变量:
     **`_cfg_stamp is None` ⟺ 手上没有一份可信的配置**。于是每个 tick 都真的重读,
     不会因为"修复后的文件恰好 mtime 没变大"(从备份还原会重置 mtime)而永远错过。
  日志与状态文件的写入都走 `_record_config_fault()` 的去重:原因不变就不打印、不重写,
  于是"永久坏配置"既不刷屏也不每 5 秒 rewrite 一次 supervisor.json。
- **自愈完全复用 `reload_config_if_changed()` / `_apply_config()`,一行新的启停逻辑都
  没有**。降级 Supervisor 就是一个 `Config()`(零实例)的普通 Supervisor;配置修好后
  `_apply_config` 走的是"config 新增了 role"那条既有分支,把实例挂成 `status="stopped"`,
  由同一个 `_tick` 在本轮启动。这是这次改动最好的信号:**如果自愈需要新机制,说明抽象
  错了**。
- **`degraded` 是派生的,不是存的**。`SupervisorState.config_error.degraded` 在
  `_snapshot()` 里从 `self._degraded` 现算。因为实例集会变(配置修好、control.json
  卸载模型),存一个可能过期的 flag 恰好就是本分支在反对的那种"安静的谎"。
- ~~**边界:配置**能**读、但一个实例都没 enable,仍然 `return 1`(维持原状)**~~
  **`return 1` 部分已于当天由 §19 推翻;"两种零引擎不能混为一谈"这一条保留且加强。**
  当时的判断是对的一半:"我把模型全关了"是用户的决定,不是故障,把它和"我根本读不到
  配置"混成一种状态,会让一个刻意的 opt-out 看起来像坏了。错的一半是括号里那句
  "同一类空转,但语义不同" —— 语义不同不代表**退出**这个动作可以留着:退出的代价
  (死在写 supervisor.json 之前 → app 只能显示转圈)与语义无关,两条路径吃的是同一份。
  详见 §19。
- **降级只包住 `load()`,不包住别的**。`supervise()` 里捕获的是明确的
  `(ConfigError, OSError, ValueError)` 三元组(空/缺 key、文件不存在或没权限、TOML 语法
  错),其余异常照旧向上抛。`_supervise` 在真正致命的错误上仍可非零退出 ——
  降级模式不是"吞掉一切异常"的许可证。
- **跨仓契约:加字段安全,今天却还没人读(这是本条最重要的遗留)**。只读查过
  `~/Repo/mynah-app/Sources`:`SupervisorState.load()` 是裸 `JSONDecoder` + `try?`,
  自定义 `init(from:)` 按名取键、从不枚举 `allKeys`,全仓没有 `keyDecodingStrategy` /
  `AnyCodable` / supervisor.json 的契约 fixture,也没有任何地方回写这个文件
  (诊断包是**逐字节拷贝**)。铁证:后端一直在写 `child_pid`,Swift 侧的 `CodingKeys`
  从来没有它 —— 未知键在生产里已经被安静忽略很久了。所以**加顶层字段安全,改名/删除
  字段致命**(除 `started_at` 外全是非可选解码,少一个键整份文件解码失败,
  `try?` 变 nil,全 app 一起读成"supervisor 从没跑过")。**但是**:app 今天没有任何
  一处读 `config_error`,而且**没有任何状态能表达"supervisor 活着、零引擎"** ——
  首跑期 `SetupStatus.activity` 会走到 `.starting` 一直转圈,首跑之后引擎行显示"离线",
  Settings 的服务行还会显示绿灯 `运行中 · pid N`(pid 活着就算数)。也就是说,后端这
  一步把"用户看不到原因"从**永久**降到了**一条 app 侧工单的距离**,但还没消灭它。
  → **待办(app 仓,需 Gin 排期)**:读 `supervisor.json.config_error`,`degraded` 为真
  时把服务行从绿灯改成故障、显示 `message`、并给一个"重新检测"的出口。
- **刻意没做:伪造一条实例记录**。往 `instances` 里塞一条
  `role="dictation", status="failed", last_error=<原因>` 能让**今天的 app** 立刻显示原因
  (`conclusiveDictationFailure` 会命中)。没做,因为配置根本读不出来时我们并不知道用户
  配了哪些实例、哪个端口 —— 那是编造一份状态。用一条谎话去修"沉默"这个病,和这次事故
  的根因是同一种。留作 Gin 拍板项。
- **教训**:`return 1` 从来不是"报告了失败",只是"停止了工作"。**一个报不出自己为什么
  失败的组件,和一个安静地用默认值兜底的组件,对用户是同一件事** —— 都是沉默。所以
  失败路径必须先保证"能出声"(状态文件、CLI、日志),再谈退不退出;能出声之后,退出
  这个选项往往就不再需要了。

## 19. 用户主动关光引擎,是设置不是故障 —— supervisor 空壳待命 + `standby` 独立字段(2026-08-20)

- **§18 收尾时留下的最后一条自杀路径**。`run_foreground()` 里还有一句:配置**读得出来**、
  但每个 `[[instances]]` 都是 `enabled = false` 时,`print(..., file=sys.stderr)` + `return 1`。
  病灶与 §18 一模一样:launchd(`KeepAlive={SuccessfulExit:False}`,默认 10 秒)拉起 →
  又退 → 又拉起,而**进程每次都死在写 `run/supervisor.json` 之前**,app 读不到任何东西,
  于是显示"引擎启动中"转圈。而这一种更冤:用户是**故意**把引擎全关掉的,那是合法选择,
  转圈却把它演成了故障。**退出的代价与语义无关** —— §18 里"语义不同所以先不改"的那个
  判断,只看了语义没看代价。
- **决定:不退出、零引擎待命、如实登记原因**,配置一改回来自动引导,不需要重启。
- **表示法:新开一个顶层 `standby`,不复用 `config_error`**(本条最重要的设计取舍)。
  两种状态在**现象**上一模一样(supervisor 活着、`instances` 为空),但在**语义**上正相反:
  一个要修,一个是设置。
  * 备选 A(否决):`ConfigErrorState(kind="NoEnabledInstances", degraded=True)`。
    改动最小,但那个字段名字就叫 `config_error`,而这里配置**一点毛病都没有** ——
    等于让 app、doctor、status、诊断包**每一个**读者都把用户自己的选择报成"配置错误"。
    §18 的 `degraded` 文档写的是"完全没有可用配置,所以零引擎";拿它表达"用户主动关光"
    是在撒谎,而这条分支从头到尾反对的就是"安静的谎"。
  * 备选 B(否决):在 `config_error` 上加一个 `is_fault: bool`。等于让每个读者都得先
    读一个 bool 才知道该不该报警;忘了读的那个读者就会报错。默认值该是什么都尴尬。
  * 选定:`SupervisorState.standby: StandbyState | None`,字段
    `reason`(机器判别,今天只有 `"no_enabled_instances"`)/ `path` / `message` / `since`。
    读者不必解析英文句子就能分流;将来若有第二种"合法的零引擎",加 `reason` 取值即可。
  * **两者互斥是构造保证的**:`_standby_state()` 第一句就是 `if self._degraded or
    self.instances: return None`。降级态意味着我们根本没读到配置,也就**无从得知用户
    enable 了什么** —— 那时候声称"这是用户的选择"是在编造同意。
- **`standby` 和 `degraded` 一样是派生的,不是存的**。每次 `_snapshot()` 现算,只有
  `since` 被记住,且实例一回来立刻清零。存一个 flag 就会出现"文件说着待命、引擎正在加载"
  的过期谎言 —— 与 §18 同一条规矩。
- **两条通道必须钉死区分(已写成测试)**:`self.instances` 是按 config 的 `enabled` 建的;
  app 的"关闭"按钮 / `mynah models unload` 走的是 `run/control.json` 这条**运行时**通道,
  实例仍然在 `instances` 里、只是 `status="stopped"`。所以"全部 unload"是**零运行引擎**、
  但**不是零配置引擎**,`standby` 必须为 null —— 否则 app 会突然失去它赖以渲染的 per-role
  行,而"重新加载"本该走 `_tick`、不该走配置重载。反向也测了:待命态下一条陈旧的
  control.json 记录不产生任何影响。
- **自愈仍然零新增机制**。待命态持有的是**真实的** `_cfg_stamp`(不同于降级态的 `None`,
  见 §18 的不变量:`None` ⟺ 手上没有可信配置)—— 这里配置是可信的,所以沿用既有 mtime
  重读:`mynah instance enable <role>` 原子写产生新 inode → stamp 变 → `_apply_config`
  走"config 新增 role"分支 → 同一个 `_tick` 本轮启动。不空转:没变化时一个 tick 只做一次
  `stat`,连 `load()` 都不调。
- **不刷屏**:开机时打一行 banner;运行中"最后一个实例被 disable"这条路径由
  `_log_standby_transition()` 打一行,并用 `_standby_since`(0 ⟺ 尚未进入待命)当"已说过"
  的标记 —— 不额外再养一个 flag,免得两个状态位不同步。
- **语气 = 契约的一部分**。`message` 只陈述**配置**说了什么,**不提**服务在不在跑 ——
  因为 `mynah status` 在服务停着时也要打印它,那时一句"服务正在以零引擎运行"就是假话。
  各个界面自己补活性上下文:supervisor 日志说 `Supervisor standing by — …`;
  `status` 服务活着时打 `standing by: no engines`、不活着时打 `no engines enabled`;
  `doctor` 活着时前缀 `supervisor up (pid N) and standing by — …`。
- **doctor 用 PASS,不是 WARN**(照 doctor.py 顶部那条家规):零 enable 时 `check_ports` /
  `check_models` 遍历空集合、一行都不出,报告会通篇绿灯却只字不提"什么都没在服务" ——
  所以**必须出这一行**;但"黄色 = 需要你处理",而把引擎全关掉的用户不需要处理任何事 ——
  所以**这一行是 PASS**。这与 §15、以及 07-27/08-01 两次"把用户的选择报成警告"的教训一致。
  `status` 同理:退出码 0,不打 `!`,并且**不**再打那个下面空无一物的
  "Point your apps here" 抬头。
- **跨仓契约:又一个顶层字段,app 仍然没人读**。规则同 §18(实测复核过):Swift 的
  `SupervisorState.init(from:)` 只按名解码 `pid` / `started_at` / `instances`,多余顶层字段
  被安静忽略(铁证:后端一直写 `child_pid`,`CodingKeys` 里从来没有它),所以**加字段安全,
  改名/删字段致命**(除 `started_at` 外全是非可选解码,少一个键整份文件解码失败)。
  但今天 app 既不读 `config_error` 也不读 `standby`:一个待命中的后端在 Settings 里仍显示
  绿灯"运行中 · pid N",引擎行显示"离线"。
  → **待办(app 仓,需 Gin 排期,与 §18 那条合并做)**:读这两个顶层记录 ——
  `config_error.degraded` 为真 → 服务行显示故障 + `message` + "重新检测";
  `standby` 非空 → 服务行显示"待命 · 未启用任何引擎"这类**中性**文案 + 一个开引擎的入口。
  两者绝不可以共用同一套红色 UI,否则后端这次的区分在最后一米又被抹平了。
- **需要 Gin 拍板的**:上面那条 app 侧工单的文案与优先级;以及要不要把
  `mynah down` 的语义与"待命"在 UI 上区分开(今天 `down` 是真停进程,待命是活着但零引擎,
  后端已经分得清,app 还没有)。
- **教训**:同一个动作(退出)在两种语义下有两套理由,但只有**一套代价**。评估"要不要保留
  这个 return"时,先算代价、再谈语义 —— §18 里那句"语义不同,要不要一起改由 Gin 定"
  之所以拖了一版,正是因为顺序反了。另外:**给状态起名字要按它对读者的意思起,不是按它在
  代码里恰好复用了哪个结构**;`config_error` 装不下"一切正常,只是关着"。

---

## 20. 孤儿回收器把别人家的引擎也杀了 —— 认亲要多条证据的并集(2026-08-20)

- **事故**:一个子 agent 跑测试时进到了未打桩的 `run_foreground()`,其中的
  `_reap_orphan_engines()` 把开发机上**正在使用**的三个引擎(8765/8766/8767)全部
  SIGKILL,`exit code -9`,中断约半分钟。
- **根因**:回收器的第 2 道是 `pgrep -f "mynah\.(...)"` **全机器**扫描。杀之前确实有
  `_is_engine_process()` 核对身份,但它只能证明「**这是个** Mynah 引擎」,不能证明
  「**这是我的**」。一台机器上跑第二个实例(开发 checkout、测试、另一个 `MYNAH_HOME`)
  是完全正常的事,而回收器眼里它们和自己的孤儿一模一样。
- **决策 —— 认亲判据是并集,不是单一闸门**。杀之前必须同时满足:
  (A) `_is_engine_command` 证明是 Mynah 引擎(原有,不变);
  (B) 至少一条所有权证据成立 ——
  ① **记录在案**:pid 出现在**我们自己**的 `run/supervisor.json` 的 `child_pid` 里;
  ② **端口**:进程 argv 绑定的端口属于**我们的**配置(`--port`,relay 的 `--listen` /
  `--upstream`);
  ③ **户口章**:进程环境里的 `$MYNAH_HOME` 是**我们的**。
- **为什么必须是并集**:三条各自堵一个方向,少一条就漏一类。只留 ① 会漏掉命令行匹配
  不上任何模式的孩子;只留 ③ 会让**升级路径**留下杀不掉的孤儿 —— 旧版本 spawn 的子进程
  身上根本没有章,「有章」若是唯一闸门,它们将永远清不掉、把端口永久占死,端口闸门随之
  失效;只留 ② 会漏掉「配置里已经改掉那个端口、但孩子确实是我的」。
- **唯一的一票否决**:章明确写着**别人家**的 `MYNAH_HOME` = 正面证明它不是我的,
  即便端口跟我撞了也放过。两个实例配到同一组端口是用户的配置冲突,不是杀人许可证。
- **fail-safe 方向(本函数的总原则)**:拿不准一律偏向**不杀**。放过一个孤儿的代价是
  端口冲突,开机前的端口闸门已有清晰报错(2026-08-09 修过);杀错一个陌生进程的代价是
  **用户数据静默丢失**。所以:环境读不到 = 既不算证据也不算否决(和「旧版本没盖章」
  从外面无法区分,必须一视同仁);argv 解析不出端口 = 没有证据;`cfg=None` = 只有
  记录在案的 pid 会死。放过的每一个都打印一行理由 —— 08-20 那次之所以无声无息,
  正是因为这里从不说话。
- **盖章的实现细节**:`instance.py` 显式把 `MYNAH_HOME` 写进子进程环境(此前只有
  `HF_HOME`),不靠继承,这样无论 supervisor 怎么起(launchd plist / 前台 `mynah up` /
  没有该变量的 shell)章都在且是解析后的绝对路径;relay 子进程同样要盖 —— 它持有的是
  **公开端口**,恰恰是最需要被正确归属的那个进程。读取用 `ps -Eww`(macOS 同用户可读),
  `-ww` 不可省,否则按终端宽度截断会把章截没、变成假的 unknown;匹配锚定我方完整取值 +
  要求后面紧跟另一个 `VAR=` 或结尾,兼容带空格的家目录,也防更长的别人家目录冒充前缀。
  argv 与环境分两次 `ps` 读:端口解析只许看 argv,否则某个环境变量的值里写着
  `--port 8765` 就能伪造所有权。
- **测试纪律**:`tests/test_reaper_ownership.py` 顶部有 SAFETY NOTE + autouse 夹具,
  封掉本模块所有能碰到真实进程的接缝。**任何测试都不许在未打桩的情况下调用
  `_reap_orphan_engines()` 或 `run_foreground()`** —— 这条纪律本身就是事故的一部分。
- **教训**:进程身份有两个层次 ——「是什么」和「是谁的」。只校验前者,等于让每一个
  同类进程都成为合法目标;而 SIGKILL 是不可撤销的,所以证明责任必须落在**要杀的那一方**。


## 21. 听写引擎可选:FireRedASR2-AED 作为高级、用户自下载的引擎(2026-10-18,TASK-162)

- **决定**:用户可以选听写引擎(`mynah models use <id>`);FireRedASR2-AED 是**可选、高级**
  的下载项,**永远不默认、不随 `--all` / `--role` / 首次运行下载**(`ModelSpec.advanced`)。
- **事实(2026-10-18 逐项核实)**:
  - 无需研究版 PyTorch(4.7 GB):官方 k2-fsa sherpa-onnx 有 FireRedASR2-AED 的 int8 ONNX
    转换,`csukuangfj2/sherpa-onnx-fire-red-asr2-zh_en-int8-2026-02-26`(HF 仓库实测
    1,236,616,153 字节 = encoder 817 MB + decoder 417 MB + tokens + 测试 wav);
    同一份也是 sherpa-onnx `asr-models` release 里的 838 MB tar.bz2。`approx_bytes` 取 1.3 GB(≥ 实际)。
  - 授权:上游 FireRedTeam/FireRedASR2S LICENSE 与 HF 模型卡均为 Apache-2.0;
    注册表署名 FireRedTeam · Xiaohongshu(ONNX 转换 k2-fsa / sherpa-onnx)。sherpa-onnx 本身 Apache-2.0。
  - 运行时:PyPI `sherpa-onnx` 1.13.8,有 cp312 `macosx_11_0_arm64` wheel
    (2 MB + `sherpa-onnx-core` 9.5 MB),已在 Apple Silicon / py3.12 实跑通过
    (`OfflineRecognizer.from_fire_red_asr`)。放进 `fire` extra(uv.lock 已手工追加两条,
    未用新版 uv 重写整个锁文件),pkg 打包带 `[diarize,fire]`:只多约 12 MB,权重不进 pkg。
  - 另:HF 上已出现 `mlx-community/FireRedASR2-AED-mlx`(236 下载),本次未评估,走 sherpa-onnx 路线。
- **引擎** `fireredasr-sherpa`(`mynah._fire_serve`),与 Qwen 引擎同一 OpenAI 兼容面。三道保险:
  1. **音量归一**:安静片段 peak 归一到 0.9,增益上限 32×,纯静音(peak ≤ 1e-3)不放大;
     超过 45 s 在最安静处切块(模型单次上限约 60 s)。
  2. **空结果回落**:FireRed 返回空/仅空白/抛异常 → 同进程**懒加载** Qwen3-ASR-0.6B 重跑
     (首次回落才加载,日志打 `FALLBACK`,响应仍合法并带 `engine` 字段);纯静音直接返回空。
     sherpa 对静音会吐 `<sil>` 标签,已剥离。
  3. **不因怪输入崩溃**:解码失败 400、空文件 400、超长 413。
- **选择机制**:`models use` 只接受已下载的、能当听写引擎的模型(角色 dictation/meeting 的
  ASR),并要求运行时可用;用 `config.set_instance_fields` 行级编辑 + tomllib 校验 + 原子写,
  supervisor 的配置重读自动接手。回切 `models use qwen3-asr-0.6b` 同一路径。
  `models list --json` 追加 `advanced` / `selectable` / `display_name` 与顶层
  `active_dictation_model`(只加不改,**不升 BACKEND_API**)。
- **实测(真 wav,本机 Apple Silicon)**:官方 test_wavs 与压到峰值 0.02 的安静副本给出
  相同文本(中英混说正确);Qwen 回落路径用真模型验证(同线程加载+推理,二次复用)。
  FireRed 输出英文为全大写、无标点,是已知特性,需要标点时靠 Enhance。
- **未做**:镜像包(`scripts/pack_mirror.py` 需把该模型打包上传到 R2 才能走镜像下载);
  FireRed 的 task-160 空输出 44 s 原始 wav 未复测(无该文件)。

## 22. FireRedASR2 第二个引擎(MLX 版)+ 文本整理 + 实测对比(2026-10-18,TASK-162 续)

完整数字见 `docs/fire-engines-comparison.md`。

- **新增** 引擎 `fireredasr-mlx` / 注册表 `fireredasr2-aed-mlx`(高级、可选、不进 `--all`),
  与 ONNX 版共用 `_fire_serve`(`--runtime mlx`):同一套音量归一、空结果回落 Qwen、HTTP 面。
  显示名改为 "FireRed ASR 2 (ONNX)" / "FireRed ASR 2 (MLX)"(id 不变)。
- **事实**:`mlx-community/FireRedASR2-AED-mlx` = 单个 float32 `model.safetensors` 4,565,783,672 字节
  (sha256 已核对),无模型卡/无许可证元数据——是 Apache-2.0 上游 FireRedTeam/FireRedASR2-AED
  的机械转换,注册表按 Apache-2.0 并署名 FireRedTeam + mlx-community。运行时是 `mlx-audio`
  (MIT,模型代码 `stt/models/fireredasr2`),新 extra `fire-mlx`。mlx-audio 要求 `transformers>=5.14`,
  所以单一 uv.lock 里 transformers 5.13.1→5.17.0、tokenizers 0.22.2→0.23.3(另增 miniaudio、mlx-audio);
  手工并入 4 个包块 + mynah 块(+76/-20 行),`uv lock --check`/`uv export --locked` 通过。**没有**
  重打 pkg;pkg 脚本仍只带 `[diarize,fire]`,但锁文件的 transformers 版本已随之变。
- **线程**:MLX 的 GPU stream 绑线程,所以 `create_app` 现在在**同一个 worker 线程**里构建引擎并推理。
- **实测结论**:23 段(17 段 Gin 历史录音 + 6 段官方 wav)。0 个空输出(带归一)。MLX 比 ONNX 快约
  1.5×(0.12 vs 0.18 s/s),但下载 4.6 GB(ONNX 1.2 GB)、常驻约 5 GB。**MLX 原始(未归一)喂 20 s、
  峰值 0.039 的片段会返回空**——task-160 的故障在 MLX 版复现;归一后正常。两个 FireRed 版都把英文术语音译成汉字
  ("beta"→"贝塔"),与 Qwen 1.7B 的分歧约 4–6%,并不比 Qwen 0.6B 离 1.7B 更近(2.9%)。
- **建议**:ONNX 留作高级引擎;MLX 代码保留但不主推(不进 pkg extras、不在 UI 上突出)。
- **文本整理**(`tidy.py`,规则、确定性、无模型):仅对 FireRed 输出(Qwen 回落不动),补英文大小写
  与句末标点,不改汉字/数字,已干净文本原样通过且幂等。配置 `tidy_text`(缺省:FireRed 引擎开);
  `mynah models tidy on|off [--json]` 原子写配置;`models list --json` 顶层加 `tidy_text`;
  用户词表 `~/.mynah/tidy_terms.txt`。局限:中文内部逗号不猜;长英文串内断句是启发式;未知专有名词小写。
  若规则不够,备选是 sherpa-onnx 的 CT-Transformer 中英标点模型(70–280 MB),需另行决定。

## 23. 标点能不能跟着说话人走 —— 录音 v1 风险 spike 1(2026-11-04,TASK-182.01)

- **问题**:`--diarize` 路径完全没有标点,句子在 pyannote 段落边界处被切开。上游流程里带标点的
  分块文字(`chunks[].text`)一直都在,丢在两步:对齐器每个 token 只留字母数字(`clean_token`),
  `build_speaker_segments_from_turns` 按 pyannote 段落拼字。
- **做法**(`scripts/spike_recording_pipeline.py`):与 `_diarize_cli` 完全同一次上游
  `transcribe(diarize=True, return_chunks=True)`(同模型、同对齐器、pyannote 走 MPS、静音防护),
  然后纯 Python 回投:对齐器的 token 是分块文字里字母数字的有序切分,所以可以逐字找回原位,
  把其后的标点挂回该 token;在句末(。！？!?… 及英文 ". ")切段,每句取计时 token 多数的说话人。
  **没有任何 context / prompt / 词表选项**(`--help` 只有 `audio -o --model --from-json`)。
- **产物**(私人会议,不入库):`/private/tmp/claude-501/-Users-gin-Repo-mynah-app/5d90aac2-9596-49cf-80cf-abb4f494756f/scratchpad/spike-out/01.spike.json`
  (第 1 轮;第 2 轮 `01.spike.run2.json` 的 segments 与之逐条相同)。`segments[]` = `{start, end, speaker, text}`。
- **结果(01.m4a,51:13)**:163 块、14,840 个对齐字**全部**用上(0 剩余、0 未计时);477 句,
  477 句都以句末标点结尾;全形标点 1,803 个、ASCII 标点 0 个;每句一位说话人(按构造)。
  回投本身 0.017 s。对照:`--diarize` 的段落文字只含 13,380 个字 —— 落在 pyannote 段落空隙里的
  约 1,460 字(9.8%)被丢掉了,spike 不丢。
- **06:23–07:20 并列**(上 = spike;下 = 今天 `mynah transcribe --diarize -f json` 的 `speaker_segments`,
  原 JSON 字间有空格,此处去掉;SPEAKER_03 即 A05/A06 的「Speaker 4」):

  spike:
  ```
  [06:24.0] SPEAKER_03 没有，不能回复了，是单方面解除，他收到就可以正式解除。
  [06:28.9] SPEAKER_03 然后第三个就是云网部那边，我们数据云接入云网处，就是云网那边我们怎么接入上外网，今上午有了一个实质性的进展，嗯，会后再说吧，这个有一点复杂。
  [06:41.8] SPEAKER_03 然后第三个就是过渡资源池费用。
  [06:44.9] SPEAKER_03 嗯，上周因为跟联通开了会，所以他们上周五的时候也给了一版最新的这个价格过来，但是还没有进行核算。
  [06:53.3] SPEAKER_03 我看到它有总数，也有附件清单，争取看这周上半周把他们的费用核算做完，同步也跟进一下他们跟主管部门和需求部门沟通的情况吧。
  [07:04.0] SPEAKER_03 然后第四个就是电子政务外网的项目，嗯，因为上周按照云网那边的意见，已经把现在的基本上费用和大数已经定了下来。
  [07:14.8] SPEAKER_03 这周上半周的话，主要就是把三千单一方案全部出来了。
  [07:18.5] SPEAKER_02 啊，基本情况就是这样。
  ```
  `--diarize`:
  ```
  [06:24.0] SPEAKER_03 不有不能回复了是单方面解除他收到就可以正式解除
  [06:28.9] SPEAKER_03 然后第三个就是云网部那边我们数据云接入云网处就是云网那边我们怎么接入上外网今上午有了一个实质性的进展嗯会后再说吧这个有点复杂
  [06:41.8] SPEAKER_03 然后第三个就是过渡资源池费用嗯上周因为跟联通开了会所以他们上周五的时候也给了一版最新的这个价格过来但是还没有进行核算
  [06:53.2] SPEAKER_03 我看到它有总数也有附件清单争取看这周上半周把他们的费用核算做完同步也跟进下他们跟主管部门和需求部门沟通的情况吧
  [07:04.0] SPEAKER_03 然第四个就是电子政务外网的项目嗯因为上周按照云网那边的意见已经把现在的基本上费用和大数经了下来这周上半周的话主要就是把三千单一方案全部出来了
  [07:18.5] SPEAKER_02 基本情况是样
  ```
  **判定**:spike 这段是**完整句子、每句一位说话人、全形标点**(，。),没有被段落切断,也没有丢字
  (对比 `--diarize` 的「然第四个」「大数经了下来」「基本情况是样」)。最后一句的 SPEAKER_02 是
  pyannote 自己的归属(`--diarize` 同样给了 SPEAKER_02;修正稿认为仍是发言人4),回投不改变它。
- **说话人跨句**:477 句里 159 句含不止一位说话人的字,44 句少数方占比 > 30%(≥ 5 字的句子里 42 句)。
  抽查 12 句(对照修正稿的发言时间):6 句是真的两人连说而 ASR 没在换人处断句(07:40、09:07、
  30:09、30:20、40:05、43:21),6 句是 pyannote 把同一个人拆成两三个标签(10:34–12:43 那段
  发言人3 的独白)。即约 4–5% 的句子真跨两人;这类句子以多数方的名字整句显示。
- **耗时(同一台 Mac、同一版本 backend 0.3.3,`/usr/bin/time -p` 墙钟)**:
  - 第 1 对(先 `--diarize` 后 spike,09:32–09:52):`--diarize` 558.90 s,spike 650.32 s,**比值 1.164**。
    这一对不公平:`--diarize` 起跑时另一个会话在跑 `swift test -c release`(两个进程),交接时
    1 分钟负载 20.91。两边做的事逐字相同(163 块、11,032 个生成 token、同样的 14,840 字与 1,074 段),
    spike 的 CPU 时间反而更少(user 105 s vs 133 s),多出的 91 s 是等待,不是工作。
  - 第 2 对(机器空闲、无其他转写/构建,**顺序反过来**先 spike,10:53–11:10,负载 2–3):
    spike **513.83 s**,`--diarize` **520.39 s**,**比值 0.987**(spike 快 1.3%,噪声内)。
    spike 分段计时:模型加载+切块 2.5 s,ASR+对齐 444 s(86%),pyannote 67 s,回投 0.017 s。
  - 结论:回投不增加可测的时间;TASK-182.04 放进 `diarize_serve` 后还是同一次 `transcribe`
    (只多 `return_chunks=True` 与回投),不需要第二遍 ASR,也不单独跑对齐器,模型常驻还省掉加载,
    预期 ≤ `--diarize` 的耗时。
- **已知局限**(给 182.04):ASR 每块(平均约 19 s)末尾几乎总带句号,换块处偶尔会把一句切成两句;
  ASR 漏断句的两人连说只能整句归多数方 —— 可以在 182.04 加「换人处有足够长的连续段就切」的规则再评估。
- **对 A05/A06 的提醒(go 也适用)**:两张稿子的 06:23 引文写着「word for word, as heard」,
  但稿上那句是整理过的说法;实际听到的是上面 07:04.0 与 07:14.8 两句(含「嗯，因为」「已经定了下来」
  「全部出来了」),且「第四个」从 07:04 开始,不是 06:23。若引文要求逐字,应换成实际输出。

**Go / no-go(规则:每句一位说话人、全形标点、最多慢 10%)**:**GO**。每句一位说话人 ✔(按构造,
477/477);全形标点 ✔(1,803 全形 / 0 ASCII);耗时 ✔ —— 公平的第 2 对慢 −1.3%(比值 0.987);
第 1 对的 1.164 超过 10%,但已证实是同机另一会话的构建负载造成的(同样的工作、更少的 CPU 时间),
不是做法本身的代价。

## 24. 录音管线正式模块 —— `recording_pipeline.py`(2026-11-05,TASK-182.04)

- **做法**:沿用 §23 的回投法,做成 `src/mynah/recording_pipeline.py`(`RecordingPipeline.run`)。
  一次 `Session.transcribe(return_timestamps=True, return_chunks=True, context="")`,**不让上游做
  diarize**;ASR 跑完后管线自己调上游的 `infer_speaker_turns` + `diarize_word_segments`(字的说话人
  与 `--diarize` 逐字相同),再回投、在句末切段、每句取多数说话人。
  **为什么不用 `diarize=True`**:上游把 pyannote 放在 ASR 之后的同一个调用里,缺权重 / 推理失败时
  抛出来,前面几十分钟的 ASR 结果一起丢掉。分开后,载入失败(ImportError / 缺权重的 RuntimeError)
  和推理失败都只让 `speakers=false`(`speakers_note` 写明原因),时间与文字照常返回。耗时不变:
  同样的 ASR + 对齐 + pyannote,各跑一次。
- **字与分块的对应**:管线包一层对齐器,记下每次调用的文字、语言和字数,用它切上游的扁平字表 ——
  不再像 spike 那样按时间窗口猜。对不上的分块(理论上不会发生)整块保留文字、保留每个字的时间与票。
- **说话人人数**:直接调上游 `validate_diarization_config`(`Session.transcribe` 用的同一个),
  只在错误信息后补「Got min_speakers=…, max_speakers=…」;在任何 ASR 之前就检查。
- **日文 / 韩文**:对齐器包装层把 nagisa / soynlp 缺失的 RuntimeError 转成 `RecordingUnavailable`
  (`.language` = Japanese / Korean),在第一块就停,不是整个文件跑完才失败。其他 RuntimeError 原样抛出。
- **取消**:`on_progress` 收到 `chunk_completed` 时检查取消事件,抛 `Cancelled`;ASR 结束后与
  pyannote 结束后各再查一次(pyannote 本身中途不能打断)。
- **没有 context**:`run` / `load` / `__init__` / 命令行都没有 context、prompt、hint、vocab 参数,
  每次 ASR 调用都传 `context=""`。
- **对 spike 数据的回放**:把 §23 第 1 轮保存的上游结果(163 块、14,840 字)交给新模块的 `reproject`,
  得到的 477 句与 spike **逐条相同**(时间、说话人、文字),14,840 字全部在文字里。
- **换人处切段(可选,默认关)**:`split_on_speaker_change=True` / `--split-on-speaker-change`:
  一句之中说话人换了,且前后两段都 ≥ 8 个计时字、≥ 2 s,就在换人处切。在 01.m4a 的数据上:
  切 22 处,§23 核实过的 6 句真两人连说**全部命中**,但 10:34–12:43(pyannote 把同一人拆开)也切了 3 处,
  其余 13 处没有对照稿核实过。门槛放宽到 4 字 / 1 s 切 40 处(该段 4 处);收紧到 10 字 / 3 s 切 14 处,
  漏掉 1 句真的。**默认关**的理由:切出来的段不以句末标点结尾(不是整句),已知至少 3/22 是错切,
  开不开是产品取舍,要拿修正稿核实剩下 13 处再定。
- **命令行**(给后面的计时用,写 JSON:segments + `elapsed_sec` / `load_sec` / `run_sec` + 分段耗时):
  `PYTHONPATH=src .venv/bin/python -m mynah.recording_pipeline AUDIO -o OUT.json --require-speakers`
  (装好的 .pkg 里:`/usr/local/mynah/python/bin/python3 -m mynah.recording_pipeline AUDIO -o OUT.json`)。
  30 s 冒烟(01.m4a 06:23 起):3 句、带说话人,`run_sec` 13.4,峰值 RSS 6.1 GB;同一段在
  `HF_HUB_OFFLINE=1` + 不存在的 `PYANNOTE_MODEL_ID` 下 exit 0、3 句、speaker 全为 null、`speakers=false`。
- **评审后补的(同日)**:
  - 载入说话人模型时**任何**异常都降级(`speaker_model_failed`):上游 `_load_pyannote_pipeline`
    只把 ImportError 包好,OSError(torch dylib 载不进)或 AttributeError(torchaudio 2.9 删了
    `list_audio_backends`)原本会在 ASR 跑完后才抛出,把整段听写丢掉。
  - 什么都没说(没有任何分块有文字,含零长度音频)就不跑 pyannote,`speakers=false`、`speakers_note=no_speech`。
  - 日文 / 韩文只有在分词器真的缺(用同一段文字探一次 `tokenize_text`)时才转成 `RecordingUnavailable`;
    对齐器权重载不进之类的错误原样抛出,不再被说成「这个语言不支持」。
  - 一整句都没拿到时间戳时,这句从同块最后一个有时间的字结束处开始,说话人按那段时间的 pyannote 段取 ——
    不再跳回块首(段的开始时间保持递增)。
  - 没有句末标点的文字(泰文、音乐、噪声):一段超过 `MAX_UNPUNCTUATED_SEC`(30 s)后在下一个分块结尾切。
    01.m4a 回放:0 处这种切,477 句仍与 spike 逐条相同。
  - 英文句号:缩写(Mr./Dr./U.S./e.g.…)不切;数字后的句号在后面是空格 + 大写字母开头时切(`2020. Then`);
    空格后的 ASCII 引号算开引号。已知仍会错的:`好的。"下一个"` 这种中文里的 ASCII 引号、`No. 5`。
  - 命令行:说话人人数和音频文件在载入模型**之前**检查(错误 exit 2);新增 `--require-speakers`:
    没有说话人标签时照样写 JSON 但 exit 4 —— 计时那一阶段要加上,否则缺权重时 pyannote 被跳过、
    墙钟看起来比 §23 基线快却没有任何提示。
  - 已知、不改(给 TASK-182.07):取消只在分块边界生效;pyannote 那一步中途不能打断,两小时文件上可能
    要等几分钟才真正停下。计时时请记下 `stats.seconds.speakers`。
- **待测**(TASK-182.04 第 6 条,另一阶段在空闲机器上跑):01.m4a 全长与两小时文件的墙钟和记忆体峰值 —— 结果见 §25。

## 25. 录音管线实测耗时与记忆体 —— 01.m4a 全长 + 两小时文件(2026-11-05,TASK-182.04 第 6 条)

- **机器与环境**:Gin 的 Mac(Mac16,5,Apple M4 Max,128 GB,macOS 27.2);worktree 的
  `src/mynah/recording_pipeline.py`(`HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python -m mynah.recording_pipeline
  AUDIO -o OUT.json --require-speakers`,包在 `/usr/bin/time -l` 里)。dev venv 与装好的 backend 0.3.3
  同版本(torch 2.13.0、pyannote.audio 4.0.7、mlx 0.32.0、transformers 5.17.0)。起跑前确认
  两个仓库都没有 CI 在跑、没有 swift-build / swift-test / xctest / pytest 进程;每 30 s 记一次负载和
  这些进程的个数。产物(私人会议,不入库)在 scratchpad `wave2/timing/`。
- **两小时文件**:`ffmpeg -f concat` 把 01.m4a 接三遍、`-t 7200 -c copy`,ffprobe 时长 7200.000000 s。

| 跑次 | 音频 | 墙钟 | 速率(音频秒/墙钟秒) | 最大 RSS | 峰值 footprint | 1 分钟负载(中位 / 最高) |
|---|---|---|---|---|---|---|
| 01.m4a(10:36–10:45) | 3,073.24 s | **552.69 s** | **5.561** | 6.77 GB | 16.46 GB | 4.71 / 6.61 |
| 两小时 第 1 次(10:45–11:07) | 7,200 s | 1,309.58 s | 5.498 | 7.59 GB | 17.14 GB | 6.12 / 25.98 ⚠ |
| 两小时 第 2 次(11:09–11:31) | 7,200 s | **1,332.44 s** | **5.404** | 7.59 GB | 17.14 GB | 3.80 / 13.88 |

- **判定**:
  - 01.m4a 552.69 s,对 §23 spike 的 513.83 s 是 **+7.6%**(比值 1.076),在 10% 以内 ✔。
    06:23 那段逐字都在:07:04.0「然后第四个就是电子政务外网的项目，嗯，……已经定了下来。」、
    07:14.8「这周上半周的话，主要就是把三千单一方案全部出来了。」;全部 477 句与 §23 spike 第 1 轮
    **逐条相同**(时间、说话人、文字,477/477)。
  - 两小时第 2 次(干净那次)速率 5.404,是 01.m4a 的 **0.972**(慢 2.8%),在 15% 以内 ✔;
    第 1 次 0.989 也在内。
- **负载说明(不调掉,如实记)**:
  - 01.m4a 那次没有任何构建 / 测试 / CI,但后台 Spotlight 的 `spotlightknowledged.updater` 约 89% CPU、
    OneDrive 35–50%,1 分钟负载中位 4.7(§23 第 2 对是 2–3)。分段:ASR+对齐 481.0 s(§23 是 444 s)、
    pyannote 68.2 s(§23 67 s)、回投 2.4 s。多出来的约 37 s 全在 ASR 段;user CPU 90 s,不比 §23 多,
    所以更像是和后台争用,不是管线多做了事 —— 但没有隔离实验证明。
  - 两小时第 1 次中途 self-hosted runner 跑了两个 mynah-app CI(10:53–10:57、11:02–11:06,
    负载冲到 26),**这次不作数**,机器安静后重跑第 2 次。第 2 次只在 11:15 有约 1 分钟出现 1 个
    构建 / 测试进程(负载 13.9),其余时间负载 2.5–5。奇怪的是第 2 次反而比第 1 次慢 23 s
    (ASR 1,148.7 s vs 1,131.0 s、pyannote 171.3 s vs 166.4 s)—— 同一台机器两次之间约 2% 的抖动,
    比被 CI 干扰的影响还大,所以这些数字的误差约在 ±2–3%。
- **记忆体**:最大 RSS 01.m4a 6.77 GB → 两小时 7.59 GB;macOS 的 **峰值 footprint** 16.46 GB → 17.14 GB。
  MLX / MPS 在统一记忆体里申请的 Metal 缓冲区**不计入 RSS**,但计入 footprint,所以对使用者来说该看
  footprint(约 17 GB)。音频长 2.34 倍,footprint 只多 0.68 GB,没有随长度线性涨
  (多出来的部分具体是哪些没有逐项测)。
- **两小时输出是否完整**:1,087 句,第一句 0.32 s 起、最后一句 7,199.94 s 结束;句子起点递增、
  0 句 end < start、0 句没有说话人、1,087/1,087 句以句末标点结尾;对齐器 34,825 字全部用上
  (分句文字里数到 34,827 个字/词单位,与 01.m4a 的 14,842 vs 14,840 同样多 2 个,是计数口径差;
  `chunks_unmatched` / `chunks_unaligned` / `tokens_untimed` 均为 0)。375 块、2,151 个 pyannote 段。
  两次两小时的输出 **逐条相同**(1,087/1,087),管线是确定性的。
- **发现(给 TASK-182.16 / 182.19)**:两小时文件里第一份 01.m4a 的文字**和单跑 01.m4a 不一样**
  (头 3,073 s 只有 463 句,与单跑的 477 句逐条相同的只有 2 句;06:23 那段第一份写成
  「三千三一八万全部给了」,第三份是「三千三一方案全部来了」)。原因:上游
  `mlx_qwen3_asr.chunking.split_audio_into_chunks` 是**在整段的中点附近找最安静处、递归二分**,
  所以分块边界取决于整个文件的长度,同一段话在不同长度的文件里会被切在不同位置、听写出不同的字。
  这不是计时问题,但意味着「同一段录音、剪得长短不同就会出不同文字」,搜寻 / 比对类功能不能假设
  文字只由那几秒音频决定。
- **回投随长度超线性**:回投(含给字配说话人)01.m4a 2.4 s、两小时 11.1 s —— 字数 2.35 倍、时间 4.7 倍,
  接近「字数 × pyannote 段数」(14,840×1,074 → 34,825×2,151,5.5 倍)的增长 —— 上游
  `diarize_word_segments` 与 `_speaker_for` 都是逐段扫描,但没有逐函数测量是哪一个。占墙钟 0.8%,现在不用改;
  四小时以上的文件再看。

## 26. 录音模式上 Accurate 端点 —— 不带提示、可取消(2026-11-06,TASK-182.07)

- **契约**(`diarize_serve.py`,`/v1/audio/transcriptions` + `mode=recording`):
  表单 `file`、`mode=recording`、`request_id`(App 自己取,这样答复回来之前就能用它取消;不给就生成 32 位 hex)、
  `language`(不给 / `auto` = 自动侦测)、`min_speakers` / `max_speakers`(默认 1–8,上游的默认)。
  回 JSON:`task`、`mode`、`request_id`、`language`、`duration`、`speakers`、`speakers_note`、`text`、
  `segments[{start, end, speaker|null, text}]`;`speaker` 是 pyannote 原始标签(`SPEAKER_00`),显示名由 App 的说话人表决定。
  错误一律 `{"error": {"type", "message", …}}`:400 `invalid_request`(带 `field` / `value`;缺 `file` 时 `field`=`file`;
  只送了一个人数而与另一个的默认值冲突时,点名送来的那个)、401 `unauthorized`(钥匙在读表单之前就查,
  那时还不知道 mode,所以引擎的每个 401 都在原本的 `detail` 旁边加这个 `error` 物件,是加法不是改法)、
  409 `duplicate_request_id`、422 `recording_unavailable`(`reason` = 管线的稳定代码 `rp.UNAVAILABLE_*`,
  今天只有 `language`,TASK-182.09 加缺对齐模型;`language` 在原因不是语言时为 null)、499 `cancelled`、
  其他意外失败 500 `internal_error`(不再是裸 500)。唯一例外:multipart 本身坏掉时 Starlette 在读表单那一步就回
  `{"detail"}`,那时同样不知道 mode。
  取消:`POST /v1/recordings/{request_id}/cancel` → 202 `{"state": "stopping", "stage": queued|listening|speakers}`;
  不认识 / 已结束的 id → 404 `not_found`。被取消的那个请求自己回 499 —— **它回来的那一刻锁已经释放**,
  这就是 TASK-182.12 / 182.26 等的「引擎确认」。499 取 Google API 把 CANCELLED 映射成 HTTP 的惯例。
  `mynah version --json` 加 `features: ["recordings"]`,`backend_api` 仍是 1(加键不算破坏性改动,同 `commands`)。
- **SPEC 8.1「会议角色上忽略 prompt」的更正**:只对录音请求丢掉 `prompt`(记一行日志);`diarize=false` 的 Accurate 听写与
  「再听一次」原样把词汇表当 context 传下去,MacWhisper 走的默认分离路径也不变。管线本身没有任何能带提示的参数(§24)。
- **未知的 `mode` 值照旧走今天的行为**,不回 400:这个字段是我们加的,不是 OpenAI 的,第三方客户端不该因为它坏掉。

**TASK-182.04 留下的四个工程问题,各自的决定:**

1. **说话人那一步中途不能打断 → 现在能打断,提前释放引擎。** pyannote 的 `apply(file, hook=…)` 在每个分割批次和每个
   嵌入批次后都会调 `hook`;管线把 pyannote 包一层(`_CancellableSpeakers`),取消事件一设,下一次 hook 就抛 `Cancelled`。
   上游 `infer_speaker_turns` 把它包成 RuntimeError,管线顺着 `__cause__` 认出来,原样以 `Cancelled` 抛出(不会被当成
   「diarization_failed」降级成没说话人的成功结果)。所以取消在说话人阶段也是「一个批次之内」生效,不用等 70 s(01.m4a)/
   170 s(两小时)。**同时改了 `diarize_device`**:它原本在 GPU 上失败就把管线搬到 CPU 重跑一次 —— 取消也会触发,
   而且会把 pyannote 永久降到 CPU(之后每次慢约 25 倍)。现在取消不重试、不降级。
   不选「报 stopping… 但锁照占」:取消路由确实回 `stopping` + 当前阶段,但那只是确认收到,锁在被取消的请求回 499 时才放。
   不选「取消就立刻放锁、让 pyannote 在后台跑完」:那会让下一个请求的 MLX 推理和还没停的 pyannote 同时占 GPU 与记忆体(峰值叠加)。
   没有调用者给的取消事件时(命令行)不装 hook,行为与 §24 完全相同。
2. **`speakers_note` 进契约,`stats` 不进。** `speakers_note` 是稳定的代码(`pyannote_not_installed` /
   `speaker_model_unavailable` / `speaker_model_failed` / `diarization_failed` / `no_speech`),App 的 A03 路径要靠它区分
   「这台 Mac 没装 Speaker labels」和「这次没认出说话人」。`stats`(分段耗时、字数、各种计数)是诊断用的,键名会随实现变,
   放进契约就成了要维护的承诺;改为每次录音结束在引擎日志里打一行(含 stats)。App 的估计(TASK-182.06)量的是墙钟,不需要它。
3. **一块被误判成日文 / 韩文导致整个文件失败。** 首选:请求带了语言(TASK-182.12 传 Intake 表单选的语言),上游就对
   **每一块**都用这个语言(提示和对齐都用 `forced_language`),根本不会逐块侦测 —— 测试钉住了这一点。没带语言(自动侦测)时:
   只有「第一块有字的」被认成日 / 韩(上游本来就用第一块决定整个文件的语言),或者调用者明确选了日 / 韩,才回 422;
   之后某一块被认成日 / 韩,这一块**保留文字、用该块的起止时间**(没有逐字时间),说话人按那段时间的 pyannote 段取,
   stats 记 `chunks_language_untimed`。理由:两小时文件跑到第 90 分钟才整段失败,代价远大于一块只有粗时间。
   已知代价:一个开头是中文、后面大半是日文的文件,会得到大半「只有块级时间」的结果,而不是 422。
4. **记忆体(两小时峰值约 17 GB footprint)。** 端点层能做的都做了,不加记忆体闸门:
   - 用引擎**已经载入的** 1.7B(`RecordingPipeline(STATE["session"], …)`),不像 `RecordingPipeline.load` 那样再载一份(省约 3.4 GB)。
   - 对齐器第一次录音时才建,权重在第一块对齐时载入(和上游自己的时间戳路径一样在工作执行绪里),之后留着;
     只做听写的引擎永远不占这份记忆体。
   - 每次录音结束(含失败、取消)`gc.collect()` + `mx.clear_cache()` + `torch.mps.empty_cache()`,把 MLX 与 pyannote 的
     GPU 缓冲还回去,因为引擎之后还要继续给听写用。
   - 上传以 1 MB 分块写到临时档,不把整个 wav(两小时约 230 MB)读进记忆体。
   - 24 GB 的 Mac 能不能跑,仍是 TASK-182.09 / 182.23 的实机检查,不在端点里猜。
- **客户端断线也会取消**:录音请求在等锁和执行期间,每秒查一次 `request.is_disconnected()`;App 退出或放弃,连线一断
  (TCP 中继 `relay.py` 一端 EOF 就关掉另一端),就照取消处理。真 uvicorn 实测:跑到第 2 块时关掉 socket,0.87 s 内在
  第 4 块边界停下、锁释放;不关的话 6 块全部跑完、200。
- **测试**:`tests/test_diarize_serve_recording.py`(真 FastAPI app + 真 `RecordingPipeline` + 上游真分块循环,只伪造模型),
  `tests/test_recording_pipeline.py` 新增 6 条(强制语言、误判块、强制日文、说话人阶段取消、取消不在 CPU 重试、无 hook 的管线),
  `tests/test_appapi.py` 一条(`version --json` 的 `features`)。

## 27. FireRed 只保留 MLX 版(2026-11-15)

- **决定**:不再发布 sherpa-onnx / int8 ONNX 版 FireRed。注册表删除 `fireredasr2-aed`
  (引擎 `fireredasr-sherpa`)。唯一的 FireRed 引擎是 `fireredasr2-aed-mlx`
  (`fireredasr-mlx`,显示名 "FireRed ASR 2 (MLX)"),仍是高级、可选、不进 `--all`。
  pkg 的 extra 从 `fire` 改为 `fire-mlx`(`mlx-audio`)。
- **回落**:配置里若还有该 ONNX 引擎或模型 id,读配置时改成默认听写 Qwen3-ASR 0.6B
  (`qwen3-mlx` / `qwen3-asr-0.6b`)并写回文件。不改指向 MLX 权重——用户机器上未必有。
  其它未知引擎不动。
