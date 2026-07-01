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
