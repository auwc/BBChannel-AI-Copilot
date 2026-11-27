# BBChannel AI Co-Pilot (`BBChannel-AI-Copilot`)

专为 **FGO（Fate/Grand Order）+ BBChannel** 打造的**非侵入式 AI 协同外挂 / 幕间物语自动连刷助手**。

在不修改 `BBchannel.exe` 原程序的前提下，直接复用你本地 BBChannel 的图像模板库（`assets/`）、`adb.exe` 与 3T 刷本轴（`scripts_settings.json`），把 **0 Token 传统高速机刷** 和 **多模态视觉大模型（VLM）异常脱困** 结合起来：

> **核心理念**：常规战斗 0 Token 本地机刷，只在 BBChannel 一定会报错挂掉的环节由 AI 精准接管，打完本场后自动交还给 BBChannel 继续刷！

---

## 核心特性

1. **BBChannel 悬浮协同监护（`bbc_supervisor.py`）**：
   - 启动后自动吸附一个可拖动的小型悬浮开关（`AI接管: 开 / 接管本场` + 实时费用）在 `BBchannel.exe` 窗口旁。
   - **自动拦截 BBC 报错弹窗**（如 `队伍配置错误`、`编制限制`、`助战排序不符合`、`等待目标图像超时` 等），并在超时挂机前提前抢救。
   - **打完本场自动交还 BBC**：AI 解决当前异常关并推进到下一关的「助战选择 (`ASSIST_SELECT`)」后，自动点击 BBChannel 的「开始」并确认「助战设置及刷本类型确认」弹窗，无缝恢复原版机刷。
2. **「该支援角色 / 助战不存在」0 Token 极速自愈**：
   - 本地 OpenCV 瞬时识别加载界面上的半透明 `该支援角色不存在。[退出]` 弹窗（经 187 张实战截图验证 0 误报、0 Token）。
   - 在 BBChannel 干等 180 秒超时挂掉前，自动暂停 BBC → 点掉「退出」→ 退回「助战选择」→ 自动重启 BBC 重选有效助战（全程约 5 秒，0 消耗）。
3. **无视锁 NPC 助战 & 编制限制自动换人**：
   - 彻底取消队伍强校验，锁 NPC 助战秒过。
   - 遇到 `编制限制` / `先发成员不足` 时，自动唤醒视觉大模型（带 0~1000 归一化坐标网格 + 离散编队动作），读红字调整从者站位并出击。
4. **严格区分「幕间物语」与「自由关卡」**：
   - 进入章节舞台后自动忽略已完成或普通的「自由关卡」，无剩余幕间时自动点左上角「前往幕间物语」退回总列表；若不慎触发「连续出击」弹窗也会自动点「关闭」退出。
5. **直接复用 BBChannel 3T 轴 + 0 Token 自适应补刀**：
   - 常规 3T 战斗直接读取 `../scripts_settings.json`（0 Token 执行技能与宝具顺序）。
   - 遇到锁助战 NP 不够、单挑、或 4 回合以上高血量连战，自动切换本地自适应规则（动态处理技能选人弹窗、无监督头像聚类打 Brave Chain），实战 14 回合连战全程 0 Token 过关。
6. **高难幕间失败自动查 Mooncell 攻略 + AI 逐回合战术接管（`guide_lookup.py`）**：
   - 遇到带特殊机制的高难幕间（无敌/回避/Break 血条/单挑等）常规轴翻车时：**严禁消耗圣晶石/令咒复活**，自动点「撤退」。
   - 自动识别从者与关卡名，实时请求 **Mooncell FGO Wiki (`fgo.wiki`)** 拉取 `<从者名>/从者任务` 的精确敌方配置与机制说明（本地缓存于 `debug_logs/guide_cache.json`），提炼成实战要点。
   - 重打时自动从 **第 1 回合** 切换为 **攻略驱动的 AI 逐回合战术指挥**（集火目标、留回避/无敌/御主技能抗宝具、破无敌后再开宝具），通关后自动恢复 0 Token 机刷；若连续失败达上限（`max_fail_retries: 2`）则自动暂停防止死循环。
7. **极低成本 + 硬预算熔断**：
   - 实测使用 `deepseek-flash` 视觉模型：**每通关 1 场幕间战斗平均仅消耗 ¥0.004（不到半分钱）**。
   - 内置实时 Token 计费与历史账单（`debug_logs/usage_history.jsonl`），支持 `max_budget`（默认 `¥2.0`）硬上限，触达自动熔断暂停。

---

## 环境要求

- **操作系统**：Windows 10 / 11
- **模拟器**：MuMu 模拟器 12（推荐，默认端口 `127.0.0.1:7555`）、雷电、蓝叠等支持 ADB 的安卓模拟器，分辨率设为 **16:9（推荐 1920×1080）**
- **BBChannel**：已下载并可正常运行的 BBChannel（本工具需要复用其 `assets/` 模板和 `adb/`）
- **Python**：Python 3.9 ~ 3.13（推荐官方 Python 或 Anaconda / Miniconda）
- **视觉大模型 API（可选）**：任意 OpenAI 兼容多模态接口（推荐 DeepSeek `deepseek-flash`，也支持 Gemini Flash、Qwen-VL、GPT-4o-mini、OpenRouter 等）；**不填 API Key 也可以 `--no-ai` 纯本地模式运行**

---

## 安装步骤（一步一步跟着做）

### 第 1 步：放进 BBChannel 根目录

将本仓库克隆（或下载 ZIP 解压）到你的 **BBChannel 根目录下的 `ai_interlude` 文件夹** 中：

```powershell
# 假设你的 BBChannel 安装在 D:\programs\BBChannel\BBchannel
cd D:\programs\BBChannel\BBchannel
git clone https://github.com/auwc/BBChannel-AI-Copilot.git ai_interlude
```

确认目录结构如下（`ai_interlude` 与 `BBchannel.exe`、`assets` 同级）：

```text
BBchannel/
├── BBchannel.exe
├── scripts_settings.json
├── assets/
├── adb/
└── ai_interlude/              <-- 本项目放在这里
    ├── bbc_supervisor.py
    ├── main.py
    ├── config.example.json
    ├── requirements.txt
    ├── 启动BBC+AI协同.cmd
    └── 启动AI刷幕间.cmd
```

> 如果你把本项目放在其他目录，也可以正常使用，只需在 `config.json` 里把 `"bbc_root"` 改成你本地 `BBchannel` 文件夹的绝对路径即可。

---

### 第 2 步：安装 Python 依赖

打开 PowerShell / CMD，进入 `ai_interlude` 目录执行：

```powershell
cd D:\programs\BBChannel\BBchannel\ai_interlude
pip install -r requirements.txt
```

> 使用 Anaconda / Miniconda 的用户可以直接在 **Anaconda Prompt** 中运行上述命令。
> 如果系统装了多个 Python，可以设置环境变量 `FGO_AI_PYTHON` 指向你想用的 `python.exe`。

---

### 第 3 步：创建并编辑配置文件 `config.json`

复制示例配置文件为 `config.json`（`config.json` 已被 `.gitignore` 忽略，不会泄露密钥）：

```powershell
copy config.example.json config.json
```

用记事本或 VS Code 打开 `config.json`，按需修改以下 3 处：

1. **模拟器连接（`device`）**：
   - MuMu 12 默认：`adb_serial` 填 `"127.0.0.1:7555"`（若开了多开或用雷电/蓝叠，请填你模拟器对应的 ADB 端口，如 `127.0.0.1:16384` 或 `emulator-5554`）。
   - `adb_path` 留空即可，程序会自动查找 BBChannel 自带的 `adb.exe`。
2. **打手站位与 BBC 轴（`gameplay`）**：
   - `server`：简中服填 `"CH"`（日服 `"JP"`，繁中 `"CNTW"`）。
   - `bbc_script_path`：默认 `"../scripts_settings.json"`，直接复用你在 BBChannel 里配好的当前刷本轴。
   - `prefer_dps_slots`：主力打手站位优先级（1/2/3 号位）。例如你的主手在 2 号位（双 CBA + 娄希），就填 `[2, 1, 3]`，自适应补放单体充能时会优先给主手。
3. **视觉大模型与预算熔断（`ai`）**：
   - 填入你的 `base_url`、`api_key`、`model`（也可以不写进文件，改为设置系统环境变量 `FGO_AI_API_KEY`）。
   - `max_budget`：硬预算上限（默认 `2.0`，即累计消耗到 ¥2.00 自动暂停 AI 调用，防止意外超支）。

```json
"ai": {
    "enabled": true,
    "base_url": "https://api.deepseek.com",
    "api_key": "sk-你的真实密钥",
    "model": "deepseek-flash",
    "max_budget": 2.0,
    "battle_ai_from_turn": 0
}
```

---

### 第 4 步：测试模拟器与识图连接

先启动模拟器和 FGO，再运行连接自检：

```powershell
python main.py --check
```

看到 `ADB 连接成功，设备原始分辨率: 1920x1080` 并输出当前识别到的游戏场景（同时生成 `test_screen.png`），即说明安装成功！

---

## 使用方式

### 模式一：BBChannel + AI 协同模式（推荐）

适合**日常挂 BBChannel 刷本 / 刷幕间**，保留 BBChannel 原版全部功能，同时获得自动异常处理与「该助战不存在」0 Token 自愈：

1. 先正常打开 `BBchannel.exe` 并连接模拟器、配好你的刷本队伍/轴。
2. 双击运行 **`启动BBC+AI协同.cmd`**（或命令行 `python bbc_supervisor.py`）。
3. BBChannel 界面旁会出现一个深色悬浮条：
   - **`AI接管: 开/关`**：一键启用或暂停自动监护。
   - **`接管本场`**：手动强制让 AI 接管当前这一场，打完自动交还 BBC。
   - **`防自由本: 开/关`**（对应 `config.json` 中 `interlude_guard`，默认开启）：刷幕间物语时保持开启——即使 BBChannel 自己全程没报错，监控器也会每 1.5 秒 0-Token 巡检画面，一旦 BBC 打完退回章节地图舞台或弹出「连续出击」，立刻暂停 BBC、关闭自由本并切到下一个真正的幕间助战页再交还 BBC；**日后刷活动/狗粮/QP 时一键点成 `防自由本: 关` 即可**。
   - 底部实时显示当前状态、接管次数与累计费用。
4. 正常点 BBChannel 的「开始」刷本即可；遇到不支持的关卡、编制限制或「该助战不存在」弹窗时，监护器会自动接管并在完成后恢复 BBC 机刷。

### 模式二：独立 AI 幕间物语连刷模式

适合**一次性清几十上百个未通关的幕间物语**（无需打开 BBChannel）：

1. 在游戏里手动进入 **迦勒底之门 → 幕间物语** 列表界面。
2. 双击运行 **`启动AI刷幕间.cmd`**（或命令行 `python main.py`）。
3. 常用命令行参数：

| 命令 | 作用 |
| --- | --- |
| `python main.py` | 完整混合模式（BBC 轴 0 Token 机刷 + AI 选关/解编制限制） |
| `python main.py --no-ai` | 纯本地无 AI 模式（0 API 消耗，兼容锁 NPC 助战与自适应出卡） |
| `python main.py --dry-run` | 只识图并打印计划操作，不实际点击（适合调试） |
| `python main.py --max-quests 10` | 刷满 10 场自动停止 |
| `python main.py --tactical 恩奇都` | 预先拉取指定从者的 Mooncell 攻略，直接从 T1 启用高难 AI 战术接管 |
| `python main.py --usage` | 查看历史累计 Token 消耗与预估费用 |
| `python test_suite.py` | 运行全部 14 项离线单元测试（验证环境与模板完整） |

随时在黑框按 **`Ctrl+C`** 可安全停止。

---

## 常见问题（FAQ）

1. **双击 `.cmd` 提示找不到 Python 或缺少模块？**
   - 确认已执行 `pip install -r requirements.txt`；如果电脑装了多个 Python（如微软商店 stub + Anaconda），请在命令行设置 `set FGO_AI_PYTHON=你的python.exe完整路径` 后启动，或直接用 Anaconda Prompt 运行 `python bbc_supervisor.py`。
2. **日志和 AI 截图保存在哪里？**
   - 独立模式日志：`debug_logs/farmer_live.log`
   - BBC 协同模式日志：`debug_logs/supervisor_live.log`
   - 费用账单：`debug_logs/usage_history.jsonl`
   - 每次调用 AI 时的带坐标网格截图也会保存在 `debug_logs/` 中，方便排查误点原因。
3. **大概花多少钱？**
   - 战斗期间默认 `battle_ai_from_turn: 0`（0 Token）。以 `deepseek-flash` 为例，正常幕间选关/关弹窗每场仅需 1~3 次调用（约 **¥0.002 ~ ¥0.005 / 场**），¥2.00 预算大约够清 200+ 个幕间。
4. **怎么防止误刷普通自由关卡浪费体力？**
   - 程序内置两重保险：① 进入章节舞台后由 AI 严格区分「幕间物语」和「自由关卡」，无幕间立刻点左上角「前往幕间物语」返回；② 一旦检测到「连续出击」弹窗（幕间不会出现），自动点「关闭」立即退出。

---

## 免责声明与开源协议

- 本项目采用 [MIT License](LICENSE) 开源，仅供个人学习计算机视觉、自动化测试与多模态 Agent 交互研究使用。
- 请勿将本工具用于商业用途，使用本工具产生的一切游戏账号风险及 API 调用费用由使用者自行承担。
- 本项目为外部非侵入式脚本，不包含也不分发任何 BBChannel 闭源二进制文件或游戏受版权保护素材。
