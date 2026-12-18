# KataGomo · 浏览器五子棋

15 路五子棋，基于 KataGo 的 C++ 搜索核心，编译为 WebAssembly，神经网络前向走 WebGPU，前端为 Miuix 单页界面，通过 GitHub Pages 直接部署。规则链路覆盖页面、Worker、WASM Bridge 与 C++ 搜索；当前已接通自由规则、标准五子棋和有禁手（RENJU）。

## 在线地址

- 主页面：<https://nana-smy.github.io/KataGomo/wasm/b10gpu.html>
- 菜单修复验证页：<https://nana-smy.github.io/KataGomo/wasm/b10gpu-menu.html>
- 仓库：<https://github.com/nana-smy/KataGomo>
- 当前分支：`Gom2024`，Pages 根目录 `/docs`

## 当前状态

- 可以在浏览器里完整对弈：落子、悔棋、重做、棋谱、SGF 导入导出、胜率曲线、执子切换、规则选择。
- 引擎走 KataGo C++ MCTS + WASM，神经网络使用 `b10_freestyle15x` 五子棋权重，前向通过 WebGPU worker 执行。
- 页面选择 `freestyle / standard / renju` 后，Worker 会把规则 ID 传给 WASM Bridge，Bridge 映射为 C++ `Rules::BASICRULE_FREESTYLE / STANDARD / RENJU`，合法着法、终局判定和搜索使用同一套规则。
- 默认搜索线程为 **2**；设置里可选 `1 / 2 / 4`。
- 页面默认每步限时 12 秒；历史实测“我方落子 → AI 落子”端到端约 **9–12 秒**，`VISITS` 约 400–700，`深度` 仍为 **1 手**。
- 4 线程时搜索期间整机 CPU 约 30–46%，空闲约 2–5%；2 线程更低。
- 对 Gomocalc 的“一步平衡点”建议器跑过 10 局全胜，但这不是完整对弈 AI，不能当作棋力结论。

> 当前版本优先保证“能正常下完一局”和“CPU 不空转”，搜索深度和有效 visits 仍然偏低，棋力还不是最终目标。

## 功能

- 15×15 规则：自由规则（FREESTYLE）、标准五子棋（STANDARD）、有禁手（RENJU）
- Swap2 / Soosorv-8 开局协议入口已保留；协议状态机尚未接入，当前按自由规则对局
- 黑白双方信息、落子时钟、当前行棋方
- 智子式胜率曲线，点击曲线可跳转手数
- 棋谱列表、首步/前一步/后一步/末步、悔棋、重做
- 新局、AI 提示、自动对局参数
- 设置：每步限时、线程数、棋力预设、棋风、显示手数/坐标/禁手/棋钟/日志/分析
- SGF 载入、保存、复制
- 移动端适配；顶部菜单支持下拉，不被横向滚动容器裁切
- 远程控制桥：`kgCmd` / `kgState`，便于外部脚本驱动对局

## 技术结构

| 路径 | 作用 |
| --- | --- |
| `docs/wasm/b10gpu.html` | 五子棋主页面，Miuix UI、棋盘、胜率曲线、设置、桥接 |
| `docs/wasm/engine-worker-b10gomoku-v*.js` | 引擎 worker，装载 WASM、模型和 cfg |
| `docs/wasm/gpu-worker-b10gomoku-v*.js` | WebGPU 前向 worker |
| `docs/wasm/gpu-worker-b10-port-fix-gomoku-v2.js` | GPU 输入/输出缓冲布局常量 |
| `docs/wasm/dist/model.b10gomoku3.json` | 模型图描述 |
| `docs/wasm/dist/model.b10gomoku3.f16.bin.gz` | f16 权重 |
| `docs/wasm/dist/gtp-wasm-nn3.cfg` | 五子棋 GTP/WASM 配置，`numSearchThreads = 2` |
| `cpp/wasm_bridge.cpp` | WASM C API：初始化规则映射、落子、genmove、reset |
| `cpp/game/rules.{h,cpp}` | 基础规则枚举与规则解析；`FREESTYLE / STANDARD / RENJU` |
| `cpp/neuralnet/eigenbackend.cpp` | Eigen/WebGPU 后端与 `kg_webgpu_eval` 桥 |
| `cpp/search/` | KataGo MCTS 搜索、时间控制 |
| `.github/workflows/` | GitHub Actions 构建、Pages 发布、页面修复 |

## 本地运行

静态页面需要 HTTP 服务，不能直接 `file://` 打开：

```bash
cd docs
python3 -m http.server 8000
# 打开 http://localhost:8000/wasm/b10gpu.html
```

模型默认从 `docs/wasm/dist/` 和 `ghfast.top` 镜像加载；首次约 6MB，之后走浏览器缓存。

## 构建与部署

- `build-gpu.yml`：构建 WASM/WebGPU 版本；合并到 `Gom2024` 后发布到 `docs/wasm/dist/gpu/`
- `page-v*.yml`：发布页面版本
- `gomoku-bridge-fix.yml`：修正落子颜色与远程 reset
- `gomoku-cpu-fix.yml`：把搜索线程从 8 降到 2
- `gomoku-menu-fix.yml`：修复移动端顶部菜单被裁切
- `repo-cleanup.yml`：清理无关实验分支

Pages 源为 `Gom2024` 分支的 `/docs`。

## 远程桥协议

页面每 100ms 读取 `localStorage.kgCmd`，并把状态写回 `localStorage.kgState`。

```js
// 新局：AI 执黑，人类执白，每步 12 秒
localStorage.kgCmd = JSON.stringify({
  id: Date.now(), type: 'new', human: 2, ai: 1, seconds: 12
});

// 人类落子，并让 AI 应手
localStorage.kgCmd = JSON.stringify({
  id: Date.now(), type: 'move', x: 7, y: 7, ask: true
});
```

`kgState` 返回 `ready / thinking / gameOver / turn / ai / human / moves / last`。颜色由页面 `currentSide()` 决定，外部传入的 `c` 会被忽略，避免连续同色。

## 已知限制

- `深度` 仍为 1 手，`VISITS` 只有几百；GPU 前向没有换成有效深搜。
- MCTS 仍在 CPU；WebGPU 只接管神经网络前向，线程等待和树搜索会占 CPU。
- Swap2 / Soosorv-8 还只是入口：前三手、交换选择、再交换判定和开局库状态机尚未进入引擎。
- 现有权重主要来自自由规则训练；标准/有禁手下规则判定已经对齐，但规则专属棋力仍可能需要后续训练或微调。
- 旧标签页如果还开着 `?auto=1`，会再起一套搜索线程，导致 CPU 叠加。
- Gomocalc 的“一步平衡点”不是完整对弈引擎，10:0 只代表赢了这个单步建议器。
- GitHub Pages 对 HTML 有缓存；更新后如果样式仍旧，强制刷新或使用带新 query 的地址。

## 上游与许可

搜索核心、神经网络格式和大量基础设施来自 [KataGo](https://github.com/lightvector/KataGo)。本仓库的五子棋改造、WASM/WebGPU 桥和页面代码按仓库 `LICENSE` 使用；第三方库遵循各自许可证。
