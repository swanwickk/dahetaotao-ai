# dahetaotao-ai

> **轻量级六角格兵棋神经网络 AI 架构、自博弈训练框架、特征协议与预训练权重开源仓库**  
> *Lightweight 97k-Parameter Unit-Graph Self-Attention Neural Network, Real-Rule 3-Ply Lookahead & Self-Play RL Framework for Hex-and-Counter Wargames*

---

## 版权与开源范围声明

本仓库仅公开作者原创的 **神经网络架构代码、抽象环境接口、特征协议文档、真实规则三步前瞻算法、自博弈训练框架、O(1) 寻路预索引模板、预训练纯数学权重（97,419 参数）与技术总结文章**。

为充分尊重桌面兵棋原作品版权，本仓库 **完全不包含** 任何商业桌游或《大河滔滔》本体的以下内容：
- 不包含任何可游玩的游戏客户端、网页界面或美术底图；
- 不包含地图地形/河流/公路/铁路坐标数据；
- 不包含历史部队算子表（战力、移动力、初设与增援数据）；
- 不包含战斗结果表（CRT）及完整游戏规则裁决引擎；
- 不包含任何真实对局轨迹数据。

---

## 核心技术亮点

![轻量级神经网络模型（97,419 参数）与真实规则三步前瞻架构](./docs/images/fig2_nn_architecture.png)

- **97,419 参数轻量级单位图自注意力网络**（`src/model/graphValuePolicyNet.ts`）：以活跃单位为图节点（20 维/单位），经 4 头带 10 桶空间/阵营关系偏置的图自注意力与 4 头池化输出 192 维动态拓扑上下文，接入共享价值头（`320 → 192 → 96 → 1 + 128 Skip`）与红/蓝完全解耦的独立策略头（各 `32 → 96 → 1`）。纯 TypeScript 零第三方运行依赖，附完整解析反向传播。
- **V4.5 公路长驱真寻路前瞻与残乱单位段间逃生检测**（`src/search/realRuleLookahead.ts`）：在保持 1-Ply 风险梯度纯净零失真的前提下，将 Ply-2 敌军候选扫描半径对具备公路/铁路高速机动的敌军由 `move + 2` 拓宽至 `move + 4`（仍由真实合法寻路 `getReachableHexes` 严格过滤，杜绝直线距离误报），并为首动阶段已受损/混乱的高 VP 单位开启 Ply-2.5/Ply-3 紧后次动逃生空间前瞻；40 种子全量 H2H 实证在 V4.4 之上**再获 `+0.20 VP/局` 净提升（红方胜率 `25% → 30%`、不败率 `50% → 63%`、阵亡再降 `1.73 → 1.57`，蓝方 `0.00` 零回退）**。
- **V4.4 防孤军穿插三面口袋门控与精确风险评估升级**（`src/search/combinatorialCombat.ts`）：基于人机实战复盘定位并修复 5 项通用结构性风险评估缺陷——① 100% 双方对称的“三面重兵口袋”门控（`isThreeSidedEnemyPocket`：除进攻目标外同时紧邻 `≥2` 个外部敌格且外部战力 `≥ 3×` 自身战力时阻断孤军深入，正常正面交锋零损耗）；② 精确 `imminentHardWrap` 合围预判（消除宽敞 `5/6` 安全格误报）；③ 掩护受损友军时的精确边际堆叠风险 `ΔRisk = max(0, Risk(F∪{u}) - Risk(F))`；④ 分级濒危脱险排序（`DG+DMG` / 边墙 / 0 退路优先脱身，防止队友先堵死唯一退路）；⑤ 几何边界距离平滑护栏。40 种子（120 局）双向 H2H 实证在 V4.3 之上**再度双边净胜 `+0.90 VP/局`（红方 `+0.28`、不败率 `50% → 63%`、阵亡直降 `-17%`、手工初设 `MAN(10)` 冲至 `+1.70` / `80%` 胜率；蓝方 `+0.62`）**。
- **V4.3 多目标联合战斗分配与遇险优先动态协同排序**（`src/search/combinatorialCombat.ts`）：以精确 Branch-and-Bound 取代单场贪心选战，在多战线共享攻方约束下联合最大化整阶段期望收益并先手触发火力打击协同；40 种子双边交叉 H2H 实证在 V4.2 之上净胜 **`+1.20 VP/局`**。
- **红/蓝独立双脑 + 零均值 3-Ply 搜索值蒸馏 + 手工初设混训（`g14 · v4.4 · Dual-Brain`，32,800 局）**（`weights/pretrained_97k_int16.ts`、`training/selfPlayTrainer.ts`）：在非对称兵棋中彻底消除共享价值头的双边漂移拉扯，为红方（`g14`，Elo `2011`）与蓝方（`g12`，Elo `1954`）分别配备 97,419 参数专精权重（Int16 量化总误差 `< 5 × 10⁻⁵`，推理零额外开销）。通过在同分布自博弈中注入 **零均值对齐 3-Ply 搜索值蒸馏**（`distillWeight=0.25`，完全消除系统均值漂移，将 3-Ply 反扑/边界陷阱辨识直接蒸馏进 1-Ply 图注意力网络）与 **25% 线程无关手工初设混训**，`g14` 红方大脑在 150 局独立对局（Arena + `ALL50` + 未见种子）上相对 `g13` 再涨 **`+0.58 VP/局`**（跨双代蓝方冠军 190 局净胜 **`+0.47 VP/局`**，30 局手工初设专项暴涨 **`+1.17 VP/局`**），叠加 V4.2/V4.3/V4.4 引擎累计较 `g12 · v4.1` 单脑基线双向提升约 **`+3.45 VP/局`**；同时经 370 局跨人口支付矩阵审核拦截了蓝方专杀过拟合体，锁定全对手纳什通吃型 `g12` 蓝方冠军脑。
- **基于真实规则的三步前瞻与终局精确边界（V4.2）**（`src/search/realRuleLookahead.ts`）：摒弃脱离地形与控制区的直线近似估算，直接调用抽象环境的真实合法寻路接口完成敌军反扑推演（Ply-2）、战后零退路合围检测（Ply-2.5）与遭袭混乱后的下回合安全腹地脱险空间评估（Ply-3）；并在最终回合（`turn >= maxTurn` / `noEnemyTurnLeft`）严格关闭虚拟下回合反击/逃生幻想，双边交叉对比 V4.1 净胜 `+0.30 VP/局`。
- **图论 BFS 链式合围补位**（`src/search/chainEncirclement.ts`）：通过最短链式滑步规划消除叠放冗余、闭合六角格物理合围环。
- **O(1) 棋盘占用/控制区哈希预索引与邻格缓存**（`src/pathfinding/fastHexIndex.ts`）：显著降低寻路与 ZOC 判定开销，使三步前瞻与并发自博弈吞吐提升 3.5×–5×。
- **无偏双头自博弈训练与双边擂台门控**（`training/selfPlayTrainer.ts`、`training/bilateralArena.ts`）：严格隔离价值头无偏同分布训练（`TD(λ)`, `γ=0.997` + 零均值 3-Ply 搜索值蒸馏）与分阵营策略头优势加权回归（AWR + 过滤原地不动 + 对称精英池 + 仅开局前两回合专家引导），并以轮换种子红蓝换边擂台与跨人口支付矩阵自动拦截退化与专杀过拟合。
- **Int16 Base64 极简量化**（`src/model/weightCodec.ts`、`weights/pretrained_97k_int16.ts`）：将 97,419 个浮点参数压缩至约 260 KB，最大绝对量化误差 `4.27 × 10⁻⁵`，适合纯前端浏览器离线部署。

---

## 目录结构

```text
dahetaotao-ai/
├── README.md
├── LICENSE
├── docs/
│   ├── article.md                   # 技术长文《以〈大河滔滔〉为例，使用神经网络训练兵棋 AI 初探》
│   ├── FEATURE_SPEC.md              # 128 维全局 / 20 维单位 / 32 维候选落点完整特征协议
│   └── images/                      # 文章高清架构图、训练演进曲线、前瞻对照图与基准表
├── src/
│   ├── env/
│   │   ├── wargameEnv.ts            # 抽象六角格兵棋环境接口（完全解耦具体游戏）
│   │   └── scenarioMeta.example.ts  # 虚构占位剧本配置示例
│   ├── model/
│   │   ├── graphValuePolicyNet.ts   # 97,419 参数单位图自注意力 + 双头网络（前向 + 精确反向传播）
│   │   ├── featureExtractor.ts      # 基于抽象环境的 20 维单位特征与 32 维候选策略特征提取
│   │   └── weightCodec.ts           # Float64 ↔ Int16 Base64 量化编解码
│   ├── search/
│   │   ├── realRuleLookahead.ts     # 基于真实寻路的三步前瞻搜索框架
│   │   └── chainEncirclement.ts     # BFS 六角格链式轮转合围算法
│   └── pathfinding/
│       └── fastHexIndex.ts          # O(1) 棋盘占用/ZOC 预索引与高速 Dijkstra 模板
├── training/
│   ├── selfPlayTrainer.ts           # 无偏价值头 TD(λ) + 分阵营 AWR + 对称精英池更新器
│   └── bilateralArena.ts            # 轮换随机种子红蓝换边擂台与退化回滚守门器
├── weights/
│   └── pretrained_97k_int16.ts      # 97,419 参数 Int16 量化预训练权重（纯数学矩阵）
└── tests/
    └── model.test.ts                # 权重解码、前向推理、数值梯度校验、三步前瞻与训练器自检
```

---

## 快速验证与接入指引

### 1. 运行类型检查与算法自检测试

```bash
npm install
npm run typecheck
npm test
```

测试套件使用合成随机状态与极简测试桩自动验证：
- 预训练 97,419 参数 Int16 权重解码与量化精度（`< 5e-5`）；
- 价值头与红/蓝策略头前向推理与有限差分**数值梯度一致性校验**；
- `planRingChainRotation` 链式合围闭环与 `FastBoardIndex` O(1) 寻路一致性；
- `searchBestMove3Ply` 识别边界受困与开阔腹地脱险的能力；
- `hybridDualHeadUpdate` 与 `evaluateBilateralArenaGate` 训练及门控逻辑。

### 2. 接入你自己的兵棋引擎

1. 实现 `src/env/wargameEnv.ts` 中定义的 `WargameEnv<TState>` 接口，提供你自己的地图拓扑、合法寻路与状态推演；
2. 参照 `docs/FEATURE_SPEC.md` 填充 128 维全局特征（或按自身兵棋调整维度），复用 `src/model/featureExtractor.ts` 提取单位图与候选落点特征；
3. 调用 `training/selfPlayTrainer.ts` 与 `training/bilateralArena.ts` 开展并发自博弈训练，并使用 `src/model/weightCodec.ts` 将训练成果量化导出至前端或桌面端。

---

## 延伸阅读

- 技术长文：[docs/article.md](./docs/article.md)
- 特征协议规范：[docs/FEATURE_SPEC.md](./docs/FEATURE_SPEC.md)
