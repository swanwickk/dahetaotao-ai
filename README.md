# dahetaotao-ai

> **轻量级六角格兵棋神经网络 AI 架构（v9.0 173k×2 红蓝双脑）、对称多兵团联合规划器、自博弈训练框架与预训练纯数学权重开源仓库**  
> *Lightweight 173k×2 Dual-Brain HexConv + Entity Transformer, Dual-Head Hazard Risk Control, Symmetric Multi-Unit Joint Phase Planner & Self-Play RL Framework for Hex-and-Counter Wargames*

---

## 版权与开源范围声明

本仓库仅公开作者原创的 **神经网络架构代码、抽象环境接口、特征协议文档、多兵团联合规划与真实规则前瞻算法、自博弈训练框架、O(1) 寻路预索引模板、预训练纯数学权重与技术总结文章**。

为充分尊重桌面兵棋原作品版权，本仓库 **完全不包含** 任何商业桌游或《大河滔滔》本体的以下内容：
- 不包含任何可游玩的游戏客户端、网页界面或美术底图；
- 不包含地图地形/河流/公路/铁路坐标数据；
- 不包含历史部队算子表（战力、移动力、初设与增援数据）；
- 不包含战斗结果表（CRT）及完整游戏规则裁决引擎；
- 不包含任何真实对局轨迹数据。

---

## 最新里程碑：v9.0 红蓝独立双脑 + 全图空间卷积 + 对称多兵团联合规划

![从 97K 单脑到 173K×2 红蓝双脑联合规划架构演进](./docs/images/art2_fig1_arch.png)

- **173,358 × 2 参数红蓝物理独立双脑（`src/model/hexConvTransformerV9.ts`、`weights/pretrained_173k_v9_dual_int16.ts`）**：在上一代 `97,419` 参数单位图自注意力主干之上，叠加 **4-Hop 抽象六角格空间卷积（22→16→16→24→24→24）**、**2 层 Pre-LN 单位图 Transformer（28→48，4 头 QKV + FFN 96）** 以及 **起止格空间与动作上下文联合条件化策略头**；红蓝双脑参数完全物理独立（`g36` RED + `g31` BLUE，累计 120k+ 局演进，Int16 量化最大误差 `8.06 × 10⁻⁵`），彻底根治非对称共享价值头漂移。
- **双头险境预警机制（Dual-Head Hazard，`combineDualHeadScore`）**：在终局净得分估值头之外增设独立战损风险预测头，在搜索评估中按阈值平滑施加风险扣减（初设期清零、首回合轻权、中后期全权），大幅压降强随机 CRT 下的尾部崩盘惨败。
- **100% 对称多兵团联合规划器（`src/search/jointPhasePlanner.ts`）**：取代逐算子序贯贪心移动——每阶段同时构建多组差异化全军方案（主力神经、残兵急救、焦点合围、领先期开阔腹地防口袋），统一评估整阶段战果与对手反扑最坏态势，并对高风险前 3 名单位执行 1 轮归因坐标微调（Credit-Assignment Coordinate Ascent），辅以防死锁让位与濒危优先撤离执行顺序。
- **40 局全手动初设总验收实测（9/14 硬指标达标，详见 [进阶续篇](./docs/article_v9_sequel.md)）**：
  - 同水平全手动对弈 **65% 不败（26/40，其中 20 局 `≥ +1`）**，惨败（`≤ -4`）仅 **2/40 局**；
  - 红方场均纵队战损由 `1.74` 近乎腰斩至 **`0.90` 支/局**，孤军冒进阵亡 `0.60`、漏杀 `0.07`、原地停滞率 `9.2%` 全部达标；
  - 执红对两档前代强蓝方分别取得 **`+0.42` / `+0.65` VP/局** 净胜；蓝方侧 40 局全手动强压均分 **`-4.83`（21/40 大胜）**；
  - 前后端推理数值误差 `< 10⁻⁶`，双脑 34.6 万参数量化后可直接打包进纯前端 1.30 MB 离线单文件运行。

![40 局全手动初设总验收 9/14 进展明细](./docs/images/art2_fig2_metrics.png)

---

## 核心技术沉淀（v4.x → v9.0 完整模块）

- **v9.0 全图空间卷积 + 2 层单位 Transformer + 双头险境网络**（`src/model/hexConvTransformerV9.ts`）：接受任意抽象 `AbstractHexTopology`，零第三方依赖、零堆分配前向推理，向下兼容 v4.5 `97,419` 参数权重。
- **v9.0 对称多兵团联合规划器**（`src/search/jointPhasePlanner.ts`）：基于 `WargameEnv<TState>` 的全军多方案生成、整阶段反扑评估、归因坐标微调与防死锁执行调度。
- **v4.5 97,419 参数单位图自注意力基线与完整解析反向传播**（`src/model/graphValuePolicyNet.ts`）：保留轻量级版本与全套有限差分可验证解析梯度，便于教学与小算力复现。
- **v4.2–v4.5 真实规则三步前瞻、多目标组合战斗分配与防口袋门控**（`src/search/realRuleLookahead.ts`、`src/search/combinatorialCombat.ts`、`src/search/chainEncirclement.ts`）：包含真实寻路公路长驱反扑、Branch-and-Bound 多目标联合选战、三面口袋门控与 BFS 链式合围补位。
- **O(1) 棋盘占用/控制区哈希预索引**（`src/pathfinding/fastHexIndex.ts`）：静态邻接表缓存与单次预索引，显著提升寻路与 ZOC 判定速度。
- **无偏双头自博弈训练与双边擂台门控**（`training/selfPlayTrainer.ts`、`training/bilateralArena.ts`）：严格区分价值头无偏同分布训练与策略头优势加权回归（AWR），并配备轮换未见种子双边擂台守门。

---

## 目录结构

```text
dahetaotao-ai/
├── README.md
├── LICENSE
├── docs/
│   ├── article.md                        # 第一期技术长文《初探》（97k 单脑 + 3-Ply 前瞻）
│   ├── article_v9_sequel.md              # 第二期进阶续篇（173k×2 双脑 + 多兵团联合规划 + 40 局全手动验收）
│   ├── FEATURE_SPEC.md                   # 128 维全局 / 20 维单位 / 32 维候选落点完整特征协议
│   └── images/                           # 架构演进图、40 局验收明细、消融对照图与基准表
├── src/
│   ├── env/
│   │   ├── wargameEnv.ts                 # 抽象六角格兵棋环境接口（完全解耦具体游戏）
│   │   └── scenarioMeta.example.ts       # 虚构占位剧本配置示例
│   ├── model/
│   │   ├── hexConvTransformerV9.ts       # v9.0 173,358 参数 4-Hop HexConv + 2 层 Transformer + 双头险境网络
│   │   ├── graphValuePolicyNet.ts        # v4.5 97,419 参数单位图自注意力 + 完整解析反向传播
│   │   ├── featureExtractor.ts           # 基于抽象环境的 20 维单位特征与 32 维候选策略特征提取
│   │   └── weightCodec.ts                # Float64 ↔ Int16 Base64 量化编解码
│   ├── search/
│   │   ├── jointPhasePlanner.ts          # v9.0 100% 对称多兵团联合规划与归因坐标微调
│   │   ├── realRuleLookahead.ts          # 基于真实寻路的三步前瞻搜索框架
│   │   ├── combinatorialCombat.ts        # 多目标组合战斗分配、三面口袋门控与濒危排序
│   │   └── chainEncirclement.ts          # BFS 六角格链式轮转合围算法
│   └── pathfinding/
│       └── fastHexIndex.ts               # O(1) 棋盘占用/ZOC 预索引与高速 Dijkstra 模板
├── training/
│   ├── selfPlayTrainer.ts                # 无偏价值头 TD(λ) + 分阵营 AWR + 对称精英池更新器
│   └── bilateralArena.ts                 # 轮换随机种子红蓝换边擂台与退化回滚守门器
├── weights/
│   ├── pretrained_173k_v9_dual_int16.ts  # v9.0 173,358 × 2 参数红蓝独立双脑 Int16 预训练纯数学权重
│   └── pretrained_97k_int16.ts           # v4.5 97,419 × 2 参数轻量级 Int16 预训练纯数学权重
└── tests/
    └── model.test.ts                     # v4.5 与 v9.0 权重解码、前向推理、梯度校验、联合规划与前瞻自检
```

---

## 快速验证与接入指引

### 1. 运行类型检查与算法自检测试

```bash
npm install
npm run typecheck
npm test
```

测试套件使用合成抽象图与极简测试桩自动验证：
- **v9.0 双脑 173,358 × 2 参数** Int16 权重解码、抽象六角格拓扑 4-Hop HexConv + 2 层 Entity Transformer 双头前向推理、空间条件化策略头与双头险境阈值评分；
- **v9.0 对称多兵团联合规划器**（`planJointPhaseSymmetric` 与 `selectNextJointPlanMove`）的濒危优先撤离与防死锁让位调度；
- v4.5 `97,419` 参数权重解码、有限差分**数值梯度一致性校验**、链式合围、O(1) 寻路、三步前瞻、多目标组合选战与双边擂台门控。

### 2. 接入你自己的兵棋引擎

1. 实现 `src/env/wargameEnv.ts` 中的 `WargameEnv<TState>` 接口，并提供你自己的抽象 `AbstractHexTopology`；
2. 参照 `docs/FEATURE_SPEC.md` 填充全局特征、单位特征与 22 通道单格空间特征；
3. 调用 `src/model/hexConvTransformerV9.ts` 与 `src/search/jointPhasePlanner.ts` 即可在纯前端或 Node.js 环境直接运行 v9.0 双脑联合规划推理。

---

## 延伸阅读

- 第一期技术长文（初探）：[docs/article.md](./docs/article.md)
- 第二期技术长文（v9.0 双脑与联合规划进阶续篇）：[docs/article_v9_sequel.md](./docs/article_v9_sequel.md)
- 特征协议规范：[docs/FEATURE_SPEC.md](./docs/FEATURE_SPEC.md)
