# PPO 联赛与难局复练

这套研究流程在 Rust 加速的本地普通炮弹场地运行。训练中的 18 个移动与开火动作全部由网络选择。已有的冻结炮弹威胁预测器给网络提供观测。随机生成的地图用于训练，换边对照使用独立地图。

| 训练组 | 对手抽样与难局 |
| --- | --- |
| `fixed` | 固定对手名单，在可用席位中等概率抽样 |
| `league` | 根据各对手最近 64 个已结算结果，增加打不好的对手的抽样概率，同时保留均匀抽样和历史模型 |
| `hard` | 联赛训练加难局复练。从自身中弹、反弹自伤或拖到超时之前的真实游戏状态重新开局 |

各组共享 v5、Killfield Hybrid、Killfield Planner、贴身规则对手、两个简化对手和冻结初始模型。更新的对手模型每 40 次 PPO 批次保存一次。难局缓冲按对手与事件分类，同一对手有相应难局时，每次换局有 25% 概率从缓冲抽取。状态包含双方位置、炮弹和开火锁存。接近超时的场景保留炮弹和导航状态的相对时间，并给出至少 12 秒应对时间。对手控制器会重新初始化。复练期间由当前网络现场收集新数据，PPO 使用本轮采样的动作和概率。

## 运行三组对照

需要 Windows、Python、NumPy 和 Rust。先构建本项目的 Rust 场地，再按 [对手适配说明](killfield-opponents.md) 下载并核验上游版本。发布分支不附上游文件或官方游戏资源。

```powershell
python -B -m tools.build_native_arena
python -B tools/fetch_killfield.py
python -B -m unittest discover -s tests -p test_curriculum_replay.py -v
$end = (Get-Date).AddHours(9).ToString('o')
python -B -m tools.plan_curriculum --initial models/research/initial-a.npz --initial-layouts models/research/initial-a.layouts.json --route models/research/maze-route.npz --profile configs/experiments/standard-shell-layouts.json --v5 models/neural/review-neural-e971334ee0a7.npz --output-dir experiments/research-league --plan experiments/research-league/plan.json --deadline $end
python -B -m tools.run_league_campaign --plan experiments/research-league/plan.json --journal experiments/research-league/campaign.json
```

三组从同一权重出发，使用相同的种子、场地数、学习率、PPO 更新数和训练样本数。墙钟耗时另行报告，因为对手预测的计算量不同。中断或少做更新的组会标为不完整。默认每组 200 次 PPO 批次，即 153,600 场地步、1,800 次梯度更新。开发对照在每个对手上按相同地图和出生点交换位置，按得分与取胜效率选出继续训练的路线。后续两段从选中权重开始，分别用不同的地图种子，重新初始化 PPO 优化器。最后用另一批未参与选模的起点复评，记录胜负、双亡、超时、取胜耗时、自伤和配对得分区间。

训练中短暂的内存不足会暂停采样至多 120 秒，保留当前优化器、训练对手和场地状态。若资源持续不可用，训练保存当前权重并释放运行锁。调度器归档中断产物，再从该阶段规定的起始权重和种子重试，最多三次。等预算评测只接受更新数、实际用于优化的场地步和梯度更新数全部达标的模型。接力任务等待前一队列结束并确认交接阶段完成。

模拟场尚未覆盖官网的所有道具与贴身碰撞。官网 Laika 的成绩需要单独复测。该训练借鉴 [AlphaStar 对手联赛](https://doi.org/10.1038/s41586-019-1724-z) 和 [优先重复关卡](https://proceedings.mlr.press/v139/jiang21b.html) 的思路。默认桌面模式和官网历史成绩仍见项目主页。
