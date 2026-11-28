# 无窗口训练和复评

这套训练使用工程内的普通炮弹近似场地。在同一批无窗口对战中，可以混合简化代理、现用规则搜索、冻结神经网络、自己的历史权重。规则搜索默认按固定间隔决策，并限制同时参与的场地数。模型按对手在最近训练中的结果调整抽样，保留固定对手和一部分历史对手。

混合版的分头权重继续输出移动与开火。纯神经训练还可以加载 18 动作联合权重，每步直接输出移动和开火组合。版本若声明学习迷宫寻路依赖，需要用 `--maze-route` 提供 SHA-256 对应的权重。

## 在分发包内跑通短跑

使用 Windows PowerShell，在已经安装 NumPy 和可用 PyTorch 的项目环境里执行。给命令指定带时区的截止时间。下例的标签完全从本地简化规则生成。

```powershell
python -B tools/generate_headless_teacher.py --out experiments/local-teacher.npz --seconds 15
$leagueLimit = (Get-Date).AddMinutes(20).ToString('o')
$leagueModel = (Get-Content -Raw configs/neural-ai.json | ConvertFrom-Json).model
$leaguePure = (Get-Content -Raw configs/neural-ai.json | ConvertFrom-Json).pure_model
python -B tools/train_league_neural.py --initial $leagueModel --data experiments/local-teacher.npz --opponent $leaguePure --rule-lanes 2 --rule-period 6 --batch 16 --seconds 100 --out experiments/local-ppo.npz --deadline $leagueLimit
```

查看 `experiments/local-ppo.json` 的更新数、对手身份、结算和超时，以及 `smoke_evidence.passed`。短跑用于验证训练流程。这里的训练表没有官网莱卡成绩。

`--reward-version decisive-v2` 调高早胜的奖励，给超时和自伤扣分，并对己方真实命中给分。`--rule-imitation-weight 0.2` 可以额外学习规则对手在获胜局中的移动和开火决策，需要启用至少一个 `--rule-lanes` 场地。

用 `--opponent-hybrid <混合权重> --hybrid-lanes 1` 加入一条冻结的混合对手场地。该对手先跑规则搜索，再在离线物理预测允许的动作中参考神经网络选择移动，开火由规则和离线预测决定。复评时，`--actor-hybrid` 对主模型启用这条路线。要让对手使用同一条路线，可用 `--opponent hybrid:<混合权重>`。

## 冻结模型并评估

```powershell
python -B tools/evaluate_league_neural.py --actor experiments/local-ppo.npz --opponent tactical-rule --opponent $leaguePure --opponent proxy-evader --training-layouts experiments/local-ppo.layouts.json --seed 81041 --pairs 12 --max-sim-seconds 40 --out experiments/local-ppo-evaluation.json --deadline $leagueLimit
```

每个地图和起始位置跑两局，训练者和对手交换座位。单独保留胜负、两车同时结束、超过时限和未完成局。每分钟胜局包含未结算场次的已用时间。用不同种子的完整对照做最终验证，选权重时只使用开发对照。正式官网实测需运行官网 Local 裁判入口。

评估时加 `--replay-dir experiments/local-replay` 可保存第一局的逐帧动作和可双击打开的 `replay.html`。导出前会在同一地图和出生点重跑动作并核对每步状态。

发布审阅包可带自选的实验权重。包内 `EXPERIMENT_MODELS.json` 给出版本及其配置路径。以下命令读取首个配置，在官网本地模式打开可见窗口。

```powershell
$leagueTrial = (Get-Content -Raw EXPERIMENT_MODELS.json | ConvertFrom-Json).models[0]
python -B tools/official_ai/evaluate_strong.py --variant $leagueTrial.variant --controller-config $leagueTrial.controller_config --visible --seconds 120
```
