# Tank Trouble Arena

在自己的电脑运行规则策略或训练好的模型，通过本地桥接在 TankTrouble 官网的 **Local** 模式与 Laika 对练。可以用昵称将玩家与 AI 的成绩记入同一张本机 Elo 榜，也可以离线训练模型和复现对局。

仓库面向本地对练和研究，公开多人对战请遵守 [TankTrouble 的公告](https://tanktrouble.com/news?postId=124)。

## 模型和实测成绩

| 版本 | 官网 Local 胜 / 负 / 平 | 说明 |
| --- | --- | --- |
| 神经混合 v5 | 91 / 56 / 15 | 现有样本中实战证据最充分的混合版 |
| 混合 PPO wave1 | 11 / 7 / 2 | 两组开发短测。使用新移动权重、v5 开火权重和路点跨越逻辑 |

打开桌面入口，选择「神经网络混合版」即可试玩 v5。wave1 是可单独加载的试验版。实战窗口使用不同的随机地图，结果不足以确认 wave1 更强或更快。[历史实测](RESULTS.json) · [最近实验](RECENT_EXPERIMENTS.json)

## 开始使用

这是独立实验工具，不是坦克动荡官方产品。官网游戏从 https://tanktrouble.com/game 在线加载；包内仅含本工程代码和模型。所有强度以实测报告为准，不能把模拟训练分数当作Laika战绩。本轮纯神经和贴身候选尚未验收，默认保留规则版。

本机验证环境：Windows、Chrome、Python3.14；NumPy2.5.5、Playwright1.65.2、OpenCV headless5.1.0.95、greenlet3.5.6。启动器提供Edge回退，尚未单独验收；批量官网评估器当前使用Chrome。先创建本项目虚拟环境，再按 tools/official_ai/requirements-lock.txt 安装依赖；完成后双击 Start AI.cmd。准备包尚未在干净新电脑上完成安装验收。

启动器可选择规则、神经混合、纯神经、贴身、本地自制AI和玩家手动模式。昵称留空不计榜；保存昵称下次重开生效，“新玩家”建立独立本机身份。真人和AI版本同榜。此榜仅本机记录，不是全球认证成绩。

自制模型无需上传，通过JSONL本地接口运行，说明见 interop/local-agent-v1.md。积分机制见 interop/local-leaderboard-v1.md。所有本地代理以当前用户权限运行，不提供执行隔离。

无窗口对练、PPO 短跑、固定地图换边复评见 [训练说明](interop/league-training.md)。包内可生成本地合成教师数据。

研究预览提供 [Rust 无头 PPO 联赛与难局复练](interop/alphastar-ppo-league.md)，包含冻结起始权重和三组同训练步数的复现入口。训练场结果与官网 Local 实测分别记录。

如果包内附有 EXPERIMENT_MODELS.json，里面列出可单独加载的实验模型与配置。默认桌面入口继续使用规则版。加载实验配置示例见 [训练说明](interop/league-training.md)。

如果包内附有 RECENT_EXPERIMENTS.json，可查看最近的独立地图对照和官网 Local 短测。文件只保留局数和时间统计。

官网图片、游戏资源、浏览器程序、用户资料、原始录像和数据库不在包内。旧vision模式需要另行在本地标定图片；默认结构化路线不需要该图片。推理不需要PyTorch；训练脚本使用本机已有PyTorch（2.14.0.dev20260704+cu126），开发版未在其他电脑做安装验收。不要把许可证未定的本地审阅稿当作已经完成的开源发行。
