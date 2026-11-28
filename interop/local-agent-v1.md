# 本地自制 AI 接口 v1

模型留在本机，不必上传。规则、神经网络、Rust/C++程序均可通过标准输入输出参赛。此接口先服务现有官网本地模式；没有全球服务或官方原生排行榜。

桌面原快捷方式下拉选择“本地自制AI”，默认运行参考NumPy纯神经模型。自定义命令放在 configs/local-agent.json，也可运行：

```powershell
python -B tools/official_ai/launcher.py --policy external --agent-config configs/local-agent.json
python -B tools/official_ai/evaluate_strong.py --variant external --seconds 120 --controller-config configs/local-agent.json --report-root reports/my-agent-test
```

配置中的 command 是参数数组，不经过shell；首项 `$PYTHON` 由启动器替换为当前Python解释器。外部模型运行于用户权限下，接口没有提供执行隔离。请明确选择自己的程序；不会扫描电脑或自动执行发现的模型。

默认每次推理150毫秒预算，输入拥有者异步观察，不等待模型。超过250毫秒的动作不进入键盘；超时或非法回复停止输入、保存记录。模型应在hello握手前完成加载，启动预算最多10秒且受本轮绝对截止限制。每轮动作建议间隔约50毫秒，转向脉冲30毫秒。普通炮弹连续请求fire会由输入层执行按下/松开/按下。

## JSONL 协议

stdout每行只输出一个UTF-8 JSON对象，日志写stderr。请求最大1MiB、回复最大64KiB（含换行）；禁止NaN与Infinity。主机先发：

```json
{"protocol":"tta-agent-v1","type":"hello"}
```

代理回复：

```json
{"protocol":"tta-agent-v1","type":"hello","name":"MyTank","version":"1","model_sha256":"可选声明"}
```

之后主机发送当前可观察状态，不包含Laika策略内部状态或未来预测：

```json
{"protocol":"tta-agent-v1","type":"observation","seq":1,"round_id":"当前回合ID","budget_ms":150,"snapshot":{}}
```

实际snapshot字段与现有 observations.jsonl 中一致：own_id、tanks、walls、projectiles、武器、分数与当前时间。模型只需返回：

```json
{"protocol":"tta-agent-v1","type":"action","seq":1,"round_id":"当前回合ID","action":{"move":1,"turn":0,"fire":false}}
```

move、turn必须是整数-1/0/1，fire必须是布尔值。seq和非空round_id必须与请求一致；换局、观测失效与过期回复不会复用。接口默认不叠加规则战术或物理动作筛选，自制AI自行决定策略。

参考程序：tools/agents/numpy_agent.py。它读取便携NPZ并使用纯神经策略，支持传统11输出和新联合18动作学生。当前纯神经权重仍是实验候选，不承诺已强于Laika。代理声明的名称、版本和模型哈希保留为“声明”，不作为全球认证；本机榜已将玩家与AI放在一起，全球服务尚未部署。

带学习迷宫依赖的纯神经权重需要在参考程序参数中添加 `--maze-route`，后接配套权重路径。参考程序会核对配套文件在模型中记录的 SHA-256。

对战目录保存实际输入、代理配置身份和控制来源。自行编写配置可能包含本机路径或私有参数；公开项目只打包参考配置，不打包个人配置和浏览器资料。
# 现场时限与记录

官网异步通道的 timeout_ms 范围为1–200毫秒（默认150），动作自观测请求起250毫秒过期。超尺寸单帧观测会拒绝该帧并允许下一帧恢复；超时或非法回复终止代理。记录实际采用的seq、局号、耗时、缓存复用和过期丢弃。整局没有实际采用任何合法动作的对局不加入本机积分榜。

2026-11-22官网60秒接线验证：686个带身份的动作请求实际采用，无超时或非法回复；该场使用弱BC参考模型，0胜4负不构成强度验收。手动/侧栏另有自动化官网接线检查，不登记为真人成绩。入口按所选variant执行对应控制器，省略--reflex也不会将纯神经或自制AI替换为规则版。

