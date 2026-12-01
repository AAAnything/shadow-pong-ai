# 影子乒乓 Shadow Pong

挥动手臂，让屏幕中的影子角色回击乒乓球。

这是《智能计算系统》课程设计的初版工程。摄像头提供人体关节位置，动作映射模块驱动二维角色，球拍随角色手部移动。项目围绕单帧网络、时序网络和损失函数开展对照实验。

角色使用实心上半身轮廓，右臂跟随姿态输入，左臂和躯干保持固定姿势。摄像头输入只使用右肩、右肘、右腕，头部和躯干采用固定角色几何绘制。

## 当前进度

- 已实现单人对墙回球、计分、暂停、重新发球和鼠标试玩。
- 已接入姿态模型，支持关键点置信度检查和跟踪丢失时暂停。
- 已实现 MLP、GRU 的合成数据训练、权重保存、加载和离线评测。
- 已验证游戏窗口启动、模型推理、姿态模型空图推理及核心自动化测试。
- 待完成真人摄像头试玩、真实动作数据采集、延迟测量和回球效果对比。

## 快速试玩

需要 Windows、Python 和能够显示桌面窗口的环境。本机已用 Python 3.13、PyTorch 2.11 和 OpenCV 5.1 验证初版。

在仓库根目录打开 PowerShell，首次运行

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m shadow_pong.game
```

环境准备完成后，双击 scripts/play.cmd 即可启动。

移动鼠标控制球拍，将来球打向左侧墙壁，反弹回来后继续接球。每回击一次得一分，漏球后分数清零并重新发球。

| 操作 | 作用 |
| --- | --- |
| 移动鼠标 | 控制角色手部和球拍 |
| 空格 | 暂停或继续 |
| R | 重新开始 |
| + / - | 提高或降低摄像头动作灵敏度 |
| Esc | 退出 |

## 摄像头控制

首次安装额外依赖并下载姿态模型

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-camera.txt
.\.venv\Scripts\python.exe -m shadow_pong.camera
.\.venv\Scripts\python.exe -m shadow_pong.game --camera 0
```

完成准备后也可以双击 scripts/camera.cmd。默认摄像头编号为 0，多摄像头设备可以更换为 1。站在摄像头前，保持右肩、右肘、右腕入镜，右手控制球拍。角色绘制采用镜像坐标，画面在本机处理。

摄像头坐标经过速度自适应低通滤波，静止时加强平滑，快速挥拍时提高跟随速度。短于 150 毫秒的检测缺失保持上一位置，持续缺失时显示 TRACKING LOST 并暂停来球。重新检测到有效姿态后恢复。初始20个有效帧校准右臂比例，随后锁定尺度。肩部作为右臂相对坐标原点，角色身体保持固定，避免肩宽变化使整个角色缩放。三帧中值滤波抑制单帧跳点，静止死区抑制细小移动。校准时将右手放在舒适的接球位置并保持片刻，屏幕显示 CALIBRATING。按 C 可重新记录身体尺度和持手中心位置。可追加 --ratio 1.2 调整角色手臂比例，支持范围为 0.8～1.3。

该滤波是摄像头输入的工程处理。后续模型对比应保持各组滤波设置一致，并另外测量它对延迟的影响。

姿态模型从 Google 官方地址下载到 assets/，不随仓库提交。接口依据 [MediaPipe Pose Landmarker 官方文档](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker?tab=Python)。

## 神经网络在项目中做什么

摄像头球拍坐标单独映射到可玩区域，上下范围为100～650像素。启动时前20个有效帧记录舒适持手位置，并将这个位置映射到接球区域中心；在此基础上向上或向下移动手控制球拍。左右范围映射到500～1065像素，避免角色绘制比例限制接球范围。灵敏度以映射区域中心为基准默认放大1.5倍，可按 + 或 - 以0.1为步长调节，范围为0.5～3.0倍，启动时也可以追加 --sensitivity 2.0。灵敏度作用于平滑后的动作，滤波参数保持原设置。

模型数据格式保持为6个关节的二维坐标加角色比例，共13维。当前摄像头控制采用校准后的右臂尺度，把右肘和右腕相对右肩的位置映射到角色，左臂填入固定姿势。动作模型输出后同样固定闲置手臂和肩部，球拍由右手控制。已有合成模型的训练分布与这一右臂输入有差异，后续需要相应调整数据并重新训练。

| 方案 | 处理方式 | 实验用途 |
| --- | --- | --- |
| 规则映射 | 按角色比例直接变换坐标 | 默认试玩及参照 |
| MLP | 单帧全连接网络 | 单帧网络基线 |
| GRU | 最近 8 帧，64 维时序隐藏层 | 测试历史信息的作用 |
| GRU 加组合损失 | 相同网络，改变训练误差约束 | 单独比较损失函数 |

组合损失为

```text
总损失 = 位置误差 + 2 × 手腕误差 + 0.5 × 速度误差 + 0.2 × 骨长误差
```

位置、手腕项采用坐标均方误差。速度项比较相邻帧位移，骨长项比较肩肘、肘腕间距。系数为初版设置，后续在验证集上调整。

## 训练与评测

在根目录运行以下命令，或双击 scripts/train.cmd 顺序训练三种配置并比较

```powershell
.\.venv\Scripts\python.exe -m shadow_pong.motion train --kind mlp --output runs/mlp.pt
.\.venv\Scripts\python.exe -m shadow_pong.motion train --kind gru --output runs/gru.pt
.\.venv\Scripts\python.exe -m shadow_pong.motion train --kind gru --combined --output runs/gru-combined.pt
.\.venv\Scripts\python.exe -m shadow_pong.motion evaluate --checkpoints runs/mlp.pt runs/gru.pt runs/gru-combined.pt
```

默认训练 30 轮，按验证集位置误差保存最佳权重，实验产物保存在本机 runs/。

加载训练好的模型试玩

```powershell
.\.venv\Scripts\python.exe -m shadow_pong.game --checkpoint runs/gru-combined.pt
.\.venv\Scripts\python.exe -m shadow_pong.game --camera 0 --checkpoint runs/gru-combined.pt
```

当前使用程序生成的合成动作，模拟连续挥臂和坐标噪声，通过运动学转换生成目标。训练、验证、测试分别使用随机种子 42、43、44，窗口均为 8 帧。真人录像数据的训练入口尚待实现。

首轮采用 512 条训练序列、128 条验证序列、256 条测试序列，训练 30 轮。测试手腕平均欧氏距离如下，单位为肩宽

| 方法 | 手腕误差 |
| --- | --- |
| 规则映射 | 0.0340 |
| MLP | 0.1193 |
| GRU | 0.1328 |
| GRU 加组合损失 | 0.1294 |

组合损失小幅改善了 GRU 的手腕误差，规则映射在本轮数据上仍有更低误差。合成结果用于检查训练链路，真人跟随和实际击球收益需要另行实验。

## 目录

```text
shadow-pong/
├─ shadow_pong/              Python 源码
│  ├─ game.py                角色绘制、球拍碰撞和游戏入口
│  ├─ camera.py              姿态输入及模型下载
│  ├─ motion.py              模型、损失函数、训练及评测
│  ├─ tracking.py            摄像头坐标抗抖动
│  └─ avatar.py              上半身影子角色绘制
├─ scripts/                 Windows 启动脚本
├─ tests/                   核心行为测试
├─ requirements.txt         游戏及训练依赖
├─ requirements-camera.txt  摄像头模式依赖
└─ README.md
```

运行后生成的 .venv/、assets/、runs/ 保留在本机，分别存放运行环境、下载模型和实验产物。

## 开发验证

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

测试覆盖批量动作转换、网络输出、损失反向传播，以及击球、漏球和快速扫拍的碰撞行为。游戏命令追加 --frames 10 可运行 10 帧后自动关闭，用于窗口启动检查。

## 后续课程实验

1. 采集和检查真人动作，按参与者或原始视频划分数据，再切窗口。
2. 增加真实数据读取和固定动作回放，让各组使用一致的输入。
3. 比较静止抖动、快速挥拍误差、跟随延迟和固定来球下的回球率。
4. 根据失败案例调整网络或损失，完成报告和答辩。
