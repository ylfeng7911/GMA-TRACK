# GMA-Track

面向动态视角无人机集群的全局运动感知多目标跟踪。方法与实验见 [MUAV 研究报告](MUAV_C-TWiX_GMT_GME_研究报告.md)。

学习式关联分支通过 GMT 交换候选对信息，GME 在短期关联前估计并补偿共同位移。运动预测分支在补偿坐标中运行 KF-Medium。短期关联将学习分数与映射到 [-1, 1] 的预测框 IoU 等权融合，再进行一次匈牙利分配。长期关联用原图坐标处理剩余候选。

## 使用已有检测运行跟踪

测试环境为 Python 3.10、PyTorch 2.0.1 和 CUDA 11.8。另需 NumPy、SciPy、pandas 和 einops。请自行提供对应帧率的 GMA-Track 联合 STA 与独立 LTA 检查点，二者均须含 state_dict。本仓库只包含核心源码与报告，不分发数据、权重或实验调度脚本。

检测输入为无表头的空格分隔文本，每行依次为 frame、占位 ID、类别、置信度、xmin、ymin、xmax、ymax。帧号从 1 开始，类别为 1，坐标为原图像素，右下角计入宽高。示例参数需按实际视频替换，总帧数包括无检测的帧。

```bash
python track.py --fps 25 --width 1920 --height 1080 --frames 750 \
  --detections detections.txt --sta sta/best.pth --lta lta/best.pth \
  --output tracks.txt
```

输出按轨迹组织，沿用 TWiX 的十列格式 frame,id,x,y,w,h,score,1,1,1。profiles.json 保存 MUAV 25 FPS 和 UAVSwarm 30 FPS 的原生配置。

## 样本与方法

- samples.py 的 Windows 读取单序列有效 GT 行，前六列为 frame,id,x,y,w,h。输入框须先裁到图像边界。可通过 raw_gt 提供裁剪前有效标注，供公共运动可靠性判定使用。序列名以连字符和数字结尾。
- set_replay 接受跟踪器回放数组（frame,id,xmin,ymin,xmax,ymax）和八列检测数组。回放 ID 用于查找 GME 历史，GT ID 用于构造关联监督。
- model.py 的 JointSTA 联合训练入口返回关联分数、身份标签、运动回归损失和候选分类损失。训练时将后两项与 loss.py 的双向对比损失相加。LTA 用独立的 association("lta") 和长期窗口训练。
- twix.py、gme.py、gme_decisions.py 分别实现 GMT 关联网络、公共位移投票、显式零候选评分。motion.py、cascade.py 和 track.py 实现运动分支、轨迹管理与在线跟踪。

```python
from samples import Windows
from model import JointSTA
from loss import BidirectionalContrastiveLoss

# gt、replay、detections 为同一序列的 NumPy 数组，size 为 (width, height)。
ds = Windows(name, gt, frames, fps, size, "sta", device="cuda")
ds.set_replay(replay, detections)
net = JointSTA(fps)
scores, labels, reg, ce = net(ds[0], ds, ds.labels, ds.sizes)
loss = BidirectionalContrastiveLoss()(scores, labels) + reg + ce
loss.backward()
```

该示例演示单样本前向及反向传播。复现实验还需按报告准备初始权重、标准化统计和训练配置。

## 致谢

关联网络、双向损失和轨迹管理基于 Mehdi Miah 等人的 [TWiX](https://github.com/Guepardow/TWiX)，保留上游 MIT 许可及版权声明，见 LICENSE。
