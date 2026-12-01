# 两级台阶全身参考蒸馏

冻结同一 30K Actor，输入参考的一级落点、相机设置和起点在各组中共用。新增教师以两足位姿、支撑面和全身动量拟合整段轨迹，学生用时序卷积预测骨盆位姿与双腿十二个关节的修正，再用 IK 保持脚底目标。教师监督来自离线轨迹优化。物理执行另用冻结 Actor 实测。

| 六个起点各一次 | 入阶四参数网络 | 全身优化教师 | 全身时序学生 |
| --- | ---: | ---: | ---: |
| 首份参考几何合格 | 6/6 | 5/6 | 6/6 |
| 指定先行脚首先在一级承重 | 6/6 | 6/6 | 6/6 |
| 严格按三步承重并稳定登顶 | 0/6 | 0/6 | 0/6 |
| 允许补步后稳定登顶 | 0/6 | 1/6 | 0/6 |
| 整次回放中最慢一次规划 | 167 ms | 1485 ms | 198 ms |

几何合格要求三次完整落脚，整足在踏面内，平面误差 ≤10 mm，触地高度误差 ≤6 mm，支撑踝漂移 ≤5 mm，最大足部穿阶 ≤2 mm。教师左脚先行、楼梯移近 8 cm 时，支撑踝漂移 8.1 mm。学生左脚先行、偏移 0 cm 的最大穿入 1.42 mm。三组的执行评分均使用实际接触力和实测骨盆位移，见上级实验说明。各组仅运行一次。各起点的时序、参考几何、耗时及成功条件见 [paired.csv](paired.csv)。

单独恢复右脚先行、移远 8 cm 的第 40 帧。首份完整参考在明确单支撑帧估计所需压力中心，按水平合力与全身角动量变化计算，统计超出支撑足外包矩形 2 cm 的帧。三组分别为 68/87、0/88、68/88，分母含竖向力过低而单列的 5、0、3 帧。这个检查不能证明摩擦与各关节力矩都可行。学生第 66 帧右脚在一级承重，第 110 帧左脚也落到一级，随后第 135、146 帧左右脚分别在顶层承重。两脚未持续同时承重。完整接近场景和恢复第 40 帧是两个独立试验。

训练代码版本为 5e33d17ebb9e80cec3a664d5795f40d855f893b1，使用 72 条干预回放的 141 个参考窗口。按整组起步侧和楼梯位置留出验证，107 个训练窗口，34 个验证窗口。种子、输入文件哈希与冻结 Actor 标识见 [training.json](training.json)。优化标签能改善支撑力矩平衡，但仅拟合姿态与一阶差分仍会留下足以放大为压力中心误差的逐帧偏差。教师在六例中也只有一例通过允许补步的宽松登顶判据。

复测命令如下。恢复快照时追加 `--case right-+8 --decision-snapshot outputs/right8-fork40-pair/frame40.npz` 并使用新的输出目录。

```bash
uv sync --extra stair-preview
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/eval_g1_two_stairs.py outputs/stair-distill-reproduction \
  --starts-from outputs/g1-two-stairs-5af5175 \
  --arms learned-preview centroidal-preview student-preview \
  --reference-weights docs/experiments/stair_reference_30k/reference.pt \
  --student-weights docs/experiments/stair_reference_30k/whole_body/student.pt
```

GRAFT 将地形信息用于冻结跟踪器的下肢执行目标修正，本实验将学习位置移到跟踪器的参考输入。支撑阶段的压力中心和换重分析参考了 Caron 等在楼梯行走中对质心与足底受力的处理。[GRAFT](https://graft-humanoid.github.io/) · [Caron 等](https://scaron.info/publications/icra-2019.html)
