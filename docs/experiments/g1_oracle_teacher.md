# 冻结 30K Latent 的真值地形教师对照

以地形适配参考驱动已有跟踪器，验证其用作教师的可行性。实现复用项目的 foothold synthesis 与有界、多帧的下肢逆运动学，没有训练新的教师策略。

- 浅起伏地形种子 2000–2007，rough_scale 0.45。四个窗口取自 walk2_subject1，分别覆盖前进、返回、普通后退和慢速后退。每次回放最多 150 个 20 ms 控制步。各组从已保存的相同 qpos、qvel 和参考帧开始。
- 原始组接收原始参考。教师组根据仿真场景的高度场和地面平面取两者的较高面。每个场景用 256 个位置与 MuJoCo 的垂直射线核对。生成参考时在支撑期搜索落脚邻域，结合地形起伏和位移代价选择位置，摆动期插值并修正净空，根据支撑脚偏移调整骨盆，再用下肢 IK 得到参考姿态。时间轴相同。
- 教师仅替换 Actor 的运动目标和未来足部目标。相机、权重、动作接口、动力学以及终止判据共用。参考缓存保存于每个 seed-motion-reference.npz。未适配参考通过同样的数据路径进行了输入一致性自检。
- 每步指标按原始动作评分。先识别参考摆动区间，再寻找离地至少两帧后连续两帧触地的首次事件。落脚误差为该时刻实际踝部到原定落点的水平距离。落脚步长为两踝间距在该步参考行进方向的投影。摆动行程为同一只脚从上次连续支撑末帧到本次实际触地的位移投影。额外保存参考时刻的位置误差，以覆盖缺少可配对触地事件的步子。
- 骨盆误差按每个控制帧对原始参考计算。滑移取连续三帧接触的中间帧，根据实际 qpos、qvel 和重建的 MuJoCo 接触点雅可比计算切平面速度，每只脚每帧先对接触点取均值。
- 各动作、种子先单独平均，再等权汇总；依赖触地的组间比较只用两组均能识别的相同步子。窗口内各步不视为独立地形。

## 复现

在仓库根目录执行以下命令。输入需要正式 30K checkpoint、四段裁剪后的 LAFAN 参考和种子 2000–2007 的原始起点。默认目录布局见 `scripts/oracle_teacher/paths.py`。可用 `G1_EVAL_PANEL`、`G1_EVAL_CHECKPOINT`、`G1_TEACHER_OUTPUT` 指定所在目录。评估会复用输出目录中已有的逐次回放；更换输入或重跑时使用新的空输出目录。

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts"
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python scripts/oracle_teacher/identity.py
.venv/bin/python scripts/oracle_teacher/run.py
.venv/bin/python scripts/oracle_teacher/score.py
.venv/bin/python scripts/oracle_teacher/report.py
```

正式回放基于提交 `10f38d564a502ee65f0f575c830305792ead3e3d` 的仿真环境和评估依赖。32 对回放全部完成 150 个控制步。原始组与教师组的实际落点误差均值分别为 14.90 和 14.58 cm，骨盆水平误差为 8.42 和 8.49 cm，滑移速度为 7.44 和 7.63 cm/s。前进在 8/8 个种子上改善落点，返回段仅 1/8 改善。此次结果未达到全动作蒸馏条件。
