# BoneStructure2

Orbbec RGB-D（Astra+）→ RTMDet 人框 → RTMPose 2D → 深度反投影 3D → 骨长/关节角。

## 启动

```bat
scripts\build.bat
scripts\run_rtmdet_lite_astra.bat   :: 单人
scripts\run_rtmdet_dual_astra.bat   :: 双人
```

Astra+ + RTMDet-nano + RTMPose-t，工作距离 **2.0–2.8 m**。

## 快捷键（实时）

| 键 | 作用 |
|----|------|
| **R** | 开始/停止录制锁定目标的 3D 姿态到 `logs/pose3d_*.jsonl` |
| **U** | 清除已注册 ID |
| **S** | 保存骨长快照 |
| **D** | 单人 / 双人模式切换 |
| **ESC** | 退出 |

## 3D 姿态回放

```bat
scripts\run_replay.bat
```

左键拖动旋转，右键平移，滚轮缩放；Space 暂停，←/→ 逐帧，L 骨长，ESC 退出。

## 相机

当前交付路径为 **Astra+**（OpenNI2 / `backend: astra`）。需安装 SensorDriver；不要用 OrbbecViewer v2 预览。
