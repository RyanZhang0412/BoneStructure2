# BoneStructure2 部署包

目标机：锐龙工控 / NUC（x64 Windows 10+）  
设备：**Astra+**（OpenNI2）

## 启动

```bat
run_rtmdet_lite_astra.bat   :: 单人（画面中带锁定）
run_rtmdet_dual_astra.bat   :: 双人（最多 2 人）
```

RTMDet-nano 人检 + RTMPose-t，工作距离 **2.0–2.8 m**，需全身关节可见才会注册。运行中也可按 **D** 切换单人/双人。

## 快捷键

- **U**：清除已注册 ID
- **S**：保存骨长快照
- **R**：录制 / 停止 3D 姿态（`logs/pose3d_*.jsonl`）
- **D**：单人 / 双人
- **ESC**：退出

## 录制 / 回放

- **R**：开始 / 停止录制 → `logs\pose3d_YYYYMMDD_HHMMSS.jsonl`
- 回放（无参数=最新一条）：

```bat
run_replay.bat
run_replay.bat logs\pose3d_YYYYMMDD_HHMMSS.jsonl
```

Space 暂停，方向键/A/D 逐帧，L 骨长，+/- 倍速。  
**鼠标**：左键旋转，右键/中键平移，滚轮缩放，R 重置视角。
