FastBEV ONNX 推理交付包（704x256，双目前视）

目录
  onnx/0515_2d_model.onnx          一阶段 2D
  onnx/0515_3d_model.onnx          二阶段 3D
  model/epoch_30.pth               对应 PyTorch 权重（解码结构用，前向走 ONNX）
  calib/1202config.npu.704x256.json
      板端直接用的内外参（基于 1201 新标定 + 共同 Yaw 刚体校准，修正广角远端 z 轴上浮）。内参已从 1920x1088 缩到 704x256，ego2cam 未改。
  calib/cam2m_in.json  cam2m_ex.json    广角，原始 1920x1088 标定（已更新为 1202 版；旧 0908 备份在 calib/backup_0908/）
  calib/cam8m_in.json  cam8m_ex.json    长焦，原始 1920x1088 标定（已更新为 1202 版）
  configs/                         模型结构配置
  tools/onnx_infer_deploy.py       推理脚本
  tools/infer_config_dianchuang.yaml   DT=0.033s，给 30fps 原图
  tools/infer_config_10hz.yaml         DT=0.1s，给已抽成 10Hz 的 dump
  run_onnx_infer.sh

输入
  每帧四个 bin，704x256 RGB，CHW（0907 及以后）或 HWC（0902–0905）：
    {stem}.image0.bin  或  {stem}_image0.bin     广角
    {stem}.image1.bin  或  {stem}_image1.bin     长焦
    {stem}.cur_vel.bin 或  {stem}_cur_vel.bin    自车速度 m/s
    {stem}.yawrate.bin 或  {stem}_yawrate.bin

标定怎么用
  PC 脚本读取 cam2m_*.json / cam8m_*.json，并按 1920x1088 -> 704x256 缩放内参。
  不要把 0908config.npu.704x256.json 再送进这个缩放逻辑，否则会缩两次。
  板端若直接读 json、自己不再缩放，用 0908config.npu.704x256.json。

运行
  conda activate fastbev
  cd onnx_deploy_delivery
  ./run_onnx_infer.sh /path/to/bin_dir /path/to/viz
  # 10Hz dump:
  ./run_onnx_infer.sh /path/to/bin_dir /path/to/viz --infer-config tools/infer_config_10hz.yaml

依赖已安装的 fastbev / mmdet3d 环境（本包不包含框架代码）。
