# 接入分析算法

算法是可在检测节点、在线测试和视频流中复用的配置。注册后可通过管理端 POST /api/v1/algorithms/{id}/test 或开放端 POST /open/v1/algorithms/{id}/infer 调用。帧输入使用 image 字段，内容为 JPEG Base64。输出 score 在 0 到 1 之间，detections 中每项提供 label、score 和原图像素坐标 box，顺序为左上 x、左上 y、右下 x、右下 y。

## 挂载本地权重

Compose 将仓库 models 目录挂到 /models。把经过验证的权重放入目录，在算法页选择 onnx、填写文件路径和标签。支持单个 RGB NCHW float32 输入，像素除以 255，固定输入尺寸时直接缩放。第一个输出须是已完成后处理的 [N,6] 或 [1,N,6]，六列依次为 x1、y1、x2、y2、score、class_id。原始 YOLO 输出需做解码和 NMS，可通过插件处理。安装 yolo 可选依赖后可使用 ultralytics 引擎加载本地 .pt 和兼容 .engine 文件。不要加载来源不明的权重。

```sh
curl -H "Authorization: Bearer $OMNI_ADMIN_KEY" -H 'Content-Type: application/json' \
  http://127.0.0.1:8080/api/v1/algorithms \
  -d '{"id":"ppe","name":"安全帽检测","engine":"onnx","path":"/models/ppe.onnx","labels":["helmet","person"],"device":"cpu","threshold":0.6}'
```

## 自定义 Python 插件

参考[区域入侵示例](../python/omni-worker/plugins/algorithms/intrusion.py)。将可信代码放在每个目标 Worker 的 plugins/algorithms 下，导出继承 AlgorithmPlugin 的 Plugin 类，设置唯一 name，实现 infer(self, data)。需要的额外参数可通过 self.spec 读取。点击重载后，注册 engine 为 plugin、plugin 为 intrusion 的算法。示例消费上游检测框，适合放在人员检测之后。roi 是归一化矩形。模块在 Worker 进程中执行，拥有该进程的文件与网络权限。控制台仅注册配置。

## HTTP 服务

使用 engine 为 http，url 指向 Worker 可访问的 POST 地址。Worker 原样发送 input 对象，远端返回 JSON 检测结果。需要鉴权时 key_env 填 Worker 环境变量名，Worker 加入 Bearer 请求头。仅允许可信服务接收帧和上下文。

```json
{"score":0.94,"detections":[{"label":"person","score":0.94,"box":[20,30,90,180]}]}
```

## 视频采样

地址支持 synthetic、Worker 可读的文件、RTSP 与 RTMP。fps 控制采样频率，diff 是灰度变化比例下限，threshold 是命中分数下限，cooldown 是两次上报间隔秒数。先用 synthetic 测试触发和投递，再替换为真实源。请使用受控媒体网关隔离摄像头凭证。
