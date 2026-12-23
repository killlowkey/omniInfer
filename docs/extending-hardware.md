# 接入新硬件

先在 Worker 的 [hal.py](../python/omni-worker/src/omni_worker/hal.py) 添加探测函数并注册到 detectors。每个设备上报 kind、name 和 free_mb，未安装驱动时返回空列表。为外部命令设置超时。Rust 的 [DeviceProbe](../crates/omni-hal/src/lib.rs) 提供控制面本机的探测扩展点。实际调度只依赖 Worker 心跳。设备标签使用稳定的小写名称，例如 cuda 或 ascend。

实现 InferenceEngine 的 infer 和 close，按厂商设备要求做预处理、上下文释放以及并发控制。将可信 Python 包安装到 Worker 环境并声明 entry point。例如：

```toml
[project.entry-points."omni_worker.engines"]
myedge = "vendor_worker:EdgeEngine"
```

重启 Worker。通过管理 API 注册 engine 为 myedge、device 为对应设备种类的算法，设置 min_free_mb 限制空闲内存或通过 node_id 固定目标。先跑单图，再绑定视频流。未连接设备时请用模拟探测器测试，并在真机验证精度、内存占用及卸载行为。

调度策略接口见 [SchedulerBackend](../crates/omni-scheduler/src/lib.rs)。候选节点由心跳决定，按内存和 CPU 负载排序。当前不会自动创建云主机或分配独占 GPU。Ascend、RKNN、DCU 与 Metal 需要补充对应推理实现。
