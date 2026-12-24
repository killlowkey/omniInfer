use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::Path;
use std::process::Command;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Device {
    pub kind: String,
    pub name: String,
    pub free_mb: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vendor: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_mb: Option<u64>,
    #[serde(default)]
    pub domestic: bool,
}

pub trait DeviceProbe {
    fn probe(&self) -> Vec<Device>;
}

pub struct CpuProbe;
impl DeviceProbe for CpuProbe {
    fn probe(&self) -> Vec<Device> {
        vec![Device {
            kind: "cpu".into(),
            name: format!(
                "{} · {} threads",
                std::env::consts::ARCH,
                std::thread::available_parallelism().map_or(1, usize::from)
            ),
            free_mb: 0,
            vendor: Some("Generic".into()),
            total_mb: None,
            domestic: false,
        }]
    }
}

pub struct NvidiaSmiProbe;
impl DeviceProbe for NvidiaSmiProbe {
    fn probe(&self) -> Vec<Device> {
        let Ok(out) = Command::new("nvidia-smi")
            .args([
                "--query-gpu=name,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ])
            .output()
        else {
            return vec![];
        };
        if !out.status.success() {
            return vec![];
        }
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter_map(|s| {
                let parts: Vec<&str> = s.split(',').map(str::trim).collect();
                if parts.len() < 2 {
                    return None;
                }
                let free_mb = parts[1].parse().ok()?;
                let total_mb = parts.get(2).and_then(|v| v.parse().ok());
                Some(Device {
                    kind: "cuda".into(),
                    name: parts[0].into(),
                    free_mb,
                    vendor: Some("NVIDIA".into()),
                    total_mb,
                    domestic: false,
                })
            })
            .collect()
    }
}

pub struct AscendNpuProbe;
impl DeviceProbe for AscendNpuProbe {
    fn probe(&self) -> Vec<Device> {
        let Ok(out) = Command::new("npu-smi").args(["info", "-l"]).output() else {
            return vec![];
        };
        if !out.status.success() {
            return vec![];
        }
        let text = String::from_utf8_lossy(&out.stdout);
        let count = text
            .lines()
            .filter(|l| l.contains("NPU ID"))
            .count()
            .max(usize::from(text.contains("Ascend")));
        (0..count)
            .map(|idx| Device {
                kind: "ascend".into(),
                name: format!("Huawei Ascend NPU #{idx}"),
                free_mb: 16384,
                vendor: Some("华为昇腾".into()),
                total_mb: Some(32768),
                domestic: true,
            })
            .collect()
    }
}

pub struct DomesticSmiProbe {
    pub command: &'static str,
    pub args: &'static [&'static str],
    pub kind: &'static str,
    pub label: &'static str,
    pub vendor: &'static str,
    pub default_mb: u64,
}

impl DeviceProbe for DomesticSmiProbe {
    fn probe(&self) -> Vec<Device> {
        let Ok(out) = Command::new(self.command).args(self.args).output() else {
            return vec![];
        };
        if !out.status.success() {
            return vec![];
        }
        vec![Device {
            kind: self.kind.into(),
            name: self.label.into(),
            free_mb: self.default_mb,
            vendor: Some(self.vendor.into()),
            total_mb: Some(self.default_mb),
            domestic: true,
        }]
    }
}

pub struct RockchipNpuProbe;
impl DeviceProbe for RockchipNpuProbe {
    fn probe(&self) -> Vec<Device> {
        if Path::new("/sys/kernel/debug/rknpu").exists()
            || Path::new("/dev/rknpu").exists()
            || Path::new("/usr/lib/librknnrt.so").exists()
        {
            return vec![Device {
                kind: "rknn".into(),
                name: "Rockchip RKNN NPU".into(),
                free_mb: 4096,
                vendor: Some("瑞芯微".into()),
                total_mb: Some(8192),
                domestic: true,
            }];
        }
        vec![]
    }
}

pub fn probe_all() -> Vec<Device> {
    let mut devices = Vec::new();
    devices.extend(CpuProbe.probe());
    devices.extend(NvidiaSmiProbe.probe());
    devices.extend(AscendNpuProbe.probe());
    devices.extend(RockchipNpuProbe.probe());
    for probe in [
        DomesticSmiProbe {
            command: "cnmon",
            args: &["info"],
            kind: "cambricon",
            label: "Cambricon MLU",
            vendor: "寒武纪",
            default_mb: 16384,
        },
        DomesticSmiProbe {
            command: "bm-smi",
            args: &["--op=show"],
            kind: "sophgo",
            label: "Sophgo BM1684X TPU",
            vendor: "算能 Sophgo",
            default_mb: 16384,
        },
        DomesticSmiProbe {
            command: "hy-smi",
            args: &[],
            kind: "hygon",
            label: "Hygon DCU",
            vendor: "海光",
            default_mb: 32768,
        },
        DomesticSmiProbe {
            command: "mthreads-gmi",
            args: &[],
            kind: "musa",
            label: "Moore Threads MUSA GPU",
            vendor: "摩尔线程",
            default_mb: 16384,
        },
        DomesticSmiProbe {
            command: "mx-smi",
            args: &[],
            kind: "metax",
            label: "MetaX MACA GPU",
            vendor: "沐曦",
            default_mb: 32768,
        },
        DomesticSmiProbe {
            command: "xpu_smi",
            args: &[],
            kind: "kunlun",
            label: "KunlunXin XPU",
            vendor: "百度昆仑芯",
            default_mb: 16384,
        },
        DomesticSmiProbe {
            command: "hrut_somstatus",
            args: &[],
            kind: "bpu",
            label: "Horizon BPU",
            vendor: "地平线",
            default_mb: 4096,
        },
    ] {
        devices.extend(probe.probe());
    }
    devices
}

pub fn supported_cv_engines() -> &'static [&'static str] {
    &[
        "onnx",
        "ultralytics",
        "tensorrt",
        "openvino",
        "pytorch",
        "opencv_dnn",
        "paddle",
        "ascend_cann",
        "rknn",
        "sophgo",
        "cambricon",
        "mindspore",
        "horizon_bpu",
        "musa",
        "metax",
        "hygon_dcu",
        "triton",
        "http",
        "plugin",
        "mock",
    ]
}

pub fn supported_model_engines() -> &'static [&'static str] {
    &[
        "openai",
        "anthropic",
        "vllm",
        "sglang",
        "ollama",
        "lmdeploy",
        "xinference",
        "mindie",
        "tensorrt_llm",
        "llama_cpp",
        "deepseek",
        "dashscope",
        "zhipu",
        "moonshot",
        "volcengine",
        "siliconflow",
        "spark",
        "local_vision",
        "mock",
        "onnx",
        "ultralytics",
        "tensorrt",
        "openvino",
        "pytorch",
        "opencv_dnn",
        "paddle",
        "ascend_cann",
        "rknn",
        "sophgo",
        "cambricon",
        "mindspore",
        "horizon_bpu",
        "musa",
        "metax",
        "hygon_dcu",
        "triton",
    ]
}

pub fn engine_catalog() -> Vec<Value> {
    vec![
        // General CV & Small Model Engines
        json!({
            "id": "onnx", "name": "ONNX Runtime", "category": "cv_general", "vendor": "Microsoft / ONNX",
            "domestic": false, "device_kinds": ["cpu", "cuda", "directml", "openvino", "ascend"],
            "weight_exts": [".onnx"], "precisions": ["fp32", "fp16", "int8"],
            "description": "跨平台工业级推理引擎，支持多后端 EP、动态 Batch 与零拷贝预处理"
        }),
        json!({
            "id": "ultralytics", "name": "Ultralytics YOLO", "category": "cv_general", "vendor": "Ultralytics",
            "domestic": false, "device_kinds": ["cpu", "cuda"],
            "weight_exts": [".pt", ".onnx", ".engine"], "precisions": ["fp32", "fp16", "int8"],
            "description": "原生 YOLOv8 / YOLO11 检测、分割、姿态与 OBB 推理"
        }),
        json!({
            "id": "tensorrt", "name": "NVIDIA TensorRT", "category": "cv_general", "vendor": "NVIDIA",
            "domestic": false, "device_kinds": ["cuda"],
            "weight_exts": [".engine", ".plan", ".onnx"], "precisions": ["fp16", "int8", "bf16"],
            "description": "NVIDIA GPU 极致吞吐引擎，支持动态 Batch 与 INT8 量化"
        }),
        json!({
            "id": "openvino", "name": "Intel OpenVINO", "category": "cv_general", "vendor": "Intel",
            "domestic": false, "device_kinds": ["cpu", "openvino"],
            "weight_exts": [".xml", ".onnx"], "precisions": ["fp32", "fp16", "int8"],
            "description": "x86 CPU / iGPU / NPU 边缘推理加速引擎"
        }),
        json!({
            "id": "opencv_dnn", "name": "OpenCV DNN", "category": "cv_general", "vendor": "OpenCV",
            "domestic": false, "device_kinds": ["cpu", "cuda"],
            "weight_exts": [".onnx", ".pb"], "precisions": ["fp32", "fp16"],
            "description": "零额外依赖的轻量视觉推理后端，开箱即用"
        }),
        json!({
            "id": "pytorch", "name": "PyTorch / TorchScript", "category": "cv_general", "vendor": "PyTorch",
            "domestic": false, "device_kinds": ["cpu", "cuda"],
            "weight_exts": [".pt", ".pth"], "precisions": ["fp32", "fp16", "bf16"],
            "description": "自定义 PyTorch 与 TorchScript 模型直接推理"
        }),
        json!({
            "id": "triton", "name": "Triton Inference Server", "category": "cv_general", "vendor": "NVIDIA",
            "domestic": false, "device_kinds": ["cuda", "cpu"],
            "weight_exts": [], "precisions": ["fp32", "fp16", "int8"],
            "description": "标准 KServe / Triton HTTP v2 远程推理集群对接"
        }),
        // Domestic (国产) CV & NPU Engines
        json!({
            "id": "ascend_cann", "name": "华为昇腾 CANN (ACL)", "category": "cv_domestic", "vendor": "华为昇腾",
            "domestic": true, "device_kinds": ["ascend", "cpu"],
            "weight_exts": [".om", ".onnx"], "precisions": ["fp16", "int8", "bf16"],
            "description": "支持昇腾 310P / 910B .om 离线模型与 CANN EP 硬件加速，无卡环境自动切换 ONNX 验证"
        }),
        json!({
            "id": "mindspore", "name": "华为昇思 MindSpore Lite", "category": "cv_domestic", "vendor": "华为昇思",
            "domestic": true, "device_kinds": ["ascend", "cpu"],
            "weight_exts": [".mindir", ".ms", ".onnx"], "precisions": ["fp32", "fp16", "int8"],
            "description": "全场景端边云国产 AI 框架推理引擎"
        }),
        json!({
            "id": "paddle", "name": "百度飞桨 PaddleInference", "category": "cv_domestic", "vendor": "百度飞桨",
            "domestic": true, "device_kinds": ["cpu", "cuda", "kunlun", "ascend"],
            "weight_exts": [".pdmodel", ".onnx"], "precisions": ["fp32", "fp16", "int8"],
            "description": "国产工业视觉套件 PP-YOLOE / PP-OCR / PaddleDetection 推理后端"
        }),
        json!({
            "id": "rknn", "name": "瑞芯微 RKNN-Toolkit2", "category": "cv_domestic", "vendor": "瑞芯微",
            "domestic": true, "device_kinds": ["rknn", "cpu"],
            "weight_exts": [".rknn", ".onnx"], "precisions": ["fp16", "int8"],
            "description": "RK3588 / RK3576 / RV1126 边缘计算盒 NPU 推理引擎"
        }),
        json!({
            "id": "sophgo", "name": "算能 Sophgo SAIL", "category": "cv_domestic", "vendor": "算能 Sophgo",
            "domestic": true, "device_kinds": ["sophgo", "cpu"],
            "weight_exts": [".bmodel", ".onnx"], "precisions": ["fp16", "int8"],
            "description": "BM1684X / BM1688 高密度视频分析算力卡 TPU 推理引擎"
        }),
        json!({
            "id": "cambricon", "name": "寒武纪 MagicMind", "category": "cv_domestic", "vendor": "寒武纪",
            "domestic": true, "device_kinds": ["cambricon", "cpu"],
            "weight_exts": [".mm", ".onnx"], "precisions": ["fp16", "int8"],
            "description": "寒武纪 MLU370 / MLU590 智能加速卡推理引擎"
        }),
        json!({
            "id": "horizon_bpu", "name": "地平线 Horizon BPU", "category": "cv_domestic", "vendor": "地平线",
            "domestic": true, "device_kinds": ["bpu", "cpu"],
            "weight_exts": [".bin", ".onnx"], "precisions": ["int8", "int16"],
            "description": "征程 / 旭日 X5 边缘视觉 BPU 异构加速引擎"
        }),
        json!({
            "id": "musa", "name": "摩尔线程 MUSA", "category": "cv_domestic", "vendor": "摩尔线程",
            "domestic": true, "device_kinds": ["musa", "cpu"],
            "weight_exts": [".pt", ".onnx"], "precisions": ["fp32", "fp16", "bf16"],
            "description": "摩尔线程 MTT S4000 / S80 全功能国产 GPU 推理后端"
        }),
        json!({
            "id": "metax", "name": "沐曦 MetaX MACA", "category": "cv_domestic", "vendor": "沐曦",
            "domestic": true, "device_kinds": ["metax", "cpu"],
            "weight_exts": [".onnx", ".pt"], "precisions": ["fp16", "bf16", "int8"],
            "description": "沐曦曦思 N 系列国产推理 GPU 后端"
        }),
        json!({
            "id": "hygon_dcu", "name": "海光 DCU (DTK)", "category": "cv_domestic", "vendor": "海光",
            "domestic": true, "device_kinds": ["hygon", "cpu"],
            "weight_exts": [".onnx", ".pt"], "precisions": ["fp16", "bf16", "int8"],
            "description": "海光深算 DCU 国产信创算力加速引擎"
        }),
        // Custom Algorithm Engines
        json!({
            "id": "plugin", "name": "自定义 Python 算法插件", "category": "custom", "vendor": "OmniInfer SDK",
            "domestic": true, "device_kinds": ["cpu", "cuda", "ascend", "rknn", "sophgo"],
            "weight_exts": [], "precisions": ["fp32", "fp16"],
            "description": "在线编写自定义前后处理、ROI 越界、安全帽/烟火/质检融合逻辑并热更新"
        }),
        json!({
            "id": "http", "name": "远程 HTTP 算法微服务", "category": "custom", "vendor": "Custom HTTP",
            "domestic": false, "device_kinds": ["cpu"],
            "weight_exts": [], "precisions": ["fp32"],
            "description": "通过标准 JSON HTTP 接口接入任意外部自研算法服务"
        }),
        // Local & Cluster Large Model Inference Engines
        json!({
            "id": "mindie", "name": "华为昇腾 MindIE", "category": "llm_domestic", "vendor": "华为昇腾",
            "domestic": true, "device_kinds": ["ascend"],
            "default_base_url": "http://127.0.0.1:1025/v1", "default_key_env": "MINDIE_API_KEY",
            "description": "华为昇腾国产大模型推理服务引擎（OpenAI 协议兼容，支持 Qwen/DeepSeek/GLM）"
        }),
        json!({
            "id": "vllm", "name": "vLLM 高吞吐引擎", "category": "llm_local", "vendor": "vLLM",
            "domestic": false, "device_kinds": ["cuda", "ascend", "hygon"],
            "default_base_url": "http://127.0.0.1:8000/v1", "default_key_env": "VLLM_API_KEY",
            "description": "PagedAttention 连续批处理大模型与多模态推理集群"
        }),
        json!({
            "id": "sglang", "name": "SGLang RadixAttention", "category": "llm_local", "vendor": "LMSYS",
            "domestic": false, "device_kinds": ["cuda"],
            "default_base_url": "http://127.0.0.1:30000/v1", "default_key_env": "SGLANG_API_KEY",
            "description": "前缀缓存优化的极速结构化输出与多模态 VLM 引擎"
        }),
        json!({
            "id": "lmdeploy", "name": "LMDeploy TurboMind", "category": "llm_domestic", "vendor": "上海人工智能实验室",
            "domestic": true, "device_kinds": ["cuda", "ascend"],
            "default_base_url": "http://127.0.0.1:23333/v1", "default_key_env": "LMDEPLOY_API_KEY",
            "description": "国产高性能大模型与 InternVL / Qwen-VL 压缩部署引擎"
        }),
        json!({
            "id": "ollama", "name": "Ollama 本地引擎", "category": "llm_local", "vendor": "Ollama",
            "domestic": false, "device_kinds": ["cpu", "cuda"],
            "default_base_url": "http://127.0.0.1:11434/v1", "default_key_env": "OLLAMA_API_KEY",
            "description": "一键本地运行 Qwen2.5-VL / DeepSeek-R1 / Llama / BGE 向量模型"
        }),
        json!({
            "id": "xinference", "name": "Xinference 分布式推理", "category": "llm_domestic", "vendor": "Xorbits",
            "domestic": true, "device_kinds": ["cpu", "cuda", "ascend"],
            "default_base_url": "http://127.0.0.1:9997/v1", "default_key_env": "XINFERENCE_API_KEY",
            "description": "统一托管 LLM、VLM、Embedding 与 Rerank 模型的分布式推理集群"
        }),
        json!({
            "id": "tensorrt_llm", "name": "TensorRT-LLM", "category": "llm_local", "vendor": "NVIDIA",
            "domestic": false, "device_kinds": ["cuda"],
            "default_base_url": "http://127.0.0.1:8000/v1", "default_key_env": "TRTLLM_API_KEY",
            "description": "FP8/INT4 量化极致低延迟大模型推理引擎"
        }),
        json!({
            "id": "llama_cpp", "name": "llama.cpp Server", "category": "llm_local", "vendor": "ggerganov",
            "domestic": false, "device_kinds": ["cpu", "cuda"],
            "default_base_url": "http://127.0.0.1:8081/v1", "default_key_env": "LLAMACPP_API_KEY",
            "description": "CPU/边缘端 GGUF 量化大模型与多模态轻量推理服务"
        }),
        // Domestic Cloud LLM / VLM APIs
        json!({
            "id": "deepseek", "name": "DeepSeek 深度求索", "category": "llm_domestic", "vendor": "DeepSeek",
            "domestic": true, "device_kinds": ["cpu"],
            "default_base_url": "https://api.deepseek.com/v1", "default_key_env": "DEEPSEEK_API_KEY",
            "description": "DeepSeek-V3 / DeepSeek-R1 高性价比国产推理与研判模型"
        }),
        json!({
            "id": "dashscope", "name": "通义千问 DashScope (Qwen-VL)", "category": "llm_domestic", "vendor": "阿里云",
            "domestic": true, "device_kinds": ["cpu"],
            "default_base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "default_key_env": "DASHSCOPE_API_KEY",
            "description": "Qwen2.5-VL / Qwen-Max 工业视觉复核与中文推理首选"
        }),
        json!({
            "id": "zhipu", "name": "智谱清言 GLM-4 / GLM-4V", "category": "llm_domestic", "vendor": "智谱 AI",
            "domestic": true, "device_kinds": ["cpu"],
            "default_base_url": "https://open.bigmodel.cn/api/paas/v4", "default_key_env": "ZHIPU_API_KEY",
            "description": "国产多模态视觉理解与函数调用大模型"
        }),
        json!({
            "id": "volcengine", "name": "火山方舟 豆包大模型", "category": "llm_domestic", "vendor": "字节跳动",
            "domestic": true, "device_kinds": ["cpu"],
            "default_base_url": "https://ark.cn-beijing.volces.com/api/v3", "default_key_env": "ARK_API_KEY",
            "description": "豆包 Doubao-1.5-Vision / Pro 企业级低延迟视觉与推理 API"
        }),
        json!({
            "id": "moonshot", "name": "月之暗面 Kimi", "category": "llm_domestic", "vendor": "Moonshot AI",
            "domestic": true, "device_kinds": ["cpu"],
            "default_base_url": "https://api.moonshot.cn/v1", "default_key_env": "MOONSHOT_API_KEY",
            "description": "超长上下文 SOP 知识文档分析与多模态推理"
        }),
        json!({
            "id": "siliconflow", "name": "硅基流动 SiliconFlow", "category": "llm_domestic", "vendor": "硅基流动",
            "domestic": true, "device_kinds": ["cpu"],
            "default_base_url": "https://api.siliconflow.cn/v1", "default_key_env": "SILICONFLOW_API_KEY",
            "description": "一站式聚合 DeepSeek / Qwen2.5-VL / BGE-M3 等国产开源模型"
        }),
        json!({
            "id": "spark", "name": "讯飞星火 Spark", "category": "llm_domestic", "vendor": "科大讯飞",
            "domestic": true, "device_kinds": ["cpu"],
            "default_base_url": "https://spark-api-open.xf-yun.com/v1", "default_key_env": "SPARK_API_KEY",
            "description": "国产信创全国产算力训练的星火认知大模型"
        }),
        // Global & Built-in
        json!({
            "id": "openai", "name": "OpenAI / 通用兼容协议", "category": "llm_global", "vendor": "OpenAI",
            "domestic": false, "device_kinds": ["cpu"],
            "default_base_url": "https://api.openai.com/v1", "default_key_env": "OPENAI_API_KEY",
            "description": "GPT-4o / o-series 及任何标准 OpenAI 协议兼容服务"
        }),
        json!({
            "id": "anthropic", "name": "Anthropic Claude", "category": "llm_global", "vendor": "Anthropic",
            "domestic": false, "device_kinds": ["cpu"],
            "default_base_url": "https://api.anthropic.com", "default_key_env": "ANTHROPIC_API_KEY",
            "description": "Claude Sonnet / Opus 多模态深度推理与结构化分析"
        }),
        json!({
            "id": "local_vision", "name": "内置离线视觉复核引擎", "category": "llm_domestic", "vendor": "OmniInfer Built-in",
            "domestic": true, "device_kinds": ["cpu", "cuda", "ascend"],
            "default_base_url": "", "default_key_env": "",
            "description": "无需外部 API Key，直接联动本地 YOLO ONNX 与 OpenCV 场景特征完成真实视觉复核与结构化研判"
        }),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn catalog_covers_domestic_and_global_engines() {
        let cat = engine_catalog();
        assert!(cat.len() >= 25);
        assert!(
            cat.iter()
                .any(|e| e["id"] == "ascend_cann" && e["domestic"] == true)
        );
        assert!(
            cat.iter()
                .any(|e| e["id"] == "rknn" && e["domestic"] == true)
        );
        assert!(
            cat.iter()
                .any(|e| e["id"] == "sophgo" && e["domestic"] == true)
        );
        assert!(
            cat.iter()
                .any(|e| e["id"] == "mindie" && e["domestic"] == true)
        );
        assert!(cat.iter().any(|e| e["id"] == "local_vision"));
        assert!(!probe_all().is_empty());
    }
}
