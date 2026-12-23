# OmniInfer worker

From this directory, run `uv sync --locked` and then `uv run omni-worker`. Python 3.12 is pinned for development. For local Ultralytics detection models, run `uv sync --extra yolo` and `uv run --extra yolo omni-worker`. TensorRT engines require compatible NVIDIA drivers, CUDA, TensorRT and a matching serialized engine.

The listener defaults to `OMNI_WORKER_HOST=127.0.0.1` and `OMNI_WORKER_PORT=8090`. Set the advertised `OMNI_WORKER_URL` separately when changing the listener. Every five seconds the worker reports `OMNI_WORKER_ID` (local), advertised URL (http://127.0.0.1:8090), devices, CPU load fraction and algorithm plugins to `OMNI_SERVER_URL` (http://127.0.0.1:8080).

Only GET /health is public. Configure the same `OMNI_WORKER_TOKEN` at both ends. Replace the development default `local-worker` before deployment. Keep the worker private and restrict model, stream and plugin configuration to trusted operators. Configuration controls access to local files, network destinations and named environment variables. Never include credentials in URLs. Use HTTPS on untrusted networks and supply bearer credentials in headers.

## Inference

OpenAI, vLLM and Anthropic use their official Python clients (OpenAI for vLLM). Set `key_env` to an environment variable name. Defaults are `OPENAI_API_KEY`, `VLLM_API_KEY` and `ANTHROPIC_API_KEY`. vLLM defaults to http://127.0.0.1:8000/v1. Supply `model` for an upstream model name different from `name`. Chat streams use one JSON object per line. Embeddings are supported by OpenAI, vLLM and mock. Anthropic embedding requests return HTTP 400.

ONNX CPU detection accepts a single float32 RGB NCHW input scaled to [0,1]. Fixed spatial dimensions stretch the JPEG to the model size. The first output must contain postprocessed rows [x1,y1,x2,y2,score,class_id] in model pixels, with shape [N,6] or [1,N,6]. Boxes are converted back to source pixels. Local Ultralytics models use the supplied device. Remote HTTP algorithms receive the input JSON directly and return detections and score. Set their own `key_env` for a remote bearer token.

Install a Python distribution exposing an InferenceEngine class under entry point group `omni_worker.engines` and restart to add a backend. For trusted algorithm code, place a module exporting a Plugin subclass of AlgorithmPlugin in `OMNI_PLUGIN_DIR` (default `plugins/algorithms` relative to the working directory). POST /reload refreshes these modules. The intrusion example expects an image and upstream detections, and checks person centers against a normalized `roi` rectangle.

Video sources accept synthetic, file paths, RTSP and RTMP through OpenCV FFmpeg. Set `fps` to the sampling rate, `diff` to the minimum mean absolute grayscale change divided by 255, `threshold` to the minimum result score and `cooldown` to seconds between successful triggers. File playback restarts after end of file.

Run `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy src` and `uv run pytest` for local verification. Tests use a generated ONNX graph and mock SDK network transports. No external model credentials are needed.
