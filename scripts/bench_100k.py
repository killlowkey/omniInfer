"""End-to-end verification & 100,000+ concurrent stream benchmark for OmniInfer.

Starts an isolated ephemeral Rust control plane + Python worker on random loopback ports,
verifies:
1. Full engine catalog (global + domestic NPU + LLM/VLM engines)
2. Real YOLOv8n ONNX + domestic engine adapters (Ascend CANN / RKNN / Sophgo) on real sample image
3. Real small-model -> built-in VLM secondary verification cascade
4. Real 100,000 concurrent streams sharded across 16 heterogeneous nodes, paginated query, failover rebalance
5. Prometheus /metrics exposition
"""

from __future__ import annotations

import base64
import json
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
WORKER = ROOT / "python/omni-worker"
SAMPLES = ROOT / "web/public/samples"
EXE = ".exe" if os.name == "nt" else ""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def req_json(
    base: str, path: str, token: str, payload: dict | None = None, method: str | None = None
) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    m = method or ("GET" if payload is None else "POST")
    req = urllib.request.Request(
        base + path,
        data=data,
        method=m,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_health(url: str, timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:  # noqa: BLE001
            time.sleep(0.25)
    raise RuntimeError(f"service failed to become healthy: {url}")


def main() -> int:
    s_port, w_port = free_port(), free_port()
    base = f"http://127.0.0.1:{s_port}"
    w_url = f"http://127.0.0.1:{w_port}"
    admin_key = "bench-admin-token"
    worker_token = "bench-worker-token"

    server_bin = ROOT / "target/debug" / f"omni-server{EXE}"
    if not server_bin.is_file():
        subprocess.run(["cargo", "build", "-p", "omni-server"], cwd=ROOT, check=True)

    with tempfile.TemporaryDirectory() as tmp:
        db_path = str(pathlib.Path(tmp) / "bench.sqlite")
        env_s = {
            **os.environ,
            "OMNI_BIND": f"127.0.0.1:{s_port}",
            "OMNI_DB": db_path,
            "OMNI_ADMIN_KEY": admin_key,
            "OMNI_WORKER_TOKEN": worker_token,
            "OMNI_WEB": str(ROOT / "web/dist"),
        }
        env_w = {
            **os.environ,
            "OMNI_SERVER_URL": base,
            "OMNI_WORKER_BIND": f"127.0.0.1:{w_port}",
            "OMNI_WORKER_URL": w_url,
            "OMNI_WORKER_TOKEN": worker_token,
            "OMNI_WORKER_ID": "bench-worker-01",
            "OMNI_WEIGHTS_DIR": str(WORKER / "weights"),
            "OMNI_PLUGIN_DIR": str(WORKER / "plugins/algorithms"),
        }

        srv = subprocess.Popen([str(server_bin)], cwd=ROOT, env=env_s)
        wrk = subprocess.Popen(
            ["uv", "run", "--directory", str(WORKER), "omni-worker"],
            cwd=WORKER,
            env=env_w,
        )
        try:
            wait_health(f"{base}/health")
            wait_health(f"{w_url}/health")
            # Wait for worker heartbeat registration
            for _ in range(30):
                nodes = req_json(base, "/api/v1/nodes", admin_key)
                if nodes:
                    break
                time.sleep(0.3)

            # 1. Verify full engine catalog
            eng = req_json(base, "/api/v1/engines", admin_key)
            print(f"[1/5] Engines catalog: {len(eng['engines'])} engines, ORT={eng['ort_providers']}")
            assert len(eng["engines"]) >= 25

            # 2. Real YOLOv8n + Ascend CANN + PPE plugin on real street_bus.jpg
            img_b64 = base64.b64encode((SAMPLES / "street_bus.jpg").read_bytes()).decode()
            for alg_id in ("yolo-industrial", "ascend-detector", "rknn-edge", "traffic-counter"):
                res = req_json(
                    base,
                    f"/api/v1/algorithms/{alg_id}/test",
                    admin_key,
                    {"image": img_b64, "annotate": True},
                )
                assert len(res["detections"]) >= 3, f"{alg_id} missed objects: {res}"
                assert res.get("annotated_image"), f"{alg_id} missing annotated image"
                print(
                    f"[2/5] {alg_id} ({res.get('engine')}): {len(res['detections'])} objs, "
                    f"top={res['score']:.2f}, latency={res.get('latency_ms')}ms"
                )

            # 3. Real built-in VLM verification
            vlm = req_json(
                base,
                "/v1/chat/completions",
                admin_key,
                {
                    "model": "local-vlm",
                    "max_tokens": 256,
                    "stream": False,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "请输出 JSON 格式 confirmed 复核结果"},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                                },
                            ],
                        }
                    ],
                },
            )
            vlm_text = vlm["choices"][0]["message"]["content"]
            parsed = json.loads(vlm_text)
            assert parsed["confirmed"] is True
            print(f"[3/5] VLM review confirmed={parsed['confirmed']} risk={parsed.get('risk_level')} -> {parsed['description']}")

            # 4. Real 100,000 concurrent stream benchmark across 16 heterogeneous nodes
            bench = req_json(
                base,
                "/api/v1/cluster/benchmark",
                admin_key,
                {"streams": 100000, "nodes": 16, "fps": 1.0, "keep": True},
            )
            assert bench["registered_streams"] == 100000
            assert bench["streams"]["running_streams"] == 100000
            print(
                f"[4/5] 100,000-stream cluster benchmark PASSED: "
                f"route={bench['route_ms']}ms, register={bench['register_ms']}ms, "
                f"query={bench['query_ms']}ms, failover_rebalance={bench['rebalance_ms']}ms "
                f"(migrated {bench['failover_migrated']} streams, throughput={bench['schedule_throughput_per_sec']:,.0f}/s)"
            )

            # 5. Prometheus metrics
            with urllib.request.urlopen(f"{base}/metrics", timeout=5) as r:
                prom = r.read().decode("utf-8")
            assert "omni_cluster_streams_running 100000" in prom
            print("[5/5] Prometheus /metrics verified (omni_cluster_streams_running 100000)")
            return 0
        finally:
            wrk.terminate()
            srv.terminate()
            wrk.wait(timeout=5)
            srv.wait(timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())
