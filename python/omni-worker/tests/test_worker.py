import json
import threading
from unittest.mock import Mock

import httpx
import numpy as np
import onnx
import pytest
from fastapi.testclient import TestClient
from onnx import TensorProto as T
from onnx import helper as h

import omni_worker.app as worker
from omni_worker.engines import decode, encode
from omni_worker.schemas import Stream
from omni_worker.streams import Sampler

MOCK = {"id": "demo", "name": "Demo", "engine": "mock"}
STREAM = {
    "id": "camera",
    "name": "Cam",
    "url": "synthetic",
    "fps": 30,
    "threshold": 0.8,
    "cooldown": 30,
    "algorithm": MOCK,
    "pipeline_id": "pipe",
}


@pytest.fixture
def client(monkeypatch):
    messages = []
    event = threading.Event()

    async def capture(path, payload):
        messages.append((path, payload))
        if path == "/internal/trigger":
            event.set()

    monkeypatch.setattr(worker, "send", capture)
    monkeypatch.setattr(worker.hal, "devices", worker.hal.cpu)
    monkeypatch.setenv("OMNI_WORKER_TOKEN", "secret")
    with TestClient(worker.app) as c:
        assert c.get("/health").status_code == 200
        assert c.post("/reload").status_code == 401
        c.headers["Authorization"] = "Bearer secret"
        c.messages = messages
        c.event = event
        yield c


@pytest.mark.parametrize("device_present", [False, True])
def test_rknn_probe_skips_restricted_debugfs(monkeypatch, device_present):
    def probe_path(path):
        probe = Mock()
        if path == "/sys/kernel/debug/rknpu":
            probe.exists.side_effect = PermissionError("debugfs is restricted")
        else:
            probe.exists.return_value = device_present and path == "/dev/rknpu"
        return probe

    monkeypatch.setattr(worker.hal, "Path", probe_path)
    devices = worker.hal.rknn()
    assert [d["kind"] for d in devices] == (["rknn"] if device_present else [])


def test_mock(client):
    body = {
        "model": MOCK,
        "max_tokens": 40,
        "messages": [{"role": "user", "content": "confirmed?"}],
    }
    assert json.loads(client.post("/chat", json=body).json()["text"])["confirmed"]
    body["messages"][0]["content"] = "KB: sample"
    chunks = client.post("/chat", json={**body, "stream": True}).text.splitlines()
    assert "KB: sample" in "".join(json.loads(c)["text"] for c in chunks)
    assert (
        len(
            client.post("/embed", json={"model": MOCK, "input": ["hello"]}).json()[
                "vectors"
            ][0]
        )
        == 256
    )


def test_stream_crop_plugin(client):
    assert client.post("/streams/start", json=STREAM).is_success
    assert client.event.wait(4)
    snap = client.get("/streams/camera/snapshot")
    assert snap.status_code == 200
    snap_data = snap.json()
    assert snap_data["image"] and snap_data["frames_sampled"] >= 1
    assert client.post("/streams/stop", json={"id": "camera"}).is_success
    assert client.get("/streams/camera/snapshot").status_code == 404
    data = dict(client.messages)
    assert data["/internal/heartbeat"]["devices"][0]["kind"] == "cpu"
    event = data["/internal/trigger"]
    assert event["pipeline_id"] == "pipe" and event["stream_id"] == "camera"
    image = event["input"]["image"]
    result = client.post("/crop", json={"image": image, "box": [0, 0, 50, 80]})
    assert decode(result.json()["image"]).shape[:2] == (80, 50)
    assert "intrusion" in client.post("/reload", json={}).json()["plugins"]
    plugin = {**MOCK, "engine": "plugin", "plugin": "intrusion"}
    assert client.post(
        "/infer", json={"input": event["input"], "algorithm": plugin}
    ).json()["intrusion"]
    sampler = Sampler(Stream(**STREAM, diff=1))
    assert sampler.read() and sampler.read() is None


def test_http(client, monkeypatch):
    def remote(url, json, headers, timeout):
        assert json == {"data": 1}
        return httpx.Response(
            200,
            json={"detections": [], "score": 0.6},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", remote)
    spec = {**MOCK, "engine": "http", "url": "http://remote/infer"}
    body = {"algorithm": spec, "input": {"data": 1}}
    assert client.post("/infer", json=body).json()["score"] == 0.6
    spec["url"] = "http://user:pass@remote/infer"
    result = client.post("/infer", json=body)
    assert result.status_code == 400 and "pass" not in result.text


def test_onnx(client, tmp_path, monkeypatch):
    monkeypatch.setenv("OMNI_WEIGHTS_DIR", str(tmp_path))
    path = tmp_path / "fixture.onnx"
    output = h.make_tensor("boxes", T.FLOAT, [1, 6], [1, 2, 4, 6, 0.9, 0])
    node = h.make_node("Constant", [], ["out"], value=output)
    graph = h.make_graph(
        [node],
        "fixture",
        [h.make_tensor_value_info("image", T.FLOAT, [1, 3, 8, 8])],
        [h.make_tensor_value_info("out", T.FLOAT, [1, 6])],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    spec = {**MOCK, "engine": "onnx", "path": str(path), "labels": ["person"]}
    image = encode(np.zeros((16, 16, 3), np.uint8))
    assert client.post("/load", json={"model": spec}).is_success
    result = client.post(
        "/infer", json={"algorithm": spec, "input": {"image": image}}
    ).json()
    assert result["detections"][0]["box"] == [2, 4, 8, 12]
    assert result["detections"][0]["label"] == "person"
    assert client.post("/unload", json={"model": spec}).is_success
    assert not worker.app.state.registry.cache


def test_onnx_yolo_format_and_weight_upload(client, tmp_path, monkeypatch):
    monkeypatch.setenv("OMNI_WEIGHTS_DIR", str(tmp_path))
    # Build a synthetic YOLOv8/11-shaped ONNX model: input [1, 3, 16, 16], output [1, 6, 10]
    # 2 classes (4 box coords + 2 class scores), 10 candidate boxes (2 overlapping -> NMS keeps best)
    arr = np.zeros((6, 10), dtype=np.float32)
    arr[:, 0] = [8.0, 8.0, 8.0, 4.0, 0.92, 0.05]
    arr[:, 1] = [8.2, 8.2, 8.0, 4.0, 0.70, 0.02]
    output = h.make_tensor("out_t", T.FLOAT, [1, 6, 10], arr.flatten().tolist())
    node = h.make_node("Constant", [], ["output0"], value=output)
    graph = h.make_graph(
        [node],
        "yolo_fixture",
        [h.make_tensor_value_info("images", T.FLOAT, [1, 3, 16, 16])],
        [h.make_tensor_value_info("output0", T.FLOAT, [1, 6, 10])],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    meta = model.metadata_props.add()
    meta.key = "names"
    meta.value = "{0: 'person', 1: 'car'}"
    onnx.checker.check_model(model)
    raw_bytes = model.SerializeToString()

    # Upload weight file via worker endpoint
    bad = client.post(
        "/weights",
        params={"name": "bad.txt"},
        content=b"nope",
        headers={"Content-Type": "application/octet-stream"},
    )
    assert bad.status_code == 400

    up = client.post(
        "/weights",
        params={"name": "yolo_demo.onnx"},
        content=raw_bytes,
        headers={"Content-Type": "application/octet-stream"},
    )
    assert up.status_code == 200
    up_data = up.json()
    assert up_data["path"] == "weights/yolo_demo.onnx"
    assert up_data["labels"] == ["person", "car"]

    listed = client.get("/weights").json()["weights"]
    assert any(w["name"] == "yolo_demo.onnx" for w in listed)

    # Non-square 32x16 image -> letterbox scale=0.5, pad_x=0, pad_y=4
    spec = {
        **MOCK,
        "id": "yolo_demo",
        "engine": "onnx",
        "path": "weights/yolo_demo.onnx",
        "threshold": 0.5,
    }
    image = encode(np.zeros((16, 32, 3), np.uint8))
    res = client.post(
        "/infer", json={"algorithm": spec, "input": {"image": image}}
    ).json()
    assert len(res["detections"]) == 1
    det = res["detections"][0]
    assert det["label"] == "person"
    assert det["score"] == pytest.approx(0.92, abs=1e-3)
    # cx=8, cy=8, w=8, h=4 in 16x16 letterbox -> [4,6,12,10] -> undo pad_y=4, scale=0.5 -> [8,4,24,12]
    assert det["box"] == pytest.approx([8.0, 4.0, 24.0, 12.0], abs=0.2)

    assert client.delete("/weights/yolo_demo.onnx").status_code == 200
    assert client.get("/weights").json()["weights"] == []


def test_domestic_engines_local_vision_plugins_and_multiplex_streams(
    client, tmp_path, monkeypatch
):
    # 1. Capabilities endpoint reports domestic + global engines
    caps = client.get("/capabilities")
    assert caps.status_code == 200
    engines = caps.json()["capabilities"]["engines"]
    for key in ("onnx", "ascend_cann", "rknn", "sophgo", "paddle", "local_vision"):
        assert key in engines

    # 2. Build a tiny synthetic YOLO ONNX fixture and run through domestic adapters + opencv_dnn
    monkeypatch.setenv("OMNI_WEIGHTS_DIR", str(tmp_path))
    shape = (1, 84, 100)
    out_arr = np.zeros(shape, dtype=np.float32)
    out_arr[0, 0, 0], out_arr[0, 1, 0], out_arr[0, 2, 0], out_arr[0, 3, 0] = (
        320,
        320,
        160,
        200,
    )
    out_arr[0, 4, 0] = 0.92
    const = h.make_tensor("out_const", T.FLOAT, shape, out_arr.flatten().tolist())
    node = h.make_node("Constant", inputs=[], outputs=["output0"], value=const)
    inp = h.make_tensor_value_info("images", T.FLOAT, [1, 3, 640, 640])
    out = h.make_tensor_value_info("output0", T.FLOAT, list(shape))
    model = h.make_model(h.make_graph([node], "yolo_dom", [inp], [out]))
    model.opset_import[0].version = 13
    wpath = tmp_path / "dom_yolo.onnx"
    onnx.save(model, str(wpath))

    frame = np.full((240, 320, 3), 120, np.uint8)
    img_b64 = encode(frame)

    for eng in ("ascend_cann", "rknn", "sophgo", "cambricon", "paddle"):
        res = client.post(
            "/infer",
            json={
                "algorithm": {
                    "id": f"alg_{eng}",
                    "name": eng,
                    "engine": eng,
                    "path": str(wpath),
                    "labels": ["person"],
                    "annotate": True,
                },
                "input": {"image": img_b64},
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["engine"] == eng
        assert body["detections"] and body["detections"][0]["label"] == "person"
        assert body.get("annotated_image")

    # 3. LocalVisionLlmAdapter real offline VLM verification + chat
    vlm = client.post(
        "/chat",
        json={
            "model": {"id": "lv", "name": "LocalVision", "engine": "local_vision"},
            "max_tokens": 128,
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
    assert vlm.status_code == 200
    parsed = json.loads(vlm.json()["text"])
    assert "confirmed" in parsed and "description" in parsed

    # 4. Custom Plugin CRUD + AST security guard + hot-reload
    monkeypatch.setenv("OMNI_PLUGIN_DIR", str(tmp_path / "plugins"))
    monkeypatch.delenv("OMNI_ALLOW_PLUGIN_EDIT", raising=False)
    denied = client.put(
        "/plugins/blocked_default",
        json={"code": "class Plugin: pass"},
    )
    assert denied.status_code == 403
    monkeypatch.setenv("OMNI_ALLOW_PLUGIN_EDIT", "1")
    bad = client.put(
        "/plugins/evil_test",
        json={"code": "import subprocess\nclass Plugin: pass"},
    )
    assert bad.status_code == 400
    bad_os = client.put(
        "/plugins/evil_os",
        json={"code": "import os\nclass Plugin: pass"},
    )
    assert bad_os.status_code == 400
    bad_eval = client.put(
        "/plugins/evil_eval",
        json={
            "code": "from omni_worker.engines import AlgorithmPlugin\nclass Plugin(AlgorithmPlugin):\n    def infer(self, d):\n        return eval('1')\n"
        },
    )
    assert bad_eval.status_code == 400

    good_code = (
        "from omni_worker.engines import AlgorithmPlugin, Data\n"
        "class Plugin(AlgorithmPlugin):\n"
        "    name = 'custom_demo'\n"
        "    description = 'test plugin'\n"
        "    def infer(self, data: Data) -> Data:\n"
        "        return {'detections': [{'label': 'ok', 'score': 0.99, 'box': [1,2,30,40]}], 'score': 0.99}\n"
    )
    saved = client.put("/plugins/custom_demo", json={"code": good_code})
    assert saved.status_code == 200
    assert "custom_demo" in saved.json()["plugins"]
    inf = client.post(
        "/infer",
        json={
            "algorithm": {
                "id": "cd",
                "name": "cd",
                "engine": "plugin",
                "plugin": "custom_demo",
            },
            "input": {},
        },
    )
    assert inf.status_code == 200 and inf.json()["score"] == 0.99
    assert client.delete("/plugins/custom_demo").status_code == 200

    # 5. High-density timing-wheel multiplexed batch streams (2,000 streams on 1 worker!)
    batch = [
        {
            "id": f"mux_{i}",
            "name": f"Cam {i}",
            "url": f"cluster://cam-{i}",
            "fps": 1.0,
            "threshold": 0.5,
            "cooldown": 30.0,
            "algorithm": MOCK,
            "pipeline_id": "pipe",
            "mode": "multiplexed",
        }
        for i in range(2000)
    ]
    st = client.post("/streams/batch/start", json={"streams": batch})
    assert st.status_code == 200 and st.json()["multiplexed"] == 2000
    stats = client.get("/streams/stats").json()
    assert stats["multiplexed_streams"] == 2000
    stop = client.post(
        "/streams/batch/stop", json={"ids": [f"mux_{i}" for i in range(2000)]}
    )
    assert stop.status_code == 200 and stop.json()["stopped"] == 2000


def test_security_guards_triton_v2_and_regressions(client, tmp_path, monkeypatch):
    import cv2

    monkeypatch.setenv("OMNI_WEIGHTS_DIR", str(tmp_path))
    # 1. Path traversal outside weights dir rejected
    outside = tmp_path.parent / "escaped.onnx"
    outside.write_bytes(b"fake")
    try:
        r_trav = client.post(
            "/infer",
            json={
                "algorithm": {**MOCK, "engine": "onnx", "path": str(outside)},
                "input": {"image": encode(np.zeros((16, 16, 3), np.uint8))},
            },
        )
        assert r_trav.status_code == 400
    finally:
        outside.unlink(missing_ok=True)

    # 2. Pickle (.pt) weight upload rejected by default, allowed when opted in
    r_pt = client.post(
        "/weights",
        params={"name": "model.pt"},
        content=b"not-safe",
        headers={"Content-Type": "application/octet-stream"},
    )
    assert r_pt.status_code == 400
    monkeypatch.setenv("OMNI_ALLOW_PICKLE_WEIGHTS", "1")
    r_pt_ok = client.post(
        "/weights",
        params={"name": "model.pt"},
        content=b"ok-bytes",
        headers={"Content-Type": "application/octet-stream"},
    )
    assert r_pt_ok.status_code == 200
    assert client.delete("/weights/model.pt").status_code == 200

    # 3. SSRF metadata IP and forbidden key_env blocked on HttpEngine
    r_meta = client.post(
        "/infer",
        json={
            "algorithm": {
                **MOCK,
                "engine": "http",
                "url": "http://169.254.169.254/latest/meta-data",
            },
            "input": {"data": 1},
        },
    )
    assert r_meta.status_code == 400
    r_env = client.post(
        "/infer",
        json={
            "algorithm": {
                **MOCK,
                "engine": "http",
                "url": "https://example.com/detect",
                "key_env": "OMNI_WORKER_TOKEN",
            },
            "input": {"data": 1},
        },
    )
    assert r_env.status_code == 400

    # 4. TritonEngine parses standard KServe/Triton v2 outputs[] tensor
    def fake_triton(url, json, headers, timeout):
        assert "inputs" in json
        arr = np.zeros((1, 6, 10), dtype=np.float32)
        arr[0, :, 0] = [160.0, 120.0, 80.0, 60.0, 0.91, 0.05]
        return httpx.Response(
            200,
            json={
                "outputs": [
                    {
                        "name": "output0",
                        "shape": [1, 6, 10],
                        "datatype": "FP32",
                        "data": arr.flatten().tolist(),
                    }
                ]
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", fake_triton)
    img_b64 = encode(np.zeros((240, 320, 3), np.uint8))
    r_triton = client.post(
        "/infer",
        json={
            "algorithm": {
                **MOCK,
                "id": "triton_v2",
                "engine": "triton",
                "url": "https://triton.example.com/v2/models/yolo/infer",
                "labels": ["person", "car"],
            },
            "input": {"image": img_b64},
        },
    )
    assert r_triton.status_code == 200
    tbody = r_triton.json()
    assert tbody["detections"] and tbody["detections"][0]["label"] == "person"

    # 5. Static image sample reads multiple consecutive frames without EOF error
    sample_dir = tmp_path / "samples"
    sample_dir.mkdir()
    cv2.imwrite(str(sample_dir / "still.jpg"), np.full((64, 64, 3), 80, np.uint8))
    monkeypatch.setenv("OMNI_SAMPLES_DIR", str(sample_dir))
    sampler = Sampler(Stream(**{**STREAM, "url": "sample://still.jpg"}))
    f1 = sampler.read()
    f2 = sampler.read()
    sampler.close()
    assert f1 is not None and f2 is not None

    # 6. Intrusion plugin preserves upstream detections when image is omitted
    r_intr = client.post(
        "/infer",
        json={
            "algorithm": {
                **MOCK,
                "id": "intr_no_img",
                "engine": "plugin",
                "plugin": "intrusion",
            },
            "input": {
                "detections": [
                    {"label": "person", "score": 0.9, "box": [10, 10, 50, 50]}
                ]
            },
        },
    )
    assert r_intr.status_code == 200
    assert r_intr.json()["intrusion"] is True
    assert len(r_intr.json()["detections"]) == 1


def test_video_overlay_infer_and_raw_snapshot(client):
    img_b64 = encode(np.zeros((180, 320, 3), np.uint8))
    spec = {**MOCK, "annotate": True}

    # Default respects spec.annotate=True and reports frame dimensions
    res_ann = client.post(
        "/infer", json={"algorithm": spec, "input": {"image": img_b64}}
    ).json()
    assert res_ann["frame_width"] == 320 and res_ann["frame_height"] == 180
    assert res_ann.get("annotated_image")

    # Explicit annotate=False overrides spec.annotate=True for fast vector video overlay
    res_raw = client.post(
        "/infer",
        json={"algorithm": spec, "input": {"image": img_b64, "annotate": False}},
    ).json()
    assert res_raw["frame_width"] == 320 and res_raw["frame_height"] == 180
    assert "annotated_image" not in res_raw

    # Stream snapshot returns annotated frame by default and raw frame when raw=true
    assert client.post("/streams/start", json=STREAM).is_success
    assert client.event.wait(4)
    snap_ann = client.get("/streams/camera/snapshot").json()
    snap_raw = client.get("/streams/camera/snapshot", params={"raw": "true"}).json()
    assert snap_ann["annotated"] is True
    assert snap_raw["annotated"] is False
    assert snap_raw["frame_width"] == 320 and snap_raw["frame_height"] == 240
    assert (
        snap_raw["image"]
        and snap_ann["image"]
        and snap_raw["image"] != snap_ann["image"]
    )
    assert client.post("/streams/stop", json={"id": "camera"}).is_success


def test_bugfix_regressions(client, tmp_path, monkeypatch):
    import cv2

    # 1. Plugin AST allowlist blocks sandbox escape attempts (io, getattr, wholesale omni_worker import)
    monkeypatch.setenv("OMNI_PLUGIN_DIR", str(tmp_path / "plugins"))
    monkeypatch.setenv("OMNI_ALLOW_PLUGIN_EDIT", "1")
    for name, code in [
        ("bad_io", "import io\nclass Plugin: pass"),
        (
            "bad_getattr",
            (
                "from omni_worker.engines import AlgorithmPlugin\n"
                "class Plugin(AlgorithmPlugin):\n"
                "    name = 'bad_getattr'\n"
                "    def infer(self, d):\n"
                "        getattr(self, '__class__')\n"
                "        return {'detections': [], 'score': 0.0}\n"
            ),
        ),
        ("bad_mod", "import omni_worker.engines\nclass Plugin: pass"),
    ]:
        resp = client.put(f"/plugins/{name}", json={"code": code})
        assert resp.status_code == 400, (
            f"expected 400 for {name}, got {resp.status_code}"
        )

    # 2. Empty image returns 400 (never 502) and reversed crop box succeeds
    empty_res = client.post("/crop", json={"image": "", "box": [0, 0, 10, 10]})
    assert empty_res.status_code == 400
    img_b64 = encode(np.full((60, 80, 3), 100, np.uint8))
    rev_crop = client.post("/crop", json={"image": img_b64, "box": [50, 40, 10, 10]})
    assert rev_crop.status_code == 200
    assert decode(rev_crop.json()["image"]).shape[:2] == (30, 40)

    # 3. Per-request threshold lower than spec.threshold is respected by Registry._validate_result
    spec_high = {**MOCK, "threshold": 0.99}
    r_high = client.post(
        "/infer", json={"algorithm": spec_high, "input": {"image": img_b64}}
    ).json()
    assert r_high["detections"] == []
    r_override = client.post(
        "/infer",
        json={"algorithm": spec_high, "input": {"image": img_b64, "threshold": 0.5}},
    ).json()
    assert len(r_override["detections"]) == 1

    # 4. Compliant worker in ppe_safety produces score 0.0 and honors annotate=False
    compliant_frame = np.full((200, 120, 3), (30, 30, 30), np.uint8)
    # Yellow hard-hat in head region + high-vis orange vest in torso region
    cv2.rectangle(compliant_frame, (20, 20), (100, 65), (0, 220, 255), -1)
    cv2.rectangle(compliant_frame, (20, 70), (100, 140), (0, 140, 255), -1)
    ppe_res = client.post(
        "/infer",
        json={
            "algorithm": {
                **MOCK,
                "id": "ppe_test",
                "engine": "plugin",
                "plugin": "ppe_safety",
                "annotate": True,
            },
            "input": {
                "image": encode(compliant_frame),
                "annotate": False,
                "detections": [
                    {"label": "person", "score": 0.92, "box": [20, 20, 100, 190]}
                ],
            },
        },
    ).json()
    assert ppe_res["compliant"] is True
    assert ppe_res["score"] == 0.0
    assert "annotated_image" not in ppe_res

    listed = client.get("/plugins").json()["plugins"]
    by_name = {item["name"]: item for item in listed}
    assert by_name["ppe_safety"]["title"] == "安全帽与反光衣合规检测"
    assert by_name["ppe_safety"]["category"] == "安全生产"
    assert by_name["ppe_safety"]["scene"]
    assert by_name["ppe_safety"]["outputs"]
    assert by_name["ppe_safety"]["recommended_sample"]
    assert by_name["defect_inspect"]["requires_base_model"] is False
    assert by_name["ppe_safety"]["requires_base_model"] is True

    # 5. Alibaba IMDS (100.100.100.200) and AWS IPv6 IMDS blocked unconditionally
    for imds in ("http://100.100.100.200/latest", "http://[fd00:ec2::254]/latest"):
        r = client.post(
            "/infer",
            json={
                "algorithm": {**MOCK, "engine": "http", "url": imds},
                "input": {"data": 1},
            },
        )
        assert r.status_code == 400


def test_zero_copy_frame_inference_and_artifact_sync(tmp_path, monkeypatch):
    import asyncio
    import hashlib

    from omni_worker.artifacts import ArtifactSyncer
    from omni_worker.engines import Registry
    from omni_worker.schemas import AlgorithmSpec

    # 1. Zero-copy _frame skips JPEG decode completely for MockEngine / Registry
    reg = Registry()
    frame = np.full((120, 160, 3), 80, np.uint8)
    out = reg.infer(AlgorithmSpec(**MOCK), {"_frame": frame, "annotate": False})
    assert out["frame_width"] == 160 and out["frame_height"] == 120
    assert len(out["detections"]) == 1

    # 2. ArtifactSyncer pulls weight delta by SHA-256 and skips when already up-to-date
    monkeypatch.setenv("OMNI_WEIGHTS_DIR", str(tmp_path / "weights"))
    payload = b"FAKE-ONNX-WEIGHT-BYTES"
    digest = hashlib.sha256(payload).hexdigest()
    downloads = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal downloads
        if request.url.path == "/internal/artifacts/manifest":
            return httpx.Response(
                200,
                json={
                    "version": 3,
                    "weights": [
                        {"name": "synced.onnx", "sha256": digest, "size": len(payload)}
                    ],
                    "plugins": [],
                },
            )
        if request.url.path == "/internal/artifacts/weights/synced.onnx":
            downloads += 1
            return httpx.Response(200, content=payload)
        return httpx.Response(404)

    syncer = ArtifactSyncer()

    async def run_sync():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as ac:
            r1 = await syncer.sync_if_needed(
                3,
                client=ac,
                server_url="http://control-plane",
                auth_header="Bearer secret",
                registry=reg,
                on_weight_changed=lambda _p: None,
                inspect_weight=lambda p: {"name": p.name, "size": p.stat().st_size},
                requested_weight="synced.onnx",
            )
            r2 = await syncer.sync_if_needed(
                3,
                client=ac,
                server_url="http://control-plane",
                auth_header="Bearer secret",
                registry=reg,
                on_weight_changed=lambda _p: None,
                inspect_weight=lambda p: {"name": p.name, "size": p.stat().st_size},
            )
            return r1, r2

    r1, r2 = asyncio.run(run_sync())
    assert r1["synced"] is True
    assert r1["updated_weights"] == ["synced.onnx"]
    assert r1["weight"]["size"] == len(payload)
    assert r2["synced"] is False
    assert downloads == 1
    assert (tmp_path / "weights" / "synced.onnx").read_bytes() == payload


def test_decoupled_stream_mjpeg_and_sse(client, monkeypatch):
    import threading
    import time

    real_infer = worker.app.state.registry.infer

    def slow_infer(spec, data):
        time.sleep(0.25)
        return real_infer(spec, data)

    monkeypatch.setattr(worker.app.state.registry, "infer", slow_infer)
    stream_cfg = {**STREAM, "id": "cam_smooth", "fps": 2.0}
    assert client.post("/streams/start", json=stream_cfg).is_success
    try:
        # Capture loop must run well ahead of slow AI inference
        time.sleep(0.35)
        meta = client.get("/streams/cam_smooth/snapshot?meta_only=true").json()
        assert meta["image"] is None
        assert meta["frames_captured"] >= 4
        assert meta["frames_captured"] > meta["frames_sampled"]

        # Verify MJPEG endpoint yields multiple multipart JPEG frames and closes cleanly on stop
        stopper = threading.Timer(
            0.25, lambda: client.post("/streams/stop", json={"id": "cam_smooth"})
        )
        stopper.start()
        mjpeg_resp = client.get("/streams/cam_smooth/mjpeg?quality=75")
        stopper.join()
        assert mjpeg_resp.status_code == 200
        assert "multipart/x-mixed-replace" in mjpeg_resp.headers["content-type"]
        raw = mjpeg_resp.content
        assert b"Content-Type: image/jpeg" in raw
        assert b"Content-Length:" in raw
        assert raw.count(b"\xff\xd8") >= 2 and raw.count(b"\xff\xd9") >= 2

        # Restart and verify SSE detection metadata endpoint streams JSON without image bytes
        assert client.post("/streams/start", json=stream_cfg).is_success
        time.sleep(0.1)
        stopper2 = threading.Timer(
            0.25, lambda: client.post("/streams/stop", json={"id": "cam_smooth"})
        )
        stopper2.start()
        sse_resp = client.get("/streams/cam_smooth/events")
        stopper2.join()
        assert sse_resp.status_code == 200
        assert "text/event-stream" in sse_resp.headers["content-type"]
        payloads = [
            json.loads(line[5:])
            for line in sse_resp.text.splitlines()
            if line.startswith("data:")
        ]
        assert payloads
        assert payloads[0]["id"] == "cam_smooth"
        assert "image" not in payloads[0]
        assert payloads[0]["frames_captured"] >= 1
    finally:
        client.post("/streams/stop", json={"id": "cam_smooth"})
        assert client.get("/streams/cam_smooth/mjpeg").status_code == 404
        assert client.get("/streams/cam_smooth/events").status_code == 404


def test_stream_multiplex_and_downscale(client):
    import struct
    import threading
    import time

    import cv2

    s1 = {**STREAM, "id": "mux_cam_1", "fps": 2.0}
    s2 = {**STREAM, "id": "mux_cam_2", "fps": 2.0}
    assert client.post("/streams/start", json=s1).is_success
    assert client.post("/streams/start", json=s2).is_success
    try:
        time.sleep(0.2)
        # Verify downscaled MJPEG cache key produces a smaller JPEG frame
        full_enc = worker.app.state.streams.encode_mjpeg_frame(
            "mux_cam_1", quality=75, max_width=0
        )
        small_enc = worker.app.state.streams.encode_mjpeg_frame(
            "mux_cam_1", quality=75, max_width=160
        )
        assert full_enc is not None and small_enc is not None
        small_arr = np.frombuffer(small_enc[1], dtype=np.uint8)
        small_img = cv2.imdecode(small_arr, cv2.IMREAD_COLOR)
        assert small_img is not None and max(small_img.shape[:2]) <= 160

        def _stop_both():
            client.post("/streams/stop", json={"id": "mux_cam_1"})
            client.post("/streams/stop", json={"id": "mux_cam_2"})

        stopper = threading.Timer(0.3, _stop_both)
        stopper.start()
        resp = client.post(
            "/streams/multiplex",
            json={
                "streams": [
                    {
                        "id": "mux_cam_1",
                        "max_width": 160,
                        "max_fps": 12,
                        "quality": 68,
                    },
                    {
                        "id": "mux_cam_2",
                        "max_width": 160,
                        "max_fps": 12,
                        "quality": 68,
                    },
                ]
            },
        )
        stopper.join()
        assert resp.status_code == 200
        assert "application/x-omni-stream-mux" in resp.headers["content-type"]

        # Parse binary mux packets: [1B kind][2B id_len][4B payload_len][id][payload]
        raw = resp.content
        pos = 0
        seen_frames: set[str] = set()
        seen_meta: set[str] = set()
        while pos + 7 <= len(raw):
            kind, id_len, payload_len = struct.unpack("!BHI", raw[pos : pos + 7])
            pos += 7
            sid = raw[pos : pos + id_len].decode("utf-8")
            pos += id_len
            payload = raw[pos : pos + payload_len]
            pos += payload_len
            if kind == 1:
                assert payload[:2] == b"\xff\xd8"
                seen_frames.add(sid)
            elif kind == 2:
                meta = json.loads(payload.decode("utf-8"))
                assert meta["id"] == sid
                seen_meta.add(sid)
        assert {"mux_cam_1", "mux_cam_2"} <= seen_frames
        assert {"mux_cam_1", "mux_cam_2"} <= seen_meta
    finally:
        client.post("/streams/stop", json={"id": "mux_cam_1"})
        client.post("/streams/stop", json={"id": "mux_cam_2"})


def test_exclude_rois_tripwire_schedule_strip_and_padded_crop(client):
    from datetime import datetime

    from omni_worker.engines import IoUTracker, decode, filter_detections
    from omni_worker.streams import _build_keyframes_strip, _in_arming_schedule

    # 1. Exclude ROI polygon filters detections inside masked zone while keeping others
    dets = [
        {
            "label": "person",
            "score": 0.9,
            "box": [10, 10, 30, 30],
        },  # center (20,20) -> inside exclude
        {
            "label": "person",
            "score": 0.85,
            "box": [120, 120, 160, 160],
        },  # center (140,140) -> kept
    ]
    exclude_poly = [[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]]
    kept = filter_detections(dets, 200, 200, exclude_rois=[exclude_poly])
    assert len(kept) == 1
    assert kept[0]["box"] == [120, 120, 160, 160]

    # 2. Tripwire line-crossing detection on IoUTracker
    tracker = IoUTracker(iou_threshold=0.05)
    tripwire = {"points": [[0.5, 0.0], [0.5, 1.0]], "direction": "both"}
    t1 = tracker.update(
        [{"label": "person", "score": 0.9, "box": [60, 40, 110, 90]}],
        now_ts=1.0,
        tripwire=tripwire,
        frame_width=200,
        frame_height=200,
    )
    assert not t1[0].get("crossed_line")
    t2 = tracker.update(
        [{"label": "person", "score": 0.9, "box": [85, 40, 135, 90]}],
        now_ts=2.0,
        tripwire=tripwire,
        frame_width=200,
        frame_height=200,
    )
    assert t2[0].get("crossed_line") is True
    assert t2[0]["dwell_sec"] >= 1.0

    # 3. Arming schedule (daytime + overnight wrap)
    day_sched = [{"days": [1, 2, 3, 4, 5], "start": "08:00", "end": "18:00"}]
    assert _in_arming_schedule(day_sched, datetime(2026, 12, 21, 10, 30)) is True  # Mon
    assert _in_arming_schedule(day_sched, datetime(2026, 12, 21, 20, 0)) is False
    night_sched = [{"days": [1, 2, 3, 4, 5, 6, 7], "start": "22:00", "end": "06:00"}]
    assert _in_arming_schedule(night_sched, datetime(2026, 12, 21, 23, 15)) is True
    assert _in_arming_schedule(night_sched, datetime(2026, 12, 22, 3, 45)) is True
    assert _in_arming_schedule(night_sched, datetime(2026, 12, 22, 12, 0)) is False

    # 4. 3-frame temporal keyframes strip produces valid wide JPEG
    f0 = np.full((120, 160, 3), 40, dtype=np.uint8)
    f1 = np.full((120, 160, 3), 120, dtype=np.uint8)
    f2 = np.full((120, 160, 3), 200, dtype=np.uint8)
    strip_b64 = _build_keyframes_strip([(1.0, f0), (3.0, f1)], f2, 5.0)
    assert strip_b64 is not None
    strip_img = decode(strip_b64)
    assert strip_img.shape[1] == 720 and strip_img.shape[0] == 180


def test_multi_plugin_shared_engine_and_supported_labels(client):
    from omni_worker.schemas import Stream

    # 1. All 6 built-in plugins expose supported_labels & default_vlm_prompt
    plugins_resp = client.get("/plugins").json()["plugins"]
    by_name = {p["name"]: p for p in plugins_resp}
    for required in (
        "object_detect",
        "ppe_safety",
        "fire_smoke",
        "intrusion",
        "traffic_count",
        "defect_inspect",
    ):
        assert required in by_name, f"missing plugin {required}"
        assert len(by_name[required]["supported_labels"]) >= 2
        assert by_name[required]["default_vlm_prompt"]

    # 2. Single stream mounting multiple base-dependent plugins invokes shared base engine ONCE
    stream = Stream.model_validate(
        {
            "id": "multi_plug_cam",
            "name": "多插件共享引擎测试",
            "url": "synthetic",
            "fps": 2.0,
            "threshold": 0.3,
            "cooldown": 5.0,
            "analysis_mode": "hybrid",
            "engine_config": {"engine": "mock", "threshold": 0.25},
            "plugins": [
                {"plugin": "object_detect", "enabled": True, "classes": ["person"]},
                {
                    "plugin": "ppe_safety",
                    "enabled": True,
                    "classes": ["no_helmet", "no_vest"],
                },
                {"plugin": "fire_smoke", "enabled": True, "classes": ["fire", "smoke"]},
            ],
        }
    )
    frame = np.full((240, 320, 3), (30, 30, 35), dtype=np.uint8)

    orig_infer = worker.app.state.registry.infer
    base_calls = 0

    def spy_infer(spec, data):
        nonlocal base_calls
        if spec.engine != "plugin":
            base_calls += 1
        return orig_infer(spec, data)

    worker.app.state.registry.infer = spy_infer
    try:
        out = worker.app.state.streams._infer_stream_frame(stream, frame)
    finally:
        worker.app.state.registry.infer = orig_infer

    assert base_calls == 1, f"expected shared base engine to run once, got {base_calls}"
    assert set(out["active_plugins"]) == {"object_detect", "ppe_safety", "fire_smoke"}
    assert any(
        d.get("plugin") == "object_detect" and d["label"] == "person"
        for d in out["detections"]
    )
    assert any(
        d.get("plugin") == "ppe_safety" and d["label"] in ("no_helmet", "no_vest")
        for d in out["detections"]
    )
    assert "object_detect" in out["plugin_results"]
    assert "ppe_safety" in out["plugin_results"]
    assert "fire_smoke" in out["plugin_results"]

    # 3. Start/stop self-contained small_only & large_only streams without algorithm or pipeline_id
    for mode_id, payload in [
        (
            "sc_small",
            {
                "id": "sc_small",
                "name": "纯小模型流",
                "url": "synthetic",
                "fps": 2.0,
                "threshold": 0.3,
                "cooldown": 5.0,
                "analysis_mode": "small_only",
                "engine_config": {"engine": "mock"},
                "plugins": [
                    {"plugin": "object_detect", "enabled": True, "classes": ["person"]}
                ],
            },
        ),
        (
            "sc_large",
            {
                "id": "sc_large",
                "name": "纯大模型流",
                "url": "synthetic",
                "fps": 1.0,
                "threshold": 0.5,
                "cooldown": 10.0,
                "analysis_mode": "large_only",
                "vlm_review": {"model": "test-vlm", "prompt": "巡检画面异常"},
            },
        ),
    ]:
        r = client.post("/streams/start", json=payload)
        assert r.status_code == 200, r.text
        client.post("/streams/stop", json={"id": mode_id})

    # 5. /crop with pad_ratio expands cropped area
    canvas = np.zeros((200, 200, 3), dtype=np.uint8)
    r_crop = client.post(
        "/crop",
        json={"image": encode(canvas), "box": [50, 50, 100, 100], "pad_ratio": 0.2},
    )
    assert r_crop.status_code == 200
    cropped = decode(r_crop.json()["image"])
    assert cropped.shape[0] == 70 and cropped.shape[1] == 70
