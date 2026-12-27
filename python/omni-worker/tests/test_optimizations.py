import base64
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import httpx
import numpy as np
import onnx
import openai
import pytest
from fastapi.testclient import TestClient
from onnx import TensorProto as T
from onnx import helper as h

import omni_worker.app as worker
from omni_worker.engines import (
    IoUTracker,
    OnnxEngine,
    Registry,
    _decode_yolo_outputs,
    _nms_xyxy,
    decode,
    encode,
)
from omni_worker.providers import (
    _UNSUPPORTED_PARAM_CACHE,
    OpenAIAdapter,
    _downscale_image_data_url,
    adapter,
)
from omni_worker.schemas import AlgorithmSpec, Chat, ModelSpec, Stream
from omni_worker.vision_index import COCO_ZH, describe_frame_visuals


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
        c.headers["Authorization"] = "Bearer secret"
        c.messages = messages
        c.event = event
        yield c


def _make_dummy_yolo_onnx(path, *, shape=(1, 84, 10), dtype=T.FLOAT, hw=(16, 16)):
    arr = np.zeros(shape, dtype=np.float32 if dtype == T.FLOAT else np.float16)
    arr[0, 0, 0], arr[0, 1, 0], arr[0, 2, 0], arr[0, 3, 0] = 8.0, 8.0, 6.0, 6.0
    arr[0, 4, 0] = 0.91
    raw_vals = arr.flatten().tolist()
    output = h.make_tensor("out_t", T.FLOAT, list(shape), [float(v) for v in raw_vals])
    node = h.make_node("Constant", [], ["output0"], value=output)
    graph = h.make_graph(
        [node],
        "dummy_yolo",
        [h.make_tensor_value_info("images", dtype, [1, 3, hw[0], hw[1]])],
        [h.make_tensor_value_info("output0", T.FLOAT, list(shape))],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    onnx.save(model, str(path))


def _ref_decode_yolo(raw: np.ndarray, conf_thres: float, iou_thres: float = 0.45):
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    rows, cols = arr.shape
    if rows >= 5 and rows < cols:
        preds = arr.T
        cls_scores = preds[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(preds.shape[0]), cls_ids]
        mask = scores >= conf_thres
        if not np.any(mask):
            return []
        xywh = preds[mask, :4]
        scores = scores[mask]
        cls_ids = cls_ids[mask]
    else:
        cls_scores = arr[:, 5:] * arr[:, 4:5]
        cls_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(rows), cls_ids]
        mask = scores >= conf_thres
        if not np.any(mask):
            return []
        xywh = arr[mask, :4]
        scores = scores[mask]
        cls_ids = cls_ids[mask]
    boxes = np.column_stack(
        [
            xywh[:, 0] - xywh[:, 2] * 0.5,
            xywh[:, 1] - xywh[:, 3] * 0.5,
            xywh[:, 0] + xywh[:, 2] * 0.5,
            xywh[:, 1] + xywh[:, 3] * 0.5,
        ]
    )
    return _nms_xyxy(boxes, scores, cls_ids, conf_thres, iou_thres, 100)


def test_onnx_blob_preprocessing_and_warmup(tmp_path, monkeypatch):
    monkeypatch.setenv("OMNI_WEIGHTS_DIR", str(tmp_path))
    fp32_path = tmp_path / "m_fp32.onnx"
    _make_dummy_yolo_onnx(fp32_path, dtype=T.FLOAT, hw=(32, 32))
    spec = AlgorithmSpec(
        id="onnx_fp32", name="fp32", engine="onnx", path=str(fp32_path)
    )
    eng = OnnxEngine(spec)

    rng = np.random.default_rng(42)
    padded = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    fast_blob = eng._prepare_batch_blob(padded)
    ref_rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    ref_blob = (
        np.ascontiguousarray(ref_rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
    )[None]
    assert fast_blob.dtype == np.float32
    assert fast_blob.shape == (1, 3, 32, 32)
    assert np.allclose(fast_blob, ref_blob, atol=1e-5)

    # fp16 path
    eng._input_type = "tensor(float16)"
    fp16_blob = eng._prepare_batch_blob(padded)
    assert fp16_blob.dtype == np.float16
    assert np.allclose(fp16_blob.astype(np.float32), ref_blob, atol=1e-2)

    # uint8 path
    eng._input_type = "tensor(uint8)"
    u8_blob = eng._prepare_batch_blob(padded)
    assert u8_blob.dtype == np.uint8
    assert np.array_equal(u8_blob[0], ref_rgb.transpose(2, 0, 1))

    # Warmup tolerates session errors without raising
    class BrokenSession:
        def run(self, *_a, **_kw):
            raise RuntimeError("warmup boom")

    eng._input_type = "tensor(float)"
    eng.session = BrokenSession()
    eng._warmup()  # must not raise

    # Batch blob helper matches single blobs
    p2 = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    batched = eng._prepare_batch_blobs([padded, p2])
    assert batched.shape == (2, 3, 32, 32)
    assert np.allclose(batched[0], fast_blob[0], atol=1e-5)


def test_onnx_input_reuse_is_thread_local_and_matches_opencv(tmp_path, monkeypatch):
    monkeypatch.setenv("OMNI_WEIGHTS_DIR", str(tmp_path))
    path = tmp_path / "input.onnx"
    _make_dummy_yolo_onnx(path, hw=(16, 32))
    engine = OnnxEngine(
        AlgorithmSpec(id="input", name="test", engine="onnx", path=str(path))
    )
    pixels = np.arange(16 * 64 * 3, dtype=np.uint8).reshape(16, 64, 3)
    frames = [pixels[:, ::2], pixels[:, 1::2]]
    expected = cv2.dnn.blobFromImages(frames, scalefactor=1 / 255, swapRB=True)
    first = engine._prepare_batch_blob(frames[0])
    assert engine._prepare_batch_blob(frames[0]) is first
    with ThreadPoolExecutor(max_workers=1) as pool:
        second = pool.submit(engine._prepare_batch_blob, frames[1]).result()
    assert not np.shares_memory(first, second)
    np.testing.assert_array_equal(first, expected[:1])
    np.testing.assert_array_equal(second, expected[1:])
    for kind, ref in (
        ("float", expected),
        ("float16", expected.astype(np.float16)),
        ("uint8", np.stack(frames).transpose(0, 3, 1, 2)[:, ::-1]),
    ):
        engine._input_type = f"tensor({kind})"
        got = engine._prepare_batch_blobs(frames)
        assert got.flags.c_contiguous and got.dtype == ref.dtype
        np.testing.assert_array_equal(got, ref)


def test_decode_yolo_outputs_consistency():
    rng = np.random.default_rng(7)
    # YOLOv8/11 [1, 84, 8400]
    v8 = rng.uniform(0.0, 0.2, size=(1, 84, 8400)).astype(np.float32)
    v8[0, :4, :] = rng.uniform(10.0, 600.0, size=(4, 8400)).astype(np.float32)
    for idx, cls_id, sc in [(10, 0, 0.91), (500, 67, 0.77), (1234, 2, 0.45)]:
        v8[0, :4, idx] = [100.0 + idx * 0.1, 150.0, 60.0, 80.0]
        v8[0, 4 + cls_id, idx] = sc
    fast_v8 = _decode_yolo_outputs(v8, 0.25)
    ref_v8 = _ref_decode_yolo(v8, 0.25)
    assert fast_v8 == ref_v8
    assert len(fast_v8) == 3

    # YOLOv5 [1, 25200, 85]
    v5 = rng.uniform(0.0, 0.15, size=(1, 25200, 85)).astype(np.float32)
    v5[0, :, :4] = rng.uniform(10.0, 600.0, size=(25200, 4)).astype(np.float32)
    v5[0, 100, :4] = [200.0, 200.0, 50.0, 80.0]
    v5[0, 100, 4] = 0.9
    v5[0, 100, 5 + 1] = 0.8
    fast_v5 = _decode_yolo_outputs(v5, 0.25)
    ref_v5 = _ref_decode_yolo(v5, 0.25)
    assert fast_v5 == ref_v5
    assert len(fast_v5) == 1
    v5[0, 100, 5 + 2] = 0.8  # ties must keep the first class
    v5[0, 200, :7] = [320, 320, 50, 80, -0.9, -0.6, -0.9]
    assert _decode_yolo_outputs(v5, 0.25) == _ref_decode_yolo(v5, 0.25)

    # End-to-end [1, N, 6]
    e2e = np.array(
        [[[1, 2, 3, 4, 0.1, 0], [5, 6, 20, 30, 0.9, 2], [2, 2, 9, 9, 0.5, 1]]],
        dtype=np.float32,
    )
    fast_e2e = _decode_yolo_outputs(e2e, 0.25)
    assert [d[5] for d in fast_e2e] == [2, 1]


def test_iou_tracker_velocity_ema_and_small_target():
    tracker = IoUTracker(iou_threshold=0.3, max_age_sec=2.5, ema_alpha=0.5)
    # 1. Small fast-moving target: frames 1 & 2 establish velocity, frame 3 skips far enough that IoU == 0
    r1 = tracker.update(
        [{"label": "person", "score": 0.80, "box": [10, 10, 40, 40]}], now_ts=1.0
    )
    tid = r1[0]["track_id"]
    r2 = tracker.update(
        [{"label": "person", "score": 0.80, "box": [30, 10, 60, 40]}], now_ts=1.1
    )
    assert r2[0]["track_id"] == tid
    # Next step jumps +40px (no overlap with [30,10,60,40] -> [70,10,100,40]!), predicted box matches
    r3 = tracker.update(
        [{"label": "person", "score": 0.80, "box": [70, 10, 100, 40]}], now_ts=1.3
    )
    assert r3[0]["track_id"] == tid
    assert r3[0]["dwell_sec"] == pytest.approx(0.3, abs=0.01)

    # 2. EMA confidence smoothing suppresses single-frame spike and dip
    r4 = tracker.update(
        [{"label": "person", "score": 0.20, "box": [72, 10, 102, 40]}], now_ts=1.4
    )
    assert r4[0]["track_id"] == tid
    assert r4[0]["score"] == pytest.approx(0.50, abs=0.01)  # 0.5*0.2 + 0.5*0.8
    r5 = tracker.update(
        [{"label": "person", "score": 0.98, "box": [74, 10, 104, 40]}], now_ts=1.5
    )
    assert r5[0]["score"] == pytest.approx(0.74, abs=0.01)  # 0.5*0.98 + 0.5*0.50

    # 3. Small-target center-distance auxiliary match works on zero-IoU slight jump even without velocity
    t_small = IoUTracker(iou_threshold=0.3)
    s1 = t_small.update(
        [{"label": "cell phone", "score": 0.7, "box": [10, 10, 26, 26]}], now_ts=0.0
    )
    s2 = t_small.update(
        [{"label": "cell phone", "score": 0.7, "box": [28, 10, 44, 26]}], now_ts=0.1
    )
    assert s2[0]["track_id"] == s1[0]["track_id"]

    # 4. Distant target gets a brand-new track_id
    s3 = t_small.update(
        [
            {"label": "cell phone", "score": 0.7, "box": [28, 10, 44, 26]},
            {"label": "cell phone", "score": 0.7, "box": [250, 250, 266, 266]},
        ],
        now_ts=0.2,
    )
    assert len({d["track_id"] for d in s3}) == 2


def test_ppe_safety_white_helmet_truncation_and_calibration(client):
    # 1. White hard-hat on dark background with darker face underneath -> helmet_ok (white)
    white_hat_frame = np.full((260, 180, 3), (38, 42, 48), np.uint8)
    # Person box [40, 40, 140, 240] (bh=200)
    # White helmet crown
    cv2.rectangle(white_hat_frame, (52, 42), (128, 76), (242, 242, 242), -1)
    # Darker face region below helmet
    cv2.rectangle(white_hat_frame, (58, 78), (122, 112), (120, 145, 185), -1)
    # High-vis orange vest
    cv2.rectangle(white_hat_frame, (48, 114), (132, 190), (0, 140, 255), -1)

    res_white = client.post(
        "/infer",
        json={
            "algorithm": {
                "id": "ppe_w",
                "name": "PPE",
                "engine": "plugin",
                "plugin": "ppe_safety",
            },
            "input": {
                "image": encode(white_hat_frame),
                "annotate": False,
                "detections": [
                    {"label": "person", "score": 0.91, "box": [40, 40, 140, 240]}
                ],
            },
        },
    ).json()
    assert res_white["compliant"] is True
    assert res_white["ppe_details"][0]["helmet_type"] == "white"
    assert res_white["score"] == 0.0

    # 2. Person with bare dark hair standing in front of pure white wall -> NOT falsely helmet_ok
    white_wall = np.full((260, 180, 3), (248, 248, 248), np.uint8)
    # Dark hair/head smaller than box top so pure white wall peeks through top
    cv2.rectangle(white_wall, (62, 68), (118, 95), (30, 30, 35), -1)
    cv2.rectangle(white_wall, (62, 95), (118, 128), (130, 155, 195), -1)
    cv2.rectangle(white_wall, (52, 130), (128, 210), (90, 90, 95), -1)

    res_wall = client.post(
        "/infer",
        json={
            "algorithm": {
                "id": "ppe_wall",
                "name": "PPE",
                "engine": "plugin",
                "plugin": "ppe_safety",
            },
            "input": {
                "image": encode(white_wall),
                "annotate": False,
                "detections": [
                    {"label": "person", "score": 0.91, "box": [40, 40, 140, 240]}
                ],
            },
        },
    ).json()
    assert res_wall["compliant"] is False
    assert res_wall["ppe_details"][0]["has_helmet"] is False
    # Calibrated violation score must be strictly below VLM high threshold (0.80), NOT raw 0.91!
    no_helmet = next(d for d in res_wall["detections"] if d["label"] == "no_helmet")
    no_vest = next(d for d in res_wall["detections"] if d["label"] == "no_vest")
    assert 0.35 <= no_helmet["score"] < 0.80
    assert 0.35 <= no_vest["score"] < 0.80

    # 3. Top-edge truncated person (y1 <= 2, short height) gets heavily downweighted into gray zone
    trunc_frame = np.full((300, 200, 3), (40, 40, 45), np.uint8)
    res_trunc = client.post(
        "/infer",
        json={
            "algorithm": {
                "id": "ppe_tr",
                "name": "PPE",
                "engine": "plugin",
                "plugin": "ppe_safety",
            },
            "input": {
                "image": encode(trunc_frame),
                "annotate": False,
                "detections": [
                    {"label": "person", "score": 0.91, "box": [60, 0, 140, 100]}
                ],
            },
        },
    ).json()
    trunc_det = next(d for d in res_trunc["detections"] if d["label"] == "no_helmet")
    assert res_trunc["ppe_details"][0]["truncated"] is True
    assert trunc_det["score"] < no_helmet["score"]
    assert trunc_det["score"] < 0.55

    # 4. Tiny person box also gets downweighted
    res_tiny = client.post(
        "/infer",
        json={
            "algorithm": {
                "id": "ppe_tiny",
                "name": "PPE",
                "engine": "plugin",
                "plugin": "ppe_safety",
            },
            "input": {
                "image": encode(trunc_frame),
                "annotate": False,
                "detections": [
                    {"label": "person", "score": 0.91, "box": [60, 100, 86, 158]}
                ],
            },
        },
    ).json()
    tiny_det = next(d for d in res_tiny["detections"] if d["label"] == "no_helmet")
    assert res_tiny["ppe_details"][0]["low_res"] is True
    assert tiny_det["score"] < 0.50


def test_other_plugins_dedup_and_threshold(client):
    # fire_smoke ignores full-frame uniform orange lighting
    orange_wall = np.full((200, 200, 3), (0, 120, 255), np.uint8)
    fs = client.post(
        "/infer",
        json={
            "algorithm": {
                "id": "fs",
                "name": "FS",
                "engine": "plugin",
                "plugin": "fire_smoke",
            },
            "input": {"image": encode(orange_wall), "annotate": False},
        },
    ).json()
    assert fs["fire_count"] == 0

    # object_detect deduplicates near-identical upstream boxes
    blank = encode(np.zeros((200, 200, 3), np.uint8))
    od = client.post(
        "/infer",
        json={
            "algorithm": {
                "id": "od",
                "name": "OD",
                "engine": "plugin",
                "plugin": "object_detect",
            },
            "input": {
                "image": blank,
                "annotate": False,
                "detections": [
                    {"label": "person", "score": 0.9, "box": [20, 20, 100, 150]},
                    {"label": "person", "score": 0.85, "box": [21, 21, 99, 149]},
                ],
            },
        },
    ).json()
    assert od["total"] == 1

    # intrusion honors per-request threshold override
    intr = client.post(
        "/infer",
        json={
            "algorithm": {
                "id": "intr",
                "name": "I",
                "engine": "plugin",
                "plugin": "intrusion",
                "threshold": 0.2,
            },
            "input": {
                "image": blank,
                "annotate": False,
                "threshold": 0.7,
                "detections": [
                    {"label": "person", "score": 0.5, "box": [20, 20, 100, 150]}
                ],
            },
        },
    ).json()
    assert intr["count"] == 0 and intr["intrusion"] is False

    # defect_inspect clamps negative sensitivity cleanly
    df = client.post(
        "/infer",
        json={
            "algorithm": {
                "id": "df",
                "name": "D",
                "engine": "plugin",
                "plugin": "defect_inspect",
                "params": {"sensitivity": -10},
            },
            "input": {"image": blank, "annotate": False},
        },
    )
    assert df.status_code == 200


async def test_ollama_think_false_cache_and_image_downscale(monkeypatch):
    _UNSUPPORTED_PARAM_CACHE.clear()
    spec = ModelSpec(
        id="ollama-q3",
        name="Qwen3-VL",
        engine="ollama",
        model="qwen3-vl:2b",
        base_url="http://mock-ollama:11434/v1",
    )
    seen_bodies: list[dict] = []

    def mock(request):
        body = json.loads(request.content)
        seen_bodies.append(body)
        if "think" in body or "keep_alive" in body:
            return httpx.Response(
                400, json={"error": {"message": "unknown field think"}}
            )
        return httpx.Response(
            200,
            json={
                "id": "c1",
                "object": "chat.completion",
                "created": 10,
                "model": "qwen3-vl:2b",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": '{"confirmed": true}',
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    monkeypatch.setattr(
        OpenAIAdapter,
        "client",
        lambda self: openai.AsyncOpenAI(
            api_key="local",
            base_url=spec.base_url,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(mock)),
        ),
    )

    provider = adapter(spec)
    big = np.full((960, 1280, 3), 128, np.uint8)
    big_url = f"data:image/jpeg;base64,{encode(big, 90)}"
    small = np.full((240, 320, 3), 90, np.uint8)
    small_url = f"data:image/jpeg;base64,{encode(small, 90)}"

    c = Chat(
        model=spec,
        max_tokens=128,
        reasoning_effort="none",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "check"},
                    {"type": "image_url", "image_url": {"url": big_url}},
                    {"type": "image_url", "image_url": {"url": small_url}},
                ],
            }
        ],
    )
    out1 = [obj async for obj in provider.generate(c)]
    assert out1[0]["text"] == '{"confirmed": true}'
    # 1st call: sent think=False & keep_alive='30m', got 400 mentioning 'think', retried without think;
    # still saw keep_alive, got 400, retried without keep_alive -> 200
    assert seen_bodies[0]["think"] is False
    assert seen_bodies[0]["keep_alive"] == "30m"

    # Check image downscaling: big resized to max_side=640, small passed through verbatim
    sent_content = seen_bodies[0]["messages"][0]["content"]
    sent_big_b64 = sent_content[1]["image_url"]["url"].split(";base64,", 1)[1]
    sent_big_img = decode(sent_big_b64)
    assert max(sent_big_img.shape[:2]) == 640
    assert sent_content[2]["image_url"]["url"] == small_url

    # 2nd call hits _UNSUPPORTED_PARAM_CACHE: zero extra 400 round-trips!
    before = len(seen_bodies)
    out2 = [obj async for obj in provider.generate(c)]
    assert out2[0]["text"] == '{"confirmed": true}'
    assert len(seen_bodies) == before + 1
    assert "think" not in seen_bodies[-1]
    assert "keep_alive" not in seen_bodies[-1]

    # Direct helper check with invalid/tiny mock data URI leaves it untouched
    assert (
        _downscale_image_data_url("data:image/jpeg;base64,YQ==", 640)
        == "data:image/jpeg;base64,YQ=="
    )


def test_vlm_skips_decoding_small_jpegs_and_falls_back_for_unknown_headers(monkeypatch):
    from omni_worker import providers

    decoded = []

    def spy(payload):
        decoded.append(payload)
        return decode(payload)

    monkeypatch.setattr(providers, "decode", spy)
    prefix = "data:image/jpeg;base64,"
    small = prefix + encode(np.zeros((320, 640, 3), np.uint8))
    assert _downscale_image_data_url(small, 640) is small
    assert not decoded

    # A large APP segment hides the frame dimensions beyond the header budget.
    raw = base64.b64decode(encode(np.zeros((800, 400, 3), np.uint8)))
    padded = raw[:2] + b"\xff\xe2\x10\x02" + bytes(4096) + raw[2:]
    for image in (raw, padded):
        url = prefix + base64.b64encode(image).decode()
        assert decode(_downscale_image_data_url(url, 640)).shape == (640, 320, 3)
    assert len(decoded) == 2
    for malformed in ("%%%", "/9j/4QAA", "/9j/"):
        assert _downscale_image_data_url(prefix + malformed, 640) == prefix + malformed


def test_crop_batch_and_max_side(client):
    canvas = np.full((800, 1000, 3), 120, np.uint8)
    b64 = encode(canvas)

    # /crop/batch decodes once and returns scaled patches
    rb = client.post(
        "/crop/batch",
        json={
            "image": b64,
            "boxes": [[0, 0, 500, 400], [600, 200, 800, 400]],
            "pad_ratio": 0.15,
            "max_side": 320,
        },
    )
    assert rb.status_code == 200
    imgs = rb.json()["images"]
    assert len(imgs) == 2
    p0 = decode(imgs[0])
    p1 = decode(imgs[1])
    assert max(p0.shape[:2]) == 320
    assert max(p1.shape[:2]) <= 320

    # /crop honors default max_side=384
    rc = client.post(
        "/crop",
        json={"image": b64, "box": [0, 0, 800, 600]},
    )
    assert rc.status_code == 200
    pc = decode(rc.json()["image"])
    assert max(pc.shape[:2]) == 384


def test_vision_index_coco_and_describe_endpoint(client):
    assert len(COCO_ZH) == 80
    for key, zh in [
        ("person", "人"),
        ("cell phone", "手机"),
        ("laptop", "电脑"),
        ("tv", "显示器"),
        ("chair", "椅子"),
        ("backpack", "背包"),
        ("handbag", "手提包"),
        ("suitcase", "行李箱"),
        ("bottle", "水瓶"),
        ("cup", "水杯"),
        ("car", "汽车"),
        ("keyboard", "键盘"),
        ("mouse", "鼠标"),
        ("book", "书"),
    ]:
        assert zh in COCO_ZH[key]

    # Synthetic scene: person wearing WHITE upper shirt + BLACK pants holding CELL PHONE + BLACK backpack + WHITE car
    frame = np.full((360, 480, 3), (95, 110, 90), np.uint8)
    # Person [80, 40, 220, 320] (h=280, w=140)
    # Head
    cv2.rectangle(frame, (125, 45), (175, 95), (130, 160, 200), -1)
    # White upper garment (torso: y=100..200)
    cv2.rectangle(frame, (92, 100), (208, 200), (245, 245, 245), -1)
    # Black lower garment (legs: y=200..310)
    cv2.rectangle(frame, (100, 200), (200, 310), (20, 20, 22), -1)
    # Cell phone near person hand
    cv2.rectangle(frame, (188, 150), (212, 188), (25, 25, 30), -1)
    # Black backpack nearby
    cv2.rectangle(frame, (55, 110), (105, 190), (25, 25, 28), -1)
    # White car on the right
    cv2.rectangle(frame, (300, 180), (455, 280), (242, 242, 244), -1)

    dets = [
        {"label": "person", "score": 0.92, "box": [80, 40, 220, 320]},
        {"label": "cell phone", "score": 0.81, "box": [188, 150, 212, 188]},
        {"label": "backpack", "score": 0.76, "box": [55, 110, 105, 190]},
        {"label": "car", "score": 0.88, "box": [300, 180, 455, 280]},
    ]
    desc = describe_frame_visuals(frame, dets)
    assert set(desc.keys()) == {
        "objects",
        "object_zh",
        "colors",
        "person_attributes",
        "tags",
        "caption",
        "image_feature_version",
        "dhash",
        "color_hist",
        "latency_ms",
    }
    assert desc["image_feature_version"] == 1
    assert len(desc["dhash"]) == 16 and all(
        c in "0123456789abcdef" for c in desc["dhash"]
    )
    assert len(desc["color_hist"]) == 48 and all(
        0.0 <= v <= 1.0 for v in desc["color_hist"]
    )
    assert "person" in desc["objects"] and "cell phone" in desc["objects"]
    assert "人" in desc["object_zh"] and "手机" in desc["object_zh"]
    assert "白色" in desc["colors"] and "黑色" in desc["colors"]
    pa = desc["person_attributes"][0]
    assert pa["upper_color"] == "白色"
    assert pa["lower_color"] == "黑色"
    assert pa["has_phone"] is True
    assert pa["has_bag"] is True
    for tag in (
        "人",
        "手机",
        "白色衣服",
        "白色上衣",
        "白衣",
        "黑色裤子",
        "手持手机",
        "背背包",
        "白色汽车",
    ):
        assert tag in desc["tags"], f"missing tag {tag} in {desc['tags']}"
    assert "白色上衣" in desc["caption"] and "手持手机" in desc["caption"]

    # Endpoint /vision/describe with explicit detections
    r = client.post(
        "/vision/describe",
        json={"image": encode(frame), "detections": dets},
    )
    assert r.status_code == 200
    body = r.json()
    assert "白色衣服" in body["tags"] and "手机" in body["tags"]

    # Endpoint /vision/describe without detections gracefully falls back when no local detector
    import omni_worker.app as app_mod

    orig_get = app_mod._get_local_detector
    app_mod._get_local_detector = lambda: None
    try:
        r_fb = client.post("/vision/describe", json={"image": encode(frame)})
        assert r_fb.status_code == 200
        fb = r_fb.json()
        assert fb["objects"] == []
        assert "caption" in fb and isinstance(fb["latency_ms"], float)
        assert len(fb["dhash"]) == 16 and len(fb["color_hist"]) == 48
    finally:
        app_mod._get_local_detector = orig_get

    # Compression stability vs same-color different-layout discrimination
    ok, enc_buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 45])
    assert ok
    compressed = cv2.imdecode(enc_buf, cv2.IMREAD_COLOR)
    desc_comp = describe_frame_visuals(compressed, [])
    d_orig = int(desc["dhash"], 16)
    d_comp = int(desc_comp["dhash"], 16)
    hamming_comp = (d_orig ^ d_comp).bit_count()
    hist_inter_comp = sum(
        min(a, b) for a, b in zip(desc["color_hist"], desc_comp["color_hist"])
    ) / max(sum(desc["color_hist"]), sum(desc_comp["color_hist"]))

    # Rearrange the exact same pixels across quadrants (same global palette, different layout)
    rearranged = np.rot90(np.flipud(frame), 1)
    desc_rearr = describe_frame_visuals(rearranged, [])
    d_rearr = int(desc_rearr["dhash"], 16)
    hamming_rearr = (d_orig ^ d_rearr).bit_count()
    hist_inter_rearr = sum(
        min(a, b) for a, b in zip(desc["color_hist"], desc_rearr["color_hist"])
    ) / max(sum(desc["color_hist"]), sum(desc_rearr["color_hist"]))
    assert hamming_comp <= 4, f"JPEG compression drifted dHash too far: {hamming_comp}"
    assert hamming_rearr > hamming_comp + 8, (
        f"rearranged layout should differ from compressed original: {hamming_rearr} vs {hamming_comp}"
    )
    assert hist_inter_comp >= 0.90, (
        f"JPEG compression drifted color_hist too far: {hist_inter_comp}"
    )
    assert hist_inter_comp > hist_inter_rearr, (
        f"compressed hist {hist_inter_comp} should beat rearranged {hist_inter_rearr}"
    )

    # Distinct spatial layout with identical global color ratios (top-red/bottom-blue vs flipped)
    split_a = np.zeros((160, 160, 3), np.uint8)
    split_a[:80, :] = (30, 30, 220)  # red top (BGR)
    split_a[80:, :] = (220, 60, 30)  # blue bottom (BGR)
    split_b = np.flipud(split_a)
    ha = describe_frame_visuals(split_a, [])["color_hist"]
    hb = describe_frame_visuals(split_b, [])["color_hist"]
    hist_swapped = sum(min(a, b) for a, b in zip(ha, hb)) / max(sum(ha), sum(hb))
    assert hist_swapped <= 0.20, (
        f"2x2 spatial hist must separate flipped layouts: {hist_swapped}"
    )


def test_stream_preserves_all_detections_for_visual_index(client):
    # Prepare synthetic frame where person wears white shirt and holds phone
    frame = np.full((240, 320, 3), (80, 90, 85), np.uint8)
    cv2.rectangle(frame, (80, 75), (160, 145), (245, 245, 245), -1)  # white shirt
    cv2.rectangle(frame, (85, 145), (155, 215), (20, 20, 22), -1)  # black pants

    s = Stream.model_validate(
        {
            "id": "vi_cam",
            "name": "视觉索引流",
            "url": "synthetic",
            "fps": 5.0,
            "threshold": 0.3,
            "cooldown": 0.0,
            "classes": ["person"],
            "algorithm": {"id": "vi_mock", "name": "M", "engine": "mock"},
        }
    )

    orig_infer = Registry.infer

    def fake_infer(self, spec, data):
        if spec.id == "vi_mock":
            return {
                "detections": [
                    {"label": "person", "score": 0.9, "box": [70, 30, 170, 220]},
                    {"label": "cell phone", "score": 0.8, "box": [135, 100, 155, 130]},
                ],
                "score": 0.9,
                "engine": "mock",
                "frame_width": 320,
                "frame_height": 240,
            }
        return orig_infer(self, spec, data)

    Registry.infer = fake_infer
    try:
        out = worker.app.state.streams._infer_stream_frame(s, frame)
    finally:
        Registry.infer = orig_infer

    assert {d["label"] for d in out["all_detections"]} == {"person", "cell phone"}

    # Verify _dispatch_trigger emits trigger_input["visual_index"] without extra YOLO call
    import asyncio

    from omni_worker.streams import RealtimeStreamState

    state = RealtimeStreamState(stream=s, engine="mock")
    client.messages.clear()

    async def _run():
        await worker.app.state.streams._dispatch_trigger(
            state,
            frame,
            [{"label": "person", "score": 0.9, "box": [70, 30, 170, 220]}],
            0.9,
            320,
            240,
            all_detections=out["all_detections"],
        )

    asyncio.run(_run())
    triggers = [p for path, p in client.messages if path == "/internal/trigger"]
    assert triggers
    vi = triggers[-1]["input"]["visual_index"]
    assert "人" in vi["tags"] and "手机" in vi["tags"] and "白色衣服" in vi["tags"]
    assert vi["person_attributes"][0]["has_phone"] is True
    assert vi["person_attributes"][0]["upper_color"] == "白色"
    assert vi["latency_ms"] >= 0.0
    assert time.monotonic() > 0.0


def test_vision_index_indoor_white_folds_layered_and_gray_purity():
    # 1. Indoor shaded white shirt with gray folds & dark shadow (simulating CCTV exposure)
    # Person box [20, 10, 120, 210] -> upper crop y=54..122, x=42..98 (56x68)
    shaded = np.full((220, 140, 3), (90, 95, 90), np.uint8)
    # Upper garment: ~42% mid-gray fold (130), ~35% shaded white (162), ~23% dark crease (45)
    shaded[54:83, 42:98] = (130, 130, 130)
    shaded[83:107, 42:98] = (162, 162, 162)
    shaded[107:122, 42:98] = (45, 45, 45)
    d_shaded = describe_frame_visuals(
        shaded, [{"label": "person", "score": 0.9, "box": [20, 10, 120, 210]}]
    )
    assert d_shaded["person_attributes"][0]["upper_color"] == "白色"
    assert "白色衣服" in d_shaded["tags"]
    assert "白色上衣" in d_shaded["tags"]
    assert "白衣" in d_shaded["tags"]

    # 2. Layered outfit: black jacket (~55%) + white inner shirt (~45%)
    layered = np.full((220, 140, 3), (90, 95, 90), np.uint8)
    layered[54:122, 42:98] = (28, 28, 30)  # black outer jacket
    layered[54:122, 60:85] = (210, 210, 210)  # white inner shirt strip (~45%)
    d_layered = describe_frame_visuals(
        layered, [{"label": "person", "score": 0.9, "box": [20, 10, 120, 210]}]
    )
    assert d_layered["person_attributes"][0]["upper_color"] == "黑色"
    for tag in ("黑色衣服", "白色衣服", "白色上衣", "白衣"):
        assert tag in d_layered["tags"], f"missing {tag} in {d_layered['tags']}"

    # 3. Pure mid-gray RGB(128,128,128) must remain gray (no false white)
    pure_gray = np.full((220, 140, 3), (128, 128, 128), np.uint8)
    d_gray = describe_frame_visuals(
        pure_gray, [{"label": "person", "score": 0.9, "box": [20, 10, 120, 210]}]
    )
    assert d_gray["person_attributes"][0]["upper_color"] == "灰色"
    assert "白色衣服" not in d_gray["tags"]

    # 4. Pure black RGB(30,30,30) must remain black (no false white)
    pure_black = np.full((220, 140, 3), (30, 30, 30), np.uint8)
    d_black = describe_frame_visuals(
        pure_black, [{"label": "person", "score": 0.9, "box": [20, 10, 120, 210]}]
    )
    assert d_black["person_attributes"][0]["upper_color"] == "黑色"
    assert "白色衣服" not in d_black["tags"]


def test_vision_index_beige_not_white_noise_filter_and_tag_priority():
    # 1. Warm beige / light-brown hoodie (HSV S~36..44, V~160..172) must NOT be tagged as white
    beige = np.full((220, 140, 3), (126, 148, 168), np.uint8)  # warm beige/tan in BGR
    d_beige = describe_frame_visuals(
        beige, [{"label": "person", "score": 0.88, "box": [20, 10, 120, 210]}]
    )
    assert d_beige["person_attributes"][0]["upper_color"] != "白色"
    assert "白色上衣" not in d_beige["tags"]
    assert "白色衣服" not in d_beige["tags"]

    # Light-brown jacket (BGR ~(95, 118, 138), H~16, S~80, V~138)
    light_brown = np.full((220, 140, 3), (95, 118, 138), np.uint8)
    d_brown = describe_frame_visuals(
        light_brown, [{"label": "person", "score": 0.9, "box": [20, 10, 120, 210]}]
    )
    assert d_brown["person_attributes"][0]["upper_color"] == "棕色"
    assert "白色上衣" not in d_brown["tags"]

    # 2. Noise filtering: low-score / huge non-person background false detections removed,
    #    while small cell phone >=0.20, person >=0.25, and score-less synthetic boxes are kept
    scene = np.full((360, 640, 3), (80, 85, 80), np.uint8)
    cv2.rectangle(scene, (290, 120), (390, 220), (242, 242, 242), -1)  # white shirt
    cv2.rectangle(scene, (295, 220), (385, 340), (22, 22, 24), -1)  # black pants
    cv2.rectangle(scene, (490, 250), (560, 330), (30, 30, 220), -1)  # red chair
    noisy_dets = [
        {
            "label": "refrigerator",
            "score": 0.36,
            "box": [0, 0, 285, 355],
        },  # low-score huge pillar
        {
            "label": "refrigerator",
            "score": 0.58,
            "box": [0, 0, 290, 355],
        },  # >=35% area & score<0.65
        {"label": "book", "score": 0.31, "box": [320, 200, 360, 240]},  # generic <0.42
        {"label": "person", "score": 0.22, "box": [10, 10, 50, 90]},  # person <0.25
        {"label": "person", "score": 0.85, "box": [280, 60, 400, 350]},  # valid person
        {
            "label": "cell phone",
            "score": 0.22,
            "box": [350, 165, 372, 195],
        },  # small phone >=0.20
        {
            "label": "chair",
            "score": 0.55,
            "box": [490, 250, 560, 330],
        },  # valid generic >=0.42
        {"label": "laptop", "box": [430, 180, 480, 220]},  # no score -> kept for compat
    ]
    desc = describe_frame_visuals(scene, noisy_dets)
    assert "refrigerator" not in desc["objects"]
    assert "冰箱" not in desc["tags"]
    assert "book" not in desc["objects"]
    assert len(desc["person_attributes"]) == 1
    assert "cell phone" in desc["objects"]
    assert "chair" in desc["objects"]
    assert "laptop" in desc["objects"]

    # High-score huge non-person/non-vehicle (0.72 < 0.85) is filtered; >=0.85 stays allowed
    d_mid_big = describe_frame_visuals(
        scene,
        [{"label": "refrigerator", "score": 0.72, "box": [0, 0, 290, 355]}],
    )
    assert "refrigerator" not in d_mid_big["objects"]
    assert "冰箱" not in d_mid_big["tags"]

    d_hi_big = describe_frame_visuals(
        scene,
        [{"label": "refrigerator", "score": 0.88, "box": [0, 0, 290, 355]}],
    )
    assert "refrigerator" in d_hi_big["objects"]

    # Large vehicles (car/bus/truck) are exempt from the >=35% area / 0.85 filter
    d_big_car = describe_frame_visuals(
        scene,
        [{"label": "car", "score": 0.55, "box": [0, 0, 290, 355]}],
    )
    assert "car" in d_big_car["objects"]

    # 3. Tag priority ordering: garment/action/colored-object before primary nouns, synonyms last
    tags = desc["tags"]
    assert tags[:3] == ["白色上衣", "手持手机", "黑色裤子"]
    assert tags.index("红色椅子") < tags.index("人")
    assert tags.index("人") < tags.index("人员")
    assert tags.index("手机") < tags.index("人员")
    # Synonym "人员" must never sit right next to "人" at the front
    assert not (tags[0] == "人" and tags[1] == "人员")

    # Even without colors/actions, primary nouns precede synonym expansions
    plain = np.full((240, 320, 3), (70, 90, 110), np.uint8)
    d_plain = describe_frame_visuals(
        plain,
        [
            {"label": "person", "score": 0.9, "box": [40, 40, 120, 200]},
            {"label": "keyboard", "score": 0.6, "box": [180, 150, 260, 190]},
        ],
    )
    assert (
        d_plain["tags"].index("人")
        < d_plain["tags"].index("键盘")
        < d_plain["tags"].index("人员")
    )


async def test_openai_adapter_downscales_images_off_event_loop(monkeypatch):
    import asyncio

    import omni_worker.providers as prov_mod

    offloaded: list[str] = []
    orig_to_thread = asyncio.to_thread

    async def spy_to_thread(fn, *args, **kwargs):
        offloaded.append(getattr(fn, "__name__", str(fn)))
        return await orig_to_thread(fn, *args, **kwargs)

    monkeypatch.setattr(prov_mod.asyncio, "to_thread", spy_to_thread)

    def mock(request):
        return httpx.Response(
            200,
            json={
                "id": "c_async",
                "object": "chat.completion",
                "created": 10,
                "model": "qwen3-vl:2b",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    spec = ModelSpec(id="oll-t", name="T", engine="ollama", model="qwen3-vl:2b")
    monkeypatch.setattr(
        OpenAIAdapter,
        "client",
        lambda self: openai.AsyncOpenAI(
            api_key="local",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(mock)),
        ),
    )

    big = np.full((800, 1000, 3), 120, np.uint8)
    c = Chat(
        model=spec,
        max_tokens=32,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{encode(big, 85)}"
                        },
                    }
                ],
            }
        ],
    )
    out = [obj async for obj in adapter(spec).generate(c)]
    assert out[0]["text"] == "ok"
    assert "_downscale_messages_images" in offloaded


def test_shared_onnx_session_cache_and_hal_devices_ttl(tmp_path, monkeypatch):
    from omni_worker import hal
    from omni_worker.engines import (
        clear_shared_onnx_sessions,
        get_cached_onnx_weight_meta,
    )

    monkeypatch.setenv("OMNI_WEIGHTS_DIR", str(tmp_path))
    model_path = tmp_path / "shared_test.onnx"
    _make_dummy_yolo_onnx(model_path, dtype=T.FLOAT, hw=(32, 32))
    clear_shared_onnx_sessions()

    s1 = AlgorithmSpec(id="alg_a", name="A", engine="onnx", path=str(model_path))
    s2 = AlgorithmSpec(id="alg_b", name="B", engine="onnx", path=str(model_path))
    eng1 = OnnxEngine(s1)
    eng2 = OnnxEngine(s2)
    assert eng1.session is eng2.session

    meta = get_cached_onnx_weight_meta(model_path)
    assert meta is not None
    assert meta[1] == [1, 3, 32, 32]

    clear_shared_onnx_sessions(model_path)
    assert get_cached_onnx_weight_meta(model_path) is None

    calls = 0

    def fake_probe():
        nonlocal calls
        calls += 1
        return [{"kind": "cpu", "name": "mock", "free_mb": 100, "total_mb": 200}]

    monkeypatch.setattr(hal, "detectors", [fake_probe])
    hal.clear_devices_cache()
    d1 = hal.devices()
    d2 = hal.devices()
    assert calls == 1
    assert d1 == d2
    d1[0]["name"] = "mutated"
    assert hal.devices()[0]["name"] == "mock"
    hal.devices(force=True)
    assert calls == 2
    hal.clear_devices_cache()
