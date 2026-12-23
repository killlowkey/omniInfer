from omni_worker.engines import AlgorithmPlugin, Data, decode


class Plugin(AlgorithmPlugin):
    """Example: flag a person whose box center lies inside a normalized ROI."""

    name = "intrusion"

    def infer(self, data: Data) -> Data:
        h, w = decode(data["image"]).shape[:2] if data.get("image") else (1, 1)
        left, top, right, bottom = getattr(self.spec, "roi", [0, 0, 1, 1])
        matches = []
        for obj in data.get("detections", []):
            x, y, r, b = obj["box"]
            if (
                obj["label"] == "person"
                and left <= (x + r) / (2 * w) <= right
                and top <= (y + b) / (2 * h) <= bottom
            ):
                matches.append(obj)
        return {
            "detections": matches,
            "score": max((d["score"] for d in matches), default=0),
            "intrusion": bool(matches),
        }
