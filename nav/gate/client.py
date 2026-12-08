"""HTTP client for ``perception.server``: ``ping(url)`` and ``verify(url, rgb, mask, target, request_id, timeout)``."""
import base64
import json
import urllib.error
import urllib.request

import cv2
import numpy as np

PROTOCOL = 1


def _call(url, path, payload=None, timeout=10.0):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url.rstrip("/") + path, data=data,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        return json.loads(error.read())


def ping(url, timeout=10.0):
    """The server's /health; raises when it is down or speaks another protocol."""
    reply = _call(url, "/health", timeout=timeout)
    if reply.get("protocol") != PROTOCOL:
        raise RuntimeError(f"perception server at {url}: protocol {reply.get('protocol')} != {PROTOCOL}")
    if not reply.get("ok"):
        raise RuntimeError(f"perception server at {url}: model worker died {reply.get('workers')}")
    return reply


def encode_png(image):
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("PNG encoding failed")
    return base64.b64encode(data.tobytes()).decode("ascii")


def verify(url, rgb, mask, target, request_id, timeout):
    """POST /verify; returns {ok, verdict}. Raises on transport or server errors."""
    payload = {"protocol": PROTOCOL, "request_id": request_id, "target": target,
               "vocabulary": None,
               "image": encode_png(cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)),
               "mask": encode_png(((np.asarray(mask) > 0) * 255).astype(np.uint8))}
    reply = _call(url, "/verify", payload, timeout=timeout)
    if not reply.get("ok"):
        raise RuntimeError(f"perception server: {reply.get('error')}")
    return reply
