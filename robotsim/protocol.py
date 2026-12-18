from __future__ import annotations

from typing import Any, Dict
import json

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore

PROTOCOL_VERSION = "0.5"


class RPCError(Exception):
    def __init__(self, code: int, message: str, data: Any = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


def jsonable(x: Any) -> Any:
    """Convert numpy arrays/scalars (and nested structures) into JSON-serializable types."""
    if np is not None:
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, (np.float32, np.float64, np.float16)):
            return float(x)
        if isinstance(x, (np.int32, np.int64, np.int16, np.int8)):
            return int(x)
        if isinstance(x, np.bool_):
            return bool(x)

    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    return x


def make_result(msg_id: Any, result: Any) -> Dict[str, Any]:
    return {"id": msg_id, "result": jsonable(result)}


def make_error(msg_id: Any, code: int, message: str, data: Any = None) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"id": msg_id, "error": {"code": code, "message": message}}
    if data is not None:
        payload["error"]["data"] = jsonable(data)
    return payload


def parse_rpc(raw: str) -> Dict[str, Any]:
    try:
        msg = json.loads(raw)
    except Exception as e:
        raise RPCError(-32700, f"Invalid JSON: {e}")

    if not isinstance(msg, dict):
        raise RPCError(-32600, "RPC message must be a JSON object")

    if "method" not in msg or not isinstance(msg["method"], str):
        raise RPCError(-32600, "Missing/invalid `method` (string)")

    # id can be absent for notifications; we support it but prefer id present
    if "params" in msg and msg["params"] is not None and not isinstance(msg["params"], dict):
        raise RPCError(-32602, "`params` must be an object if provided")

    return msg
