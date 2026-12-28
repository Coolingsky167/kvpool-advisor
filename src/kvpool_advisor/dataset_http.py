"""HTTP upload boundary, independent of the form and capacity estimator."""
from threading import BoundedSemaphore
from urllib.parse import parse_qs, urlsplit

from .dataset_import import MAX_BYTES, import_jsonl
from .dataset_trace import dataset_info

_gate = BoundedSemaphore(1)


def import_dataset(handler):
    # Only the same-origin web UI or a local client can submit a file.
    handler.close_connection = True
    try:
        length = int(handler.headers.get("Content-Length", "0"))
        if not 0 < length <= MAX_BYTES:
            return handler._json({"error": "导入文件为空或超过 192 MiB"}, 413)
        args = parse_qs(urlsplit(handler.path).query, keep_blank_values=True, max_num_fields=2)
        if set(args) - {"mode", "block_size"} or any(len(v) != 1 for v in args.values()):
            raise ValueError("导入选项不完整或重复")
        if not _gate.acquire(blocking=False):
            return handler._json({"error": "正在导入其他数据，请完成后再试"}, 409)
        try:
            ref = import_jsonl(handler.rfile, length, mode=args.get("mode", ["chat"])[0],
                               block_size=int(args.get("block_size", ["512"])[0]))
            info = dataset_info(ref)
        finally:
            _gate.release()
        return handler._json(dict(ref=ref, label=info["trace_label"], block_size=info["block_size"],
                                  total_requests=info["total_requests"]))
    except (ValueError, OverflowError) as exc:
        return handler._json({"error": str(exc)}, 400)
    except OSError:
        return handler._json({"error": "读取或保存轨迹失败，请检查文件和本机可用空间。"}, 400)
