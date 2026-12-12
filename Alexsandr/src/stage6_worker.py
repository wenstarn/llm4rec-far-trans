"""Run PyTorch in a process that never prepares or evaluates FAR-Trans data."""

import json
import subprocess
import sys
import traceback
from types import SimpleNamespace


class WorkerOOM(RuntimeError):
    pass


class ModelWorker:
    def __init__(self):
        self.process = subprocess.Popen(
            [sys.executable, "-X", "faulthandler", "-m", "src.stage6_worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        self.torch = SimpleNamespace(
            cuda=SimpleNamespace(
                OutOfMemoryError=WorkerOOM,
                empty_cache=lambda: self.call("empty_cache"),
                max_memory_allocated=lambda: self.call("peak_vram"),
            )
        )

    def call(self, operation, *args):
        process = self.process
        try:
            process.stdin.write(json.dumps([operation, args]) + "\n")
            process.stdin.flush()
            line = process.stdout.readline()
        except (BrokenPipeError, OSError):
            line = ""
        if not line:
            code = process.wait()
            raise NativeWorkerExit(f"Stage 6 PyTorch worker exited with status {code}")
        response = json.loads(line)
        if "error" in response:
            kind = {"OutOfMemoryError": WorkerOOM, "ValueError": ValueError}
            raise kind.get(response["kind"], RuntimeError)(response["error"])
        return response["result"]

    def point(self, instruction, pairs):
        return self.call("point", instruction, pairs)

    def generate(self, prompt, max_new_tokens):
        return self.call("generate", prompt, max_new_tokens)

    def close(self):
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        finally:
            self.process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *_exception):
        self.close()


class NativeWorkerExit(RuntimeError):
    pass


def serve():
    import torch

    # Keep model and library output away from the response stream.
    replies = sys.stdout
    sys.stdout = sys.stderr
    engine = None
    for line in sys.stdin.buffer:
        operation, args = json.loads(line)
        try:
            if operation == "probe":
                available = torch.cuda.is_available()
                requested = args[0]
                device = ("cuda" if available else "cpu") if requested == "auto" else requested
                if device == "cuda" and not available:
                    raise RuntimeError("CUDA unavailable in this uv environment")
                if device == "cuda":
                    (torch.ones(8, device="cuda") * 2).sum().item()
                result = {
                    "device": device,
                    "cuda_build": torch.version.cuda,
                    "gpu": torch.cuda.get_device_name(0) if available else None,
                    "gpu_free_and_total": list(torch.cuda.mem_get_info()) if available else None,
                }
            elif operation == "load":
                from .stage6_models import Qwen

                engine = Qwen(*args)
                result = {"identity": engine.identity, "timing": engine.timing}
            elif operation == "point":
                result = engine.point(*args)
            elif operation == "generate":
                result = engine.generate(*args)
            elif operation == "peak_vram":
                result = torch.cuda.max_memory_allocated()
            elif operation == "empty_cache":
                torch.cuda.empty_cache()
                result = None
            else:
                raise ValueError(f"Unknown Stage 6 worker operation: {operation}")
            response = {"result": result}
        except Exception as error:  # noqa: BLE001 - report the worker exception to its caller
            if not isinstance(error, (ValueError, torch.cuda.OutOfMemoryError)):
                traceback.print_exc()
            response = {"error": str(error), "kind": type(error).__name__}
        replies.write(json.dumps(response) + "\n")
        replies.flush()


if __name__ == "__main__":
    serve()
