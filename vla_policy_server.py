#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field


PALIGEMMA_HF_ID = "google/paligemma-3b-pt-224"
SUPPORTED_VLA_MODELS = ("lerobot/pi05_base", "lerobot/xvla-base")
MODEL_ALIASES = {
    "lerobot/xvla_base": "lerobot/xvla-base",
    "xvla_base": "lerobot/xvla-base",
    "xvla-base": "lerobot/xvla-base",
    "pi05_base": "lerobot/pi05_base",
}


class PredictRequest(BaseModel):
    image_jpeg_base64: str = ""
    state: list[float] = Field(default_factory=list)
    task: str = ""
    reset: bool = False


class PredictResponse(BaseModel):
    action: list[float] | None = None
    actions: list[list[float]] | None = None
    latency_ms: float = 0.0
    status: str = "ok"
    error: str = ""


@dataclass
class ServerState:
    model_id: str
    policy_path: Path
    lerobot_root: Path
    local_model_path: Path | None
    pi0_base_path: Path | None
    paligemma_path: Path | None
    device: str
    dtype: str
    task_default: str
    policy: Any = None
    preprocessor: Any = None
    postprocessor: Any = None
    predict_action: Any = None
    torch_device: Any = None
    image_key: str = "observation.images.front"
    ready: bool = False
    error: str = ""


app = FastAPI(title="VLA Policy Server", version="0.1.0")
STATE: ServerState | None = None


@app.get("/health")
def health() -> dict[str, Any]:
    state = _state()
    return {
        "ready": state.ready,
        "model_id": state.model_id,
        "supported_models": list(SUPPORTED_VLA_MODELS),
        "policy_path": str(state.policy_path),
        "local_model_path": str(state.local_model_path) if state.local_model_path else "",
        "device": state.device,
        "dtype": state.dtype,
        "image_key": state.image_key,
        "offline": os.environ.get("HF_HUB_OFFLINE", ""),
        "error": state.error,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    state = _state()
    started = time.perf_counter()
    if not state.ready:
        return PredictResponse(status="error", error=state.error or "server is not ready")
    try:
        if request.reset:
            _reset_policy_state(state)
            return PredictResponse(status="reset", latency_ms=(time.perf_counter() - started) * 1000.0)

        if len(request.state) != 6:
            raise ValueError(f"state must contain 6 SO101 joint values, got {len(request.state)}")
        rgb = _decode_jpeg_rgb(request.image_jpeg_base64)
        observation = {
            state.image_key: rgb,
            "observation.state": np.asarray(request.state, dtype=np.float32),
        }
        amp_context = _autocast_context(state)
        with amp_context:
            action_tensor = state.predict_action(
                observation=observation,
                policy=state.policy,
                device=state.torch_device,
                preprocessor=state.preprocessor,
                postprocessor=state.postprocessor,
                use_amp=False,
                task=request.task or state.task_default,
                robot_type="so101_follower",
            )
        action = action_tensor.squeeze(0).detach().cpu().numpy().astype(np.float32).tolist()
        latency_ms = (time.perf_counter() - started) * 1000.0
        return PredictResponse(action=action, actions=[action], latency_ms=latency_ms, status="ok")
    except Exception as exc:
        latency_ms = (time.perf_counter() - started) * 1000.0
        return PredictResponse(status="error", error=str(exc), latency_ms=latency_ms)


def main() -> None:
    parser = argparse.ArgumentParser(description="FastAPI bridge server for remote VLA inference.")
    parser.add_argument("--model-id", default="lerobot/pi05_base", help="Hugging Face id or report id, e.g. lerobot/pi05_base or lerobot/xvla-base.")
    parser.add_argument("--policy-path", type=Path, default=None, help="Local pretrained_model/checkpoint folder. Kept for pi0-compatible usage.")
    parser.add_argument("--local-model-path", type=Path, default=None, help="Local downloaded model folder for --model-id.")
    parser.add_argument("--lerobot-root", type=Path, required=True)
    parser.add_argument("--pi0-base-path", type=Path, default=None)
    parser.add_argument("--paligemma-path", type=Path, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5556)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--task-default", default="")
    args = parser.parse_args()
    model_id = _normalize_model_id(args.model_id)
    policy_path = args.policy_path or args.local_model_path or Path(model_id)

    global STATE
    STATE = ServerState(
        model_id=model_id,
        policy_path=policy_path.expanduser() if isinstance(policy_path, Path) else Path(str(policy_path)),
        lerobot_root=args.lerobot_root.expanduser(),
        local_model_path=args.local_model_path.expanduser() if args.local_model_path else None,
        pi0_base_path=args.pi0_base_path.expanduser() if args.pi0_base_path else None,
        paligemma_path=args.paligemma_path.expanduser() if args.paligemma_path else None,
        device=args.device,
        dtype=args.dtype,
        task_default=args.task_default,
    )
    _load_server_state(STATE)
    uvicorn.run(app, host=args.host, port=args.port)


def _state() -> ServerState:
    if STATE is None:
        raise RuntimeError("server state has not been initialized")
    return STATE


def _normalize_model_id(model_id: str) -> str:
    text = str(model_id).strip()
    return MODEL_ALIASES.get(text, text)


def _autocast_context(state: ServerState):
    if state.torch_device is None or state.torch_device.type != "cuda" or state.dtype == "float32":
        return nullcontext()
    torch_dtype = getattr(torch, state.dtype)
    return torch.autocast(device_type="cuda", dtype=torch_dtype)


def _load_server_state(state: ServerState) -> None:
    try:
        _configure_lerobot_import(state.lerobot_root)
        _install_local_model_redirects(state.model_id, state.local_model_path, state.paligemma_path, state.pi0_base_path)
        _patch_saved_json_references(state.policy_path, state.model_id, state.local_model_path, state.paligemma_path, state.pi0_base_path)

        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        from lerobot.utils.control_utils import predict_action

        policy_ref = str(state.policy_path)
        cfg = PreTrainedConfig.from_pretrained(policy_ref, local_files_only=True)
        cfg.device = state.device
        policy_cls = get_policy_class(cfg.type)
        policy = _load_policy(policy_cls, cfg, state)
        torch_dtype = getattr(torch, state.dtype)
        try:
            policy.to(device=state.device, dtype=torch_dtype)
        except TypeError:
            policy.to(state.device)
            if torch_dtype is not torch.float32:
                try:
                    policy.to(dtype=torch_dtype)
                except Exception as exc:
                    print(f"dtype conversion warning: {exc}")
        policy.eval()

        preprocessor, postprocessor = make_pre_post_processors(
            policy.config,
            pretrained_path=policy_ref,
            preprocessor_overrides={"device_processor": {"device": state.device}},
            postprocessor_overrides={"device_processor": {"device": state.device}},
        )

        state.policy = policy
        state.preprocessor = preprocessor
        state.postprocessor = postprocessor
        state.predict_action = predict_action
        state.torch_device = torch.device(state.device)
        state.image_key = _select_image_key(policy.config)
        state.ready = True
        print(f"VLA policy server ready on {state.device}; model_id={state.model_id}; image_key={state.image_key}")
    except Exception as exc:
        state.error = str(exc)
        state.ready = False
        print(f"VLA policy server failed to load: {exc}")
        raise


def _configure_lerobot_import(lerobot_root: Path) -> None:
    src = lerobot_root / "src"
    import_path = src if src.exists() else lerobot_root
    sys.path.insert(0, str(import_path))


def _install_local_model_redirects(
    model_id: str,
    local_model_path: Path | None,
    paligemma_path: Path | None,
    pi0_base_path: Path | None,
) -> None:
    try:
        import transformers
    except Exception:
        return

    def redirect_name(name):
        text = str(name)
        if paligemma_path is not None and text == PALIGEMMA_HF_ID:
            return str(paligemma_path)
        if local_model_path is not None and text == model_id:
            return str(local_model_path)
        if pi0_base_path is not None and text in {"lerobot/pi0", "physical-intelligence/pi0", "pi0"}:
            return str(pi0_base_path)
        return name

    if hasattr(transformers, "AutoTokenizer"):
        original_tokenizer_from_pretrained = transformers.AutoTokenizer.from_pretrained

        def patched_tokenizer(name, *args, _original=original_tokenizer_from_pretrained, **kwargs):
            kwargs.setdefault("local_files_only", True)
            return _original(redirect_name(name), *args, **kwargs)

        transformers.AutoTokenizer.from_pretrained = patched_tokenizer

    if hasattr(transformers, "AutoProcessor"):
        original_processor_from_pretrained = transformers.AutoProcessor.from_pretrained

        def patched_processor(name, *args, _original=original_processor_from_pretrained, **kwargs):
            kwargs.setdefault("local_files_only", True)
            return _original(redirect_name(name), *args, **kwargs)

        transformers.AutoProcessor.from_pretrained = patched_processor


def _patch_saved_json_references(
    policy_path: Path,
    model_id: str,
    local_model_path: Path | None,
    paligemma_path: Path | None,
    pi0_base_path: Path | None,
) -> None:
    replacements: dict[str, str] = {}
    if local_model_path is not None:
        replacements[model_id] = str(local_model_path)
    if paligemma_path is not None:
        replacements[PALIGEMMA_HF_ID] = str(paligemma_path)
    if pi0_base_path is not None:
        replacements["lerobot/pi0"] = str(pi0_base_path)
        replacements["physical-intelligence/pi0"] = str(pi0_base_path)
    if not replacements or not policy_path.exists():
        return

    for json_path in policy_path.rglob("*.json"):
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            patched = _replace_json_strings(data, replacements)
            if patched != data:
                json_path.write_text(json.dumps(patched, indent=2), encoding="utf-8")
                print(f"patched local model reference: {json_path}")
        except Exception as exc:
            print(f"json patch warning for {json_path}: {exc}")


def _replace_json_strings(value, replacements: dict[str, str]):
    if isinstance(value, dict):
        return {key: _replace_json_strings(item, replacements) for key, item in value.items()}
    if isinstance(value, list):
        return [_replace_json_strings(item, replacements) for item in value]
    if isinstance(value, str):
        return replacements.get(value, value)
    return value


def _load_policy(policy_cls, cfg, state: ServerState):
    adapter_config = state.policy_path / "adapter_config.json"
    if adapter_config.exists():
        from peft import PeftConfig, PeftModel

        peft_config = PeftConfig.from_pretrained(str(state.policy_path))
        base_path = state.pi0_base_path or Path(str(peft_config.base_model_name_or_path)).expanduser()
        if not base_path.exists():
            raise RuntimeError(
                f"VLA LoRA adapter needs a local base model path. Missing: {base_path}. "
                "Pass --pi0-base-path or use --local-model-path for the downloaded base/checkpoint."
            )
        base_policy = policy_cls.from_pretrained(
            str(base_path),
            config=cfg,
            local_files_only=True,
            strict=False,
        )
        return PeftModel.from_pretrained(base_policy, str(state.policy_path), config=peft_config)

    return policy_cls.from_pretrained(
        str(state.policy_path),
        config=cfg,
        local_files_only=True,
        strict=False,
    )


def _select_image_key(config) -> str:
    input_features = getattr(config, "input_features", {}) or {}
    for key in input_features:
        if "image" in str(key):
            return str(key)
    return "observation.images.front"


def _reset_policy_state(state: ServerState) -> None:
    for obj in (state.policy, state.preprocessor, state.postprocessor):
        if hasattr(obj, "reset"):
            obj.reset()


def _decode_jpeg_rgb(encoded: str) -> np.ndarray:
    if not encoded:
        raise ValueError("image_jpeg_base64 is required unless reset=true")
    data = base64.b64decode(encoded)
    try:
        import cv2

        arr = np.frombuffer(data, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("cv2.imdecode returned None")
        return bgr[..., ::-1].copy()
    except Exception:
        from PIL import Image

        return np.asarray(Image.open(BytesIO(data)).convert("RGB"))


if __name__ == "__main__":
    main()
