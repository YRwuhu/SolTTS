#!/usr/bin/env python3
"""Dependency-light V1 model directory verifier for SolTTS.

Checks only the GPT-SoVITS V1 ONNX runtime contract:
  * required ONNX graphs (t2s_encoder / first-stage decoder / stage decoder / vits / prompt_encoder);
  * expected graph inputs/outputs and embedded (non-external) initializer data;
  * optional native KV-layout decoder pair consistency;
  * optional model_manifest.json integrity (sizes + sha256);
  * optional model_config.json sanity;
  * tokenizer and G2P resources when a resources directory can be located.

Exit codes: 0 valid (warnings allowed), 1 errors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

try:
    import onnx
except Exception:  # pragma: no cover
    onnx = None

REQUIRED_MODELS = [
    "t2s_encoder.onnx",
    "t2s_first_stage_decoder.onnx",
    "t2s_stage_decoder.onnx",
    "vits.onnx",
    "prompt_encoder.onnx",
]

EXPECTED_IO = {
    "t2s_encoder.onnx": (
        {"ref_seq", "text_seq", "ref_bert", "text_bert", "ssl_content"},
        {"x", "prompts"},
    ),
    "t2s_first_stage_decoder.onnx": ({"x", "prompts"}, {"y", "y_emb", "present_k_layer_0"}),
    "t2s_stage_decoder.onnx": (
        {"iy", "iy_emb", "past_k_layer_0"},
        {"y", "y_emb", "stop_condition_tensor", "present_k_layer_0"},
    ),
    "vits.onnx": ({"text_seq", "pred_semantic"}, {"audio"}),
    "prompt_encoder.onnx": ({"ref_audio", "sv_emb"}, {"ge", "ge_advanced"}),
}

KV_LAYOUT_PAIR = [
    "t2s_first_stage_decoder_kvlayout.onnx",
    "t2s_stage_decoder_kvlayout.onnx",
]

OPTIONAL_LOOP_MODELS = [
    "t2s_stage_decoder_loop.onnx",
    "t2s_stage_decoder_loop_kvlayout.onnx",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_onnx_graph(path: Path, required_inputs: set[str] | None, required_outputs: set[str] | None, errors, warnings):
    if onnx is None:
        errors.append(f"onnx package is required to validate graph structure ({path.name})")
        return
    try:
        model = onnx.load_model(str(path), load_external_data=False)
    except Exception as exc:
        errors.append(f"{path.name}: failed to load ONNX model: {exc}")
        return
    init_names = {init.name for init in model.graph.initializer}
    inputs = {i.name for i in model.graph.input if i.name not in init_names}
    outputs = {o.name for o in model.graph.output}
    if required_inputs is not None:
        missing_in = required_inputs - inputs
        if missing_in:
            errors.append(f"{path.name}: missing required inputs: {sorted(missing_in)}")
    if required_outputs is not None:
        missing_out = required_outputs - outputs
        if missing_out:
            errors.append(f"{path.name}: missing required outputs: {sorted(missing_out)}")
    external = [i.name for i in model.graph.initializer if i.data_location == onnx.TensorProto.EXTERNAL]
    if external:
        errors.append(f"{path.name}: {len(external)} initializer(s) still reference external data (e.g. {external[0]})")
    if not model.graph.initializer:
        errors.append(f"{path.name}: graph has no initializers (weights were not embedded)")
    for init in model.graph.initializer:
        if init.data_location == onnx.TensorProto.EXTERNAL:
            continue
        if init.data_type == onnx.TensorProto.FLOAT:
            expected_bytes = 4
            for d in init.dims:
                expected_bytes *= int(d)
            if len(init.raw_data) != expected_bytes and not init.float_data:
                errors.append(
                    f"{path.name}: initializer '{init.name}' byte length {len(init.raw_data)} != expected {expected_bytes}"
                )
                break
    try:
        onnx.checker.check_model(model, full_check=False)
    except Exception as exc:
        errors.append(f"{path.name}: ONNX checker rejected model: {exc}")


def check_manifest(model_dir: Path, errors, warnings):
    manifest_path = model_dir / "model_manifest.json"
    if not manifest_path.is_file():
        warnings.append("model_manifest.json not found (conversion provenance unavailable)")
        return
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"model_manifest.json is not valid JSON: {exc}")
        return
    if manifest.get("schema") != "soltts-v1-model-manifest-v1":
        errors.append(f"unsupported model_manifest.json schema: {manifest.get('schema')!r}")
    if manifest.get("model_version") not in (None, "v1"):
        errors.append(f"manifest model_version must be 'v1', got {manifest.get('model_version')!r}")
    files = manifest.get("files")
    if not isinstance(files, list):
        errors.append("model_manifest.json has no files list")
        return
    listed = set()
    for entry in files:
        if not isinstance(entry, dict) or "name" not in entry:
            errors.append("model_manifest.json contains a malformed file entry")
            continue
        name = entry["name"]
        if "/" in name or "\\" in name or name in ("..", "."):
            errors.append(f"model_manifest.json contains unsafe file name: {name!r}")
            continue
        listed.add(name)
        path = model_dir / name
        if not path.is_file():
            errors.append(f"manifest file missing on disk: {name}")
            continue
        size = entry.get("size")
        if size is not None and int(size) != path.stat().st_size:
            errors.append(f"manifest size mismatch for {name}")
        expected_hash = entry.get("sha256")
        if expected_hash and sha256_file(path) != expected_hash:
            errors.append(f"manifest sha256 mismatch for {name}")
    for required in REQUIRED_MODELS:
        if required not in listed:
            errors.append(f"manifest does not list required model file: {required}")


def check_model_config(model_dir: Path, errors, warnings):
    config_path = model_dir / "model_config.json"
    if not config_path.is_file():
        # Older V1 model directories may not ship a config; treat as warning.
        warnings.append("model_config.json not found")
        return
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"model_config.json is not valid JSON: {exc}")
        return
    if not isinstance(cfg, dict):
        errors.append("model_config.json must be a JSON object")
        return
    version = cfg.get("model_version")
    if version is not None and str(version).lower() != "v1":
        errors.append(f"model_config.json declares unsupported model_version: {version!r}")
    sample_rate = cfg.get("sample_rate")
    if sample_rate is not None and int(sample_rate) != 32000:
        errors.append(f"V1 model sample_rate must be 32000, got {sample_rate!r}")


def locate_resources(model_dir: Path, explicit: str | None) -> Path | None:
    if explicit:
        return Path(explicit).resolve()
    # resources/models_v1/<avatar>
    if model_dir.parent.name == "models_v1":
        return model_dir.parent.parent
    if (model_dir / "shared").is_dir():
        return model_dir
    return None


def check_resources(resources: Path | None, errors, warnings):
    if resources is None:
        warnings.append("resources directory not provided/inferred; tokenizer and G2P resource checks skipped")
        return
    if not resources.is_dir():
        errors.append(f"resources directory does not exist: {resources}")
        return

    required_files = [
        "shared/v1_extra/bert/tokenizer/tokenizer.json",
        "shared/v1_extra/bert/roberta.onnx",
        "shared/v1_extra/hubert/chinese-hubert-base_full.onnx",
        "shared/v1_extra/speaker_encoder.onnx",
        "shared/g2p/dicts/chinese/opencpop-strict.txt",
        "shared/g2p/dicts/chinese/mandarin_pinyin.dict",
        "shared/g2p/dicts/chinese/polyphonic.json",
        "shared/g2p/dicts/english/cmudict.dict",
    ]
    required_dirs = [
        "shared/g2p/dicts/chinese/jieba",
        "shared/g2p/dicts/japanese/open_jtalk_dic_utf_8-1.11",
    ]
    for rel in required_files:
        p = resources / rel
        if not p.is_file() or p.stat().st_size == 0:
            errors.append(f"missing or empty required resource file: {rel}")
    for rel in required_dirs:
        if not (resources / rel).is_dir():
            errors.append(f"missing required resource directory: {rel}")
    optional = [
        "shared/v1_extra/bert/roberta_noloop.onnx",
        "shared/g2p/models/checkpoint20.npz",
        "shared/g2p/dicts/english/en_special_words.txt",
        "shared/g2p/models/english/taggers/averaged_perceptron_tagger_eng",
        "shared/g2p/models/english/wordsegment",
    ]
    for rel in optional:
        if not (resources / rel).exists():
            warnings.append(f"optional resource missing: {rel}")


def verify_model_dir(model_dir: Path, resources_arg: str | None = None) -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    checks: dict = {}

    if not model_dir.is_dir():
        errors.append(f"model directory does not exist: {model_dir}")
        return {"ok": False, "model_dir": str(model_dir), "errors": errors, "warnings": warnings, "checks": checks}

    if onnx is None:
        warnings.append("onnx package unavailable; ONNX structure checks cannot run")

    model_files = []
    for name in REQUIRED_MODELS:
        p = model_dir / name
        model_files.append(name)
        if not p.is_file():
            errors.append(f"missing required model file: {name}")
            continue
        if p.stat().st_size == 0:
            errors.append(f"model file is empty: {name}")
            continue
        req_in, req_out = EXPECTED_IO[name]
        check_onnx_graph(p, req_in, req_out, errors, warnings)
    checks["required_models"] = model_files

    kv_present = [name for name in KV_LAYOUT_PAIR if (model_dir / name).is_file()]
    if kv_present and len(kv_present) != len(KV_LAYOUT_PAIR):
        errors.append("native KV layout model pair is incomplete: both files are required")
    for name in kv_present:
        check_onnx_graph(model_dir / name, None, {"y", "y_emb"}, errors, warnings)
    checks["kv_layout_present"] = [name for name in KV_LAYOUT_PAIR if (model_dir / name).is_file()]

    for name in OPTIONAL_LOOP_MODELS:
        p = model_dir / name
        if p.is_file():
            check_onnx_graph(p, None, None, errors, warnings)

    check_manifest(model_dir, errors, warnings)
    check_model_config(model_dir, errors, warnings)
    resources = locate_resources(model_dir, resources_arg)
    check_resources(resources, errors, warnings)
    checks["resources_dir"] = str(resources) if resources else None

    return {
        "ok": len(errors) == 0,
        "model_dir": str(model_dir),
        "errors": errors,
        "warnings": warnings,
        "checks": checks,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Verify a SolTTS V1 ONNX model directory")
    parser.add_argument("model_dir", help="Path to resources/models_v1/<avatar>")
    parser.add_argument("--resources", default=None, help="Path to resources directory (optional)")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print JSON result")
    args = parser.parse_args(argv)

    result = verify_model_dir(Path(args.model_dir).resolve(), args.resources)
    if args.as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        status = "OK" if result["ok"] else "FAILED"
        print(f"[verify_model_dir] {status}: {result['model_dir']}")
        for w in result["warnings"]:
            print(f"  warning: {w}")
        for e in result["errors"]:
            print(f"  error: {e}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
