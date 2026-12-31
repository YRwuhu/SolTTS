import os
import sys
import json
import torch
import numpy as np
try:
    import onnx
except ImportError:
    onnx = None

import argparse
import datetime
import hashlib
import logging
import tempfile
import shutil
from io import BytesIO
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_weights(path, name="Model"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ {name} weight file not found: {path}")
    
    filesize = os.path.getsize(path)
    logger.info(f"Loading {name} weights: {os.path.basename(path)} ({filesize / 1024 / 1024:.2f} MB)...")
    
    if filesize == 0:
        raise ValueError(f"❌ {name} weight file is EMPTY (0 bytes): {path}. Please check your download.")

    try:
        # Check for missing 'PK' header (common in some SoVITS formats)
        with open(path, "rb") as f:
            meta = f.read(2)
            if meta != b"PK":
                logger.warning(f"  Missing 'PK' header in {name}. Attempting to patch in-memory...")
                data = b"PK" + f.read()
                bio = BytesIO(data)
                checkpoint = torch.load(bio, map_location='cpu', weights_only=False)
            else:
                # Try weights_only=True first (Safer for newer models)
                try:
                    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
                except Exception:
                    logger.warning(f"  Standard safe load failed for {name}, trying legacy load...")
                    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    except Exception as e2:
        if "stack underflow" in str(e2).lower() or "pickle" in str(e2).lower():
            logger.error(f"❌ CRITICAL ERROR: Failed to unpickle {name} weights.")
            logger.error(f"   This usually means the file is CORRUPTED or missing a valid header.")
            logger.error(f"   Note: We attempted to auto-fix missing 'PK' headers, but it still failed.")
        raise e2

    # Handle different SoVITS save formats
    if isinstance(checkpoint, dict):
        if 'weight' in checkpoint:
            return checkpoint['weight']
        # Maybe it's a Lightning checkpoint (GPT)
        if 'state_dict' in checkpoint:
            return checkpoint['state_dict']
        return checkpoint # Assume it's the raw state_dict
    return checkpoint

# ==============================================================================
# UTILS MOCKING (Required for torch.load to unpickle SoVITS models)
# ==============================================================================

class HParams:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            if type(v) == dict:
                v = HParams(**v)
            self[k] = v

    def keys(self): return self.__dict__.keys()
    def items(self): return self.__dict__.items()
    def values(self): return self.__dict__.values()
    def __len__(self): return len(self.__dict__)
    def __getitem__(self, key): return getattr(self, key)
    def __setitem__(self, key, value): return setattr(self, key, value)
    def __contains__(self, key): return key in self.__dict__
    def __repr__(self): return self.__dict__.__repr__()

import types
utils_mock = types.ModuleType("utils")
utils_mock.HParams = HParams
sys.modules["utils"] = utils_mock

# ==============================================================================
# KEY GENERATION HELPERS
# ==============================================================================

def get_t2s_keys():
    keys = ["ar_audio_embedding.word_embeddings.weight", "ar_audio_position.alpha"]
    for i in range(24):
        keys.extend([
            f"transformer_encoder.layers.{i}.self_attn.in_proj_weight",
            f"transformer_encoder.layers.{i}.self_attn.in_proj_bias",
            f"transformer_encoder.layers.{i}.self_attn.out_proj.weight",
            f"transformer_encoder.layers.{i}.self_attn.out_proj.bias",
            f"transformer_encoder.layers.{i}.linear1.weight",
            f"transformer_encoder.layers.{i}.linear1.bias",
            f"transformer_encoder.layers.{i}.linear2.weight",
            f"transformer_encoder.layers.{i}.linear2.bias",
            f"transformer_encoder.layers.{i}.norm1.weight",
            f"transformer_encoder.layers.{i}.norm1.bias",
            f"transformer_encoder.layers.{i}.norm2.weight",
            f"transformer_encoder.layers.{i}.norm2.bias",
        ])
    keys.append("ar_predict_layer.weight")
    return keys

def get_vits_keys():
    keys = ["vq_model.enc_p.ssl_proj.weight", "vq_model.enc_p.ssl_proj.bias"]
    for i in range(3):
        keys.extend([
            f"vq_model.enc_p.encoder_ssl.attn_layers.{i}.emb_rel_k",
            f"vq_model.enc_p.encoder_ssl.attn_layers.{i}.emb_rel_v",
            f"vq_model.enc_p.encoder_ssl.attn_layers.{i}.conv_q.weight",
            f"vq_model.enc_p.encoder_ssl.attn_layers.{i}.conv_q.bias",
            f"vq_model.enc_p.encoder_ssl.attn_layers.{i}.conv_k.weight",
            f"vq_model.enc_p.encoder_ssl.attn_layers.{i}.conv_k.bias",
            f"vq_model.enc_p.encoder_ssl.attn_layers.{i}.conv_v.weight",
            f"vq_model.enc_p.encoder_ssl.attn_layers.{i}.conv_v.bias",
            f"vq_model.enc_p.encoder_ssl.attn_layers.{i}.conv_o.weight",
            f"vq_model.enc_p.encoder_ssl.attn_layers.{i}.conv_o.bias"
        ])
    for i in range(3):
        keys.extend([
            f"vq_model.enc_p.encoder_ssl.norm_layers_1.{i}.gamma",
            f"vq_model.enc_p.encoder_ssl.norm_layers_1.{i}.beta",
            f"vq_model.enc_p.encoder_ssl.ffn_layers.{i}.conv_1.weight",
            f"vq_model.enc_p.encoder_ssl.ffn_layers.{i}.conv_1.bias",
            f"vq_model.enc_p.encoder_ssl.ffn_layers.{i}.conv_2.weight",
            f"vq_model.enc_p.encoder_ssl.ffn_layers.{i}.conv_2.bias",
            f"vq_model.enc_p.encoder_ssl.norm_layers_2.{i}.gamma",
            f"vq_model.enc_p.encoder_ssl.norm_layers_2.{i}.beta"
        ])
    for i in range(6):
        keys.extend([
            f"vq_model.enc_p.encoder_text.attn_layers.{i}.emb_rel_k",
            f"vq_model.enc_p.encoder_text.attn_layers.{i}.emb_rel_v",
            f"vq_model.enc_p.encoder_text.attn_layers.{i}.conv_q.weight",
            f"vq_model.enc_p.encoder_text.attn_layers.{i}.conv_q.bias",
            f"vq_model.enc_p.encoder_text.attn_layers.{i}.conv_k.weight",
            f"vq_model.enc_p.encoder_text.attn_layers.{i}.conv_k.bias",
            f"vq_model.enc_p.encoder_text.attn_layers.{i}.conv_v.weight",
            f"vq_model.enc_p.encoder_text.attn_layers.{i}.conv_v.bias",
            f"vq_model.enc_p.encoder_text.attn_layers.{i}.conv_o.weight",
            f"vq_model.enc_p.encoder_text.attn_layers.{i}.conv_o.bias"
        ])
    for i in range(6):
        keys.extend([
            f"vq_model.enc_p.encoder_text.norm_layers_1.{i}.gamma",
            f"vq_model.enc_p.encoder_text.norm_layers_1.{i}.beta",
            f"vq_model.enc_p.encoder_text.ffn_layers.{i}.conv_1.weight",
            f"vq_model.enc_p.encoder_text.ffn_layers.{i}.conv_1.bias",
            f"vq_model.enc_p.encoder_text.ffn_layers.{i}.conv_2.weight",
            f"vq_model.enc_p.encoder_text.ffn_layers.{i}.conv_2.bias",
            f"vq_model.enc_p.encoder_text.norm_layers_2.{i}.gamma",
            f"vq_model.enc_p.encoder_text.norm_layers_2.{i}.beta"
        ])
    keys.extend(["vq_model.enc_p.text_embedding.weight", 
                 "vq_model.enc_p.mrte.cross_attention.conv_q.weight", "vq_model.enc_p.mrte.cross_attention.conv_q.bias",
                 "vq_model.enc_p.mrte.cross_attention.conv_k.weight", "vq_model.enc_p.mrte.cross_attention.conv_k.bias",
                 "vq_model.enc_p.mrte.cross_attention.conv_v.weight", "vq_model.enc_p.mrte.cross_attention.conv_v.bias",
                 "vq_model.enc_p.mrte.cross_attention.conv_o.weight", "vq_model.enc_p.mrte.cross_attention.conv_o.bias",
                 "vq_model.enc_p.mrte.c_pre.weight", "vq_model.enc_p.mrte.c_pre.bias",
                 "vq_model.enc_p.mrte.text_pre.weight", "vq_model.enc_p.mrte.text_pre.bias",
                 "vq_model.enc_p.mrte.c_post.weight", "vq_model.enc_p.mrte.c_post.bias"])
    for i in range(3):
        keys.extend([
            f"vq_model.enc_p.encoder2.attn_layers.{i}.emb_rel_k",
            f"vq_model.enc_p.encoder2.attn_layers.{i}.emb_rel_v",
            f"vq_model.enc_p.encoder2.attn_layers.{i}.conv_q.weight",
            f"vq_model.enc_p.encoder2.attn_layers.{i}.conv_q.bias",
            f"vq_model.enc_p.encoder2.attn_layers.{i}.conv_k.weight",
            f"vq_model.enc_p.encoder2.attn_layers.{i}.conv_k.bias",
            f"vq_model.enc_p.encoder2.attn_layers.{i}.conv_v.weight",
            f"vq_model.enc_p.encoder2.attn_layers.{i}.conv_v.bias",
            f"vq_model.enc_p.encoder2.attn_layers.{i}.conv_o.weight",
            f"vq_model.enc_p.encoder2.attn_layers.{i}.conv_o.bias"
        ])
    for i in range(3):
        keys.extend([
            f"vq_model.enc_p.encoder2.norm_layers_1.{i}.gamma",
            f"vq_model.enc_p.encoder2.norm_layers_1.{i}.beta",
            f"vq_model.enc_p.encoder2.ffn_layers.{i}.conv_1.weight",
            f"vq_model.enc_p.encoder2.ffn_layers.{i}.conv_1.bias",
            f"vq_model.enc_p.encoder2.ffn_layers.{i}.conv_2.weight",
            f"vq_model.enc_p.encoder2.ffn_layers.{i}.conv_2.bias",
            f"vq_model.enc_p.encoder2.norm_layers_2.{i}.gamma",
            f"vq_model.enc_p.encoder2.norm_layers_2.{i}.beta"
        ])
    keys.extend(["vq_model.enc_p.proj.weight", "vq_model.enc_p.proj.bias",
                 "vq_model.dec.conv_pre.weight", "vq_model.dec.conv_pre.bias"])
    for i in range(5):
        keys.extend([f"vq_model.dec.ups.{i}.bias", f"vq_model.dec.ups.{i}.weight_g", f"vq_model.dec.ups.{i}.weight_v"])
    for i in range(15):
        for c in [1, 2]:
            for j in range(3):
                keys.extend([f"vq_model.dec.resblocks.{i}.convs{c}.{j}.bias",
                             f"vq_model.dec.resblocks.{i}.convs{c}.{j}.weight_g",
                             f"vq_model.dec.resblocks.{i}.convs{c}.{j}.weight_v"])
    keys.extend(["vq_model.dec.conv_post.weight", "vq_model.dec.cond.weight", "vq_model.dec.cond.bias"])
    for f in [0, 2, 4, 6]:
        keys.extend([f"vq_model.flow.flows.{f}.pre.weight", f"vq_model.flow.flows.{f}.pre.bias"])
        for i in range(4):
            keys.extend([f"vq_model.flow.flows.{f}.enc.in_layers.{i}.bias",
                         f"vq_model.flow.flows.{f}.enc.in_layers.{i}.weight_g",
                         f"vq_model.flow.flows.{f}.enc.in_layers.{i}.weight_v",
                         f"vq_model.flow.flows.{f}.enc.res_skip_layers.{i}.bias",
                         f"vq_model.flow.flows.{f}.enc.res_skip_layers.{i}.weight_g",
                         f"vq_model.flow.flows.{f}.enc.res_skip_layers.{i}.weight_v"])
        keys.extend([f"vq_model.flow.flows.{f}.enc.cond_layer.bias",
                     f"vq_model.flow.flows.{f}.enc.cond_layer.weight_g",
                     f"vq_model.flow.flows.{f}.enc.cond_layer.weight_v",
                     f"vq_model.flow.flows.{f}.post.weight",
                     f"vq_model.flow.flows.{f}.post.bias"])
    keys.append("vq_model.quantizer.vq.layers.0._codebook.embed")
    return keys

def get_prompt_encoder_keys():
    return [
        "ref_enc.spectral.0.fc.weight", "ref_enc.spectral.0.fc.bias",
        "ref_enc.spectral.3.fc.weight", "ref_enc.spectral.3.fc.bias",
        "ref_enc.temporal.0.conv1.conv.weight", "ref_enc.temporal.0.conv1.conv.bias",
        "ref_enc.temporal.1.conv1.conv.weight", "ref_enc.temporal.1.conv1.conv.bias",
        "ref_enc.slf_attn.w_qs.weight", "ref_enc.slf_attn.w_qs.bias",
        "ref_enc.slf_attn.w_ks.weight", "ref_enc.slf_attn.w_ks.bias",
        "ref_enc.slf_attn.w_vs.weight", "ref_enc.slf_attn.w_vs.bias",
        "ref_enc.slf_attn.fc.weight", "ref_enc.slf_attn.fc.bias",
        "ref_enc.fc.fc.weight", "ref_enc.fc.fc.bias",
        "sv_emb.weight", "sv_emb.bias",
        "ge_to512.weight", "ge_to512.bias",
        "prelu.weight"
    ]

ENCODER_KEYS = [
    "encoder.ar_text_embedding.word_embeddings.weight",
    "encoder.bert_proj.weight",
    "encoder.bert_proj.bias",
    "encoder.ar_text_position.alpha",
    "vits.ssl_proj.weight",
    "vits.ssl_proj.bias",
    "vits.quantizer.vq.layers.0._codebook.embed"
]

# ==============================================================================
# CORE PIPELINE FUNCTIONS
# ==============================================================================

class ConverterError(RuntimeError):
    """Fatal V1 conversion error: conversion must not publish partial/invalid models."""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _tensor_shape(tensor):
    try:
        return tuple(int(d) for d in tensor.shape)
    except Exception:
        return None


def patch_and_save_embedded(shell_path, weight_map, output_path, is_fp16=True):
    """Embed checkpoint weights into an ONNX shell. Fails closed on any integrity issue."""
    if onnx is None:
        raise ConverterError("onnx is not installed; cannot build V1 models.")
    if not os.path.exists(shell_path):
        raise ConverterError(f"ONNX shell not found: {shell_path}")

    logger.info(f"Embedding weights into {os.path.basename(shell_path)} -> {os.path.basename(output_path)}")
    model = onnx.load_model(shell_path, load_external_data=False)
    initializer_map = {init.name: init for init in model.graph.initializer}

    # Every external-data initializer in the shell is a required tensor.
    required = [name for name, init in initializer_map.items()
                if init.data_location == onnx.TensorProto.EXTERNAL]
    if not required:
        required = list(initializer_map.keys())

    missing = [name for name in required if name not in weight_map or weight_map[name] is None]
    if missing:
        raise ConverterError(
            f"Missing required tensor(s) for {os.path.basename(shell_path)}: {', '.join(missing[:8])}"
            + (f" (+{len(missing) - 8} more)" if len(missing) > 8 else ""))

    count = 0
    for key in required:
        tensor = weight_map[key]
        tensor_proto = initializer_map[key]
        expected_dims = tuple(int(d) for d in tensor_proto.dims)
        expected_size = 1
        for d in expected_dims:
            expected_size *= d

        try:
            numpy_array = tensor.to(torch.float16).cpu().numpy().astype(np.float32) if is_fp16 else tensor.to(torch.float32).cpu().numpy()
        except Exception as exc:
            raise ConverterError(f"Cannot convert tensor '{key}' to numpy: {exc}") from exc

        if numpy_array.size != expected_size or tuple(numpy_array.shape) != expected_dims:
            raise ConverterError(
                f"Tensor shape mismatch for '{key}' in {os.path.basename(shell_path)}: "
                f"shell expects {list(expected_dims)} ({expected_size} elements), got {list(numpy_array.shape)} ({numpy_array.size} elements)")

        tensor_proto.raw_data = numpy_array.tobytes()
        del tensor_proto.external_data[:]
        tensor_proto.data_location = onnx.TensorProto.DEFAULT
        count += 1

    unpatched = [t.name for t in model.graph.initializer if t.data_location == onnx.TensorProto.EXTERNAL]
    if unpatched:
        raise ConverterError(
            f"{len(unpatched)} external tensor(s) were NOT patched in {os.path.basename(shell_path)}: {', '.join(unpatched[:8])}")

    for init in model.graph.initializer:
        if init.data_location == onnx.TensorProto.EXTERNAL:
            raise ConverterError(f"External tensor remains: {init.name}")
        if init.data_type == onnx.TensorProto.FLOAT:
            expected_bytes = 4
            for d in init.dims:
                expected_bytes *= int(d)
            if len(init.raw_data) != expected_bytes:
                raise ConverterError(
                    f"Initializer '{init.name}' byte length {len(init.raw_data)} does not match expected {expected_bytes}")

    try:
        onnx.checker.check_model(model, full_check=False)
    except Exception as exc:
        raise ConverterError(f"ONNX checker rejected {os.path.basename(shell_path)}: {exc}") from exc

    tmp_path = output_path + ".tmp"
    try:
        onnx.save(model, tmp_path)
        os.replace(tmp_path, output_path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise
    logger.info(f"  Embedded {count} tensors.")


def simplify_model(input_path: str, output_path: str):
    try:
        from onnxsim import simplify
        logger.info(f"Simplifying: {os.path.basename(input_path)}")
        model = onnx.load(input_path)
        model_simp, check = simplify(model)
        if not check:
            logger.warning(f"Simplification verification failed for {os.path.basename(input_path)}; keeping previous stage.")
            return False
        onnx.save(model_simp, output_path)
        return True
    except ImportError:
        logger.warning("onnxsim not found, skipping simplification")
        return False
    except Exception as e:
        logger.error(f"Simplification failed: {e}")
        return False


def quantize_model_dynamic(input_path: str, output_path: str):
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        from onnxruntime.quantization.shape_inference import quant_pre_process
        logger.info(f"Quantizing: {os.path.basename(input_path)}")

        with tempfile.TemporaryDirectory() as tmp_dir:
            preprocessed_path = os.path.join(tmp_dir, "preprocessed.onnx")
            try:
                quant_pre_process(input_model_path=input_path, output_model_path=preprocessed_path, skip_symbolic_shape=True)
            except Exception:
                shutil.copy(input_path, preprocessed_path)

            quantize_dynamic(
                model_input=preprocessed_path,
                model_output=output_path,
                weight_type=QuantType.QInt8,
                per_channel=False,
                reduce_range=False,
                extra_options={"ActivationSymmetric": False, "WeightSymmetric": True, "ForceQuantizeNoInputCheck": True},
                op_types_to_quantize=["MatMul", "Gemm", "Attention", "LSTM", "GRU"]
            )
        return True
    except ImportError:
        logger.warning("onnxruntime and its quantization tools not found, skipping quantization")
        return False
    except Exception as e:
        logger.error(f"Quantization failed: {e}")
        return False


EXPECTED_MODEL_IO = {
    "t2s_encoder.onnx": ({"ref_seq", "text_seq", "ref_bert", "text_bert", "ssl_content"}, {"x", "prompts"}),
    "t2s_first_stage_decoder.onnx": ({"x", "prompts"}, {"y", "y_emb", "present_k_layer_0"}),
    "t2s_stage_decoder.onnx": ({"iy", "iy_emb", "past_k_layer_0"}, {"y", "y_emb", "stop_condition_tensor", "present_k_layer_0"}),
    "vits.onnx": ({"text_seq", "pred_semantic"}, {"audio"}),
    "prompt_encoder.onnx": ({"ref_audio", "sv_emb"}, {"ge", "ge_advanced"}),
}


def verify_converted_models(directory):
    if onnx is None:
        raise ConverterError("onnx is not installed; cannot verify converted models.")
    for name, (required_inputs, required_outputs) in EXPECTED_MODEL_IO.items():
        path = os.path.join(directory, name)
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            raise ConverterError(f"Required model file missing or empty: {name}")
        try:
            model = onnx.load_model(path, load_external_data=False)
        except Exception as exc:
            raise ConverterError(f"Failed to load converted model {name}: {exc}") from exc
        init_names = {init.name for init in model.graph.initializer}
        inputs = {i.name for i in model.graph.input if i.name not in init_names}
        outputs = {o.name for o in model.graph.output}
        missing_in = required_inputs - inputs
        missing_out = required_outputs - outputs
        if missing_in:
            raise ConverterError(f"{name} is missing required inputs: {sorted(missing_in)}")
        if missing_out:
            raise ConverterError(f"{name} is missing required outputs: {sorted(missing_out)}")
        external = [i.name for i in model.graph.initializer if i.data_location == onnx.TensorProto.EXTERNAL]
        if external:
            raise ConverterError(f"{name} still references external tensor data: {', '.join(external[:5])}")
        try:
            onnx.checker.check_model(model, full_check=False)
        except Exception as exc:
            raise ConverterError(f"ONNX checker rejected converted model {name}: {exc}") from exc

    pair = ["t2s_first_stage_decoder_kvlayout.onnx", "t2s_stage_decoder_kvlayout.onnx"]
    present = [os.path.isfile(os.path.join(directory, p)) for p in pair]
    if any(present) and not all(present):
        raise ConverterError("KV layout model pair is incomplete: both first-stage and stage kvlayout models are required.")


def write_manifest(staging_dir, args, git_version=None):
    files = []
    for name in sorted(os.listdir(staging_dir)):
        path = os.path.join(staging_dir, name)
        if not os.path.isfile(path) or name == "model_manifest.json":
            continue
        files.append({
            "name": name,
            "size": os.path.getsize(path),
            "sha256": sha256_file(path),
        })
    manifest = {
        "schema": "soltts-v1-model-manifest-v1",
        "model_version": "v1",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "converter_version": git_version or "v1_converter",
        "sources": {
            "ckpt": {"name": os.path.basename(args.ckpt), "sha256": sha256_file(args.ckpt)},
            "pth": {"name": os.path.basename(args.pth), "sha256": sha256_file(args.pth)},
        },
        "options": {
            "simplify": bool(args.simplify),
            "quantize": bool(args.quantize),
            "clean": bool(args.clean),
        },
        "files": files,
    }
    manifest_path = os.path.join(staging_dir, "model_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest_path


def publish_staging(staging_dir, out_dir):
    """Publish validated staging contents into out_dir with rollback on failure."""
    os.makedirs(out_dir, exist_ok=True)
    staged = sorted(os.listdir(staging_dir))
    backup_dir = tempfile.mkdtemp(prefix=".publish_backup_", dir=os.path.dirname(out_dir) or ".")
    moved_old = []
    installed = []
    try:
        for name in staged:
            src = os.path.join(staging_dir, name)
            dst = os.path.join(out_dir, name)
            if os.path.exists(dst):
                backup_dst = os.path.join(backup_dir, name)
                shutil.copy2(dst, backup_dst)
                moved_old.append((dst, backup_dst))
            tmp_dst = dst + ".publish_tmp"
            shutil.copy2(src, tmp_dst)
            os.replace(tmp_dst, dst)
            installed.append(dst)
    except Exception:
        for p in installed:
            try:
                os.remove(p)
            except OSError:
                pass
        for dst, backup_dst in moved_old:
            try:
                if os.path.exists(backup_dst):
                    shutil.copy2(backup_dst, dst)
            except OSError:
                pass
        raise
    finally:
        shutil.rmtree(backup_dir, ignore_errors=True)


def run_conversion(args):
    ckpt = os.path.abspath(args.ckpt)
    pth = os.path.abspath(args.pth)
    shells = os.path.abspath(args.shells)
    out_dir = os.path.abspath(args.out)

    if not os.path.isfile(ckpt):
        raise ConverterError(f"GPT checkpoint not found: {ckpt}")
    if not os.path.isfile(pth):
        raise ConverterError(f"SoVITS weights not found: {pth}")
    if not os.path.isdir(shells):
        raise ConverterError(f"Shells directory not found: {shells}")

    required_shells = [
        "t2s_encoder_fp32.onnx",
        "t2s_first_stage_decoder_fp32.onnx",
        "t2s_stage_decoder_fp32.onnx",
        "vits_fp32.onnx",
        "prompt_encoder_fp32.onnx",
    ]
    missing_shells = [s for s in required_shells if not os.path.isfile(os.path.join(shells, s))]
    if missing_shells:
        raise ConverterError(f"Required shell template(s) missing: {', '.join(missing_shells)}")

    logger.info("Loading PyTorch weights...")
    gpt_weights = load_weights(ckpt, "GPT")
    sovits_weights = load_weights(pth, "SoVITS")

    work_items = [
        {
            "name": "t2s_encoder",
            "shell": "t2s_encoder_fp32.onnx",
            "is_fp16": False,
            "map": lambda: {
                **{f"encoder.{k[6:]}": gpt_weights[k] for k in gpt_weights if k.startswith("model.ar_") or k.startswith("model.bert_")},
                **{"vits.ssl_proj.weight": sovits_weights["ssl_proj.weight"],
                   "vits.ssl_proj.bias": sovits_weights["ssl_proj.bias"],
                   "vits.quantizer.vq.layers.0._codebook.embed": sovits_weights["quantizer.vq.layers.0._codebook.embed"]}
            }
        },
        {
            "name": "t2s_first_stage_decoder",
            "shell": "t2s_first_stage_decoder_fp32.onnx",
            "is_fp16": True,
            "map": lambda: {k: gpt_weights[f"model.{k.replace('transformer_encoder', 'h')}"]
                           for k in get_t2s_keys() if f"model.{k.replace('transformer_encoder', 'h')}" in gpt_weights}
        },
        {
            "name": "t2s_stage_decoder",
            "shell": "t2s_stage_decoder_fp32.onnx",
            "is_fp16": True,
            "map": lambda: {k: gpt_weights[f"model.{k.replace('transformer_encoder', 'h')}"]
                           for k in get_t2s_keys() if f"model.{k.replace('transformer_encoder', 'h')}" in gpt_weights}
        },
        {
            "name": "vits",
            "shell": "vits_fp32.onnx",
            "is_fp16": True,
            "map": lambda: {k: sovits_weights[k[9:] if k.startswith("vq_model.") else k]
                           for k in get_vits_keys() if (k[9:] if k.startswith("vq_model.") else k) in sovits_weights}
        },
        {
            "name": "prompt_encoder",
            "shell": "prompt_encoder_fp32.onnx",
            "is_fp16": True,
            "map": lambda: {k: sovits_weights[k] for k in get_prompt_encoder_keys() if k in sovits_weights}
        }
    ]

    parent = os.path.dirname(out_dir) or "."
    os.makedirs(parent, exist_ok=True)
    staging = tempfile.mkdtemp(prefix=".soltts_v1_staging_", dir=parent)
    try:
        for item in work_items:
            shell_path = os.path.join(shells, item["shell"])
            name = item["name"]
            fp32_path = os.path.join(staging, f"{name}_fp32.onnx")
            int8_path = os.path.join(staging, f"{name}_int8.onnx")
            opt_path = os.path.join(staging, f"{name}_opt.onnx")
            final_path = os.path.join(staging, f"{name}.onnx")

            patch_and_save_embedded(shell_path, item["map"](), fp32_path, is_fp16=item["is_fp16"])
            current_path = fp32_path

            if args.quantize:
                if quantize_model_dynamic(current_path, int8_path):
                    current_path = int8_path
                else:
                    logger.warning(f"Quantization failed for {name}, falling back to previous stage.")

            if args.simplify:
                if simplify_model(current_path, opt_path):
                    current_path = opt_path
                else:
                    logger.warning(f"Simplification failed for {name}, falling back to previous stage.")

            logger.info(f"Finalizing {name}: {os.path.basename(current_path)} -> {os.path.basename(final_path)}")
            shutil.copy2(current_path, final_path)

            if args.clean:
                for p in [fp32_path, int8_path, opt_path]:
                    if os.path.exists(p):
                        try:
                            os.remove(p)
                        except OSError as e:
                            logger.warning(f"Failed to remove {p}: {e}")

        verify_converted_models(staging)
        write_manifest(staging, args)
        publish_staging(staging, out_dir)
        logger.info(f"All V1 models converted and verified in {out_dir}")
    except Exception:
        logger.exception("V1 conversion failed; staging files were discarded and output was not modified.")
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="SolTTS V1 Unified Converter")
    parser.add_argument("--ckpt", required=True, help="Path to GPT .ckpt file")
    parser.add_argument("--pth", required=True, help="Path to SoVITS .pth file")
    parser.add_argument("--shells", required=True, help="Directory containing template ONNX shells")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--simplify", action="store_true", help="Enable model simplification")
    parser.add_argument("--quantize", action="store_true", help="Enable dynamic INT8 quantization")
    parser.add_argument("--clean", action="store_true", help="Remove intermediate files")
    args = parser.parse_args(argv)
    try:
        run_conversion(args)
    except Exception as exc:
        logger.error(f"Conversion failed: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
