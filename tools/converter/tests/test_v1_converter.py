import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

_CONVERTER_DIR = str(Path(__file__).resolve().parent.parent)
if _CONVERTER_DIR not in sys.path:
    sys.path.insert(0, _CONVERTER_DIR)

import numpy as np
import onnx
from onnx import TensorProto, helper

import v1_converter
import verify_model_dir


def make_external_shell(path: Path, initializers):
    inits = []
    nodes = []
    outputs = []
    for idx, (name, dims) in enumerate(initializers):
        tp = TensorProto()
        tp.name = name
        tp.data_type = TensorProto.FLOAT
        tp.dims.extend(dims)
        tp.data_location = TensorProto.EXTERNAL
        ext = tp.external_data.add()
        ext.key = "location"
        ext.value = "dummy.bin"
        inits.append(tp)
        out = f"out_{idx}"
        nodes.append(helper.make_node("Identity", [name], [out]))
        outputs.append(helper.make_tensor_value_info(out, TensorProto.FLOAT, dims))
    graph = helper.make_graph(nodes, "shell", [], outputs, initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def make_verified_model(path: Path, inputs, outputs):
    inp_vis = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, 2]) for n in sorted(inputs)]
    out_vis = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, 2]) for n in sorted(outputs)]
    nodes = [helper.make_node("Identity", [inp_vis[0].name], [o.name]) for o in out_vis]
    init = TensorProto()
    init.name = "const_dummy"
    init.data_type = TensorProto.FLOAT
    init.dims.extend([1])
    init.raw_data = np.array([0.0], dtype=np.float32).tobytes()
    graph = helper.make_graph(nodes, path.stem, inp_vis, out_vis, initializer=[init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))


class V1ConverterStrictTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="soltts_converter_test_")
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_patch_requires_all_external_tensors_and_exact_shape(self):
        shell = make_external_shell(self.root / "shell.onnx", [("w", [2, 3])])
        with self.assertRaises(v1_converter.ConverterError):
            v1_converter.patch_and_save_embedded(str(shell), {}, str(self.root / "out.onnx"), is_fp16=False)
        with self.assertRaises(v1_converter.ConverterError):
            v1_converter.patch_and_save_embedded(
                str(shell), {"w": v1_converter.torch.ones((2, 2), dtype=v1_converter.torch.float32)},
                str(self.root / "out.onnx"), is_fp16=False)
        self.assertFalse((self.root / "out.onnx").exists())

    def test_patch_embeds_weights_and_metadata(self):
        shell = make_external_shell(self.root / "shell.onnx", [("w", [2, 3])])
        out = self.root / "out.onnx"
        v1_converter.patch_and_save_embedded(
            str(shell), {"w": v1_converter.torch.ones((2, 3), dtype=v1_converter.torch.float32)},
            str(out), is_fp16=False)
        self.assertTrue(out.is_file())
        model = onnx.load_model(str(out), load_external_data=False)
        init = model.graph.initializer[0]
        self.assertEqual(init.data_location, TensorProto.DEFAULT)
        self.assertEqual(len(init.external_data), 0)
        self.assertEqual(len(init.raw_data), 2 * 3 * 4)

    def test_publish_staging_rolls_back_on_failure(self):
        out = self.root / "target"
        out.mkdir()
        (out / "a.txt").write_text("old", encoding="utf-8")
        staging = self.root / "staging"
        staging.mkdir()
        (staging / "a.txt").write_text("new", encoding="utf-8")
        (staging / "b.txt").write_text("newb", encoding="utf-8")
        # Make destination b.txt a directory so replacing it fails after a.txt was replaced.
        (out / "b.txt").mkdir()
        with self.assertRaises(Exception):
            v1_converter.publish_staging(str(staging), str(out))
        self.assertEqual((out / "a.txt").read_text(encoding="utf-8"), "old")
        self.assertTrue((out / "b.txt").is_dir())

    def test_manifest_records_hashes_and_options(self):
        staging = self.root / "staging"
        staging.mkdir()
        (staging / "model.onnx").write_bytes(b"abc")
        ckpt = self.root / "gpt.ckpt"; ckpt.write_bytes(b"ckpt")
        pth = self.root / "sovits.pth"; pth.write_bytes(b"pth")
        args = type("Args", (), {
            "ckpt": str(ckpt), "pth": str(pth), "simplify": True, "quantize": False, "clean": True
        })()
        path = v1_converter.write_manifest(str(staging), args)
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema"], "soltts-v1-model-manifest-v1")
        self.assertEqual(manifest["model_version"], "v1")
        self.assertEqual(manifest["sources"]["ckpt"]["sha256"], v1_converter.sha256_file(ckpt))
        self.assertEqual(manifest["files"][0]["name"], "model.onnx")
        self.assertEqual(manifest["files"][0]["sha256"], v1_converter.sha256_file(staging / "model.onnx"))


class VerifyModelDirTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="soltts_verify_test_")
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _make_resources(self):
        res = self.root / "resources"
        for rel in [
            "shared/v1_extra/bert/tokenizer/tokenizer.json",
            "shared/v1_extra/bert/roberta.onnx",
            "shared/v1_extra/hubert/chinese-hubert-base_full.onnx",
            "shared/v1_extra/speaker_encoder.onnx",
            "shared/g2p/dicts/chinese/opencpop-strict.txt",
            "shared/g2p/dicts/chinese/mandarin_pinyin.dict",
            "shared/g2p/dicts/chinese/polyphonic.json",
            "shared/g2p/dicts/english/cmudict.dict",
        ]:
            p = res / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x", encoding="utf-8")
        for rel in [
            "shared/g2p/dicts/chinese/jieba",
            "shared/g2p/dicts/japanese/open_jtalk_dic_utf_8-1.11",
        ]:
            (res / rel).mkdir(parents=True, exist_ok=True)
        return res

    def _make_model_dir(self, resources):
        md = resources / "models_v1" / "demo"
        md.mkdir(parents=True, exist_ok=True)
        for name, (inputs, outputs) in verify_model_dir.EXPECTED_IO.items():
            make_verified_model(md / name, inputs, outputs)
        return md

    def test_valid_model_dir_passes(self):
        res = self._make_resources()
        md = self._make_model_dir(res)
        result = verify_model_dir.verify_model_dir(md, str(res))
        self.assertTrue(result["ok"], result["errors"])

    def test_manifest_tamper_and_missing_file_detected(self):
        res = self._make_resources()
        md = self._make_model_dir(res)
        ckpt = self.root / "gpt.ckpt"; ckpt.write_bytes(b"c")
        pth = self.root / "p.pth"; pth.write_bytes(b"p")
        args = type("Args", (), {"ckpt": str(ckpt), "pth": str(pth), "simplify": False, "quantize": False, "clean": True})()
        v1_converter.write_manifest(str(md), args)
        result = verify_model_dir.verify_model_dir(md, str(res))
        self.assertTrue(result["ok"], result["errors"])
        (md / "vits.onnx").write_bytes(b"tampered")
        result = verify_model_dir.verify_model_dir(md, str(res))
        self.assertFalse(result["ok"])
        self.assertTrue(any("sha256 mismatch" in e for e in result["errors"]))

    def test_unescaped_kv_pair_and_missing_required_model_fail(self):
        res = self._make_resources()
        md = self._make_model_dir(res)
        (md / "t2s_encoder.onnx").unlink()
        make_verified_model(md / "t2s_stage_decoder_kvlayout.onnx", {"iy"}, {"y"})
        result = verify_model_dir.verify_model_dir(md, str(res))
        self.assertFalse(result["ok"])
        self.assertTrue(any("missing required model file: t2s_encoder.onnx" in e for e in result["errors"]))
        self.assertTrue(any("KV layout" in e for e in result["errors"]))


if __name__ == "__main__":
    unittest.main()
