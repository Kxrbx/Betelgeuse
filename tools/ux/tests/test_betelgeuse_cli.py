#!/usr/bin/env python3
"""Focused tests for the Betelgeuse user CLI."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

CLI = Path(__file__).resolve().parents[1] / "betelgeuse.py"
spec = importlib.util.spec_from_file_location("betelgeuse_cli", CLI)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules[spec.name] = module
spec.loader.exec_module(module)


class RangeHandler(BaseHTTPRequestHandler):
    payload = b""

    def do_GET(self):  # noqa: N802
        data = self.payload
        header = self.headers.get("Range", "")
        if header.startswith("bytes="):
            start = int(header.split("=", 1)[1].rstrip("-"))
            data = data[start:]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(self.payload)-1}/{len(self.payload)}")
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class DownloadResumeTest(unittest.TestCase):
    def test_resume_and_verify(self):
        payload = bytes(range(256)) * 4096
        digest = hashlib.sha256(payload).hexdigest()
        RangeHandler.payload = payload
        server = ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as folder:
                dest = Path(folder) / "file.bin"
                part = dest.with_name(dest.name + ".part")
                part.write_bytes(payload[: len(payload) // 2])
                url = f"http://127.0.0.1:{server.server_port}/file.bin"
                module.download(url, dest, len(payload), digest, "file.bin")
                self.assertEqual(dest.read_bytes(), payload)
                self.assertFalse(part.exists())
        finally:
            server.shutdown()
            server.server_close()


class HubHandler(BaseHTTPRequestHandler):
    payloads = {}
    requests = []
    commit = "0123456789abcdef0123456789abcdef01234567"

    def do_GET(self):  # noqa: N802
        HubHandler.requests.append((self.path, self.headers.get("Authorization")))
        parsed = urlsplit(self.path)
        if parsed.path.startswith("/api/models/"):
            siblings = []
            for name, payload in HubHandler.payloads.items():
                siblings.append({
                    "rfilename": name,
                    "size": len(payload),
                    "lfs": {"sha256": hashlib.sha256(payload).hexdigest()},
                })
            data = json.dumps({"sha": HubHandler.commit, "siblings": siblings}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        prefix = f"/org/repo/resolve/{HubHandler.commit}/"
        if not parsed.path.startswith(prefix):
            self.send_error(404)
            return
        name = parsed.path[len(prefix):]
        data = HubHandler.payloads.get(name)
        if data is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class HubPullTest(unittest.TestCase):
    def test_nested_file_auth_revision_and_download(self):
        payloads = {
            "config.json": b'{"model_type":"inkling2"}',
            "tiktoken/tokenizer.model": b"small tokenizer fixture",
        }
        HubHandler.payloads = payloads
        HubHandler.requests = []
        server = ThreadingHTTPServer(("127.0.0.1", 0), HubHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        saved = {
            "HF": module.HF,
            "MODEL_REPO": module.MODEL_REPO,
            "MODEL_FILES": module.MODEL_FILES,
        }
        old_token = os.environ.get("HF_TOKEN")
        try:
            module.HF = f"http://127.0.0.1:{server.server_port}"
            module.MODEL_REPO = "org/repo"
            module.MODEL_FILES = [
                (name, hashlib.sha256(data).hexdigest()) for name, data in payloads.items()
            ]
            os.environ["HF_TOKEN"] = "test-token"
            with tempfile.TemporaryDirectory() as folder:
                module.cmd_pull(type("Args", (), {
                    "what": "inkling-2-mini",
                    "dir": folder,
                    "revision": "refs/pr/3",
                    "no_oracle": True,
                    "no_latent": True,
                    "no_dspark": True,
                })())
                self.assertEqual((Path(folder) / "config.json").read_bytes(), payloads["config.json"])
                self.assertEqual(
                    (Path(folder) / "tiktoken" / "tokenizer.model").read_bytes(),
                    payloads["tiktoken/tokenizer.model"],
                )
            self.assertTrue(any("revision/refs%2Fpr%2F3" in path for path, _ in HubHandler.requests))
            self.assertTrue(any("/resolve/" + HubHandler.commit + "/tiktoken/tokenizer.model" in path
                                for path, _ in HubHandler.requests))
            self.assertTrue(all(token == "Bearer test-token" for _, token in HubHandler.requests))
        finally:
            if old_token is None:
                os.environ.pop("HF_TOKEN", None)
            else:
                os.environ["HF_TOKEN"] = old_token
            module.HF = saved["HF"]
            module.MODEL_REPO = saved["MODEL_REPO"]
            module.MODEL_FILES = saved["MODEL_FILES"]
            server.shutdown()
            server.server_close()

    def test_checkpoint_discovery_uses_shard_index(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "config.json").write_text("{}")
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}})
            )
            self.assertFalse(module.has_checkpoint(root))
            (root / "model-00001-of-00002.safetensors").write_bytes(b"a")
            (root / "model-00002-of-00002.safetensors").write_bytes(b"b")
            self.assertTrue(module.has_checkpoint(root))

    def test_public_repository_needs_no_token(self):
        payload = b"public fixture"
        HubHandler.payloads = {"config.json": payload}
        HubHandler.requests = []
        server = ThreadingHTTPServer(("127.0.0.1", 0), HubHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        old_hf = module.HF
        old_tokens = {name: os.environ.pop(name, None) for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
        try:
            module.HF = f"http://127.0.0.1:{server.server_port}"
            resources = module.resolve_hf_snapshot(
                "org/repo", "main", [("config.json", hashlib.sha256(payload).hexdigest())]
            )
            self.assertEqual(resources["config.json"].size, len(payload))
            self.assertTrue(HubHandler.requests)
            self.assertTrue(all(token is None for _, token in HubHandler.requests))
        finally:
            module.HF = old_hf
            for name, value in old_tokens.items():
                if value is not None:
                    os.environ[name] = value
            server.shutdown()
            server.server_close()


class ConfigTest(unittest.TestCase):
    def test_context_and_threads(self):
        hw = {"gpu": {"vram_mib": 12288}, "ram_gib": 15.4, "cpu": {"physical": 6}}
        self.assertEqual(module.choose_context(hw, 0), 16896)
        self.assertEqual(module.choose_threads(hw, 0), 5)
        self.assertEqual(module.choose_context({**hw, "gpu": {"vram_mib": 24576}}, 0), 65536)
        self.assertEqual(module.choose_context({**hw, "ram_gib": 8}, 0), 8192)


    def test_expert_cache_scales_with_vram(self):
        model = Path("Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
        self.assertEqual(module.auto_config({"gpu": {"vram_mib": 12288}}, model)["expert_cache_mib"], 2560)
        self.assertEqual(module.auto_config({"gpu": {"vram_mib": 16376}}, model)["expert_cache_mib"], 5120)
        self.assertEqual(module.auto_config({"gpu": {"vram_mib": 16376}}, model, 32768)["expert_cache_mib"], 6400)
        self.assertEqual(module.auto_config({"gpu": {"vram_mib": 24564}}, model)["expert_cache_mib"], 10240)
        gsq = Path("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.gguf")
        self.assertEqual(module.auto_config({"gpu": {"vram_mib": 15000}}, gsq)["expert_cache_mib"], 4096)


    def test_n_cpu_moe_moves_vram_between_layers_and_cache(self):
        model = Path("Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
        hw = {"gpu": {"vram_mib": 16376}}
        self.assertEqual(module.auto_config(hw, model, 32768, 25)["expert_cache_mib"], 6400)
        fewer = module.auto_config(hw, model, 32768, 23)
        self.assertEqual((fewer["n_cpu_moe"], fewer["expert_cache_mib"]), (23, 5376))
        self.assertEqual(module.auto_config({"gpu": {"vram_mib": 24564}}, model, 32768, 20)["expert_cache_mib"], 8192)
        with self.assertRaises(SystemExit):
            module.auto_config(hw, model, 32768, 40)


    def test_expert_cache_uses_free_vram(self):
        model = Path("Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
        plan = module.auto_config({"gpu": {"vram_mib": 16376, "used_mib": 1000}}, model)
        self.assertEqual(plan["expert_cache_mib"], 4096)
        self.assertEqual((plan["context"], plan["kv_type"]), (131072, "q8_0"))
        desktop = module.auto_config({"gpu": {"vram_mib": 16376, "used_mib": 2441}}, model)
        self.assertEqual((desktop["context"], desktop["expert_cache_mib"]), (131072, 2560))
        tight = module.auto_config({"gpu": {"vram_mib": 16376, "used_mib": 3500}}, model)
        self.assertEqual((tight["context"], tight["expert_cache_mib"]), (65536, 2304))
        small = module.auto_config({"gpu": {"vram_mib": 12288, "used_mib": 0}}, model)
        self.assertEqual((small["expert_cache_mib"], small["context"], small["kv_type"]), (2560, 4096, "q4_0"))


class HardwareProbeTest(unittest.TestCase):
    def test_nvidia_smi_is_optional(self):
        with patch.object(module.subprocess, "run", side_effect=FileNotFoundError):
            self.assertEqual(module.nvidia_info(), {})

    def test_nvidia_smi_free_vram_and_gpu_choice(self):
        out = "RTX 3060, 8.6, 12288, 300, 580.10, GPU-aaaa-1111\nRTX 4080, 8.9, 16376, 1000, 581.02, GPU-bbbb-2222\n"
        done = subprocess.CompletedProcess([], 0, stdout=out, stderr="")
        with patch.object(module.subprocess, "run", return_value=done), patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            gpu = module.nvidia_info()
            self.assertEqual((gpu["name"], gpu["vram_mib"], gpu["used_mib"]), ("RTX 4080", 16376, 1000))
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"
            self.assertEqual(module.nvidia_info()["name"], "RTX 3060")
            os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-aaaa,GPU-bbbb-2222"
            self.assertEqual(module.nvidia_info()["name"], "RTX 3060")
            os.environ["CUDA_VISIBLE_DEVICES"] = "1,0"
            self.assertEqual(module.nvidia_info()["name"], "RTX 4080")
        self.assertTrue(module.driver_ok("1000.1"))
        self.assertFalse(module.driver_ok("575.64"))

    def test_update_keeps_install_dir(self):
        class Resp:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self): return b"exit 0\n"
        done = subprocess.CompletedProcess([], 0)
        with patch.object(module.urllib.request, "urlopen", return_value=Resp()), \
                patch.object(module, "install_root", return_value=Path("/opt/bel")), \
                patch.object(module.subprocess, "run", return_value=done) as run, \
                patch.object(module.os, "name", "posix"):
            with self.assertRaises(SystemExit):
                module.cmd_update(module.argparse.Namespace(check=False))
        self.assertEqual(run.call_args[0][0][-2:], ["--install-dir", "/opt/bel"])

    def test_oracle_accepts_avx512_vnni(self):
        hw = {"cpu": {"vnni": False, "avx512_vnni": True, "avx2": False}}
        with patch.object(module, "oracle_home", return_value=Path("/nonexistent")):
            ok, reason = module.oracle_state(hw, {"oracle": True})
        self.assertFalse(ok)
        self.assertIn("not installed", reason)
        ok, reason = module.oracle_state({"cpu": {"vnni": False, "avx512_vnni": False, "avx2": False}}, {"oracle": True})
        self.assertIn("lacks", reason)

    def test_health_host(self):
        self.assertEqual(module.health_host("0.0.0.0"), "127.0.0.1")
        self.assertEqual(module.health_host("::"), "[::1]")
        self.assertEqual(module.health_host("192.168.1.5"), "192.168.1.5")
        self.assertEqual(module.health_host("fe80::1"), "[fe80::1]")


class GgufArgsTest(unittest.TestCase):
    def run_gguf(self, model_name, hw, draft=None, context=0):
        captured = {}

        def fake_run(argv, *a, **k):
            captured["argv"] = argv
            return subprocess.CompletedProcess(argv, 0)

        args = type("Args", (), {"context": context, "threads": 2, "prompt": None, "one_shot": False,
                                 "max_tokens": 0, "no_display_prompt": False, "extra": [],
                                 "no_draft": getattr(self, "no_draft", False)})()
        qwen4 = module.is_qwen4_35b(model_name)
        with patch.object(module, "find_binary", return_value=Path("bel-cli")), \
                patch.object(module.subprocess, "run", side_effect=fake_run):
            with self.assertRaises(SystemExit):
                module.cmd_run_gguf(args, hw, Path(model_name), draft, qwen4)
        return captured["argv"]

    def opt(self, argv, flag):
        return argv[argv.index(flag) + 1]

    def test_qwen4_16gb_defaults(self):
        hw = {"gpu": {"vram_mib": 16376, "used_mib": 0}, "cpu": {"physical": 8}}
        argv = self.run_gguf("Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", hw)
        self.assertEqual(self.opt(argv, "-c"), "131072")
        self.assertEqual((self.opt(argv, "-ctk"), self.opt(argv, "-ctv")), ("q8_0", "q8_0"))
        self.assertEqual(self.opt(argv, "--prefill-ubatch"), "4096")
        self.assertEqual(self.opt(argv, "--prefill-min-tokens"), "4096")
        self.assertEqual(self.opt(argv, "--moe-cache-mib"), "5120")
        n = self.opt(argv, "--n-cpu-moe")
        self.assertTrue(self.opt(argv, "-ot").startswith(f"blk\\.{n}\\."))
        self.assertEqual((self.opt(argv, "--load-mode"), self.opt(argv, "--lazy-mode")), ("none", "on"))

    def test_cli_draft_skips_server_only_flag(self):
        hw = {"gpu": {"vram_mib": 16376, "used_mib": 0}, "cpu": {"physical": 8}}
        argv = self.run_gguf("Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", hw, draft=Path("draft.gguf"))
        self.assertEqual(self.opt(argv, "--spec-type"), "draft-dflash2")
        self.assertNotIn("--spec-draft-adaptive", argv)
        self.assertIn("--spec-draft-adaptive", module.gguf_extra_args(Path("m.gguf"), Path("draft.gguf"), True))
        self.no_draft = True
        self.assertNotIn("--spec-type", self.run_gguf("Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", hw, draft=Path("draft.gguf")))

    def test_qwen4_12gb_unchanged(self):
        hw = {"gpu": {"vram_mib": 12288, "used_mib": 0}, "cpu": {"physical": 6}}
        argv = self.run_gguf("Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", hw, context=0)
        self.assertEqual(self.opt(argv, "-c"), "4096")
        self.assertEqual((self.opt(argv, "-ctk"), self.opt(argv, "-ctv")), ("q4_0", "q4_0"))
        self.assertEqual(self.opt(argv, "--moe-cache-mib"), "2560")
        self.assertEqual(self.opt(argv, "--prefill-min-tokens"), "2048")
        argv = self.run_gguf("Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", hw, context=8192)
        self.assertEqual(self.opt(argv, "-c"), "8192")

    def test_small_qwen4_gets_no_draft(self):
        hw = {"gpu": {"vram_mib": 16376, "used_mib": 0}, "cpu": {"physical": 8}}
        argv = self.run_gguf("Qwen4-8B-Q4_K_M.gguf", hw, draft=Path("draft.gguf"))
        self.assertNotIn("-md", argv)
        self.assertNotIn("--n-cpu-moe", argv)


class PartResumeTest(unittest.TestCase):
    def test_complete_part_needs_no_http(self):
        payload = b"complete shard"
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "file.bin"
            dest.with_name("file.bin.part").write_bytes(payload)
            with patch.object(module._opener, "open", side_effect=AssertionError("no HTTP expected")):
                module.download("http://invalid/", dest, len(payload), hashlib.sha256(payload).hexdigest(), "file.bin")
            self.assertEqual(dest.read_bytes(), payload)

    def test_redirect_drops_token_off_hub(self):
        handler = module._HubRedirect()
        req = module.urllib.request.Request("https://huggingface.co/x", headers={"Authorization": "Bearer t"})
        new = handler.redirect_request(req, None, 302, "Found", {}, "https://cdn-lfs.example.com/x")
        self.assertIsNone(new.get_header("Authorization"))
        new = handler.redirect_request(req, None, 302, "Found", {}, "https://cdn-lfs.huggingface.co/x")
        self.assertEqual(new.get_header("Authorization"), "Bearer t")


class PullDispatchTest(unittest.TestCase):
    def args(self, **kw):
        base = {"what": "inkling-2-mini", "dir": None, "revision": "main", "repo": None,
                "no_oracle": True, "no_latent": True, "no_dspark": True, "no_draft": True}
        base.update(kw)
        return type("Args", (), base)()

    def test_repo_goes_to_gguf_path(self):
        for args in (self.args(repo="org/model-GGUF:Q4_K_M"), self.args(what="org/model-GGUF:Q4_K_M")):
            with patch.object(module, "pull_hf_files", return_value=Path("m.gguf")) as pull, \
                    patch.object(module, "resolve_hf_snapshot", side_effect=AssertionError("inkling pulled")):
                module.cmd_pull(args)
            self.assertEqual(pull.call_args.args[0], "org/model-GGUF")
            self.assertIsNone(pull.call_args.args[2])
            self.assertEqual(pull.call_args.args[4], "Q4_K_M")

    def test_single_quant_selection(self):
        names = ["BF16/m-BF16-00001-of-00002.gguf", "BF16/m-BF16-00002-of-00002.gguf",
                 "m-Q4_K_M.gguf", "UD-IQ4_XS/m-UD-IQ4_XS-00002-of-00002.gguf",
                 "UD-IQ4_XS/m-UD-IQ4_XS-00001-of-00002.gguf", "mmproj-F16.gguf"]
        self.assertEqual(module.select_gguf_files(names, None, "r"),
                         ["UD-IQ4_XS/m-UD-IQ4_XS-00001-of-00002.gguf", "UD-IQ4_XS/m-UD-IQ4_XS-00002-of-00002.gguf"])
        self.assertEqual(module.select_gguf_files(names, "q4_k_m", "r"), ["m-Q4_K_M.gguf"])
        with self.assertRaises(SystemExit):
            module.select_gguf_files(["m-Q8_0.gguf", "m-Q6_K.gguf"], None, "r")


class CommandMappingTest(unittest.TestCase):
    def test_run_maps_to_bel_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            model = root / "model"
            model.mkdir()
            (model / "config.json").write_text("{}")
            (model / "model-00001-of-00001.safetensors").write_bytes(b"")
            capture = root / "args.txt"
            capture_env = root / "env.txt"
            script = bin_dir / "bel-cli"
            script.write_text(
                "#!/bin/sh\n"
                f"printf '%s\\n' \"$@\" > '{capture}'\n"
                f"env | grep '^INK2_ORACLE' > '{capture_env}'\n"
            )
            script.chmod(0o755)
            env = dict(os.environ)
            env.update({
                "BETELGEUSE_BIN": str(bin_dir),
                "XDG_DATA_HOME": str(root / "data"),
                "CAPTURE": str(capture),
            })
            result = subprocess.run(
                [sys.executable, str(CLI), "run", "inkling-2-mini", "--path", str(model),
                 "--prompt", "hello", "--one-shot", "--max-tokens", "8",
                 "--context", "1024", "--threads", "2", "--no-oracle"],
                text=True, capture_output=True, env=env,
            )
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            args = capture.read_text().splitlines()
            for expected in ("-m", str(model), "-c", "1024", "-t", "2", "-fa", "on",
                             "-ctk", "q8_0", "-ctv", "q4_0", "-p", "hello", "-st", "-n", "8"):
                self.assertIn(expected, args)
            self.assertIn("INK2_ORACLE=0", capture_env.read_text())


if __name__ == "__main__":
    unittest.main()
