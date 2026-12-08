"""End-to-end tests for the Serius Python SDK (native ctypes + HTTP client)."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "bindings" / "python"))

from serius import SeriusClient, SeriusError, SeriusHTTPError, SeriusModel, native_version  # noqa: E402


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _find_serius_exe() -> Path:
    for build_dir in ("build-ninja", "build-lean", "build", "build_cuda", "build-ninja2"):
        for cand in (
            REPO_ROOT / build_dir / "src" / "serius.exe",
            REPO_ROOT / build_dir / "src" / "Release" / "serius.exe",
            REPO_ROOT / build_dir / "src" / "serius",
        ):
            if cand.is_file():
                return cand
    raise FileNotFoundError("Could not find built serius executable")


def _write_tiny_model_dir(root: Path) -> None:
    vocab = {"<PAD>": 0, "<UNK>": 1, "<BOS>": 2, "<EOS>": 3}
    for b in range(256):
        vocab[chr(b) if 32 <= b < 127 else f"<0x{b:02X}>"] = 4 + b
    with open(root / "tokenizer.json", "w", encoding="utf-8") as f:
        json.dump({"model": {"vocab": vocab, "merges": []}}, f)
    with open(root / "config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "vocab_size": len(vocab),
                "hidden_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "intermediate_size": 128,
                "max_position_embeddings": 64,
            },
            f,
        )


class TestSeriusNativeBindings(unittest.TestCase):
    def test_version_and_missing_model(self) -> None:
        self.assertTrue(len(native_version()) > 0)
        with self.assertRaises(SeriusError):
            SeriusModel("nonexistent_model_file_xyz.gguf", gpu="cpu")

    def test_load_tokenize_embed_generate_stream_and_chat(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_dir = Path(td)
            _write_tiny_model_dir(model_dir)

            with SeriusModel(str(model_dir), gpu="cpu") as model:
                self.assertGreaterEqual(model.vocab_size, 260)
                self.assertEqual(model.hidden_size, 64)
                self.assertEqual(model.context_length, 64)

                toks = model.tokenize("abc")
                self.assertGreater(len(toks), 0)
                self.assertEqual(model.detokenize(toks), "abc")

                emb = model.embed("abc")
                self.assertEqual(len(emb), 64)

                with model.create_context() as ctx:
                    out = ctx.generate("hi", max_tokens=4, temperature=0.0, seed=1)
                    self.assertIsInstance(out, str)

                    pieces = list(ctx.generate("hi", max_tokens=4, temperature=0.0, seed=1, stream=True))
                    self.assertIsInstance(pieces, list)

                    reply = ctx.chat([{"role": "user", "content": "hello"}], max_tokens=4, temperature=0.0, seed=1)
                    self.assertIsInstance(reply, str)
                    ctx.reset()


class TestSeriusHttpClientE2E(unittest.TestCase):
    def test_auth_rate_limit_and_multichoice(self) -> None:
        exe = _find_serius_exe()
        port = _find_free_port()
        proc = subprocess.Popen(
            [
                str(exe),
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--api-key",
                "py-secret",
                "--rate-limit-rps",
                "2",
                "--rate-limit-burst",
                "4",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            unauth = SeriusClient(f"http://127.0.0.1:{port}", timeout=10.0)
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                try:
                    if unauth.health().get("status") == "ok":
                        break
                except Exception:
                    time.sleep(0.1)
            else:
                self.fail("serius serve did not become healthy in time")

            with self.assertRaises(SeriusHTTPError) as ctx:
                unauth.models.list()
            self.assertEqual(ctx.exception.status, 401)
            self.assertEqual(ctx.exception.code, "invalid_api_key")

            client = SeriusClient(f"http://127.0.0.1:{port}", api_key="py-secret", timeout=10.0)
            models = client.models.list()
            self.assertEqual(models["object"], "list")

            resp = client.chat.completions.create(
                messages=[{"role": "user", "content": "Ping"}],
                n=2,
                max_tokens=4,
            )
            self.assertEqual(len(resp["choices"]), 2)
            self.assertEqual(resp["choices"][0]["index"], 0)
            self.assertEqual(resp["choices"][1]["index"], 1)

            # Burst=4, 2 requests already consumed -> 3rd & 4th succeed, 5th hits 429.
            hit_429 = False
            for _ in range(5):
                try:
                    client.models.list()
                except SeriusHTTPError as exc:
                    if exc.status == 429:
                        self.assertEqual(exc.code, "rate_limit_exceeded")
                        hit_429 = True
                        break
            self.assertTrue(hit_429)
        finally:
            proc.terminate()
            proc.wait(timeout=5)
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()


if __name__ == "__main__":
    unittest.main()
