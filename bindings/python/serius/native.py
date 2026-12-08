"""Native ctypes bindings for the libserius_c / serius_c shared library."""

from __future__ import annotations

import ctypes
import json
import os
import queue
import sys
import threading
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Union


class SeriusError(RuntimeError):
    """Raised when the native Serius C library reports an error."""


_GPU_MODE_MAP = {
    "auto": 0,
    "cpu": 1,
    "cuda": 2,
}


class _ModelParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("gpu_mode", ctypes.c_int32),
        ("gpu_layers", ctypes.c_int32),
        ("quant_tag", ctypes.c_char_p),
    ]


class _GenerateParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("max_tokens", ctypes.c_uint32),
        ("temperature", ctypes.c_float),
        ("top_k", ctypes.c_int32),
        ("top_p", ctypes.c_float),
        ("seed", ctypes.c_uint64),
        ("frequency_penalty", ctypes.c_float),
        ("presence_penalty", ctypes.c_float),
        ("stop_sequences", ctypes.POINTER(ctypes.c_char_p)),
        ("num_stop_sequences", ctypes.c_uint32),
        ("json_schema", ctypes.c_char_p),
        ("prepend_bos", ctypes.c_int32),
    ]


_TOKEN_CALLBACK = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)


def _lib_filenames() -> List[str]:
    if sys.platform == "win32":
        return ["serius_c.dll"]
    if sys.platform == "darwin":
        return ["libserius_c.dylib", "serius_c.dylib"]
    return ["libserius_c.so", "serius_c.so"]


def _find_library() -> Path:
    env_path = os.environ.get("SERIUS_LIB_PATH")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
        for name in _lib_filenames():
            if (p / name).is_file():
                return p / name

    here = Path(__file__).resolve().parent
    repo_root = here.parent.parent.parent
    candidates: List[Path] = [here]
    for build_dir in ("build-ninja", "build-lean", "build", "build_cuda", "build-ninja2"):
        candidates.append(repo_root / build_dir / "src")
        candidates.append(repo_root / build_dir / "src" / "Release")

    names = _lib_filenames()
    for base in candidates:
        for name in names:
            p = base / name
            if p.is_file():
                return p

    raise SeriusError(
        "Could not locate serius_c shared library. Build target 'serius_c' or set SERIUS_LIB_PATH."
    )


_LIB: Optional[ctypes.CDLL] = None
_LIB_LOCK = threading.Lock()


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        lib_path = _find_library()
        if sys.platform == "win32":
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(lib_path.parent))
                cuda_path = os.environ.get("CUDA_PATH")
                if cuda_path:
                    cuda_bin = Path(cuda_path) / "bin"
                    if cuda_bin.is_dir():
                        os.add_dll_directory(str(cuda_bin))
            try:
                lib = ctypes.CDLL(str(lib_path))
            except OSError:
                lib = ctypes.CDLL(str(lib_path), winmode=0)
        else:
            lib = ctypes.CDLL(str(lib_path))

        lib.serius_version.argtypes = []
        lib.serius_version.restype = ctypes.c_char_p

        lib.serius_last_error.argtypes = []
        lib.serius_last_error.restype = ctypes.c_char_p

        lib.serius_model_params_default.argtypes = []
        lib.serius_model_params_default.restype = _ModelParams

        lib.serius_generate_params_default.argtypes = []
        lib.serius_generate_params_default.restype = _GenerateParams

        lib.serius_model_load.argtypes = [ctypes.c_char_p, ctypes.POINTER(_ModelParams)]
        lib.serius_model_load.restype = ctypes.c_void_p

        lib.serius_model_free.argtypes = [ctypes.c_void_p]
        lib.serius_model_free.restype = None

        lib.serius_model_vocab_size.argtypes = [ctypes.c_void_p]
        lib.serius_model_vocab_size.restype = ctypes.c_int32

        lib.serius_model_context_length.argtypes = [ctypes.c_void_p]
        lib.serius_model_context_length.restype = ctypes.c_size_t

        lib.serius_model_hidden_size.argtypes = [ctypes.c_void_p]
        lib.serius_model_hidden_size.restype = ctypes.c_size_t

        lib.serius_model_is_chatml.argtypes = [ctypes.c_void_p]
        lib.serius_model_is_chatml.restype = ctypes.c_int32

        lib.serius_context_create.argtypes = [ctypes.c_void_p]
        lib.serius_context_create.restype = ctypes.c_void_p

        lib.serius_context_free.argtypes = [ctypes.c_void_p]
        lib.serius_context_free.restype = None

        lib.serius_context_reset.argtypes = [ctypes.c_void_p]
        lib.serius_context_reset.restype = None

        lib.serius_tokenize.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
        ]
        lib.serius_tokenize.restype = ctypes.c_int32

        lib.serius_detokenize.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_int32,
        ]
        lib.serius_detokenize.restype = ctypes.c_int32

        lib.serius_generate_alloc.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(_GenerateParams),
            _TOKEN_CALLBACK,
            ctypes.c_void_p,
        ]
        lib.serius_generate_alloc.restype = ctypes.c_void_p

        lib.serius_chat_alloc.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(_GenerateParams),
            _TOKEN_CALLBACK,
            ctypes.c_void_p,
        ]
        lib.serius_chat_alloc.restype = ctypes.c_void_p

        lib.serius_embed.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
        ]
        lib.serius_embed.restype = ctypes.c_int32

        lib.serius_free_string.argtypes = [ctypes.c_void_p]
        lib.serius_free_string.restype = None

        _LIB = lib
        return _LIB


def _last_error(lib: ctypes.CDLL) -> str:
    msg = lib.serius_last_error()
    return msg.decode("utf-8", errors="replace") if msg else "unknown error"


def native_version() -> str:
    """Return the compiled C library version string."""
    lib = _get_lib()
    return lib.serius_version().decode("utf-8", errors="replace")


def _build_gen_params(
    lib: ctypes.CDLL,
    *,
    max_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    seed: int,
    frequency_penalty: float,
    presence_penalty: float,
    stop: Optional[Sequence[str]],
    json_schema: Optional[Union[Dict, str]],
    prepend_bos: Optional[bool],
):
    gp = lib.serius_generate_params_default()
    gp.max_tokens = int(max_tokens)
    gp.temperature = float(temperature)
    gp.top_k = int(top_k)
    gp.top_p = float(top_p)
    gp.seed = int(seed)
    gp.frequency_penalty = float(frequency_penalty)
    gp.presence_penalty = float(presence_penalty)
    if prepend_bos is not None:
        gp.prepend_bos = 1 if prepend_bos else 0

    keepalive: List[object] = []
    if stop:
        encoded = [s.encode("utf-8") for s in stop]
        arr_type = ctypes.c_char_p * len(encoded)
        arr = arr_type(*encoded)
        keepalive.append(encoded)
        keepalive.append(arr)
        gp.stop_sequences = arr
        gp.num_stop_sequences = len(encoded)

    if json_schema is not None:
        schema_str = json.dumps(json_schema) if isinstance(json_schema, dict) else str(json_schema)
        schema_bytes = schema_str.encode("utf-8")
        keepalive.append(schema_bytes)
        gp.json_schema = schema_bytes

    return gp, keepalive


class SeriusModel:
    """In-process Serius LLaMA/Qwen model loaded via the native C API."""

    def __init__(
        self,
        path_or_hf: str,
        *,
        gpu: str = "auto",
        gpu_layers: int = -1,
        quant: Optional[str] = None,
    ) -> None:
        self._lib = _get_lib()
        if gpu not in _GPU_MODE_MAP:
            raise ValueError(f"gpu must be one of {list(_GPU_MODE_MAP)}, got {gpu!r}")

        mp = self._lib.serius_model_params_default()
        mp.gpu_mode = _GPU_MODE_MAP[gpu]
        mp.gpu_layers = int(gpu_layers)
        quant_bytes = quant.encode("utf-8") if quant else None
        if quant_bytes is not None:
            mp.quant_tag = quant_bytes

        handle = self._lib.serius_model_load(str(path_or_hf).encode("utf-8"), ctypes.byref(mp))
        if not handle:
            raise SeriusError(_last_error(self._lib))
        self._handle: Optional[int] = int(handle)

    def close(self) -> None:
        if self._handle:
            self._lib.serius_model_free(ctypes.c_void_p(self._handle))
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "SeriusModel":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _ptr(self) -> ctypes.c_void_p:
        if not self._handle:
            raise SeriusError("SeriusModel is closed")
        return ctypes.c_void_p(self._handle)

    @property
    def vocab_size(self) -> int:
        return int(self._lib.serius_model_vocab_size(self._ptr()))

    @property
    def context_length(self) -> int:
        return int(self._lib.serius_model_context_length(self._ptr()))

    @property
    def hidden_size(self) -> int:
        return int(self._lib.serius_model_hidden_size(self._ptr()))

    @property
    def is_chatml(self) -> bool:
        return bool(self._lib.serius_model_is_chatml(self._ptr()))

    def create_context(self) -> "SeriusContext":
        ctx = self._lib.serius_context_create(self._ptr())
        if not ctx:
            raise SeriusError(_last_error(self._lib))
        return SeriusContext(self, int(ctx))

    def tokenize(self, text: str, *, add_bos: bool = False) -> List[int]:
        raw = text.encode("utf-8")
        needed = self._lib.serius_tokenize(self._ptr(), raw, 1 if add_bos else 0, None, 0)
        if needed < 0:
            raise SeriusError(_last_error(self._lib))
        if needed == 0:
            return []
        buf = (ctypes.c_int32 * needed)()
        got = self._lib.serius_tokenize(self._ptr(), raw, 1 if add_bos else 0, buf, needed)
        if got < 0:
            raise SeriusError(_last_error(self._lib))
        return [int(buf[i]) for i in range(got)]

    def detokenize(self, tokens: Sequence[int]) -> str:
        if not tokens:
            return ""
        arr = (ctypes.c_int32 * len(tokens))(*[int(t) for t in tokens])
        needed = self._lib.serius_detokenize(self._ptr(), arr, len(tokens), None, 0)
        if needed < 0:
            raise SeriusError(_last_error(self._lib))
        buf = ctypes.create_string_buffer(needed + 1)
        got = self._lib.serius_detokenize(self._ptr(), arr, len(tokens), buf, needed + 1)
        if got < 0:
            raise SeriusError(_last_error(self._lib))
        return buf.value.decode("utf-8", errors="replace")

    def embed(self, text: str) -> List[float]:
        raw = text.encode("utf-8")
        dim = self._lib.serius_embed(self._ptr(), raw, None, 0)
        if dim <= 0:
            raise SeriusError(_last_error(self._lib))
        buf = (ctypes.c_float * dim)()
        got = self._lib.serius_embed(self._ptr(), raw, buf, dim)
        if got < 0:
            raise SeriusError(_last_error(self._lib))
        return [float(buf[i]) for i in range(got)]


class SeriusContext:
    """Stateful inference context (KV cache + multi-turn prefix reuse)."""

    def __init__(self, model: SeriusModel, handle: int) -> None:
        self._model = model
        self._lib = model._lib
        self._handle: Optional[int] = handle

    def close(self) -> None:
        if self._handle:
            self._lib.serius_context_free(ctypes.c_void_p(self._handle))
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "SeriusContext":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _ptr(self) -> ctypes.c_void_p:
        if not self._handle:
            raise SeriusError("SeriusContext is closed")
        if not self._model._handle:
            raise SeriusError("Parent SeriusModel is closed")
        return ctypes.c_void_p(self._handle)

    def reset(self) -> None:
        self._lib.serius_context_reset(self._ptr())

    def _call_alloc(
        self,
        fn,
        payload: str,
        *,
        max_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        seed: int,
        frequency_penalty: float,
        presence_penalty: float,
        stop: Optional[Sequence[str]],
        json_schema: Optional[Union[Dict, str]],
        prepend_bos: Optional[bool],
        stream: bool,
    ) -> Union[str, Iterator[str]]:
        gp, _keepalive = _build_gen_params(
            self._lib,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            stop=stop,
            json_schema=json_schema,
            prepend_bos=prepend_bos,
        )
        raw_payload = payload.encode("utf-8")

        if not stream:
            ptr = fn(self._ptr(), raw_payload, ctypes.byref(gp), _TOKEN_CALLBACK(0), None)
            if not ptr:
                raise SeriusError(_last_error(self._lib))
            try:
                return ctypes.cast(ptr, ctypes.c_char_p).value.decode("utf-8", errors="replace")
            finally:
                self._lib.serius_free_string(ctypes.c_void_p(ptr))

        token_queue: "queue.Queue[Optional[Union[str, Exception]]]" = queue.Queue()
        abort_flag = threading.Event()

        def _cb(piece: bytes, _user_data) -> int:
            if abort_flag.is_set():
                return 1
            if piece:
                token_queue.put(piece.decode("utf-8", errors="replace"))
            return 0

        cb_ref = _TOKEN_CALLBACK(_cb)

        def _worker() -> None:
            # Keep _keepalive and cb_ref alive until the C call finishes.
            _ = _keepalive
            try:
                ptr = fn(self._ptr(), raw_payload, ctypes.byref(gp), cb_ref, None)
                if not ptr:
                    token_queue.put(SeriusError(_last_error(self._lib)))
                else:
                    self._lib.serius_free_string(ctypes.c_void_p(ptr))
            except Exception as exc:
                token_queue.put(exc)
            finally:
                token_queue.put(None)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

        def _iter() -> Iterator[str]:
            try:
                while True:
                    item = token_queue.get()
                    if item is None:
                        break
                    if isinstance(item, Exception):
                        raise item
                    yield item
            finally:
                abort_flag.set()
                thread.join(timeout=5.0)

        return _iter()

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        seed: int = 0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        stop: Optional[Sequence[str]] = None,
        json_schema: Optional[Union[Dict, str]] = None,
        prepend_bos: Optional[bool] = None,
        stream: bool = False,
    ) -> Union[str, Iterator[str]]:
        return self._call_alloc(
            self._lib.serius_generate_alloc,
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            stop=stop,
            json_schema=json_schema,
            prepend_bos=prepend_bos,
            stream=stream,
        )

    def chat(
        self,
        messages: Sequence[Dict[str, str]],
        *,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        seed: int = 0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        stop: Optional[Sequence[str]] = None,
        json_schema: Optional[Union[Dict, str]] = None,
        prepend_bos: Optional[bool] = None,
        stream: bool = False,
    ) -> Union[str, Iterator[str]]:
        return self._call_alloc(
            self._lib.serius_chat_alloc,
            json.dumps(list(messages)),
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            stop=stop,
            json_schema=json_schema,
            prepend_bos=prepend_bos,
            stream=stream,
        )
