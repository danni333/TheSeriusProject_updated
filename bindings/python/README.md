# Serius Python SDK

Zero-dependency Python bindings for **TheSeriusProject** supporting both:
1. **In-process native inference** (`SeriusModel` / `SeriusContext` via `serius_c`).
2. **OpenAI-compatible HTTP client** (`SeriusClient` targeting `serius serve`).

## Install (editable)

```bash
pip install -e bindings/python
```

## Native In-Process Usage

```python
from serius import SeriusModel

with SeriusModel("models/smollm2-q4/SmolLM2-135M-Instruct-Q4_0.gguf", gpu="auto") as model:
    with model.create_context() as ctx:
        for piece in ctx.chat([{"role": "user", "content": "Hello!"}], max_tokens=64, stream=True):
            print(piece, end="", flush=True)
```

If `serius_c.dll` / `libserius_c.so` is not in a standard `build*/src/` directory, set `SERIUS_LIB_PATH` to its path.

## HTTP Client Usage

```python
from serius import SeriusClient

client = SeriusClient("http://127.0.0.1:8080", api_key="secret")
resp = client.chat.completions.create(
    messages=[{"role": "user", "content": "Write a haiku about C++."}],
    n=2,
    max_tokens=64,
)
for choice in resp["choices"]:
    print(choice["index"], choice["message"]["content"])
```
