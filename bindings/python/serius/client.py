"""Zero-dependency OpenAI-compatible HTTP client for `serius serve`."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union


class SeriusHTTPError(RuntimeError):
    """Structured error returned by the Serius HTTP server."""

    def __init__(
        self,
        status: int,
        message: str,
        error_type: str = "api_error",
        param: Optional[str] = None,
        code: Optional[str] = None,
    ) -> None:
        super().__init__(f"HTTP {status} ({error_type}): {message}")
        self.status = status
        self.message = message
        self.error_type = error_type
        self.param = param
        self.code = code


class _HttpTransport:
    def __init__(self, base_url: str, api_key: Optional[str], timeout: float) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            headers.update(extra)
        return headers

    def _raise_http_error(self, exc: urllib.error.HTTPError) -> None:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
            err = parsed.get("error", {}) if isinstance(parsed, dict) else {}
            raise SeriusHTTPError(
                exc.code,
                str(err.get("message", raw or exc.reason)),
                str(err.get("type", "api_error")),
                err.get("param"),
                err.get("code"),
            ) from None
        except json.JSONDecodeError:
            raise SeriusHTTPError(exc.code, raw or str(exc.reason)) from None

    def request_json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        *,
        headers: Optional[Dict[str, str]] = None,
    ) -> Any:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req_headers = self._headers(headers)
        if data is not None:
            req_headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers=req_headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                text = resp.read().decode("utf-8", errors="replace")
                return json.loads(text) if text else {}
        except urllib.error.HTTPError as exc:
            self._raise_http_error(exc)

    def request_text(self, method: str, path: str, *, accept: str = "text/plain") -> str:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            headers=self._headers({"Accept": accept}),
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            self._raise_http_error(exc)

    def stream_sse(self, path: str, payload: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers=self._headers({"Content-Type": "application/json", "Accept": "text/event-stream"}),
            method="POST",
        )
        try:
            resp = urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            self._raise_http_error(exc)

        def _iter() -> Iterator[Dict[str, Any]]:
            with resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    body = line[5:].strip()
                    if body == "[DONE]":
                        break
                    yield json.loads(body)

        return _iter()


class _ChatCompletionsAPI:
    def __init__(self, transport: _HttpTransport) -> None:
        self._t = transport

    def create(
        self,
        *,
        messages: Sequence[Dict[str, Any]],
        model: str = "default",
        stream: bool = False,
        **kwargs: Any,
    ) -> Union[Dict[str, Any], Iterator[Dict[str, Any]]]:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "stream": stream,
            **kwargs,
        }
        if stream:
            return self._t.stream_sse("/v1/chat/completions", payload)
        return self._t.request_json("POST", "/v1/chat/completions", payload)


class _ChatAPI:
    def __init__(self, transport: _HttpTransport) -> None:
        self.completions = _ChatCompletionsAPI(transport)


class _CompletionsAPI:
    def __init__(self, transport: _HttpTransport) -> None:
        self._t = transport

    def create(
        self,
        *,
        prompt: str,
        model: str = "default",
        stream: bool = False,
        **kwargs: Any,
    ) -> Union[Dict[str, Any], Iterator[Dict[str, Any]]]:
        payload: Dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": stream,
            **kwargs,
        }
        if stream:
            return self._t.stream_sse("/v1/completions", payload)
        return self._t.request_json("POST", "/v1/completions", payload)


class _EmbeddingsAPI:
    def __init__(self, transport: _HttpTransport) -> None:
        self._t = transport

    def create(self, *, input: Union[str, Sequence[str]], model: str = "default") -> Dict[str, Any]:
        payload = {"model": model, "input": input if isinstance(input, str) else list(input)}
        return self._t.request_json("POST", "/v1/embeddings", payload)


class _ModelsAPI:
    def __init__(self, transport: _HttpTransport) -> None:
        self._t = transport

    def list(self) -> Dict[str, Any]:
        return self._t.request_json("GET", "/v1/models")

    def retrieve(self, model_id: str) -> Dict[str, Any]:
        return self._t.request_json("GET", f"/v1/models/{model_id}")

    def load(
        self,
        path: str,
        *,
        name: Optional[str] = None,
        model_type: str = "llama",
        quant: Optional[str] = None,
        admin_token: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"path": path, "type": model_type}
        if name:
            payload["name"] = name
        if quant:
            payload["quant"] = quant
        headers = {"Authorization": f"Bearer {admin_token}"} if admin_token else None
        return self._t.request_json("POST", "/v1/models/load", payload, headers=headers)

    def delete(self, model_id: str, *, admin_token: Optional[str] = None) -> Dict[str, Any]:
        headers = {"Authorization": f"Bearer {admin_token}"} if admin_token else None
        return self._t.request_json("DELETE", f"/v1/models/{model_id}", headers=headers)


class SeriusClient:
    """OpenAI-compatible client targeting a running `serius serve` instance."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        *,
        api_key: Optional[str] = None,
        timeout: float = 60.0,
    ) -> None:
        self._transport = _HttpTransport(base_url, api_key, timeout)
        self.chat = _ChatAPI(self._transport)
        self.completions = _CompletionsAPI(self._transport)
        self.embeddings = _EmbeddingsAPI(self._transport)
        self.models = _ModelsAPI(self._transport)

    def health(self) -> Dict[str, Any]:
        return self._transport.request_json("GET", "/health")

    def metrics(self, *, as_json: bool = False) -> Union[str, Dict[str, Any]]:
        if as_json:
            return self._transport.request_json("GET", "/metrics")
        return self._transport.request_text("GET", "/metrics")
