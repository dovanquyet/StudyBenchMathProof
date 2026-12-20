"""LiteLLM / OpenAI-compatible HTTP client with streaming support and sequential execution."""

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List


class LLMClient:
    """Minimal zero-dependency client for OpenAI-compatible endpoints.

    Uses streaming by default so requests are not capped by the 8,000-token
    non-streaming proxy limit, and executes 1 concurrent request at a time.
    """

    def __init__(
        self,
        base_url: str = "",
        api_key: str = "",
        timeout: int = 240,
        max_retries: int = 5,
        stream: bool = True,
    ) -> None:
        self.base_url = (
            base_url or os.environ.get("LITELLM_BASE_URL", "https://llm-api.arc.vt.edu/api/v1")
        ).rstrip("/")
        self.api_key = api_key or os.environ.get("LITELLM_API_KEY", "")
        self.timeout = timeout
        self.max_retries = max_retries
        self.stream = stream

    def chat(
        self,
        model: str,
        messages: List[Dict[str, str]],
        max_tokens: int = 16384,
        temperature: float = 0.0,
        stream: bool = None,
        reasoning_effort: str = "",
    ) -> Dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("LITELLM_API_KEY is not set.")

        use_stream = self.stream if stream is None else stream
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": use_stream,
        }
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        elif "gpt-oss" in model and "thinking" not in model:
            payload["reasoning_effort"] = "low"
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        last_err: Exception = RuntimeError("Unreachable")
        for attempt in range(self.max_retries):
            req = urllib.request.Request(f"{self.base_url}/chat/completions", data=body, headers=headers)
            t0 = time.time()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    if not use_stream:
                        data = json.loads(resp.read().decode("utf-8"))
                        msg = data["choices"][0]["message"]
                        return {
                            "content": msg.get("content") or "",
                            "reasoning": msg.get("reasoning_content") or "",
                            "usage": data.get("usage", {}),
                            "elapsed_s": round(time.time() - t0, 2),
                        }

                    content_parts: List[str] = []
                    reasoning_parts: List[str] = []
                    usage: Dict[str, Any] = {}
                    for raw_line in resp:
                        if time.time() - t0 > self.timeout:
                            break
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        chunk = json.loads(data_str)
                        if chunk.get("usage"):
                            usage = chunk["usage"]
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        if delta.get("content"):
                            content_parts.append(delta["content"])
                        if delta.get("reasoning_content"):
                            reasoning_parts.append(delta["reasoning_content"])

                    return {
                        "content": "".join(content_parts),
                        "reasoning": "".join(reasoning_parts),
                        "usage": usage,
                        "elapsed_s": round(time.time() - t0, 2),
                    }
            except urllib.error.HTTPError as e:
                last_err = e
                if e.code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                    wait_s = min(60, 5 * (2 ** attempt)) if e.code == 429 else (2 ** attempt)
                    time.sleep(wait_s)
                    continue
                raise
            except Exception as e:
                last_err = e
                if attempt + 1 < self.max_retries:
                    time.sleep(2 ** attempt)
                    continue
                raise
        raise last_err
