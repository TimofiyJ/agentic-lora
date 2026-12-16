"""Async HTTP client for vLLM's LoRA management and inference endpoints."""

import httpx

from .models import AdapterMeta


class VLLMClient:
    """Thin async wrapper around vLLM's REST API.

    Args:
        base_url: Base URL of the vLLM server, e.g. ``http://localhost:8000``.
        timeout: HTTP request timeout in seconds.
    """

    def __init__(self, base_url: str, timeout: float = 30.0):
        self._base = base_url.rstrip("/")
        self._timeout = timeout

    async def load_adapter(self, name: str, meta: AdapterMeta, load_inplace: bool = False) -> None:
        """Send a load request to vLLM.

        Args:
            name: Adapter name vLLM will use to identify it in inference requests.
            meta: Registry metadata containing the adapter path.
            load_inplace: If True, hot-swap weights without unloading first.

        Raises:
            httpx.HTTPStatusError: If vLLM returns a non-2xx response.
        """
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(
                f"{self._base}/v1/load_lora_adapter",
                json={"lora_name": name, "lora_path": meta.path, "load_inplace": load_inplace},
            )
            # vLLM returns 400 "already loaded" if the adapter survived a controller restart; treat as success.
            # Match loosely — vLLM 0.6.6.post1 renders this as "already beenloaded" (missing space).
            if resp.status_code == 400 and "already" in resp.text and "loaded" in resp.text:
                return
            resp.raise_for_status()

    async def unload_adapter(self, name: str) -> None:
        """Send an unload request to vLLM.

        Args:
            name: Adapter name to remove from GPU memory.

        Raises:
            httpx.HTTPStatusError: If vLLM returns a non-2xx response.
        """
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(
                f"{self._base}/v1/unload_lora_adapter",
                json={"lora_name": name},
            )
            # Already gone (e.g. vLLM restarted): treat as success so eviction can't wedge.
            if resp.status_code == 404 or (resp.status_code == 400 and "found" in resp.text):
                return
            resp.raise_for_status()

    async def completions(
        self,
        model: str,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
        stop: list[str] | None = None,
        repetition_penalty: float = 1.0,
    ) -> dict:
        """Call vLLM's /v1/completions endpoint (raw text continuation, no chat template).

        Args:
            model: Adapter name to use (vLLM routes to the loaded LoRA by name).
            prompt: Input text, sent to the model verbatim.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            stop: Optional stop sequences.
            repetition_penalty: vLLM sampling penalty for repeated tokens (1.0 = off).

        Returns:
            Raw vLLM completions response dict.

        Raises:
            httpx.HTTPStatusError: If vLLM returns a non-2xx response.
        """
        payload: dict = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "repetition_penalty": repetition_penalty,
        }
        if stop:
            payload["stop"] = stop
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(f"{self._base}/v1/completions", json=payload)
            resp.raise_for_status()
            return resp.json()

    async def chat_completions(
        self,
        model: str,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
        stop: list[str] | None = None,
        repetition_penalty: float = 1.0,
        system_prompt: str = "",
    ) -> dict:
        """Call vLLM's /v1/chat/completions endpoint.

        Wraps `prompt` as a single user message; vLLM applies the base model's
        chat template server-side. Required for Instruct-tuned base models —
        feeding an instruction straight through /v1/completions has no
        assistant-turn framing and the model free-runs instead of replying.

        Args:
            model: Adapter name to use (vLLM routes to the loaded LoRA by name).
            prompt: User message content.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            stop: Optional stop sequences.
            repetition_penalty: vLLM sampling penalty for repeated tokens (1.0 = off).

        Returns:
            Raw vLLM chat/completions response dict.

        Raises:
            httpx.HTTPStatusError: If vLLM returns a non-2xx response.
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        payload: dict = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "repetition_penalty": repetition_penalty,
        }
        if stop:
            payload["stop"] = stop
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(f"{self._base}/v1/chat/completions", json=payload)
            resp.raise_for_status()
            return resp.json()

    async def health(self) -> bool:
        """Return True if the vLLM server is reachable and healthy."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{self._base}/health")
                return resp.status_code == 200
        except Exception:
            return False
