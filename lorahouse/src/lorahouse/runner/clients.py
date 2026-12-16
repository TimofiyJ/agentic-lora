"""HTTP clients the runner uses: the LoRA House runner API and the ``lora_controller`` API.

Both wrap a caller-supplied ``httpx.Client`` whose ``base_url`` points at the service,
so tests can pass a ``TestClient`` for an in-process app.
"""

import time
import uuid
from typing import Any

import httpx
import structlog

log = structlog.get_logger(__name__)


class ControllerError(Exception):
    """A controller call failed.

    Args:
        status: HTTP status, or None when the controller was unreachable.
        detail: Response detail or transport error text.
    """

    def __init__(self, status: int | None, detail: str) -> None:
        super().__init__(f"{status}: {detail}")
        self.status = status
        self.detail = detail


def _detail(resp: httpx.Response) -> str:
    try:
        body = resp.json()
    except ValueError:
        return resp.text[:300]
    if isinstance(body, dict) and "detail" in body:
        return str(body["detail"])[:300]
    return str(body)[:300]


class ControllerClient:
    """Calls ``lora_controller`` (v0.2.0) endpoints and raises :class:`ControllerError` on failure.

    Args:
        client: HTTP client whose ``base_url`` is the controller URL.
    """

    def __init__(self, client: httpx.Client) -> None:
        self._client = client

    def _call(self, method: str, path: str, ok: tuple[int, ...] = (200,), **kwargs: Any) -> httpx.Response:
        try:
            resp = self._client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ControllerError(None, f"{type(exc).__name__}: {exc}") from exc
        if resp.status_code not in ok:
            raise ControllerError(resp.status_code, _detail(resp))
        return resp

    def health(self) -> dict[str, Any]:
        """``GET /health``: status, vllm_reachable, max_loras, max_lora_rank, loaded_adapters."""
        return self._call("GET", "/health").json()

    def loaded(self) -> dict[str, dict[str, Any]]:
        """``GET /adapters/loaded``: ``{name: {loaded_at, last_used, use_count, rank, description}}``."""
        return self._call("GET", "/adapters/loaded").json()

    def registry(self) -> dict[str, dict[str, Any]]:
        """``GET /registry/adapters``: full ``AdapterMeta`` entries by name."""
        return self._call("GET", "/registry/adapters").json()

    def put_entry(self, name: str, meta: dict[str, Any], *, create_only: bool) -> dict[str, Any]:
        """``PUT /registry/adapters/{name}`` with a precondition.

        Args:
            name: Adapter name.
            meta: ``AdapterMeta`` body.
            create_only: ``If-None-Match: *`` (fail if it exists); otherwise
                ``If-Match: ""`` (the existing entry must have an empty ``path``,
                i.e. be an HF-sourced entry).

        Returns:
            ``{"status": "created"|"updated", "adapter", "unloaded"}``.
        """
        headers = {"If-None-Match": "*"} if create_only else {"If-Match": '""'}
        return self._call("PUT", f"/registry/adapters/{name}", json=meta, headers=headers).json()

    def delete_entry(self, name: str) -> dict[str, Any]:
        """``DELETE /registry/adapters/{name}`` requiring an empty ``path`` (unloads first)."""
        return self._call("DELETE", f"/registry/adapters/{name}", headers={"If-Match": '""'}).json()

    def load(self, name: str) -> dict[str, Any]:
        """``POST /adapters/{name}/load`` with no body: ``{"status": "loaded"|"already_loaded", "download_ms": int|None}``."""
        return self._call("POST", f"/adapters/{name}/load").json()

    def unload(self, name: str) -> dict[str, Any]:
        """``POST /adapters/{name}/unload``."""
        return self._call("POST", f"/adapters/{name}/unload").json()


class JobGone(Exception):
    """The job is no longer held by this runner (expired, completed or reassigned)."""


class LoRAHouseAPI:
    """Runner side of the LoRA House protocol (spec §7.6).

    Args:
        client: HTTP client whose ``base_url`` is ``LORAHOUSE_URL``.
        api_key: Runner API key (``pull`` scope, ``profile_ids`` restricted).
        retries: Attempts for the completion report.
    """

    def __init__(self, client: httpx.Client, api_key: str, retries: int = 3) -> None:
        self._client = client
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._retries = retries

    def next_job(self, profile_id: uuid.UUID, wait: int) -> dict[str, Any] | None:
        """Long-poll for a job (also the heartbeat); the client timeout must exceed ``wait``.

        Args:
            profile_id: Profile this runner serves.
            wait: Long-poll window in seconds.

        Returns:
            The job payload, or None when the window closed empty.

        Raises:
            httpx.HTTPError: On transport errors and non-2xx responses.
        """
        resp = self._client.get(
            "/v1/runner/jobs/next",
            params={"profile_id": str(profile_id), "wait": wait},
            headers=self._headers,
        )
        if resp.status_code == 204:
            return None
        resp.raise_for_status()
        return resp.json()

    def event(self, job_id: str, event: dict[str, Any]) -> None:
        """Report a progress event; failures are logged, never raised, except a lost claim.

        Args:
            job_id: Job id.
            event: ``{"step", "alias"?, "status", "ms"?, "message"?}``.

        Raises:
            JobGone: When the API answers 404 or 409.
        """
        try:
            resp = self._client.post(f"/v1/runner/jobs/{job_id}/events", json=event, headers=self._headers)
        except httpx.HTTPError:
            log.warning("runner_event_failed", job_id=job_id, step=event.get("step"), exc_info=True)
            return
        if resp.status_code in (404, 409):
            raise JobGone(resp.text[:200])
        if resp.status_code >= 400:
            log.warning("runner_event_rejected", job_id=job_id, status=resp.status_code, body=resp.text[:200])

    def complete(self, job_id: str, report: dict[str, Any]) -> bool:
        """Post the completion report, retrying transport errors and 5xx.

        Args:
            job_id: Job id.
            report: ``RunnerComplete`` body.

        Returns:
            True when accepted.
        """
        for attempt in range(self._retries):
            try:
                resp = self._client.post(f"/v1/runner/jobs/{job_id}/complete", json=report, headers=self._headers)
            except httpx.HTTPError:
                log.warning("runner_complete_failed", job_id=job_id, attempt=attempt, exc_info=True)
            else:
                if resp.status_code < 300:
                    return True
                if resp.status_code < 500:
                    log.error("runner_complete_rejected", job_id=job_id, status=resp.status_code, body=resp.text[:300])
                    return False
            time.sleep(min(2**attempt, 10))
        return False
