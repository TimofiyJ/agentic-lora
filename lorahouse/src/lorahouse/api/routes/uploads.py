"""Upload sessions (spec §7.3). Owner: workstream A."""

import hashlib
import os
import uuid

from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from lorahouse.auth import Principal, require_scopes
from lorahouse.auth.deps import get_settings_dep
from lorahouse.config import Settings
from lorahouse.db import get_session
from lorahouse.errors import APIError
from lorahouse.schemas.adapters import (
    RegisterAccepted,
    UploadComplete,
    UploadCreate,
    UploadCreated,
    UploadFileOut,
)
from lorahouse.schemas.common import ERROR_RESPONSES
from lorahouse.services import ingest, upload_quota

router = APIRouter(tags=["uploads"], responses=ERROR_RESPONSES)


@router.post("/uploads", response_model=UploadCreated, status_code=201, summary="Start an upload session")
def create_upload(
    body: UploadCreate,
    request: Request,
    principal: Principal = Depends(require_scopes("write")),
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings_dep),
) -> UploadCreated:
    """Requires stored HF write consent."""
    return ingest.create_upload(session, principal, body, settings, request)


@router.put(
    "/uploads/{upload_id}/files/{filename}",
    response_model=UploadFileOut,
    summary="Upload one file (raw body)",
    openapi_extra={"requestBody": {"content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}}}},
)
async def put_upload_file(
    upload_id: uuid.UUID,
    filename: str,
    request: Request,
    principal: Principal = Depends(require_scopes("write")),
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings_dep),
) -> UploadFileOut:
    """Stream the body to ``LH_UPLOAD_DIR`` computing sha256 inline; size and daily quota are enforced while streaming."""
    limit = ingest.file_limit(filename, settings)
    await run_in_threadpool(ingest.open_upload, session, principal, upload_id, lock=False)
    budget = await run_in_threadpool(upload_quota.budget, session, principal.user.id, settings)
    budget.precheck(_content_length(request))
    directory = ingest.upload_dir(settings, upload_id)
    if not directory.is_dir():
        raise APIError(409, "upload_closed", "Upload staging area is gone")
    partial = directory / f".{filename}.{uuid.uuid4().hex}.part"
    digest, size = hashlib.sha256(), 0
    try:
        with partial.open("wb") as fh:
            async for chunk in request.stream():
                size += len(chunk)
                if size > limit:
                    raise APIError(413, "too_large", f"{filename} exceeds {limit} bytes", {"max_bytes": limit})
                budget.consume(len(chunk))
                digest.update(chunk)
                fh.write(chunk)
        os.replace(partial, directory / filename)
        return await run_in_threadpool(
            ingest.record_upload_file, session, principal, upload_id, filename, size, digest.hexdigest(), request
        )
    finally:
        budget.release()
        partial.unlink(missing_ok=True)


def _content_length(request: Request) -> int | None:
    try:
        value = int(request.headers.get("content-length", ""))
    except ValueError:
        return None
    return value if value >= 0 else None


@router.post(
    "/uploads/{upload_id}/complete", response_model=RegisterAccepted, status_code=202, summary="Finish an upload"
)
def complete_upload(
    upload_id: uuid.UUID,
    body: UploadComplete,
    request: Request,
    principal: Principal = Depends(require_scopes("write")),
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings_dep),
) -> RegisterAccepted:
    """Validate, then enqueue ``ingest_upload`` (HF push)."""
    return ingest.complete_upload(session, principal, upload_id, body, settings, request)


@router.delete("/uploads/{upload_id}", status_code=204, summary="Abort an upload")
def delete_upload(
    upload_id: uuid.UUID,
    request: Request,
    principal: Principal = Depends(require_scopes("write")),
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings_dep),
) -> Response:
    """Abort and delete staged files."""
    ingest.abort_upload(session, principal, upload_id, settings, request)
    return Response(status_code=204)
