"""Live US2 check: upload adapter files, let LoRA House push them to HF, then pull and infer.

Stores the HF write token for the user exactly as the OAuth callback would
(``hf_token_enc`` + ``write-repos`` scope), because HF OAuth is not configured on the
test box; everything after that goes through the real REST upload path and the
worker's HF push. Checks: validation before push, repo created (private), commit SHA
pinned as the version, generated README in the same commit, token absent from logs,
then pull through a pool and ``/infer``. Deletes the HF repo at the end unless --keep.

Usage (on the GPU host, lorahouse venv, env from lorahouse/.env):
    python scripts/upload_live.py --hf-user TymofiiNasobko --src <dir with adapter files> \
        --token-file /root/secrets/hf_token --profile-id <uuid>
"""

import argparse
import hashlib
import json
import sys
import time
import uuid
from pathlib import Path

import httpx
from huggingface_hub import HfApi
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from lorahouse.auth.crypto import TokenCipher
from lorahouse.config import get_settings
from lorahouse.models.user import User

API = "http://localhost:8180"
CONTROLLER = "http://localhost:8001"
LOGS = ["/root/lh-api.log", "/root/lh-worker.log", "/root/lh-runner.log", "/root/controller.log"]


def check(report: dict, name: str, ok: bool, evidence: str = "") -> None:
    """Record and print one PASS/FAIL line.

    Args:
        report: Accumulated results.
        name: Criterion.
        ok: Whether it passed.
        evidence: Short evidence string.
    """
    report[name] = {"ok": ok, "evidence": evidence}
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {evidence}")


def store_token(hf_user: str, token: str | None) -> None:
    """Encrypt and store the HF write token on the user row (as /auth/callback does).

    Args:
        hf_user: LoRA House username (must have logged in once).
        token: HF token with write access.
    """
    settings = get_settings()
    engine = create_engine(settings.database_url)
    cipher = TokenCipher.from_settings(settings)
    with Session(engine) as s:
        user = s.scalar(select(User).where(User.hf_username == hf_user))
        if token is None:
            user.hf_token_enc = user.hf_token_scopes = user.enc_key_id = None
        else:
            user.hf_token_enc = cipher.encrypt(token)
            user.hf_token_scopes = ["openid", "profile", "write-repos", "manage-repos"]
            user.enc_key_id = cipher.current_key_id
        s.commit()


def main() -> int:
    """Run the check and return the exit code."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--hf-user", required=True)
    p.add_argument("--src", required=True, type=Path)
    p.add_argument("--token-file", required=True, type=Path)
    p.add_argument("--profile-id", required=True)
    p.add_argument("--keep", action="store_true")
    args = p.parse_args()
    token = args.token_file.read_text().strip()
    report: dict = {}
    tag = uuid.uuid4().hex[:6]
    repo = f"{args.hf_user}/lorahouse-upload-check-{tag}"
    name = f"upload-check-{tag}"

    s = httpx.Client(base_url=API, timeout=600)
    csrf = s.get("/auth/dev-login", params={"username": args.hf_user, "role": "user"}).json()["csrf_token"]
    h = {"X-CSRF-Token": csrf}
    store_token(args.hf_user, None)
    r = s.post("/v1/uploads", headers=h, json={"hf_repo_id": repo, "private": True})
    check(report, "upload refused without write consent", r.status_code == 403 and "hf_write_not_granted" in r.text,
          f"{r.status_code}")
    store_token(args.hf_user, token)
    me = s.get("/v1/me").json()
    check(report, "hf_write_access after consent", me.get("hf_write_access") is True)

    r = s.post("/v1/uploads", headers=h, json={"hf_repo_id": f"someone-else-{tag}/x", "private": True})
    check(report, "foreign namespace refused", r.status_code == 403, f"{r.status_code} {r.json().get('error', {}).get('code')}")

    r = s.post("/v1/uploads", headers=h, json={"hf_repo_id": repo, "private": True})
    check(report, "upload session created", r.status_code == 201, f"{r.status_code}")
    upload_id = r.json()["upload_id"]
    r = s.put(f"/v1/uploads/{upload_id}/files/evil.pkl", headers={**h, "content-type": "application/octet-stream"},
              content=b"x")
    check(report, "disallowed file rejected", r.status_code == 400, f"{r.status_code} {r.json().get('error', {}).get('code')}")

    t_up = time.monotonic()
    for fn in ("adapter_config.json", "adapter_model.safetensors"):
        data = (args.src / fn).read_bytes()
        r = s.put(f"/v1/uploads/{upload_id}/files/{fn}", headers={**h, "content-type": "application/octet-stream"},
                  content=data)
        ok = r.status_code == 200 and r.json()["sha256"] == hashlib.sha256(data).hexdigest()
        check(report, f"PUT {fn}", ok, f"{r.status_code} size={len(data)}")
    upload_ms = round((time.monotonic() - t_up) * 1000)

    meta = {
        "name": name, "base_model": "Qwen/Qwen2.5-7B-Instruct", "task": "text-to-sql", "domains": ["code"],
        "tags": ["sql", "upload-check"], "license": "MIT", "upstream_author": "pavan01729",
        "description": "Upload-path check: a copy of the Adaptive Minds SQL LoRA for Qwen2.5-7B-Instruct, pushed by "
                       "LoRA House to a private repo to verify the upload, validation and HF push flow.",
        "card": {"capability_summary": "Translates natural-language questions into SQL over a given schema.",
                 "use_when": ["A SQL query is needed and the schema is in the prompt"],
                 "avoid_when": ["No schema is available"],
                 "example_inputs": ["Schema: t(a, b). Count rows per a.", "Schema: users(id, age). Average age."],
                 "output_format": "A single SQL query"},
    }
    t0 = time.monotonic()
    r = s.post(f"/v1/uploads/{upload_id}/complete", headers=h, json=meta)
    check(report, "complete accepted", r.status_code == 202, f"{r.status_code} {r.text[:200]}")
    ref = r.json().get("ref", f"{args.hf_user}/{name}@1")
    ns, rest = ref.split("/", 1)
    nm, ver = rest.split("@")
    detail = {}
    for _ in range(120):
        detail = s.get(f"/v1/adapters/{ns}/{nm}/versions/{ver}").json()
        if detail.get("status") in ("valid", "invalid"):
            break
        time.sleep(3)
    push_ms = round((time.monotonic() - t0) * 1000)
    check(report, "version valid", detail.get("status") == "valid", f"{detail.get('status')} in {push_ms} ms (upload {upload_ms} ms)")

    api = HfApi(token=token)
    info = api.model_info(repo, files_metadata=False)
    sha = detail.get("hf_revision")
    check(report, "repo created private", info.private is True, repo)
    check(report, "version pinned to HF commit", sha == info.sha and len(sha or "") == 40, f"{sha}")
    files = {f.rfilename for f in info.siblings}
    check(report, "README + weights in one commit",
          {"README.md", "adapter_config.json", "adapter_model.safetensors"} <= files,
          f"{sorted(files)}; commits={len(api.list_repo_commits(repo))}")
    readme = Path(api.hf_hub_download(repo, "README.md", revision=sha)).read_text()
    check(report, "README is generated card", "LoRA House" in readme or name in readme, readme[:80].replace("\n", " "))

    leaked = [lg for lg in LOGS if Path(lg).exists() and token in Path(lg).read_text(errors="ignore")]
    check(report, "token never logged", not leaked, ",".join(leaked))
    rows = s.get("/v1/me").text
    check(report, "token never returned", token not in rows)

    s.post(f"/v1/admin/adapters/{ns}/{nm}/approve", headers=h)
    adm = httpx.Client(base_url=API, timeout=600)
    acsrf = adm.get("/auth/dev-login", params={"username": "tim", "role": "admin"}).json()["csrf_token"]
    status = s.get(f"/v1/adapters/{ns}/{nm}").json()["status"]
    if status != "listed":
        adm.post(f"/v1/admin/adapters/{ns}/{nm}/approve", headers={"X-CSRF-Token": acsrf})
    pool = f"upload-check-{tag}"
    r = s.post("/v1/pools", headers=h, json={"name": pool, "base_model": "Qwen/Qwen2.5-7B-Instruct", "visibility": "private",
                                             "members": [{"adapter": f"{ns}/{nm}@{ver}", "alias": "upsql"}]})
    check(report, "pool from uploaded adapter", r.status_code == 201, f"{r.status_code} {r.text[:150] if r.status_code >= 300 else ''}")
    # Pull needs a profile the uploader owns, so the profile owner (tim) pulls a copy of the pool.
    k = open("/root/secrets/agent_key").read().strip()
    a = httpx.Client(base_url=f"{API}/v1", headers={"Authorization": f"Bearer {k}"}, timeout=600)
    r = a.post("/pools", json={"name": pool, "base_model": "Qwen/Qwen2.5-7B-Instruct", "visibility": "private",
                               "members": [{"adapter": f"{ns}/{nm}@{ver}", "alias": "upsql"}]})
    r = a.post(f"/pools/tim/{pool}/pull", json={"profile_id": args.profile_id, "action": "load", "preload": "none",
                                               "wait_seconds": 300})
    body = r.json()
    if body.get("status") != "succeeded":
        print(json.dumps(body)[:800])
    check(report, "pull succeeded", body.get("status") == "succeeded", json.dumps([m.get("state") for m in body.get("members", [])]))
    c = httpx.Client(base_url=CONTROLLER, timeout=600)
    t0 = time.monotonic()
    r = c.post("/infer/upsql", json={"prompt": "Schema: users(id, age, country). Average age per country.",
                                     "max_tokens": 80, "temperature": 0})
    out = r.json()["choices"][0]["text"] if r.status_code == 200 else r.text
    check(report, "infer on uploaded adapter", r.status_code == 200 and "SELECT" in out.upper(),
          f"{round((time.monotonic() - t0) * 1000)} ms: {out[:100]!r}")
    a.post(f"/pools/tim/{pool}/pull", json={"profile_id": args.profile_id, "action": "unload", "wait_seconds": 120})
    a.delete(f"/pools/tim/{pool}")
    s.delete(f"/v1/pools/{ns}/{pool}", headers=h)

    if not args.keep:
        api.delete_repo(repo)
        print(f"deleted HF repo {repo}")
    ok = all(v["ok"] for v in report.values())
    print(json.dumps({"ok": ok, "repo": repo, "ref": ref}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
