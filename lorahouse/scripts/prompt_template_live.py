"""Live check: a card prompt_template reaches the controller and /infer renders it.

Temporarily sets a template on curated/qwen25-sql (admin dev login; the role_token
flag sends it to review, so it is approved), pulls a one-member pool, checks the
controller entry keeps the chat tokens with {input} translated to {prompt}, runs
/infer (expects a text_completion), then unloads, archives the pool and reverts the
card. Run on the GPU host with the lorahouse venv; needs LH_DEV_LOGIN=true and
/root/secrets/{agent_key,profile_id}.
"""
import httpx, time, json
K = open("/root/secrets/agent_key").read().strip(); PID = open("/root/secrets/profile_id").read().strip()
s = httpx.Client(base_url="http://localhost:8180", timeout=60)
csrf = s.get("/auth/dev-login", params={"username": "tim", "role": "admin"}).json()["csrf_token"]
H = {"X-CSRF-Token": csrf}
tpl = "<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\nTEMPLATED: return only SQL. {input}<|im_end|>\n<|im_start|>assistant\n"
orig = s.get("/v1/adapters/curated/qwen25-sql").json()["card"]
card = {k: v for k, v in orig.items() if k != "trust"}
r = s.patch("/v1/adapters/curated/qwen25-sql", headers=H, json={"card": dict(card, prompt_template=tpl)}); print("patch", r.status_code, r.text[:300] if r.status_code >= 300 else "")
print("approve", s.post("/v1/admin/adapters/curated/qwen25-sql/approve", headers=H).status_code)
a = httpx.Client(base_url="http://localhost:8180/v1", headers={"Authorization": f"Bearer {K}"}, timeout=300)
r = a.post("/pools", json={"name": "tpl-live-check", "base_model": "Qwen/Qwen2.5-7B-Instruct", "visibility": "private", "members": [{"adapter": "curated/qwen25-sql", "alias": "tplsql"}]}); print("pool", r.status_code, r.text[:200] if r.status_code >= 300 else "")
r = a.post("/pools/tim/tpl-live-check/pull", json={"profile_id": PID, "action": "load", "preload": "none", "wait_seconds": 120}); print("pull", r.status_code, r.json().get("status"), [m.get("state") for m in r.json().get("members", [])])
c = httpx.Client(base_url="http://localhost:8001", timeout=300)
print("entry template", repr(c.get("/registry/adapters/tplsql").json()["prompt_template"][:120]))
r = c.post("/infer/tplsql", json={"prompt": "Schema: t(a,b). Question: count rows per a.", "max_tokens": 60, "temperature": 0}).json(); print("infer", r.get("object"), repr(r["choices"][0]["text"][:150]))
r = a.post("/pools/tim/tpl-live-check/pull", json={"profile_id": PID, "action": "unload", "wait_seconds": 120}); print("unload", r.json().get("status"))
print("delete pool", a.delete("/pools/tim/tpl-live-check").status_code)
r = s.patch("/v1/adapters/curated/qwen25-sql", headers=H, json={"card": dict(card, prompt_template=None)}); print("revert", r.status_code, r.text[:300] if r.status_code >= 300 else "")
print("card now", s.get("/v1/adapters/curated/qwen25-sql").json()["card"].get("prompt_template"))
print("loaded", sorted(c.get("/adapters/loaded").json()))
print("status", s.get("/v1/adapters/curated/qwen25-sql").json()["status"])
