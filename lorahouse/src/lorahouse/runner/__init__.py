"""GPU-host runner: long-polls pull jobs and drives ``lora_controller`` through its registry write API (spec §10.2).

The runner never edits ``adapters.yaml`` or downloads weights: it registers pinned
HF sources with ``PUT /registry/adapters/{name}`` and the controller downloads them
on load. Entries it writes carry the ``lorahouse`` tag; entries without it are never
modified. Owner: workstream C.
"""
