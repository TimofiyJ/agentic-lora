# LoRA House: competitive research (as of 2026-12-10)

## Executive summary
- **Nobody runs an agent-native LoRA registry for LLMs yet.** No LoRA marketplace or registry that agents can query through MCP was found. The closest things are Hugging Face's general-purpose MCP server and a community MCP server that only lists adapters already loaded in llama.cpp.
- **Hugging Face is the default store and already does about 70% of the plumbing.** Adapters get a `base_model:adapter:<id>` tag that the API can filter on (checked live: `GET /api/models?filter=base_model:adapter:Qwen/Qwen2.5-7B-Instruct` returns at least 1000 adapters). HF also has a hosted MCP server, a model-tree UI filter, TGI multi-LoRA, and vLLM's `hf_hub_resolver`. Adapters are not first-class objects though: there is no check that they will load, no capability schema, and no quality signal.
- **HF adapter metadata is poor even among popular repos (measured).** In the top 1000 Qwen2.5-7B-Instruct adapters by downloads: 33% still carry the unedited PEFT model-card template (`arxiv:1910.09700` tag), 44% have no license, 86% have no dataset tag, 39% have no pipeline_tag. An agent planner can't choose reliably from that.
- **Serving vendors have registries, but each is locked to its own platform.** Fireworks, Together (dedicated endpoints only; serverless LoRA discontinued), W&B/CoreWeave Inference, Cloudflare Workers AI, SageMaker, NIM and Anyscale all accept uploaded adapters, each with its own base models, rank cap and naming. None offers cross-vendor discovery.
- **Closest concept: W&B/CoreWeave Inference.** Upload a W&B artifact of type `lora` with `wandb.base_model`, then call `model="wandb-artifact:///team/proj/name:v1"`. Registry plus serverless pull in one step, but only 5 base models, rank capped at 16/32, no discovery or agent layer.
- **Research is moving towards "LoRA-as-tools".** LoraHub, LoraRetriever, RAMoLE ("Uploadable Machine Learning"), Adaptive Minds (ICML 2026), SLAaaT (Aug 2026). Each builds a private, one-off registry, which is the demand signal for LoRA House.
- **Diffusion hubs (Civitai, Tensor.art) show the UX to copy:** required base model, validation at upload, structured license flags, published hashes, filterable read APIs.
- **Standalone LoRA infra companies keep getting bought:** Predibase→Rubrik (Jun 2025), OpenPipe→CoreWeave (Sep 2025), Replicate→Cloudflare (announced Nov 2025; closing not confirmed). LoRA House should sit on top of these stores and servers (index, metadata, control plane), not replace them.

## Comparison table

| Competitor | Category | Upload | Metadata richness | Pull API/SDK | Agent-friendly? | Serving integration | Open / self-host | Key gaps vs LoRA House |
|---|---|---|---|---|---|---|---|---|
| **Hugging Face Hub** | General hub | `push_to_hub`, git/Xet; PEFT writes card automatically | Medium in schema, low in practice: YAML `base_model`, `library_name: peft`, license, datasets, model-index + adapter_config.json | `huggingface_hub`, REST `/api/models?filter=base_model:adapter:X`, `snapshot_download` | Partly: hosted MCP server is generic, not adapter-aware | TGI `LORA_ADAPTERS` (startup), Inference Endpoints, vLLM `hf_hub_resolver` | Hub closed SaaS; libs OSS | No load-compat check; free-form capability text; evals rarely present; no pools; poor metadata quality |
| **AdapterHub** | Adapter hub | Now just `push_adapter_to_hub` to HF; old hub accepts nothing new | Adapter card + `datasets_tag` | `adapters` lib `load_adapter()` | No | None | OSS | Effectively a view onto HF; not tied to LLM serving |
| **ModelScope** | General hub (China) | `ms-swift` `push_to_hub` | Similar to HF (not verified) | modelscope SDK | Not verified | SWIFT / vLLM | SDK OSS | Same gaps as HF; regional focus |
| **Kaggle Models** | General hub | `kagglehub.model_upload(...)` | License, version notes; no adapter fields found | kagglehub | No | None | Closed | No adapter semantics |
| **Ollama registry** | Local runtime hub | Modelfile `FROM base` + `ADAPTER path`, `ollama push` | Minimal | `ollama pull` | Local REST only | llama.cpp | Runtime OSS; registry SaaS | Pushes a derived model, not a standalone adapter; no multi-LoRA hot swap |
| **Civitai** | Diffusion LoRA marketplace | Web UI (no write API documented) | **High**: `baseModel`, `trainedWords`, license flags, file format/size, hashes, stats | Public REST `/api/v1/models?types=LORA&baseModels=...` | Read API machine-friendly; no MCP | On-site generation | Closed | Images only; no programmatic upload |
| **Tensor.art** | Diffusion LoRA marketplace | Web UI + Civitai importer | Base-model type **validated against the file** at upload; use permissions | Web | No | On-site generation | Closed | Images only; upload validation is the pattern to copy |
| **LoRAX (Predibase→Rubrik)** | Multi-LoRA server | Source: `hub`, `s3`, `local`, `pbase` | Whatever source provides | Per-request `adapter_id` + `adapter_source` | No | Native; one base per server | Apache-2.0 | No registry/discovery; maintenance post-acquisition unverified |
| **Together AI** | Serving | Models API: HF repo, presigned archive, CLI; `model_type: adapter` | Low | REST/SDK | No | Dedicated endpoints; serverless LoRA discontinued | Closed | Platform lock-in; no discovery |
| **Fireworks AI** | Serving | `firectl model create ... --base-model` | Low | `model="<lora>#<deployment>"` | No | Multi-LoRA deployments (up to ~100) | Closed | Platform lock-in |
| **W&B / CoreWeave Inference** | Registry + serverless | W&B artifact `type=lora`, `wandb.base_model` | Medium (lineage) | OpenAI-compatible, `wandb-artifact:///...:vN` | Partly | Serverless, per-token | Closed | 5 base models; rank 16/32; no cross-org discovery. **Closest rival** |
| **Cloudflare Workers AI** | Serving | Wrangler / REST | Low | `env.AI.run(model, {lora: id})` | No | Serverless | Closed | Rank ≤32, <300MB, 100 adapters/account |
| **NVIDIA NIM** | Self-hosted serving | Folder in `NIM_PEFT_SOURCE`, polled | Files only | `/v1/load_lora_adapter` | No | vLLM/TRT-LLM | NVIDIA license | Directory only; no registry |
| **AWS SageMaker / Bedrock** | Serving | SageMaker adapter inference components from S3; Bedrock import (merged, sources conflict) | Low | AWS APIs | No | Multi-adapter on SageMaker | Closed | Heavy setup; no discovery |
| **Anyscale / Ray Serve LLM** | Serving | Folders under `dynamic_lora_loading_path` | None | `model="<base>:<adapter>"` | No | vLLM | Ray OSS | Storage path only |
| **AIBrix / NVIDIA Dynamo** | K8s control plane | `ModelAdapter` CRD with `artifactURL` | CRD only | k8s API | Not directly | vLLM runtime load | OSS | Infra-level; no catalog |
| **vLLM LoRA resolver plugins** | Serving hook | n/a | n/a | `LoRAResolver.resolve_lora(base, name)` on unknown model name | n/a | Native | OSS | **Integration point** — ship a `lorahouse` resolver |
| **Replicate (Cloudflare)** | Serving | LoRA URLs as inputs (mostly image) | Low | Predictions API | No | Image LoRA hot swap | Cog OSS | LLM LoRA support looks legacy |
| **Modal / Baseten** | DIY serving | Own code | None | Own | No | Whatever you deploy | Closed | Build-it-yourself |
| **MLflow Registry** | Generic registry | `mlflow.transformers.log_model` (PEFT) | Generic tags, aliases, lineage | MLflow REST | Low | MLflow serving | OSS | Not adapter-aware |
| **W&B Registry** | Generic registry | `run.link_artifact()` | Generic + lineage | wandb SDK | Low | Via W&B Inference | Closed | Generic |
| **DVC** | Versioning | git + remote | Minimal | CLI | No | None | OSS | No registry UX (not researched deeply) |
| **Snowflake Model Registry** | Generic registry | LoRA logged as version linked to base version | Medium | Snowpark | No | Snowflake | Closed | Pattern worth noting: adapter version → base version link |

### Research systems (validate demand; not products)
- **LoraHub** (2023): few-shot weighted LoRA composition; modules under `lorahub` HF org. https://arxiv.org/abs/2307.13269
- **LoraRetriever** (ACL Findings 2024): input-embedding retrieval over 48 LoRAs. https://aclanthology.org/2024.findings-acl.263
- **RAMoLE** (2406.16989): retrieval + MoE routing; "Uploadable ML".
- **MoLE variants** (LD-MoLE, LoRA-Mixer, HotMoE): learned in-model gating.
- **Adaptive Minds** (2510.15416, ICML 2026): router agent + LoRA experts; routing prompt from a metadata file; 124 adapters on HF (MIT) identified only by folder name.
- **SLAaaT** (2608.17034, Aug 2026): agent switches adapters as a tool; up to 18x lower "capability tax".
- **Text-to-LoRA** (ICML 2025), **Drag-and-Drop LLMs** (NeurIPS 2025): generate adapters from task descriptions.

## White space LoRA House could own
1. **Planner-ready capability cards + MCP server.** Mandatory structured capability section (use_when / avoid_when, I/O contract, example prompts, prompt template). MCP tools: `search_adapters`, `get_adapter`, `pull`, `load_into(server)`, `compose_pool`; semantic search over cards and example inputs.
2. **"Will it load?" checks.** Parse adapter_config.json on upload; `POST /compat` against a server profile (base model + revision, `max_lora_rank`, `max_loras`, dtype/quant, engine) returning pass/fail with reasons.
3. **Pool / bundle manifests.** `pool.yaml` with pinned versions, one base model, rank budget, fits `max_loras`; one call loads all via `/v1/load_lora_adapter`.
4. **vLLM `LoRAResolver` plugin.** `model="lh/org/sql-expert@3"` auto-resolves, downloads and loads.
5. **Eval scores per adapter + delta vs base**, machine-readable.
6. **Agent-scoped access control.** Token scopes (search/pull, load, upload, delete), human approval for deletes, audit log, license flags agents can check.
7. **Selection telemetry.** Which adapters planners pick and step success, a ranking signal HF lacks.
8. **Federate HF.** Index `base_model:adapter:*` repos, enrich metadata, let owners claim pages.
9. **Immutable versions + safe aliases** (content hashes, pinned versions).
10. **Base-model migration tracking** (Qwen2.5 → Qwen3.5 equivalents, deprecation flags).

## Metadata fields worth copying
- **Identity:** name, namespace/org, immutable version + aliases, description, tags, task/domain (controlled vocabulary), languages.
- **Compatibility (auto-extracted from adapter_config.json):** `base_model_name_or_path` + base revision, `peft_type`, `r`, `lora_alpha`, `target_modules`, `use_dora`, `use_rslora`, `task_type`, `modules_to_save`, dtype, format (safetensors required), size, QLoRA flag, chat template/tokenizer changes, tested engines + versions.
- **Agent capability (new):** `capability_summary` (≤200 chars), `use_when` / `avoid_when`, `input_schema` / `output_format`, `example_inputs`, `prompt_template` / `system_prompt`, trigger phrases, embedding.
- **Provenance:** training datasets, method (SFT/DPO/GRPO), hyperparameters, author, paper link, parent adapter.
- **Quality:** model-index style results (task, dataset, metric, value), delta vs base, harness version, downloads/likes/agent selections + success rate.
- **Legal:** SPDX license + `allowCommercialUse`, `allowDerivatives`, `requiresAttribution`, inherited base-model license.
- **Integrity:** SHA256 (+BLAKE3), signature, pickle/malware scan status.

## Risks and positioning
- **HF covers most of the plumbing.** Position as an adapter-aware index + control plane for agentic multi-LoRA serving that federates HF. Moat: compat checks, evals, pools, resolver plugin, selection telemetry.
- **Vendor lock-in pull.** Offer "export/deploy pool to vendor X".
- **Small, churning supply.** Seed with curated, evaluated pools (e.g. re-carded Adaptive Minds, MIT).
- **Adapter generation** (Text-to-LoRA) may reduce need to store adapters — accept generated adapters with prompt as provenance.
- **Security.** Pickle `.bin` files, backdoored adapters, and **capability descriptions as a prompt-injection channel into planners**. Sanitize, mark as untrusted in MCP output, require safetensors.
- **Engine fragility.** vLLM's runtime LoRA updating is flagged development-only; keep an engine-compat matrix.
- **Consolidation.** Likely exit is acquisition by a serving/cloud company; standalone hub revenue unproven.

## Could not verify
LoRAX maintenance post-Rubrik; ModelScope/Kaggle adapter metadata; Bedrock unmerged adapter import; Cloudflare–Replicate close; Replicate LLM `lora_weights`; HF MCP tool names beyond `hf_fs`; SLAaaT adapter descriptions; MLflow PEFT adapter-only logging / MCP registry coverage; DVC.

## Sources
- HF model cards: https://huggingface.co/docs/hub/model-cards
- HF search guide: https://huggingface.co/docs/huggingface_hub/en/guides/search
- HF model-tree filter: https://huggingface.co/changelog/filter-models-by-base-models-only
- HF MCP server: https://huggingface.co/docs/hub/agents-mcp
- TGI LoRA: https://huggingface.co/docs/text-generation-inference/conceptual/lora
- TGI multi-LoRA blog: https://huggingface.co/blog/multi-lora-serving
- PEFT checkpoint format: https://huggingface.co/docs/peft/developer_guides/checkpoint
- AdapterHub on HF: https://docs.adapterhub.ml/huggingface_hub.html
- Ollama import: https://docs.ollama.com/import
- Civitai models API: https://developer.civitai.com/site/reference/models
- LoRAX adapters: https://loraexchange.ai/models/adapters/
- Rubrik–Predibase: https://techcrunch.com/2025/06/25/rubrik-acquires-predibase-to-accelerate-adoption-of-ai-agents/
- Together adapter upload: https://docs.together.ai/docs/adapter-upload
- Fireworks LoRAs: https://docs.fireworks.ai/fine-tuning/deploying-loras
- CoreWeave/W&B Inference LoRA: https://docs.coreweave.com/inference/lora.md
- CoreWeave–OpenPipe: https://techcrunch.com/2025/09/03/coreweave-acquires-agent-training-startup-openpipe/
- Cloudflare–Replicate: https://www.cloudflare.com/en-gb/press/press-releases/2025/cloudflare-to-acquire-replicate-to-build-the-most-seamless-ai-cloud-for-developers/
- Cloudflare Workers AI LoRAs: https://developers.cloudflare.com/workers-ai/features/fine-tunes/loras/
- NIM LoRA: https://docs.nvidia.com/nim/large-language-models/3.0.0/advanced-use-cases/finetune-lora.html
- SageMaker adapters: https://docs.aws.amazon.com/sagemaker/latest/dg/realtime-endpoints-adapt.html
- Anyscale multi-LoRA: https://docs.anyscale.com/llm/serving/multi-lora.md
- AIBrix LoRA: https://aibrix.readthedocs.io/latest/features/lora-dynamic-loading.html
- vLLM LoRA resolver plugins: https://docs.vllm.ai/en/latest/design/lora_resolver_plugins/
- vLLM runtime-LoRA RFC: https://github.com/vllm-project/vllm/issues/12174
- MLflow PEFT: https://mlflow.org/docs/latest/ml/deep-learning/transformers/tutorials/fine-tuning/transformers-peft/
- Snowflake LoRA adapters: https://docs.snowflake.com/en/developer-guide/snowflake-ml/model-registry/built-in-models/lora-adapters
- Adaptive Minds: https://arxiv.org/abs/2510.15416 · https://huggingface.co/pavan01729/adaptive-minds-loras
- SLAaaT: https://arxiv.org/abs/2608.17034
- RAMoLE: https://arxiv.org/abs/2406.16989
- Text-to-LoRA: https://proceedings.mlr.press/v267/charakorn25a.html
- Drag-and-Drop LLMs: https://arxiv.org/abs/2506.16406
