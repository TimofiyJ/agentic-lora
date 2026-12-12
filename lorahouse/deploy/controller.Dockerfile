# Builds the existing lora_controller (repo root as context) for the e2e compose profile.
# The controller (v0.2.0) downloads pinned HF sources into ADAPTERS_DIR, which vLLM must
# see at the same path; HF_TOKEN (private repos) belongs here, not on the runner.
FROM python:3.12-slim
WORKDIR /srv
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt huggingface_hub
COPY src/lora_controller ./lora_controller
ENV ADAPTERS_DIR=/data/lorahouse \
    MAX_LORA_RANK=64
EXPOSE 8001
CMD ["uvicorn", "lora_controller.app:app", "--host", "0.0.0.0", "--port", "8001"]
