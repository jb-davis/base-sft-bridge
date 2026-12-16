# Slurm-safe container definition for base-sft-bridge (Token Set-NLL).
# Default base image: vllm/vllm-openai:v0.32.0 (CUDA 12.9).
# For newer cluster GPU drivers, swap the FROM tag to:
#   - vllm/vllm-openai:v0.34.0 (CUDA 13.0)
#   - vllm/vllm-openai:v0.35.0 (CUDA 13.2)

FROM vllm/vllm-openai:v0.32.0

# Harden runtime environment for Slurm batch execution:
#   - PYTHONNOUSERSITE=1 prevents host ~/.local packages from shadowing container wheels
#   - VLLM_WORKER_MULTIPROC_METHOD=spawn avoids CUDA fork deadlocks
ENV PYTHONNOUSERSITE=1 \
    TOKENIZERS_PARALLELISM=false \
    VLLM_WORKER_MULTIPROC_METHOD=spawn \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1

RUN set -eux; \
    python3 -c 'import importlib.metadata as md; wanted = {"torch", "torchvision", "torchaudio", "triton", "vllm", "transformers", "huggingface-hub"}; found = {d.metadata["Name"].lower().replace("_", "-"): d.version for d in md.distributions() if d.metadata.get("Name") and d.metadata["Name"].lower().replace("_", "-") in wanted}; assert found, "No protected base packages found in base image."; open("/tmp/base_constraints.txt", "w", encoding="utf-8").write("\n".join(f"{k}=={v}" for k, v in sorted(found.items())) + "\n")'; \
    cat /tmp/base_constraints.txt; \
    if command -v uv >/dev/null 2>&1; then \
        uv pip install --system --no-cache -c /tmp/base_constraints.txt \
            "math-verify==0.9.0" \
            "datasets>=3.0.0" \
            "accelerate>=1.2.0" \
            "pytest>=8.0.0"; \
    else \
        pip install --no-cache-dir -c /tmp/base_constraints.txt \
            "math-verify==0.9.0" \
            "datasets>=3.0.0" \
            "accelerate>=1.2.0" \
            "pytest>=8.0.0"; \
    fi; \
    rm -f /tmp/base_constraints.txt; \
    python3 -c "import torch, vllm, datasets, accelerate, math_verify"

# Reset vllm-openai's server entrypoint for interactive/batch Slurm execution.
ENTRYPOINT []
CMD ["/bin/bash"]
