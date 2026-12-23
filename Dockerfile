# Headless demo of "Scalable Multi-Robot Collaboration with Large Language Models" (ICRA 2024):
# four dialogue frameworks (CMAS, DMAS, HMAS-1, HMAS-2) plan for many robots in four 2D box-moving tasks.
#
#   docker build -t osrr/yongchao98__multi-agent-framework:demo .
#   docker run --rm --network none osrr/yongchao98__multi-agent-framework:demo        # no LLM, CPU only
#   docker run --rm --network none -v "$PWD/out:/out" -e DEMO_OUT=/out/run1 \
#       --user "$(id -u):$(id -g)" osrr/yongchao98__multi-agent-framework:demo        # keep all dialogues
#
# The paper uses GPT-4 (paid API). The default demo sends no LLM request: a hand-written planner answers
# every role in the unchanged upstream loops. It takes about 12 min and ends with FAIL (exit code 1), because 5 of
# its 18 controls fail in the released code. docker/run_llm.sh uses a free local model (see its header).
FROM python:3.11-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl libegl1 libgomp1 libvulkan1 \
 && rm -rf /var/lib/apt/lists/*

# The README has no versions. The code needs openai < 1.0 (openai.ChatCompletion): versions of September 2023.
RUN pip install --no-cache-dir openai==0.28.0 numpy==1.26.0 tiktoken==0.5.1

# LLM.py loads this tokenizer: cache it for runs without network.
ENV TIKTOKEN_CACHE_DIR=/opt/tiktoken
RUN python -c "import tiktoken; tiktoken.encoding_for_model('gpt-4')" && chmod -R a+rX /opt/tiktoken

# Local model server, used only by docker/run_llm.sh (Vulkan build: NVIDIA/AMD/Intel GPU, or CPU).
ARG LLAMA_CPP=b13636
RUN mkdir /opt/llama && curl -fsSL --retry 8 --retry-all-errors \
      "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_CPP}/llama-${LLAMA_CPP}-bin-ubuntu-vulkan-x64.tar.gz" \
    | tar xz -C /opt/llama --strip-components=1 \
 && mkdir -p /etc/vulkan/icd.d \
 && echo '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0", "api_version": "1.3"}}' \
      > /etc/vulkan/icd.d/nvidia_icd.json

COPY . /opt/frameworks
RUN useradd -m planner
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORKDIR /opt/frameworks
USER planner
CMD ["python", "docker/run_frameworks.py"]
