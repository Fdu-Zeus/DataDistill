set -eu
export UV_CACHE_DIR="$PWD/cache/uv" UV_DEFAULT_INDEX=https://pypi.org/simple UV_LINK_MODE=hardlink UV_HTTP_TIMEOUT=30
.bootstrap/bin/uv venv --system-site-packages --python /opt/conda/bin/python .probe
.bootstrap/bin/uv pip install --only-binary=:all: --python .probe/bin/python transformers==5.8.1 accelerate==1.13.0 'huggingface-hub>=1.10' jmespath --no-deps
.bootstrap/bin/uv pip install --only-binary=:all: --python .probe/bin/python tokenizers==0.22.2 safetensors 'typing_extensions>=4.14' 'typer>=0.20' 'httpx>=0.27' 'tqdm>=4.66' regex 'packaging>=24' pyyaml 'filelock>=3.10' 'hf-xet>=1.2' 'shellingham>=1.5.4' fsspec 'psutil>=5.9.4' 'numpy>=1.26,<2'
.bootstrap/bin/uv pip freeze --python .probe/bin/python > manifests/probe_extra.txt
.probe/bin/python -c "import torch,transformers; print(torch.__version__,transformers.__version__);from transformers import Qwen3_5ForCausalLM,AutoTokenizer; print(Qwen3_5ForCausalLM)"
