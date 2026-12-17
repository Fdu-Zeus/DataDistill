set -eu
umask 077
export UV_CACHE_DIR="$PWD/cache/uv"
export UV_HTTP_TIMEOUT=90
export UV_DEFAULT_INDEX=https://pypi.org/simple
export UV_LINK_MODE=copy
python -m pip --isolated --disable-pip-version-check install --no-cache-dir --only-binary=:all: --index-url https://pypi.org/simple --target .bootstrap uv==0.9.22
.bootstrap/bin/uv venv --python /opt/conda/bin/python .venv
.bootstrap/bin/uv pip install --only-binary=:all: --python .venv/bin/python torch==2.8.0 transformers==5.8.1 accelerate==1.13.0 'datasets>=4.7,<5' 'pyarrow>=21' 'pandas>=2.1,<3' 'numpy>=1.26,<2' 'psutil>=5.9.4' jinja2 packaging 'pyyaml>=6.0.1' 'huggingface-hub>=1.10' 
.bootstrap/bin/uv pip freeze --python .venv/bin/python > manifests/p0_requirements.txt
