#!/bin/sh
# Run in an unpacked, hash-verified release directory under /opt/bookdist/releases.
set -eu
umask 022
release=$(pwd -P)
test "$(dirname "$release")" = /opt/bookdist/releases
uv=/opt/bookdist/tools/uv-0.12.21
export UV_CACHE_DIR=/opt/bookdist/tools/cache
export UV_PYTHON_INSTALL_DIR=/opt/bookdist/tools/python
export UV_PROJECT_ENVIRONMENT="$release/.venv"
set -- dist/lore-*.whl
test "$#" = 1 && test -f "$1"
"$uv" sync --frozen --python 3.12.14 --no-dev --no-install-project
"$uv" pip install --python "$release/.venv/bin/python" --no-deps --reinstall "$1"
"$release/.venv/bin/python" - <<'PY'
from importlib.resources import files
assert files("lore.web").joinpath("static", "index.html").is_file(), "compiled frontend missing"
PY
