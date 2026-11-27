#!/bin/sh
# Install the BookDist toolchain and local embedding service on Debian amd64.
set -eu
umask 022
test "$(id -u)" = 0
test "$(uname -m)" = x86_64
cd "$(dirname "$0")"
tools=/opt/bookdist/tools
install -d -m 0755 "$tools"
if ! command -v zstd >/dev/null || ! command -v curl >/dev/null; then
    # Freeze the missing packages from the target's apt simulation before deployment.
    : "${BOOKDIST_APT_PLAN:?provide the reviewed sorted package=version list}"
    requested=$(cat "$BOOKDIST_APT_PLAN")
    planned=$(LC_ALL=C apt-get -s --no-remove --no-upgrade --no-install-recommends install $requested)
    printf '%s\n' "$planned" | grep -Eq '^0 upgraded, [0-9]+ newly installed, 0 to remove'
    resolved=$(printf '%s\n' "$planned" | sed -n 's/^Inst \([^ ]*\) (\([^ ]*\) .*/\1=\2/p' | sort)
    test "$resolved" = "$requested"
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-remove --no-upgrade --no-install-recommends $requested
fi
for account in bookdist bookdist-ollama; do
    if ! getent passwd "$account" >/dev/null; then
        useradd --system --user-group --home-dir "/var/lib/$account" --shell /usr/sbin/nologin "$account"
    fi
    test "$(getent passwd "$account" | cut -d: -f6)" = "/var/lib/$account"
    install -d -m 0700 -o "$account" -g "$account" "/var/lib/$account"
done
stage=$(mktemp -d "$tools/.bootstrap-XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
uv="$tools/uv-0.12.21"
if ! test -x "$uv"; then
    curl --fail --location --silent --show-error --retry 3 -o "$stage/uv.whl" \
        https://files.pythonhosted.org/packages/c6/2b/8700206efe193fc279fe32c11ab9a502c8364e7882e3f6f36a00a6cc8af7/uv-0.12.21-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
    echo "0083454d25479f1cd03547c8c98c235b4af92bd07f0e61c3eae5d1cbb0c1834c  $stage/uv.whl" | sha256sum -c -
    python3 - "$stage" <<'PY'
import pathlib, shutil, sys, zipfile
stage = pathlib.Path(sys.argv[1])
with zipfile.ZipFile(stage / "uv.whl") as archive:
    name, = [n for n in archive.namelist() if n.endswith(".data/scripts/uv")]
    with archive.open(name) as source, (stage / "uv").open("wb") as target:
        shutil.copyfileobj(source, target)
PY
    install -m 0755 "$stage/uv" "$uv"
fi
export UV_PYTHON_INSTALL_DIR="$tools/python" UV_CACHE_DIR="$tools/cache"
"$uv" python install 3.12.14 --no-bin
ollama="$tools/ollama-0.40.18"
if ! test -x "$ollama/bin/ollama"; then
    curl --fail --location --silent --show-error --retry 3 -o "$stage/ollama.tar.zst" \
        https://github.com/ollama/ollama/releases/download/v0.40.18/ollama-linux-amd64.tar.zst
    echo "b82649006cb5b54ed1237fa2d1a26a7f939a4fd03150033759acbff7ff315adf  $stage/ollama.tar.zst" | sha256sum -c -
    mkdir "$stage/ollama"
    tar --zstd --no-same-owner -xf "$stage/ollama.tar.zst" -C "$stage/ollama"
    test -x "$stage/ollama/bin/ollama"
    mv -T "$stage/ollama" "$ollama"
fi
install -m 0644 bookdist-ollama.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now bookdist-ollama.service
for attempt in $(seq 1 30); do
    if curl -fsS http://127.0.0.1:11434/api/version >/dev/null; then break; fi
    sleep 1
done
"$ollama/bin/ollama" pull nomic-embed-text
python3 - <<'PY'
import json, urllib.request
with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=10) as response:
    models = json.load(response)["models"]
expected = "0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f"
if not any(m["name"] == "nomic-embed-text:latest" and m["digest"] == expected for m in models):
    raise SystemExit("The embedding model differs from the reviewed manifest.")
PY
