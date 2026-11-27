#!/bin/sh
# Make a verified release current. Installed packages and application state are separate.
set -eu
umask 022
release=$(pwd -P)
test "$(dirname "$release")" = /opt/bookdist/releases
test -x "$release/.venv/bin/lore"
test -r /etc/bookdist/bookdist.env
previous=$(readlink /opt/bookdist/current || true)
systemctl stop bookdist-worker.service bookdist-web.service bookdist-migrate.service 2>/dev/null || {
    # On an initial deployment the units do not exist yet.
    test -z "$previous" || exit 1
}
for name in bookdist-web bookdist-worker bookdist-migrate; do
    install -m 0644 "deploy/native/$name.service" /etc/systemd/system/
done
ln -sfn "$release" /opt/bookdist/current.next
mv -Tf /opt/bookdist/current.next /opt/bookdist/current
systemctl daemon-reload
systemctl start bookdist-migrate.service
systemctl enable --now bookdist-web.service bookdist-worker.service
