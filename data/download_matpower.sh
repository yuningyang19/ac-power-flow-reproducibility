#!/usr/bin/env sh
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
dest="${1:-$root/upstream/matpower}"
revision=1a828c7af590714499284e36ee9c81273388c594
if [ ! -d "$dest/.git" ]; then
    mkdir -p "$(dirname -- "$dest")"
    git clone --depth 1 --branch 8.1 https://github.com/MATPOWER/matpower.git "$dest"
fi
test "$(git -C "$dest" rev-parse HEAD)" = "$revision"
printf '%s\n' "$dest"
