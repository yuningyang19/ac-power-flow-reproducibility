#!/usr/bin/env sh
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
dest="${1:-$root/upstream}"
mkdir -p "$dest"

fetch() {
    name=$1 url=$2 revision=$3
    repo="$dest/$name"
    if [ ! -d "$repo/.git" ]; then
        git init -q "$repo"
        git -C "$repo" remote add origin "$url"
    fi
    if ! git -C "$repo" cat-file -e "$revision^{commit}" 2>/dev/null; then
        git -C "$repo" fetch --depth 1 origin "$revision"
    fi
    git -C "$repo" checkout --detach "$revision"
    test "$(git -C "$repo" rev-parse HEAD)" = "$revision"
}

fetch duff-lee https://github.com/klee669/krawczykHomotopy.git d56d149084da3df1931cc4886642c64a646698cb
fetch algpath https://gitlab.inria.fr/numag/algpath.git af0f7d891710f9ac097fefc7138b34198f4365a9
fetch certified-tracking https://github.com/klee669/CertifiedHomotopyTracking.jl.git 2103690ec27b1cd185a3b61c83fabfb3e0b57ec6
fetch powerflowcvxrs https://github.com/dclee131/PowerFlowCVXRS.git 7f5bb658d6d648ec88e6d7fac1467c20fd86eb75
