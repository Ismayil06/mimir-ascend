#!/usr/bin/env bash
# Usage: scripts/fetch-deps.sh DEST URL REV
# Fetches AscendNPU-IR at commit REV into DEST, plus the one submodule the build needs, third-party/llvm-project.
# torch-mlir and shmem are large and unused, so they stay out.
set -euo pipefail

if [ $# -ne 3 ]; then
    echo "usage: $0 DEST URL REV" >&2
    exit 2
fi

retry() {
    for i in 1 2 3; do
        "$@" && return 0
        echo "retrying ($i/3): $*" >&2
        sleep 15
    done
    return 1
}

# gitcode cuts long transfers now and then; unlike `git submodule update`, a plain fetch by commit can be repeated after that.
# The full history is the last resort for a server that refuses to serve a single commit.
fetch() {
    local dir=$1 url=$2 rev=$3
    git init -q "$dir"
    git -C "$dir" remote remove origin 2>/dev/null || true
    git -C "$dir" remote add origin "$url"
    retry git -C "$dir" fetch -q --depth 1 origin "$rev" || retry git -C "$dir" fetch -q origin
    git -C "$dir" -c advice.detachedHead=false checkout -q "$rev"
}

dest=$1
fetch "$dest" "$2" "$3"

llvm_rev=$(git -C "$dest" ls-tree HEAD third-party/llvm-project | awk '{print $3}')
llvm_url=$(git -C "$dest" config -f .gitmodules submodule.third-party/llvm-project.url)
fetch "$dest/third-party/llvm-project" "$llvm_url" "$llvm_rev"
