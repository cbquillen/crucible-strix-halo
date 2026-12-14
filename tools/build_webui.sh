#!/usr/bin/env bash
# Build llama-chat, the Web UI of llama.cpp, into rust/crucible-server/webui/dist, where the next `make crucible`
# embeds it in the server binary for serve --llama-ui (or serve --llama-ui-static DIR serves a build from disk).
#
# Nothing of the UI is kept in this repository: this script fetches llama.cpp's ui/ directory at a pinned tag (a sparse,
# blob-less clone, a few MB), checks that the tag still names the pinned commit, builds it with that tree's own
# package-lock.json, and installs the output. The only change to the output is config.json, which says {"server": ""},
# the build's own word for "the server that served me" (upstream it names a host and port).
#
# Needs git, Node.js 20 or later and npm, and the network (GitHub and the npm registry). Run it with `make webui`.
# The source checkout and the npm cache stay under build/llama-ui/, so a rebuild of the same pin is quick.
#
# Environment:
#   LLAMA_UI_REF     the llama.cpp tag or branch to build (default: the pin below)
#   LLAMA_UI_COMMIT  the commit LLAMA_UI_REF must name; empty skips the check (set it when you change the ref)
#   LLAMA_UI_REPO    the llama.cpp repository to clone (default: GitHub; a local clone works too)
#   LLAMA_UI_HUGGING_FACE  true to build in sharing to Hugging Face and its sign-in (default false: a local server)
#
# llama.cpp, and so the built UI, is under the MIT license.
set -euo pipefail

PIN_REF=b12811
PIN_COMMIT=00d5c142c8c7c0212d0933afa43ebdccd6ccaa8f
ref=${LLAMA_UI_REF:-$PIN_REF}
if [[ -n ${LLAMA_UI_COMMIT+set} ]]; then commit=$LLAMA_UI_COMMIT
elif [[ $ref == "$PIN_REF" ]]; then commit=$PIN_COMMIT
else commit=""; fi
repo=${LLAMA_UI_REPO:-https://github.com/ggml-org/llama.cpp}

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
work=$root/build/llama-ui
src=$work/src
stage=$work/dist
out=$root/rust/crucible-server/webui/dist

die() { echo "build_webui: $*" >&2; exit 1; }

command -v git >/dev/null || die "git is required"
command -v node >/dev/null && command -v npm >/dev/null || die "Node.js 20 or later and npm are required"
major=$(node -p 'process.versions.node.split(".")[0]')
(( major >= 20 )) || die "Node.js 20 or later is required (found $(node --version))"

# A checkout of another ref (or a broken one) is replaced, never reused.
have=""
[[ -d $src/.git ]] && have=$(git -C "$src" rev-parse -q --verify HEAD 2>/dev/null || true)
if [[ -z $have || ( -n $commit && $have != "$commit" ) || -z $commit ]]; then
    echo "build_webui: fetching ui/ of llama.cpp $ref"
    rm -rf "$src"
    mkdir -p "$work"
    git clone --quiet --filter=blob:none --no-checkout --depth 1 --branch "$ref" "$repo" "$src"
    git -C "$src" sparse-checkout set --no-cone /ui/
    git -C "$src" checkout --quiet
    have=$(git -C "$src" rev-parse HEAD)
fi
if [[ -n $commit && $have != "$commit" ]]; then
    die "$ref names $have, not the pinned $commit. Check the tag, or set LLAMA_UI_COMMIT."
fi
echo "build_webui: building llama.cpp $ref ($have)"

app=$src/ui/apps/chat
[[ -f $app/package-lock.json ]] || die "$ref has no ui/apps/chat/package-lock.json"
(cd "$app" && npm ci --no-audit --no-fund --cache "$work/npm-cache")

rm -rf "$stage"
(cd "$app" && LLAMA_UI_OUT_DIR=$stage LLAMA_BUILD_NUMBER=$ref \
    VITE_PUBLIC_HUGGING_FACE=${LLAMA_UI_HUGGING_FACE:-false} npm run build)
[[ -f $stage/index.html ]] || die "the build wrote no index.html to $stage"

printf '{"server": ""}\n' > "$stage/config.json"
printf '{"ref": "%s", "commit": "%s", "repo": "%s"}\n' "$ref" "$have" "$repo" > "$stage/source.json"

# Swap the new build in whole, so a failed build never leaves a half-written page behind.
rm -rf "$out.new"
cp -a "$stage" "$out.new"
rm -rf "$out"
mv "$out.new" "$out"
echo "build_webui: installed $out ($(du -sh "$out" | cut -f1)); run make crucible to embed it"
