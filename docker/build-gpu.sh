#!/usr/bin/env bash
# Use the Docker engine's local image store for all three builds.
set -euo pipefail
cd "$(dirname "$0")/.."
export DOCKER_BUILDKIT=1
export GIT_TERMINAL_PROMPT=0
source_dir=third_party/4DCodeBench
pin=6c466be34107d7f388f30f97bf059b68ba1a21b0
test "$(git rev-parse "HEAD:$source_dir")" = "$pin" || {
    echo "Unexpected 4DCodeBench Gitlink" >&2
    exit 1
}
git submodule update --init
[[ "$(git -C "$source_dir" rev-parse HEAD)" == "$pin" ]] || exit 1

# Archive exactly the tracked revision, excluding local runtime files and credentials.
for stage in base scorer; do
    image="localhost/eager4d-${stage/base/sim}:${pin:0:7}"
    git -C "$source_dir" archive --format=tar "$pin" |
        docker build --platform linux/amd64 -t "$image" -f "harness/$stage/Dockerfile" -
done
docker build --platform linux/amd64 --target gpu -t eager4d:gpu .
