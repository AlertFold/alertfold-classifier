#!/usr/bin/env bash
# Builds the Docker image, with the model in it, and tests it. Needs Docker with buildx,
# curl, jq, Trivy, Cargo and the bundle in onnx_artifacts/ettin17m_v2, or in CLASSIFIER_MODEL_DIR.
#
#   scripts/image.sh           build alertfold-classifier:dev for this computer
#   scripts/image.sh all       the same for amd64 and arm64
#   scripts/image.sh publish   and push both to the registry, as the version in
#                              Cargo.toml and as latest. The model must have passed its
#                              evaluation (training/eval_onnx_harness.py)
set -euo pipefail
cd "$(dirname "$0")/.."

name=ghcr.io/alertfold/alertfold-classifier
source=https://github.com/AlertFold/alertfold-classifier
version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
revision=$(git rev-parse HEAD)
model_dir=${CLASSIFIER_MODEL_DIR:-onnx_artifacts/ettin17m_v2}

die() { echo "error: $*" >&2; exit 1; }

command=${1:-build}
case "$command" in
    build) platforms=$(docker version --format '{{.Server.Arch}}') ;;
    all | publish) platforms='amd64 arm64' ;;
    *) die "unknown command: $command. Use build, all or publish" ;;
esac
command -v trivy >/dev/null || die "Trivy is not installed: https://trivy.dev"
[[ -f "$model_dir/manifest.json" && -f "$model_dir/model-gather-i8.onnx" && -f "$model_dir/tokenizer.json" && -f "$model_dir/expected.json" ]] \
    || die "$model_dir is missing manifest.json, model-gather-i8.onnx, tokenizer.json, or expected.json"
model=$(shasum -a 256 "$model_dir/model-gather-i8.onnx" | cut -d' ' -f1)

# Whether eval_report.json says that this very model file passed.
check_evaluation() {
    local report=$model_dir/eval_report.json
    [[ -f "$report" ]] || die "$report is missing: evaluate the model first"
    [[ "$(jq -r '.model_sha256 // empty' "$report")" = "$model" ]] \
        || die "$report is not about this model file, or is from before it said so: evaluate the model again"
    jq -e '.passed == true' "$report" >/dev/null \
        || die "the model failed its evaluation: $(jq -r '.failed_gates // [] | join(", ")' "$report")"
}

if [[ "$command" = publish ]]; then
    check_evaluation
    [[ -z "$(git status --porcelain)" ]] || die "there are changes without a commit"
    # A published version never changes.
    if docker buildx imagetools inspect "$name:$version" >/dev/null 2>&1; then
        die "$name:$version is already published"
    fi
fi

# Of the files that go into the image: an old report could be about others.
OMP_NUM_THREADS=1 cargo run --release --locked --quiet --bin verify_onnx -- \
    --bundle "$model_dir" --model model-gather-i8.onnx --bench-iters 20 \
    || die "$model_dir failed the parity check"

build() {
    docker buildx build \
        --build-context model="$model_dir" \
        --label "org.opencontainers.image.title=AlertFold classifier" \
        --label "org.opencontainers.image.description=Finds the nature of an alert when its source doesn't say it" \
        --label "org.opencontainers.image.source=$source" \
        --label "org.opencontainers.image.licenses=AGPL-3.0-only" \
        --label "org.opencontainers.image.version=$version" \
        --label "org.opencontainers.image.revision=$revision" \
        --label "com.alertfold.model.sha256=$model" \
        "$@" .
}

container=
clean() { [[ -z "$container" ]] || docker rm -f "$container" >/dev/null 2>&1 || true; container=''; }
trap clean EXIT

# Runs it like compose.example.yaml, but with a port to ask it.
try() {
    local image=$1 platform=$2 port state answer
    container=$(docker run -d --platform "$platform" --read-only --cap-drop ALL \
        --security-opt no-new-privileges --cpus 1 --memory 512m -p 127.0.0.1::8090 "$image")
    for _ in $(seq 1 60); do
        state=$(docker inspect -f '{{.State.Health.Status}}' "$container")
        [[ "$state" != healthy ]] || break
        sleep 0.5
    done
    [[ "$state" = healthy ]] || { docker logs "$container" >&2; die "$image is $state"; }
    port=$(docker port "$container" 8090/tcp | head -1)
    answer=$(curl -fsS -m 10 "http://127.0.0.1:${port##*:}/v1/classify" -H 'Content-Type: application/json' \
        -d '{"title": "New release: traefik v3.8.2"}')
    [[ "$(jq -r .nature <<<"$answer")" = update ]] || die "$image answered $answer"
    jq -e '.kind != null and .temperature > 0' <<<"$answer" >/dev/null || die "$image missing manifest fields: $answer"
    docker stop -t 10 "$container" >/dev/null
    [[ "$(docker inspect -f '{{.State.ExitCode}}' "$container")" = 0 ]] || die "$image did not stop well"
    clean
}

for arch in $platforms; do
    platform=linux/$arch image=alertfold-classifier:dev
    [[ "$command" = build ]] || image=alertfold-classifier:dev-$arch
    echo "== $platform"
    build --platform "$platform" --load -t "$image"
    try "$image" "$platform"
    trivy image --quiet --platform "$platform" --scanners vuln,secret \
        --severity HIGH,CRITICAL --ignore-unfixed --exit-code 1 "$image"
    echo "$image is correct: $(docker save --platform "$platform" "$image" | gzip -c | wc -c | awk '{ printf "%.1f MB", $1 / 1e6 }') to download"
done

if [[ "$command" = publish ]]; then
    # Everything comes from the cache of the builds above.
    build --platform linux/amd64,linux/arm64 --push -t "$name:$version" -t "$name:latest"
    echo "$name:$version is published"
fi
