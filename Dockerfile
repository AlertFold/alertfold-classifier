# Compiles for the architecture of the image on the one that builds it.
FROM --platform=$BUILDPLATFORM tonistiigi/xx:1.10.0@sha256:40fe21f44bb8cddf1eb1226db190d0a984118f62ee02a91b77d99448d28264a6 AS xx

FROM --platform=$BUILDPLATFORM rust:1-slim-trixie@sha256:ad7ede69a91f2774ba938f9beeb7971568f056854f269b7be7b27cfb4d72062e AS build
# hadolint ignore=DL3067
COPY --from=xx / /
# Debian removes older package versions, so they stay unpinned.
# hadolint ignore=DL3008
RUN apt-get update && apt-get install -y --no-install-recommends clang lld && rm -rf /var/lib/apt/lists/*
ARG TARGETPLATFORM
RUN xx-apt-get update && xx-apt-get install -y --no-install-recommends g++ libc6-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
RUN --mount=type=cache,target=/usr/local/cargo/registry --mount=type=cache,id=classifier-xx,target=/src/target \
    xx-cargo build --release --locked \
    && cp "target/$(xx-cargo --print-target-triple)/release/alertfold-classifier" / \
    && xx-verify /alertfold-classifier \
    && scripts/licenses.sh "$(xx-cargo --print-target-triple)" > /LIBRARIES && test -s /LIBRARIES

# scripts/image.sh puts another folder in place of this stage, with --build-context.
FROM scratch AS model
COPY onnx_artifacts/ettin17m_v2/ /

FROM gcr.io/distroless/cc-debian13:nonroot@sha256:147226966a55b5d45e282d5c504872f2b0abcc2ef2a3a7eba44f8e175f872bdd
COPY LICENSE licenses/ /usr/share/licenses/alertfold-classifier/
COPY --from=build /LIBRARIES /usr/share/licenses/alertfold-classifier/LIBRARIES
COPY --from=model /model-gather-i8.onnx /tokenizer.json /manifest.json /models/ettin17m_v2/
COPY --from=build /alertfold-classifier /usr/local/bin/
ENV CLASSIFIER_MODEL=/models/ettin17m_v2 CLASSIFIER_LISTEN=0.0.0.0:8090
EXPOSE 8090
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --start-interval=1s CMD ["alertfold-classifier", "health"]
ENTRYPOINT ["alertfold-classifier"]
