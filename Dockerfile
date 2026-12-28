FROM rust:1-slim-trixie AS build
# Debian removes older package versions, so they stay unpinned.
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*
WORKDIR /src
ARG CARGO_BUILD_JOBS
ARG TARGETARCH
COPY . .
RUN --mount=type=cache,target=/usr/local/cargo/registry --mount=type=cache,target=/src/target \
    CARGO_TARGET_DIR=target/$TARGETARCH cargo build --release --locked \
    && cp target/$TARGETARCH/release/alertfold-classifier /

FROM gcr.io/distroless/cc-debian13:nonroot
COPY --from=build /alertfold-classifier /usr/local/bin/
COPY models/small /models/small
ENV CLASSIFIER_MODEL=/models/small CLASSIFIER_LISTEN=0.0.0.0:8090
EXPOSE 8090
ENTRYPOINT ["alertfold-classifier"]
