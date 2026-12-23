FROM rust:alpine AS builder

RUN apk add --no-cache musl-dev gcc

WORKDIR /app

# Cache dependencies first
COPY Cargo.toml ./
RUN mkdir -p src && echo "fn main() {}" > src/main.rs \
    && target="$(rustc -vV | sed -n 's/^host: //p')" \
    && RUSTFLAGS="-C target-feature=+crt-static" cargo build --release --target "$target" \
    && rm -rf src

# Build actual binary
COPY src ./src
RUN touch src/main.rs \
    && target="$(rustc -vV | sed -n 's/^host: //p')" \
    && RUSTFLAGS="-C target-feature=+crt-static" cargo build --release --target "$target" \
    && mv "target/$target/release/ai8-openai-proxy" /ai8-openai-proxy \
    && mkdir -p /data \
    && chown 65532:65532 /data

FROM scratch

COPY --from=builder /ai8-openai-proxy /ai8-openai-proxy
COPY --from=builder --chown=65532:65532 /data /data

USER 65532:65532

ENV LISTEN_ADDR=0.0.0.0:8080 \
    TOKEN_FILE=/data/token.json \
    AUTH_FILE=/data/auth.json \
    SETTINGS_FILE=/data/settings.json \
    REQUEST_LOG_FILE=/data/request_logs.json \
    RUST_LOG=info

EXPOSE 8080
VOLUME ["/data"]

ENTRYPOINT ["/ai8-openai-proxy"]
