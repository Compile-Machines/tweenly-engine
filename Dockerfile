# The engine with its local API: http://localhost:8000
#
#   docker run -p 127.0.0.1:8000:8000 -v tweenly-videos:/data ghcr.io/compile-machines/tweenly-engine
#
# Or build it yourself:  docker build -t tweenly-engine .
# Keep the 127.0.0.1: without it, everybody on your network can use it. There is no password.

# The math, in Rust. Without the graphics card mode: a container normally can't use one.
FROM rust:1-slim-bookworm AS native
WORKDIR /native
COPY native ./
RUN PYO3_NO_PYTHON=1 PYO3_BUILD_EXTENSION_MODULE=1 cargo build --release --locked --no-default-features

# Python 3.12 has prebuilt wheels for everything pinned in requirements.txt.
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    ENGINE_DATA=/data

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY --from=native /native/target/release/lib_native.so ./app/motion/_native.abi3.so

VOLUME /data
EXPOSE 8000
# gRPC, only when ENGINE_KEY is set
EXPOSE 9000
HEALTHCHECK --interval=5s --timeout=5s --retries=20 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"]
CMD ["python", "-m", "app.api.server"]
