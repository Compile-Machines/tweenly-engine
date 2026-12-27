# The engine with its local API: http://localhost:8000
#
#   docker run -p 127.0.0.1:8000:8000 -v tweenly-videos:/data ghcr.io/compile-machines/tweenly-engine
#
# Or build it yourself:  docker build -t tweenly-engine .
# Keep the 127.0.0.1: without it, everybody on your network can use it. There is no password.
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

VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=5s --timeout=5s --retries=20 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"]
# The math is compiled for this computer's processor when it starts, which takes some seconds the first time
CMD ["python", "-m", "app.server"]
