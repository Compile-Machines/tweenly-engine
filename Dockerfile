# The engine with its local API: http://localhost:8000
#
#   docker build -t tweenly-engine .
#   docker run -p 127.0.0.1:8000:8000 -v tweenly-videos:/data tweenly-engine
#
# Keep the 127.0.0.1: without it, everybody on your network can use it. There is no password.
# Python 3.12 has a prebuilt wheel for the pinned NumPy.
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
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
CMD ["python", "-m", "app.server"]
