# A pinned renderer environment: Python, the locked Python packages and ffmpeg
# come from the image, not the host. compose.yaml mounts the repository at /app
# so books/ and out/ (checkpoints included) stay on the host.
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Kokoro weights download here on first use; compose keeps them in a volume.
ENV HF_HOME=/cache/huggingface \
    PYTHONUNBUFFERED=1

COPY audiobook.py test_audiobook.py ./
ENTRYPOINT ["python", "audiobook.py"]
