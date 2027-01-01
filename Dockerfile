FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc && \
    rm -rf /var/lib/apt/lists/*

COPY requirements-docker.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY alerts.py bot.py inference.py login.py notify.py ./
COPY model_weights.pth model_weights_v3.pth ./

# These hold credentials: never push the built image to a public registry.
COPY .env cityboy_listener.session cityboy_bot.session ./

ENV PYTHONUNBUFFERED=1
CMD ["python", "bot.py"]
