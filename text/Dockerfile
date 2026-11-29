FROM python:3.12-slim
RUN pip install --no-cache-dir fastapi==0.115.12 uvicorn==0.34.2 httpx==0.28.1
WORKDIR /kit
COPY text /kit/text
ENV KIT_MODELCTL=http://127.0.0.1:8095 TEXT_PORT=8200
CMD ["sh", "-c", "exec uvicorn text.server:app --host 127.0.0.1 --port ${TEXT_PORT}"]
