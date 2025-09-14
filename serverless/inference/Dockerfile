FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn8-runtime

RUN apt-get update && apt-get install -y curl && rm -rf /var/lib/apt/lists/*  && pip install --no-cache-dir fastapi uvicorn torch torchvision pillow

WORKDIR /app
COPY app ./app
COPY serverless/inference/server.py ./server.py

ENV PORT=8080
EXPOSE 8080

CMD ["python", "server.py"]
