# Lightweight Cloud Inference Image (Hugging Face Spaces & Render.com)
FROM python:3.12-slim

WORKDIR /app

# Install lightweight web + ONNX Runtime dependencies (no 2GB PyTorch needed)
COPY requirements-web.txt .
RUN pip install --no-cache-dir -r requirements-web.txt

# Copy physics engine, web app, and trained ONNX models
COPY env/ ./env/
COPY web/ ./web/
COPY models/ ./models/

# Hugging Face Spaces uses port 7860 by default; Render injects $PORT
ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "uvicorn web.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
