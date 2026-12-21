# ARM64 (Oracle A1.Flex) & x86_64 compatible lightweight CPU inference image
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ORT_INTRA_THREADS=2

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    libgl1 \
    libxcb1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip uninstall -y opencv-python \
    && pip install --no-cache-dir --force-reinstall "opencv-python-headless>=4.9.0"

COPY app ./app
COPY lab_pipeline ./lab_pipeline
COPY vision_pipeline ./vision_pipeline
COPY nlp_rag_pipeline ./nlp_rag_pipeline
COPY fusion_engine ./fusion_engine
COPY differential_module ./differential_module
COPY weights ./weights

EXPOSE 8001

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
