FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_DIR=/srv/model

WORKDIR /srv

# CPU-only PyTorch keeps the image small enough for a 2-4 GB VM
COPY app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 \
        --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r app/requirements.txt

COPY app/ app/
# model.pt and metrics.json come from `kaggle kernels output` (they are not in git)
COPY model/model.pt model/metrics.json /srv/model/

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
