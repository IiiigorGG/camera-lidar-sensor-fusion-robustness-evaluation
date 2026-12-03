FROM python:3.10.14-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY src/ ./src/

ENTRYPOINT ["python", "src/paint_kitti.py"]
CMD ["--help"]
