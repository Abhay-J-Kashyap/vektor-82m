# Same environment for local runs and any Docker-capable GPU host.
# Modal builds its own image from requirements.txt (see modal_app.py).
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src/ src/
COPY configs/ configs/
COPY assets/ assets/
COPY templates/ templates/
RUN pip install --no-cache-dir -e .

ENTRYPOINT ["python", "-m", "embedder"]
