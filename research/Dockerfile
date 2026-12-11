FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
# CPU por defecto; para GPU usar una imagen base con CUDA y la rueda de torch correspondiente
RUN pip install ".[ml,services]"
ENV VISUALRAG_MODE=demo
EXPOSE 8000
CMD ["uvicorn", "visualrag.service.main:create", "--factory", "--host", "0.0.0.0", "--port", "8000"]
