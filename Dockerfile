FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NUMBA_CACHE_DIR=/app/.numba_cache \
    PUBLIC_MODE=1 \
    CHECKPOINT_DIR=deploy_models \
    DEVICE=cpu \
    TORCH_THREADS=2 \
    PORT=7860 \
    HOST=0.0.0.0

WORKDIR /app

COPY requirements-space.txt /app/requirements-space.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install --no-cache-dir -r /app/requirements-space.txt

COPY app.py web_server.py visualizer.py online_bots.py elo_system.py \
     traversal_env.py encoder.py model.py mcts.py train.py /app/
COPY static /app/static
COPY deploy_models /app/deploy_models

# Pre-compile Numba JIT kernels into the image cache so container cold starts are fast
RUN mkdir -p /app/.numba_cache && \
    python -c "from online_bots import warmup_engine; warmup_engine('deploy_models', preload_models=False, device='cpu', num_threads=2)"

EXPOSE 7860

CMD ["python", "app.py"]
