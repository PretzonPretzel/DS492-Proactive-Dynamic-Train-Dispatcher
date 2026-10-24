# Use official uv base image pre-packaged with Python 3.14
FROM ghcr.io/astral-sh/uv:python3.14-bookworm-slim

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1

# Copy dependency files first
COPY pyproject.toml uv.lock ./

# Ensure uv sync targets Python 3.14 explicitly inside the container
RUN uv sync --frozen --no-install-project --python 3.14

# Copy repository content
COPY . .

EXPOSE 8888

CMD ["uv", "run", "--python", "3.14", "jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--AllowRoot", "--NotebookApp.token=''"]