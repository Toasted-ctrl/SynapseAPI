# Use Python image
FROM python:3.14-slim

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Set the working directory inside the container
WORKDIR /code

ARG VERSION
ENV APP_VERSION=${VERSION}

# Copy dependency files and install dependencies
COPY ./pyproject.toml /code/pyproject.toml
COPY ./uv.lock /code/uv.lock
RUN uv sync --frozen --no-cache

# Copy the application code
COPY ./src /code/app

# Ensure all Python files are world-readable (fixes permission issues in k8s)
RUN find /code/app -type f -name "*.py" -exec chmod 644 {} \;

# Setting src as pythonpath
ENV PYTHONPATH=/code/app

# Run the app from the virtual environment directly. "uv run" needs a writable cache
# directory, which fails in k8s with a read-only root filesystem.
CMD ["/code/.venv/bin/python", "-m", "app.main"]