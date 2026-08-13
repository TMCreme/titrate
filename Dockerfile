FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

# libpq for psycopg, build-essential for any sdist that still needs a compiler.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential libpq5 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy the metadata first so the dependency layer caches independently of source.
COPY pyproject.toml README.md ./
COPY src/titrate/__init__.py src/titrate/__init__.py
RUN pip install -e ".[dev]"

COPY . .
RUN pip install -e ".[dev]"

EXPOSE 8000

CMD ["uvicorn", "titrate.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
