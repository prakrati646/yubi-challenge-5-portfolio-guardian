# Production image: pinned base + pinned dependencies => reproducible build.
FROM python:3.11.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src ./src
COPY tests ./tests
COPY pyproject.toml README.md SUBMISSION.md ./

# End-to-end: 2-year / 50-client simulation, then a 10-seed randomised stress sweep (~20 s total).
# Exit code is non-zero if any breach, unsafe approval or audit-chain failure is detected.
CMD ["sh", "-c", "python -m yubi_pm run --out results && python -m yubi_pm sweep --seeds 10 --out results"]
