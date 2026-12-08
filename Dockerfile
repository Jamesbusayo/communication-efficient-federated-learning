
# Base image
FROM python:3.13-slim

# Application directory
WORKDIR /app

# Python settings
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Install CPU-only PyTorch and torchvision
RUN pip install --no-cache-dir torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu

# Copy application files
COPY pyproject.toml ./
COPY src/ ./src/
COPY configs/ ./configs/

# Install the application and remaining dependencies
RUN pip install --no-cache-dir .

# Create a non-root user and writable directories
RUN useradd -m appuser && \
    mkdir -p /app/data /app/results /app/analysis && \
    chown -R appuser:appuser /app

# Run as non-root user
USER appuser

# Application entry point
ENTRYPOINT ["fedcompress"]

# Default arguments
CMD ["--help"]