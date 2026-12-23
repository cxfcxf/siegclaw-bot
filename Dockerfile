FROM python:3.12-slim

# Unbuffered stdout so print()/logs appear in `docker logs` immediately.
ENV PYTHONUNBUFFERED=1

# Run as a non-root user whose uid/gid match the host (default 1000) so files
# written to bind-mounted volumes (data/, wiki-public/) are owned by you, not root.
ARG UID=1000
ARG GID=1000
RUN groupadd -g ${GID} app && useradd -m -u ${UID} -g ${GID} app

WORKDIR /app

# Install Python deps first for layer caching (keep in step with pyproject.toml).
RUN pip install --no-cache-dir \
        "discord.py>=2.3,<3" "openai>=1.30" "httpx>=0.27" "pyyaml>=6.0" "tzdata"

USER app

# App code. Runtime data (data/, wiki-public/) is bind-mounted.
COPY --chown=app:app app ./app

# The commit this image was built from, logged at startup. Declared
# last so a new sha only invalidates this layer. Local builds say "dev".
ARG GIT_SHA=dev
ENV GIT_SHA=${GIT_SHA}

CMD ["python", "-m", "app.main"]
