# Dev/runtime image for aiida-tasks.
#
# Build (from the repo root, see Makefile):
#   podman build --build-context feff=<aiida-feff checkout> \
#                --build-context mlip=<aiida-mlip checkout> \
#                --build-context mdexafs=<md-exafs checkout> \
#                -f deploy/Dockerfile -t aiida-tasks-dev:latest .
#
# At runtime the host repo is bind-mounted over /app; the editable install
# of /app keeps resolving to the mounted source. The environment is installed from uv.lock, and a copy
# of the lock stays at /etc/aiida-tasks/uv.lock (AIIDA_TASKS_LOCK_PATH).

FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN pip install uv

# pycifrw (via aiida-core[atomic-tools], from aiida-quantumespresso) has no cp312 Linux wheel for
# aarch64, so it builds from source.
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

# The environment comes from uv.lock (the pyfai aarch64 bound is a [tool.uv] constraint recorded in it).
# The plugins are path sources at /opt/aiida-feff, /opt/aiida-mlip and /opt/md-exafs (interim, see
# [tool.uv.sources] in pyproject.toml). `uv sync` installs into the system environment, and --inexact
# keeps uv and pip, which live there too. --locked fails if the lock no longer matches pyproject.toml
# or the plugin checkouts.
ENV UV_PROJECT_ENVIRONMENT=/usr/local \
    UV_PYTHON=/usr/local/bin/python \
    UV_PYTHON_DOWNLOADS=never \
    UV_NO_CACHE=1 \
    AIIDA_TASKS_LOCK_PATH=/etc/aiida-tasks/uv.lock

COPY --from=feff . /opt/aiida-feff
COPY --from=mlip . /opt/aiida-mlip
COPY --from=mdexafs . /opt/md-exafs
RUN rm -rf /opt/aiida-feff/.git /opt/aiida-feff/.venv \
           /opt/aiida-mlip/.git /opt/aiida-mlip/.venv \
           /opt/md-exafs/.git /opt/md-exafs/.venv

# Dependencies first, so editing the source does not reinstall them.
WORKDIR /app
COPY pyproject.toml uv.lock /app/
RUN uv sync --locked --inexact --extra testing --no-install-project

COPY deploy/feff8l-wrapper.sh /tmp/feff8l-wrapper.sh
RUN LARCH_BIN="$(python -c 'import larch, os; print(os.path.join(os.path.dirname(larch.__file__), "bin", "linux64"))')" \
    && sed "s|__LARCH_BIN__|$LARCH_BIN|" /tmp/feff8l-wrapper.sh > /usr/local/bin/feff8l-wrapper \
    && chmod 0755 /usr/local/bin/feff8l-wrapper \
    && rm /tmp/feff8l-wrapper.sh

COPY . /app
RUN uv sync --locked --inexact --extra testing \
    && install -D -m 0644 /app/uv.lock /etc/aiida-tasks/uv.lock
