# Dev/runtime image for aiida-tasks.
#
# Build (from the repo root, see Makefile):
#   podman build --build-context feff=<aiida-feff checkout> \
#                --build-context mlip=<aiida-mlip checkout> \
#                --build-context mdexafs=<md-exafs checkout> \
#                -f deploy/Dockerfile -t aiida-tasks-dev:latest .
#
# At runtime the host repo is bind-mounted over /app; the editable install
# of /app keeps resolving to the mounted source.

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

# aiida-feff pins pyfai below 2025.2 on aarch64 only (its [tool.uv] constraint,
# which uv pip does not read). Newer pyfai has no aarch64 wheel and would
# build from source. The file is empty on other architectures.
RUN case "$(uname -m)" in \
      aarch64|arm64) echo 'pyfai<2025.2' > /etc/uv-constraints.txt ;; \
      *) : > /etc/uv-constraints.txt ;; \
    esac

COPY --from=feff . /opt/aiida-feff
COPY --from=mlip . /opt/aiida-mlip
RUN rm -rf /opt/aiida-feff/.git /opt/aiida-feff/.venv \
           /opt/aiida-mlip/.git /opt/aiida-mlip/.venv \
    && uv pip install --system --constraint /etc/uv-constraints.txt \
         -e /opt/aiida-feff -e /opt/aiida-mlip

# Installed after aiida-feff so it replaces the released md-exafs (aiida-feff allows >=0.3.0,<0.4).
COPY --from=mdexafs . /opt/md-exafs
RUN rm -rf /opt/md-exafs/.git /opt/md-exafs/.venv \
    && uv pip install --system --constraint /etc/uv-constraints.txt -e /opt/md-exafs

COPY deploy/feff8l-wrapper.sh /tmp/feff8l-wrapper.sh
RUN LARCH_BIN="$(python -c 'import larch, os; print(os.path.join(os.path.dirname(larch.__file__), "bin", "linux64"))')" \
    && sed "s|__LARCH_BIN__|$LARCH_BIN|" /tmp/feff8l-wrapper.sh > /usr/local/bin/feff8l-wrapper \
    && chmod 0755 /usr/local/bin/feff8l-wrapper \
    && rm /tmp/feff8l-wrapper.sh

WORKDIR /app
COPY . /app
RUN uv pip install --system --constraint /etc/uv-constraints.txt -e '/app[testing]'
