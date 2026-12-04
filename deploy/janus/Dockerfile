# janus-core (MACE) image for the MD task. aiida-tasks never imports it: the daemon runs it with
#   docker run --rm -v <calc folder>:/workdir -w /workdir aiida-tasks-janus:latest janus ...
# through the host Docker socket.
#
# The MACE model file is downloaded by aiida-mlip's ModelData at submit time and shipped in the
# calculation folder, so no model is baked into this image.
#
# Version range: the same as aiida-mlip 0.5.1's pin (janus-core>=0.9.8,<0.10). md_kwargs become janus
# CLI flags, so keep this range in step with aiida-mlip.

FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

# CPU-only torch from the PyTorch index (no CUDA wheels). It is installed first so the janus-core[mace]
# resolve keeps it instead of pulling the default CUDA build from PyPI. mace-torch 0.3.17 needs torch>=2.5.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu \
 && pip install 'janus-core[mace]>=0.9.8,<0.10'

ENTRYPOINT []
CMD ["janus", "--help"]
