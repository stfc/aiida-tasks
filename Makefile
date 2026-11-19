# Interim plugin checkouts (see [tool.uv.sources] in pyproject.toml). Override on the command line,
# e.g. `make build IMAGE=aiida-tasks-dev:lock FEFF_CTX=...`.
IMAGE ?= aiida-tasks-dev:latest
FEFF_CTX ?= /Users/jks/coding/aiida-feff-provenance
MLIP_CTX ?= /Users/jks/coding/aiida-mlip
MDEXAFS_CTX ?= /Users/jks/coding/alc-dls-exafs-series
AIIDA_TASKS_IMAGE_DIGEST ?=

.PHONY: build test openapi

build:
	podman build --build-context feff=$(FEFF_CTX) --build-context mlip=$(MLIP_CTX) \
		--build-context mdexafs=$(MDEXAFS_CTX) \
		-f deploy/Dockerfile -t $(IMAGE) .

test:
	podman run --rm -v $(CURDIR):/app -e AIIDA_TASKS_IMAGE_DIGEST=$(AIIDA_TASKS_IMAGE_DIGEST) \
		$(IMAGE) pytest -q

openapi:
	podman run --rm -v $(CURDIR):/app $(IMAGE) aiida-tasks openapi --output docs/openapi.json
