IMAGE := aiida-tasks-dev:latest
FEFF_CTX := /Users/jks/.local/share/opencode/worktree/3f3a2b/agent-api
MLIP_CTX := /Users/jks/coding/aiida-mlip
MDEXAFS_CTX := /Users/jks/coding/alc-dls-exafs-series

.PHONY: build test openapi

build:
	podman build --build-context feff=$(FEFF_CTX) --build-context mlip=$(MLIP_CTX) \
		--build-context mdexafs=$(MDEXAFS_CTX) \
		-f deploy/Dockerfile -t $(IMAGE) .

test:
	podman run --rm -v $(CURDIR):/app $(IMAGE) pytest -q

openapi:
	podman run --rm -v $(CURDIR):/app $(IMAGE) aiida-tasks openapi --output docs/openapi.json
