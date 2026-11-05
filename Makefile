IMAGE := aiida-tasks-dev:latest
FEFF_CTX := /Users/jks/.local/share/opencode/worktree/3f3a2b/agent-api
MLIP_CTX := /Users/jks/coding/aiida-mlip

.PHONY: build test

build:
	podman build --build-context feff=$(FEFF_CTX) --build-context mlip=$(MLIP_CTX) \
		-f deploy/Dockerfile -t $(IMAGE) .

test:
	podman run --rm -v $(CURDIR):/app $(IMAGE) pytest -q
