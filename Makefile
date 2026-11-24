# Build and test targets. Paths come from deploy/.env (the same file compose reads), or from the command line:
#   make build FEFF_CTX=... MLIP_CTX=... MDEXAFS_CTX=...
# Relative paths in deploy/.env are relative to deploy/, as compose resolves them. Use ENGINE=docker on a
# host without Podman.
ENGINE ?= podman
ENV_FILE ?= deploy/.env
IMAGE ?= aiida-tasks-dev:latest
AIIDA_TASKS_IMAGE_DIGEST ?=

envval = $(shell sed -n 's/^$(1)=//p' $(ENV_FILE) 2>/dev/null | tail -n 1)
srcctx = $(if $(call envval,$(1)),$(if $(filter /%,$(call envval,$(1)))$(findstring ://,$(call envval,$(1))),$(call envval,$(1)),$(CURDIR)/deploy/$(call envval,$(1))),)

FEFF_CTX ?= $(call srcctx,FEFF_SRC)
MLIP_CTX ?= $(call srcctx,MLIP_SRC)
MDEXAFS_CTX ?= $(call srcctx,MDEXAFS_SRC)
RUNTIME_IMAGE ?= $(or $(call envval,AIIDA_TASKS_RUNTIME_IMAGE),aiida-tasks-runtime:latest)
AIIDA_UID ?= $(or $(call envval,AIIDA_UID),1000)
AIIDA_GID ?= $(or $(call envval,AIIDA_GID),1000)
JANUS_IMAGE ?= aiida-tasks-janus:latest

.PHONY: build test openapi runtime-image janus-image check-ctx

check-ctx:
	@test -n "$(FEFF_CTX)" -a -n "$(MLIP_CTX)" -a -n "$(MDEXAFS_CTX)" || { echo "set FEFF_SRC, MLIP_SRC and MDEXAFS_SRC in $(ENV_FILE), or pass FEFF_CTX, MLIP_CTX and MDEXAFS_CTX" >&2; exit 1; }

# The compose stack's images. Compose cannot use the build contexts without buildx under Podman, so build with the engine.
runtime-image: check-ctx
	$(ENGINE) build --build-context feff=$(FEFF_CTX) --build-context mlip=$(MLIP_CTX) \
		--build-context mdexafs=$(MDEXAFS_CTX) \
		--build-arg AIIDA_UID=$(AIIDA_UID) --build-arg AIIDA_GID=$(AIIDA_GID) \
		-f deploy/Dockerfile.service -t $(RUNTIME_IMAGE) .

janus-image:
	$(ENGINE) build -t $(JANUS_IMAGE) deploy/janus

build: check-ctx
	$(ENGINE) build --build-context feff=$(FEFF_CTX) --build-context mlip=$(MLIP_CTX) \
		--build-context mdexafs=$(MDEXAFS_CTX) \
		-f deploy/Dockerfile -t $(IMAGE) .

test:
	$(ENGINE) run --rm -v $(CURDIR):/app -e AIIDA_TASKS_IMAGE_DIGEST=$(AIIDA_TASKS_IMAGE_DIGEST) \
		$(IMAGE) pytest -q

openapi:
	$(ENGINE) run --rm -v $(CURDIR):/app $(IMAGE) aiida-tasks openapi --output docs/openapi.json
