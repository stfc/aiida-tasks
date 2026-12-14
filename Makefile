# Build and test targets. Image names and the UID/GID come from deploy/.env (the same file compose reads),
# or from the command line. Use ENGINE=docker on a host without Podman.
ENGINE ?= podman
ENV_FILE ?= deploy/.env
IMAGE ?= aiida-tasks-dev:latest
AIIDA_TASKS_IMAGE_DIGEST ?=

envval = $(shell sed -n 's/^$(1)=//p' $(ENV_FILE) 2>/dev/null | tail -n 1)

RUNTIME_IMAGE ?= $(or $(call envval,AIIDA_TASKS_RUNTIME_IMAGE),aiida-tasks-runtime:latest)
AIIDA_UID ?= $(or $(call envval,AIIDA_UID),1000)
AIIDA_GID ?= $(or $(call envval,AIIDA_GID),1000)
JANUS_IMAGE ?= aiida-tasks-janus:latest

.PHONY: build test openapi viewers runtime-image janus-image

VIEWER_ASSETS := src/aiida_tasks/transports/plot_viewer.html \
	src/aiida_tasks/transports/structure_viewer.html

$(VIEWER_ASSETS):
	$(MAKE) viewers

# The compose stack's images. Compose cannot use build contexts without buildx under Podman, so build with the engine.
runtime-image:
	$(ENGINE) build --build-arg AIIDA_UID=$(AIIDA_UID) --build-arg AIIDA_GID=$(AIIDA_GID) \
		-f deploy/Dockerfile.service -t $(RUNTIME_IMAGE) .

janus-image:
	$(ENGINE) build -t $(JANUS_IMAGE) deploy/janus

build:
	$(ENGINE) build -f deploy/Dockerfile -t $(IMAGE) .

test: $(VIEWER_ASSETS)
	$(ENGINE) run --rm -v $(CURDIR):/app -e AIIDA_TASKS_IMAGE_DIGEST=$(AIIDA_TASKS_IMAGE_DIGEST) \
		$(IMAGE) pytest -q

openapi:
	$(ENGINE) run --rm -v $(CURDIR):/app $(IMAGE) aiida-tasks openapi --output docs/openapi.json

viewers:
	./viewers/build.sh plot lean
	cp viewers/dist/plot.lean.html src/aiida_tasks/transports/plot_viewer.html
	./viewers/build.sh structure-trajectory lean
	cp viewers/dist/structure-trajectory.lean.html src/aiida_tasks/transports/structure_viewer.html
