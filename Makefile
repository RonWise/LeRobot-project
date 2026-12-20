.DEFAULT_GOAL := help
PYTHON ?= python3
COMPOSE = docker compose $(if $(wildcard .env),--env-file .env) -f docker/compose.yml $(if $(wildcard docker/compose.links.yaml),-f docker/compose.links.yaml)
export HOST_UID := $(shell id -u)
export HOST_GID := $(shell id -g)
export XAUTHORITY := $(or $(XAUTHORITY),$(wildcard $(HOME)/.Xauthority),/dev/null)
SIM = docker exec -w /app lerobot-project-simulation python -u
LEARN = docker exec $(if $(LEARN_STDIN),-i )-w /app lerobot-project-learning /opt/lerobot-v044/bin/python -u
LAB = PYTHONPATH=. HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYNPUT_BACKEND=dummy OPENBLAS_NUM_THREADS=1 SO101_VIDEO_ENCODER=cpu .venv/bin/python -Bu
SCRIPT_DIR := openreal2sim/simulation/maniskill/scripts
PLANNER := $(SCRIPT_DIR)/run_rc5_unified.py
VIEWER := $(SCRIPT_DIR)/rc5_replay_rl4vla_npz_viewer.py
LEARNING := openreal2sim.learning.so101
SETTINGS ?= configs/inference.yaml
setting = $(shell $(PYTHON) -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))[sys.argv[2]])' "$(SETTINGS)" "$(1)")
MODEL ?= $(call setting,model)
K ?= $(call setting,action_steps)
KEY ?= $(call setting,key)
MAX_STEPS ?= $(call setting,max_steps)
CHECKPOINT ?= $(shell $(PYTHON) -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["models"][sys.argv[2]])' "$(SETTINGS)" "$(MODEL)")
CONTRACT = $(CHECKPOINT)/so101_policy_contract.json
SCENE = --config_path "$(or $(CONFIG),$(call setting,config_path))" --key "$(KEY)"
SESSION ?= outputs/lab/day02_lelab
SPEC = configs/train/$(MODEL).yaml
ifneq ($(filter inference sr train check vla vla-preview dagger,$(MAKECMDGOALS)),)
ifeq ($(wildcard $(SPEC)),)
$(error Unknown MODEL. Choose S_dense500_90k, R_planner_30k or SR_dense500_90k_planner)
endif
endif
MANIFEST ?= configs/collections/$(notdir $(CONFIG))
NUM_ENVS ?= 4
WORKERS ?= 4

.PHONY: help link build up down ps inference sr sr-policy check train planner planner-headless collect
.PHONY: robot-setup preflight calibrate-scene pick-preview pick collect-real collect-export vla dagger
help:
	@echo 'SO-101 · S_dense500_90k | R_planner_30k | SR_dense500_90k_planner'
	@echo 'make link SOURCE=/path/to/inputs | build | up | ps | down'
	@echo 'make inference MODEL=... CONFIG=configs/scenes/s569_demo.yaml K=40'
	@echo 'make sr | planner | planner-headless | collect | check | train'
	@echo 'make robot-setup | preflight | calibrate-scene | pick-preview | pick'
	@echo 'make collect-real | collect-export | vla | dagger   (docs/instr.md)'
link:
	@test -n "$(SOURCE)" || { echo "Specify SOURCE=/path/to/inputs"; exit 1; }
	$(PYTHON) -B tools/link_local.py "$(SOURCE)"
build:
	$(COMPOSE) build
up:
	@mkdir -p outputs
	$(COMPOSE) up -d --wait
down:
	$(COMPOSE) down
ps:
	$(COMPOSE) ps

planner planner-headless collect: CONFIG ?= configs/scenes/s569.yaml
planner planner-headless:
	$(SIM) $(PLANNER) $(SCENE) --gripper-response lelab --planning_timeout 120 $(if $(filter planner-headless,$@),--headless) $(ARGS)
collect:
	$(SIM) $(PLANNER) $(SCENE) --run_mode collection --headless --gripper-response lelab \
		--collection_manifest "$(MANIFEST)" --num_envs $(NUM_ENVS) --planning_workers $(WORKERS) --planning_timeout 120 $(ARGS)

# Native policy server and viewer share a Unix socket on the project volume.
INFERENCE_VIEWER = $(SIM) $(VIEWER) $(SCENE) --policy_socket "$$sock" --autoplay \
	--action_steps $(K) $(foreach arg,action_chunk_mode seed policy_seed,--$(arg) $(call setting,$(arg))) --max_steps $(MAX_STEPS) $(ARGS)

ifneq ($(strip $(SR_POLICY_SOCKET)),)
inference:
	@set -eu; sock="$(SR_POLICY_SOCKET)"; test -S "$$sock" || { echo "Missing SR policy socket: $$sock"; exit 1; }; \
	$(INFERENCE_VIEWER)
else
inference:
	@set -eu; mkdir -p outputs; sock="outputs/policy_$$$$.sock"; \
	$(LEARN) -m $(LEARNING).policy_server --socket "$$sock" --checkpoint "$(CHECKPOINT)" \
		--policy-contract "$(CONTRACT)" --once $(SERVER_ARGS) & server=$$!; \
	trap 'if test -S "$$sock"; then $(LEARN) -c "from multiprocessing.connection import Client; from $(LEARNING).live_policy import POLICY_AUTHKEY; import sys; Client(sys.argv[1],family=\"AF_UNIX\",authkey=POLICY_AUTHKEY).close()" "$$sock" 2>/dev/null || true; fi' EXIT; \
	for i in $$(seq 1 1200); do test ! -S "$$sock" || break; kill -0 $$server 2>/dev/null || { wait $$server; exit 1; }; sleep 0.2; done; \
	test -S "$$sock" || { echo "Policy startup timed out"; exit 1; }; \
	$(INFERENCE_VIEWER); \
	$(if $(filter --dry_run --help -h,$(ARGS)),:,wait $$server)
endif

# Owned by sr.py. Keep stdin open until the last batch or an interrupted run.
.PHONY: sr-policy
sr-policy: LEARN_STDIN := 1
sr-policy:
	@test -n "$(SR_POLICY_SOCKET)" && exec $(LEARN) -m tools.so101_lab.sr_policy \
		--socket "$(SR_POLICY_SOCKET)" --checkpoint "$(CHECKPOINT)" --policy-contract "$(CONTRACT)" $(SERVER_ARGS)


sr:
	$(PYTHON) -Bu -m tools.so101_lab.sr --checkpoint "$(CHECKPOINT)" --scene "$(or $(CONFIG),configs/scenes/s569.yaml)" --settings "$(SETTINGS)" --max_steps $(MAX_STEPS) --action_steps $(K) $(if $(SR_BATCH_SIZE),--batch-size $(SR_BATCH_SIZE)) $(ARGS)

# Map the frozen validation placements to the completion order of this export.
ifeq ($(MODEL),S_dense500_90k)
RESOLVED = outputs/training_inputs/$(MODEL)/train.yaml
endif
check train:
	$(if $(RESOLVED),$(LEARN) -B -m tools.so101_lab.prepare_dense "$(SPEC)" "$(RESOLVED)")
	$(LEARN) -m $(LEARNING).training.run --spec "$(or $(RESOLVED),$(SPEC))" $(if $(filter check,$@),--preflight) $(ARGS)

robot-setup:
	bash docker/setup_robot.sh
preflight:
	$(LAB) -m $(LEARNING).lab_deployment.cli verify
	$(LAB) -m $(LEARNING).lab_deployment.cli preflight --session "$(SESSION)"
calibrate-scene:
	$(LAB) -m tools.so101_lab.day3_scene --session "$(SESSION)" $(ARGS)
pick pick-preview:
	$(LAB) -m tools.so101_lab.pick $(if $(filter pick,$@),--live,--preview) --session "$(SESSION)" $(ARGS)
collect-real collect-export:
	$(LAB) -m tools.so101_lab.collect $(if $(filter collect-real,$@),live,export) --session "$(SESSION)" $(ARGS)
.PHONY: vla-preview
vla vla-preview dagger:
	$(LAB) -m tools.so101_lab.vla $(if $(filter vla-preview,$@),--preview,--live) --session "$(SESSION)" --model "$(MODEL)" \
		--action_steps "$(K)" --settings "$(SETTINGS)" $(if $(filter dagger,$@),--offer-correction --series) $(ARGS)
