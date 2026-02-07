SHELL := /usr/bin/env bash

DATASET_ROOT ?= ./data/dataset
CONTROL_PORT ?= 9100
INPUT_PORT ?= 9101
STREAM_KIND ?= srt
STREAM_PORT ?= 10020
FFMPEG_BIN ?= /usr/local/bin/ffmpeg
PYTHON ?= ai-venv/bin/python
PYTHONPATH ?= .
TRAIN_HZ ?= 10
STACK ?= 4
EPISODES ?= 10
BATCH ?= 32
EPOCHS ?= 20
IMAGE_SIZE ?= 224
MOUSE_HOST ?= 192.168.2.100
MOUSE_PORT ?= 9300
RATE_HZ ?= 60
MODEL_PATH ?= ./model/first/checkpoints/latest.pt
FRAMES_DIR ?= ./data/dataset/frames/000001
WAIT_FOR_FILE ?= ./data/eval/armed_f9
HOTKEY_PORT ?= 9400
EVAL_DIR ?= ./data/eval

.PHONY: run build_dataset check_dataset train build check policy_run

run:
	DATASET_ROOT="$(DATASET_ROOT)" \
	CONTROL_PORT="$(CONTROL_PORT)" \
	STREAM_KIND="$(STREAM_KIND)" \
	STREAM_PORT="$(STREAM_PORT)" \
	FFMPEG_BIN="$(FFMPEG_BIN)" \
	"$(PYTHON)" -m ingest.control_server \
	  --dataset "$(DATASET_ROOT)" \
	  --control-port "$(CONTROL_PORT)" \
	  --input-port "$(INPUT_PORT)" \
	  --stream-kind "$(STREAM_KIND)" \
	  --stream-port "$(STREAM_PORT)" \
	  --ffmpeg "$(FFMPEG_BIN)"

build_dataset: build

build:
	PYTHONPATH="$(PYTHONPATH)" "$(PYTHON)" build_dataset.py \
	  --dataset_root "$(DATASET_ROOT)" \
	  --train_hz "$(TRAIN_HZ)" \
	  --stack "$(STACK)"

check_dataset: check

check:
	PYTHONPATH="$(PYTHONPATH)" "$(PYTHON)" check_dataset.py \
	  --dataset_root "$(DATASET_ROOT)" \
	  --episodes "$(EPISODES)"

train:
	PYTHONPATH="$(PYTHONPATH)" "$(PYTHON)" train_bc.py \
	  --dataset_root "$(DATASET_ROOT)" \
	  --epochs "$(EPOCHS)" \
	  --batch "$(BATCH)" \
	  --image_size "$(IMAGE_SIZE)"

policy_run:
	PYTHONPATH="$(PYTHONPATH)" "$(PYTHON)" -m src.runner.policy_runner \
	  --host "$(MOUSE_HOST)" \
	  --port "$(MOUSE_PORT)" \
	  --rate_hz "$(RATE_HZ)" \
	  --model_path "$(MODEL_PATH)" \
	  --frames_dir "$(FRAMES_DIR)" \
	  --log "$(EVAL_DIR)/actions.jsonl" \
	  --wait_for_file "$(WAIT_FOR_FILE)" \
	  --hotkey_port "$(HOTKEY_PORT)"
