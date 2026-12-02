SHELL := /bin/bash
PATH := $(HOME)/.local/bin:$(PATH)
PORT ?= 8000
IMAGE ?= mlops-labs-api

SRC := business api cli

.PHONY: install format format-check lint typecheck test run-api docker-build docker-run refactor all


install:
	@if ! command -v uv &> /dev/null; then \
		curl -LsSf https://astral.sh/uv/install.sh | sh; \
	fi
	uv sync --locked

# Formats the code (locally)
format:
	uv run ruff format $(SRC) tests


format-check:
	uv run ruff format --check --diff $(SRC) tests

lint:
	uv run ruff check $(SRC) tests

typecheck:
	uv run ty check $(SRC)

test:
	uv run python -m pytest tests -vv --cov=business --cov=api --cov=cli \
		--cov-report=term-missing --cov-fail-under=90

run-api:
	uv run uvicorn api.api:app --reload --port $(PORT)

docker-build:
	docker build -t $(IMAGE) .

docker-run:
	docker run --rm -p $(PORT):8000 $(IMAGE)

refactor: format lint

all: install format-check lint typecheck test
