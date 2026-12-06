.PHONY: install lint format typecheck test check

install:
	python -m pip install -e ".[dev]"

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
	ruff check --fix .

typecheck:
	mypy

test:
	pytest --cov=agent_loop --cov-report=term-missing

check: lint typecheck test
