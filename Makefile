.PHONY: test lint typecheck format

test:
	PYTHONPATH=src python3 -m unittest discover -s tests -v

lint:
	ruff check .

typecheck:
	mypy src

format:
	ruff format .

