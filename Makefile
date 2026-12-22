PYTHON ?= python
BUNDLE ?= artifacts/service

.PHONY: install test lint compare bundle serve docker-build docker-up

install:
	$(PYTHON) -m pip install -r requirements.txt -r requirements-dev.txt

test:
	$(PYTHON) -m pytest -q

lint:
	ruff check service tests

compare:
	$(PYTHON) run.py --source demo --epochs 3

bundle:
	$(PYTHON) -m service.build --source demo --output $(BUNDLE)

serve: bundle
	RECSYS_BUNDLE_DIR=$(BUNDLE) $(PYTHON) -m service

docker-build:
	docker build -t wpp-recommender-lab .

docker-up:
	docker compose up --build
