CONFIG = configs/config.yaml

run:
	python run.py --config $(CONFIG)

dry-run:
	python run.py --config $(CONFIG) --dry-run

clean:
	rm -rf artifacts/run_* logs/*.log

.PHONY: run dry-run clean
