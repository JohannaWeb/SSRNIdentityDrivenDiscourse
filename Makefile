.PHONY: corpus train analyze setup clean

# ── Corpus ──────────────────────────────────────────────────────────────────
corpus:
	python fetch_corpus.py

corpus-count:
	@wc -l corpus.jsonl

corpus-clean:
	rm -f corpus.jsonl

# ── Training ─────────────────────────────────────────────────────────────────
train:
	python train.py

train-resume:
	python train.py --resume

# ── Inference ────────────────────────────────────────────────────────────────
analyze-url:
	@test -n "$(URL)" || (echo "Usage: make analyze-url URL=https://reddit.com/..." && exit 1)
	python main.py --url "$(URL)"

analyze-query:
	@test -n "$(Q)" || (echo "Usage: make analyze-query Q='search terms'" && exit 1)
	python main.py --query "$(Q)"

analyze-weighted:
	@test -n "$(URL)" || (echo "Usage: make analyze-weighted URL=... WEIGHTS=path/to/model.pt" && exit 1)
	python main.py --url "$(URL)" --weights "$(WEIGHTS)"

# ── Setup ────────────────────────────────────────────────────────────────────
setup:
	python -m venv venv
	venv/bin/pip install -r requirements.txt

verify:
	python verify_setup.py

# ── Misc ─────────────────────────────────────────────────────────────────────
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; true
	find . -name "*.pyc" -delete
