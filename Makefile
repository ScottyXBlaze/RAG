UV			= uv
DIR			= src

CACHE		= $(shell find . -name ".mypy_cache" -o -name "__pycache__")

export HF_HOME=/home/${USER}/goinfre/.cache/huggingface
export UV_CACHE_DIR=/home/${USER}/goinfre/.uv_cache

install:
	@$(UV) sync

run:
	@$(UV) run python3 -m $(DIR) index --max_chunk_size 2000

debug:
	@$(UV) run python3 -m pdb -m $(DIR)

clean:
	@rm -rf $(CACHE)

lint:
	@$(UV) run flake8 $(DIR)
	@$(UV) run mypy $(DIR) --warn-return-any --warn-unused-ignores \
		--ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	@$(UV) run flake8 $(DIR)
	@$(UV) run mypy $(DIR) --strict
