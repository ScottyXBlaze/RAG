UV			= uv
DIR			= src

C_RESET		= \033[0m
C_GREEN		= \033[032m
C_BLUE		= \033[034m
C_MAGENTA	= \033[035m

CACHE		= $(shell find . -name ".mypy_cache" -o -name "__pycache__")

install:
	@$(UV) sync

run:
	@$(UV) run python3 -m $(DIR)

run_bonus:
	@$(UV) run python3 -m $(DIR) --bonus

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
