UV			= uv
DIR			= src

CACHE		= $(shell find . -name ".mypy_cache" -o -name "__pycache__")

export HF_HOME=/home/${USER}/goinfre/.cache/huggingface
export UV_CACHE_DIR=/home/${USER}/goinfre/.uv_cache


install:
	@$(UV) sync

run:
	@$(UV) run python3 -m $(DIR)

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

# Extra rules to run the program

index:
	uv run -m $(DIR) index

search:
	# Unanswered question
	uv run -m $(DIR) search_dataset \
		--dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
		--k 10 \
		--save_directory data/output/search_results/UnansweredQuestions
	@echo "-------------------------------------------------------------"
	uv run -m $(DIR) search_dataset \
		--dataset_path data/datasets/UnansweredQuestions/dataset_code_public.json \
		--k 10 \
		--save_directory data/output/search_results/UnansweredQuestions
	@echo "-------------------------------------------------------------"

	# Answered question
	uv run -m $(DIR) search_dataset \
		--dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json \
		--k 10 \
		--save_directory data/output/search_results/AnsweredQuestions
	@echo "-------------------------------------------------------------"
	uv run -m $(DIR) search_dataset \
		--dataset_path data/datasets/AnsweredQuestions/dataset_code_public.json \
		--k 10 \
		--save_directory data/output/search_results/AnsweredQuestions
	@echo "-------------------------------------------------------------"

search_hybrid:
	uv run -m $(DIR) search_dataset \
		--dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
		--k 10 \
		--save_directory data/output/search_results/UnansweredQuestions \
		--hybrid
	@echo "-------------------------------------------------------------"
	uv run -m $(DIR) search_dataset \
		--dataset_path data/datasets/UnansweredQuestions/dataset_code_public.json \
		--k 10 \
		--save_directory data/output/search_results/UnansweredQuestions \
		--hybrid
	@echo "-------------------------------------------------------------"

	# Answered question
	uv run -m $(DIR) search_dataset \
		--dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json \
		--k 10 \
		--save_directory data/output/search_results/AnsweredQuestions \
		--hybrid
	@echo "-------------------------------------------------------------"
	uv run -m $(DIR) search_dataset \
		--dataset_path data/datasets/AnsweredQuestions/dataset_code_public.json \
		--k 10 \
		--save_directory data/output/search_results/AnsweredQuestions \
		--hybrid
	@echo "-------------------------------------------------------------"


evaluate:
	@uv run -m $(DIR) evaluate \
		--student_search_results_path data/output/search_results/AnsweredQuestions/dataset_docs_public.json \
		--dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
	@echo "-------------------------------------------------------------"
	@uv run -m $(DIR) evaluate \
		--student_search_results_path data/output/search_results/AnsweredQuestions/dataset_code_public.json \
		--dataset_path data/datasets/AnsweredQuestions/dataset_code_public.json
