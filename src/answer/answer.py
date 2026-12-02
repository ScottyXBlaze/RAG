import json
from fnmatch import fnmatch
from pathlib import Path
from typing import Iterator
import sys

from huggingface_hub import HfApi, hf_hub_download
from llama_cpp import Llama
import tqdm

from ..indexer import Loader
from src.model.results import MinimalAnswer
from src.model.source import MinimalSource
from src.model.students import (
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from src.utils import FileManager, print_warning


class Answer:
    def __init__(self, model: str = "Qwen/Qwen3-0.6B-GGUF") -> None:
        gguf_files = [
            filename
            for filename in HfApi().list_repo_files(repo_id=model)
            if fnmatch(filename, "*.gguf")
        ]
        if not gguf_files:
            raise ValueError(f"No GGUF model file found in '{model}'.")
        if len(gguf_files) > 1:
            raise ValueError(
                f"Multiple GGUF model files found in '{model}': {gguf_files}"
            )

        model_path = hf_hub_download(
            repo_id=model,
            filename=gguf_files[0],
        )
        self.llm = Llama(
            model_path=model_path,
            verbose=False,
            n_ctx=8192,
            n_gpu_layers=-1,
        )

    def answer_query(
        self,
        prompt: str,
        sources: list[MinimalSource] | None = None,
    ) -> str:

        if sources:
            source_text = "".join(
                f"\n[Source {i + 1}]\n{source.content}\n"
                for i, source in enumerate(Loader.load_sources(sources))
            )

            base_prompt = f"""Answer the question using the provided sources.
Be as short and direct as possible.

If the answer cannot be found in the sources,
say that you don't have enough information.

Sources:
{source_text}

Question:
{prompt}

Answer:"""

        else:
            base_prompt = f"""Don't use think mode.
Be as short and direct as possible.

Question:
{prompt}

Answer:"""
        instruction = (
            "Answer the questions only based on the sources. /no_think"
        )
        response = self.llm.create_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": instruction,
                },
                {
                    "role": "user",
                    "content": base_prompt,
                },
            ]
        )
        return (
            str(response["choices"][0]["message"]["content"])
            .split("</think>", 1)[1]
            .strip()
            if not isinstance(response, Iterator)
            else ""
        )

    # answer_dataset –student_search_results_path <path> –save_directory <dir>
    def answer_datasets(
        self,
        student_search_results_path: str,
        save_directory: str,
    ) -> None:
        # Load the student result path.
        # Loop through the result and ask the llm to answer it.
        # Save the answer in the directory.
        results: list[MinimalAnswer] = []
        save_file = Path(
            save_directory, Path(student_search_results_path).name
        )
        print("-" * 79)
        print(f"Loading '{student_search_results_path}'...")
        try:
            with open(student_search_results_path, "r") as file:
                student_search_results = json.load(file)
                search_results = StudentSearchResults.model_validate(
                    student_search_results
                )
        except (OSError, json.JSONDecodeError) as e:
            print_warning(
                f"Cannot load file {student_search_results_path}",
                str(e),
                type="error",
            )
            sys.exit(1)
        FileManager.create_directory(save_directory)
        print(
            f"Answering {len(search_results.search_results)} loaded query..."
        )
        with tqdm.tqdm(
            search_results.search_results,
            total=len(search_results.search_results),
            desc="Answering questions",
            unit="questions",
            leave=False,
        ) as questions:
            for search_result in questions:
                answer = self.answer_query(
                    search_result.question, search_result.retrieved_sources
                )
                results.append(
                    MinimalAnswer(
                        answer=answer,
                        question=search_result.question,
                        question_id=search_result.question_id,
                        retrieved_sources=search_result.retrieved_sources,
                    )
                )
                temporary_save_file = save_file.with_name(
                    f"{save_file.name}.tmp"
                )
                try:
                    with open(temporary_save_file, "w") as file:
                        file.write(
                            StudentSearchResultsAndAnswer(
                                search_results=results, k=search_results.k
                            ).model_dump_json(indent=4)
                        )
                except (OSError, json.JSONDecodeError) as e:
                    print_warning(
                        f"Cannot load file {student_search_results_path}",
                        str(e),
                        type="error",
                    )
                    sys.exit(1)
                temporary_save_file.replace(save_file)
        print("Answering Done.")
