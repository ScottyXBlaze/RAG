from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils import print_warning
import tqdm

import sys
from ..model import (
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    MinimalSource,
)
import json


class Answer:
    def __init__(self, model_name: str = "Qwen/Qwen3-0.6B") -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)

    def generate_response(self, user_input: str) -> str:
        messages = [{"role": "user", "content": user_input}]

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        inputs = self.tokenizer(text, return_tensors="pt")
        response_ids = self.model.generate(**inputs, max_new_tokens=32768)[0][
            len(inputs.input_ids[0]) :
        ].tolist()
        response = self.tokenizer.decode(
            response_ids, skip_special_tokens=True
        )

        if isinstance(response, str):
            return response
        else:
            return response[0]

    def answer_dataset(
        self, student_search_results_path: str, save_directory: str
    ) -> None:
        """
        Generate answers for a given dataset of student search results.

        Args:
            student_search_results_path (str): The path to the dataset
                of student search results (Json format).
            save_directory (str): The directory to save the answers.
        """
        with open(student_search_results_path, "r", encoding="utf-8") as f:
            student_search_results = json.load(f)
            search_results = StudentSearchResults.model_validate(
                student_search_results
            )
        for search_result in search_results.search_results:
            self.answer()

    def answer(self, query: str, sources: list[MinimalSource]) -> str:
        """
        Generate an answer for a given query and sources.

        Args:
            query (str): The query to generate an answer for.
            sources (list[MinimalSource]): The sources to use for generating the answer.
        """
        print("Loading sources...")
        loaded_sources = []
        for source in (sources):
            try:
                with open(source.file_path, "r", encoding="utf-8") as f:
                    loaded_sources.append(
                        f.read()[
                            source.first_character_index : source.last_character_index
                        ]
                    )
            except Exception as e:
                print_warning(
                    f"Failed to load source {source.file_path}: {e}"
                )
                sys.exit(1)
        sources_text = "\n".join(loaded_sources)
        prompt = f"""Answer the following question only based on the provided sources."

Sources:
{sources_text}
Question: {query}
"""
        print("Generating answer...")
        return self.generate_response(prompt)
