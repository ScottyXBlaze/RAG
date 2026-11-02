import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

import os
from pathlib import Path
from src.model import question
from src.model.results import MinimalAnswer, MinimalSearchResults
from src.utils import print_warning
from ..search import Search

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
        response_ids = self.model.generate(**inputs, max_new_tokens=16384)[0][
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
        self.search = Search()
        results: list[MinimalAnswer] = []
        with open(student_search_results_path, "r", encoding="utf-8") as f:
            student_search_results = json.load(f)
            search_results = StudentSearchResults.model_validate(
                student_search_results
            )
        for search_result in tqdm.tqdm(
            search_results.search_results,
            total=len(search_results.search_results),
        ):
            answer = self.answer(
                search_result.question,
                sources=self.search.search_query(search_result.question),
            )
            result = MinimalAnswer(
                answer=answer,
                question=search_result.question,
                question_id=search_result.question_id,
                retrieved_sources=self.search.search_query(
                    search_result.question
                ),
            )
            results.append(result)
        os.makedirs(save_directory, exist_ok=True)
        with open(
            Path(save_directory, Path(student_search_results_path).name),
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                StudentSearchResultsAndAnswer(
                    k=search_results.k, search_results=results
                ).model_dump(),
                f,
                indent=4,
            )

    def answer(self, query: str, sources: list[MinimalSource]) -> str:
        """
        Generate an answer for a given query and sources.

        Args:
            query (str): The query to generate an answer for.
            sources (list[MinimalSource]): The sources to use for
                generating the answer.
        """
        loaded_sources = []
        for source in sources:
            try:
                with open(source.file_path, "r", encoding="utf-8") as f:
                    document = f.read()
                    loaded_sources.append(
                        document[
                            source.first_character_index : source.last_character_index
                        ]
                    )
            except Exception as e:
                print_warning(f"Failed to load source {source.file_path}: {e}")
                sys.exit(1)
        sources_text = "\n".join(loaded_sources)
        prompt = f"""You are a direct, concise assistant.\
Answer in one short sentence without filler.

Sources:
{sources_text}
Question: {query}
"""
        return self.generate_response(prompt)
