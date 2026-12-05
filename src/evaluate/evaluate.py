"""Package containing the evaluate part of this project."""

import json

from pydantic import ValidationError

from ..model import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)
from ..utils import FileManager, print_warning


class Evaluate:
    """
    Basic evaluation test for the RAG.

    This uses the same or almost the algorithm as the moulinette. With the
    iou who decide how much of the source is correct.
    """

    RECALL_VALUE = (1, 2, 5, 10)

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
        iou_threshold: float = 0.05,
    ) -> None:
        """
        Evaluate (compare) two sources and see how much the answer is right.

        Args:
            student_search_results_path (str): The path to the student search.
            dataset_path (str): The path to the requested search.
            iou_threshold (float = 0.05): For how much the sources match.
        """
        if not 0 <= iou_threshold <= 1:
            print_warning(
                f"IoU threshold must be between 0 and 1, got {iou_threshold}.",
                type="error",
            )
            return

        if not FileManager.check_file(
            student_search_results_path
        ) or not FileManager.check_file(dataset_path):
            return

        try:
            with open(student_search_results_path) as file:
                loaded_student = StudentSearchResults.model_validate(
                    json.load(file)
                )
        except OSError as e:
            print_warning(f"Cannot load {e.filename}")
            return
        except json.JSONDecodeError as e:
            print_warning(f"invalid json file in {e}")
            return
        except ValidationError as e:
            print_warning(f"Invalid structure {e}")
            return

        try:
            with open(dataset_path) as file:
                loaded_dataset = RagDataset.model_validate(json.load(file))
        except OSError as e:
            print_warning(f"Cannot load {e.filename}")
            return
        except json.JSONDecodeError as e:
            print_warning(f"invalid json file in {e}")
            return
        except ValidationError as e:
            print_warning(f"Invalid structure {e}")
            return

        k = loaded_student.k
        if k < 1:
            print_warning(
                f"Cannot evaluate Recall@{k}; k must be a positive integer.",
                type="error",
            )
            return

        print("-" * 79)
        print(f"Checking for :\n{dataset_path}\n{student_search_results_path}")
        print("-" * 79)
        results_by_question_id = {
            result.question_id: result
            for result in loaded_student.search_results
        }
        available_k_values = tuple(
            recall_k for recall_k in self.RECALL_VALUE if recall_k <= k
        )
        total_recall = {recall_k: 0.0 for recall_k in available_k_values}
        evaluated_questions = 0
        for dataset in loaded_dataset.rag_questions:
            if not isinstance(dataset, AnsweredQuestion):
                continue

            if not dataset.sources:
                continue

            student = results_by_question_id.get(dataset.question_id)
            retrieved_sources = student.retrieved_sources if student else []
            for recall_k in available_k_values:
                relevant_sources_found = sum(
                    self.compare_two_sources(
                        retrieved_sources, [source], recall_k, iou_threshold
                    )
                    for source in dataset.sources
                )
                total_recall[recall_k] += relevant_sources_found / len(
                    dataset.sources
                )
            evaluated_questions += 1

        if not evaluated_questions:
            print_warning(
                "The ground-truth dataset contains no answered questions "
                "with sources; Recall@k cannot be calculated.",
                type="error",
            )
            return

        for recall_k in self.RECALL_VALUE:
            if recall_k > k:
                print(
                    f"Recall@{recall_k}: unavailable "
                    f"(student results saved with k={k})"
                )
                continue
            recall = total_recall[recall_k] / evaluated_questions
            print(
                f"Recall@{recall_k}: {recall:.4f} "
                f"({evaluated_questions} answered questions)"
            )

    def compare_two_sources(
        self,
        retrieved_sources: list[MinimalSource],
        relevant_sources: list[MinimalSource],
        k: int = 1,
        iou_threshold: float = 0.05,
    ) -> bool:
        """
        Compare two sources based on the iou threshold.

        Args:
            retrieved_sources (list[MinimalSource]): The retrieved sources
                by the student.
            relevant_sources (list[MinimalSource]): The relevant sources
                to check.
            k (int = 1): The number of sources checked in the retrieved
                sources.
            iou_threshold (float = 0.05): For how much the sources match.
        Returns:
            bool: True is the sources matches.
        """
        for retrieved in retrieved_sources[:k]:
            for relevant in relevant_sources:
                if retrieved.file_path != relevant.file_path:
                    continue
                intersection = min(
                    retrieved.last_character_index,
                    relevant.last_character_index,
                ) - max(
                    retrieved.first_character_index,
                    relevant.first_character_index,
                )
                if intersection <= 0:
                    continue
                union = max(
                    retrieved.last_character_index,
                    relevant.last_character_index,
                ) - min(
                    retrieved.first_character_index,
                    relevant.first_character_index,
                )
                if union > 0 and intersection / union >= iou_threshold:
                    return True
        return False
