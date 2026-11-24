from fire.core import json

from src.model.datasets import RagDataset
from src.model.students import StudentSearchResults
from src.utils import FileManager


class Evaluate:
    def evaluate(
        self, student_search_results_path: str, dataset_path: str
    ) -> None:
        if not FileManager.check_file(
            student_search_results_path
        ) or not FileManager.check_file(dataset_path):
            print("Failed to evaluate")
        with open(student_search_results_path) as file:
            loaded_student = StudentSearchResults.model_validate(
                json.load(file)
            )
        with open(dataset_path) as file:
            loaded_dataset = StudentSearchResults.model_validate(
                json.load(file)
            )
        # Comparing the two index of two question of both file.
        for student, dataset in zip(
            loaded_student.search_results, loaded_dataset.search_results
        ):
            print("-" * 79)
            print(student.question_id)
            print("-" * 79)
            print(dataset.question_id)
            print("-" * 79)
