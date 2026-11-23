from typing import Iterator

from llama_cpp import Llama


class Answer:
    def __init__(self, model: str = "Qwen/Qwen3-0.6B-GGUF") -> None:
        self.llm = Llama.from_pretrained(
            repo_id=model,
            filename="*.gguf",
            verbose=False,
            n_ctx=8192,
            n_gpu_layers=-1,
        )

    def answer_query(
        self,
        prompt: str,
        sources: list[str] | None = None,
    ) -> str:

        if sources:
            source_text = "\n\n".join(
                f"[Source {i + 1}]\n{source}"
                for i, source in enumerate(sources)
            )

            base_prompt = f"""You are a helpful RAG assistant.
Answer the question using the provided sources.

If the answer cannot be found in the sources,
say that you don't have enough information.

Sources:
{source_text}

Question:
{prompt}

Answer:"""

        else:
            base_prompt = f"""Don't use think mode.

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
            response["choices"][0]["message"]["content"]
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
