from typing import Iterator

from llama_cpp import Llama


class Answer:
    def __init__(self, model: str) -> None:
        self.llm = Llama.from_pretrained(
            repo_id="bartowski/Qwen_Qwen3-0.6B-GGUF",
            filename="*bf16.gguf",
            verbose=False,
            n_ctx=32000,
        )

    def answer_query(self, prompt: str, sources: list[str] = []) -> str:
        if not sources:
            base_prompt: str = (
                f"Q: {prompt}\nFinish the answer with a new line charactere.\nA: "
            )
        else:
            source = "\n------------------".join(f"{a}" for a in sources)
            base_prompt = f"""Q: {prompt}

Sources:
{source}


Finish the answer with a new line charactere.

Answer: """
        output = self.llm(
            base_prompt,
            max_tokens=32000,
            stop=["\n"],
            echo=True,
        )
        return (
            output["choices"][0]["text"]
            if not isinstance(output, Iterator)
            else ""
        )
