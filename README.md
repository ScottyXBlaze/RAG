*This project has been created as part of the 42 curriculum by nyramana.*

# RAG

> Chatbots aren't enough.

## Description

RAG (Retrieval-augmented generation) is an AI technique that lets LLMs pull information from external data sources before generating an answer. Instead of relying only on its static training data, the model uses retrieved documents or databases to ground its responses in current, private, or domain-specific facts.

Its goal is to introduce us to RAG by building it from the ground up through chunking, indexing, retrieval, and more. It uses a specific pipeline, which we discuss below.

RAG is is project that uses AI to answer a question based on a database instead of what the LLM was trained to. To do that, we need to load the data we need, in our case the vLLM repository, then we can find the best match data for a query with the use of BM25. After that, we only need to give the LLM all the information he needs, and tell him to answer based on these source.

## Instructions

**Makefile:**

- To install the dependency

```bash
make install # or make
```

- To run the program (for this one the indexing)

```bash
make run
```

- To debug the program.

```bash
make debug
```

- to clean python artifacts

```bash
make clean
```

- to check for linting

```bash
make lint # for strict mode use make lint-strict
```

**Manual usage:**

This project contains a lot of command that can be used. Make sure to have *uv* in your system.

Before doing anything, make sure that you have enough space to install the model and the libraries. You can also change the cache directory by setting the HF_HOME and UV_CACHE_DIR variables, such as:

```bash
export HF_HOME=/home/${USER}/goinfre/.cache/huggingface
export UV_CACHE_DIR=/home/${USER}/goinfre/.uv_cache
```

- To install the dependency

```bash
uv sync
```

- To check for help.

```bash
uv run -m src
```

- To index document.

```bash
uv run -m src index [--max-chunk-size <50-2000>]
```

- To search for a query in the indexed file.

```bash
uv run -m src search <query> [-k <int>] [-semantic|-hybrid]
```

- To search for a whole list of query in a dataset in the indexed file.

```bash
uv run -m src search_dataset <dataset_path> <-k int> <save_directory> [-semantic|-hybrid]
```

- To answer a query.

```bash
uv run -m src answer <query> [-k <int>] [-semantic|-hybrid]
```

- To answer a whole list of query in a dataset.

```bash
uv run -m src answer_dataset <student_search_results_path> <save_directory>
```

- To evaluate the search result with the answer.

```bash
uv run -m src evaluate student_search_results_path dataset_path [-IoU <0-1>]
```

- To run the server (Bonus).

```bash
uv run -m src server [-port <1-65535>]
```

Always make sure to check the help from the *src* to see more details.

## Resources

- [RAG](https://www.geeksforgeeks.org/nlp/what-is-retrieval-augmented-generation-rag/)
- [BM25](https://www.geeksforgeeks.org/nlp/what-is-bm25-best-matching-25-algorithm/)
- [TF-IDF](https://www.geeksforgeeks.org/machine-learning/understanding-tf-idf-term-frequency-inverse-document-frequency/)
- [llama-cpp-python](https://github.com/abetlen/llama-cpp-python)

### AI Usage

- AI was primarily used to understand how certain concepts work, such as RRF and llama-cpp-python usage.
- To check for misspelled words in the README file.

## Extras

### System architecture

This project architecture is really simple. 

```bash
src/
├── answer # Answer using llama-cpp-python and qwen3/0.6b
│   ├── __init__.py
│   └── answer.py
├── evaluate # Evaluate the response and the retrieved one
│   ├── __init__.py
│   └── evaluate.py
├── indexer # To index and load the files
│   ├── __init__.py
│   ├── bm25.py
│   ├── chunker.py
│   ├── indexer.py
│   ├── loader.py
│   └── vector.py
├── model # Useful model for the pipeline
│   ├── __init__.py
│   ├── datasets.py
│   ├── question.py
│   ├── results.py
│   ├── source.py
│   └── students.py
├── search # To search a query in the database
│   ├── __init__.py
│   ├── cache.py
│   └── search.py
├── __init__.py
├── __main__.py # The entry point
├── api.py # For hosting the local http api
└── utils.py # Some utility function and classes
```

Every component is separated in a directory to make the organization simple. Almost every part is also a class so that they are easy to manage.

They mainly interact in the __main__ file with some exception like the search who need some function in the indexing.

### Chunking strategy

I implemented two chunking strategy using *langchain_text_splitters*. It uses the RecursiveCharacterTextSplitter to split a large document into chunks. The chunker tries separators from more meaningful to less meaningful. It split at a preferred boundary when possible, combines pieces that still fit within the limit, and use a smaller boundaries when a chunk is too large.

- For python, the separator prioritize class and function definitions, then blank lines, lines, space, and finally individual characters (like when we use AST).

- For markdown, they prioritize heading, code fences, blank lines, lines, spaces, and finally characters.

This prioritize a more structured chunk, but it does not guarantee every class, function, or Markdown section stays intact if it exceeds the limit.

### Retrieval method

The retrieval method is straightforward for both semantic and lexical retrieval.

- For lexical (default): The query is transformed using a stemming library, then compared with chunks using BM25. This favors exact terms and related word forms.

- For semantic (bonus): It embeds the query, normalizes it, and ranks saved chunk vectors by dot product—which, for normalized vectors, is cosine similarity. This can find conceptually related chunks even when they use different wording.

### Performance analysis

For performance, This project is fast for most of the commands.

- Indexing takes at most 30 seconds for the lexical one.
- For semantic, It takes much longer because of the use of LLM, it can reach up to 10 minutes and it's normal.
- For searching for query, both semantic and lexical can retrieve chunk in less than 500ms.
- For answering a query, it takes much longer based on the number of data given in the llm but should not take more than 3 minutes. This means that answering 100 query can take up to 30 minutes which is, again, normal.

### Design decisions

This project was made like our old project *pac-man*: everything is organized in directories, making it easier to extend for later use and especially when searching for a specific section.

### Challenges faced

This is by far the hardest project I've done. The amount of things I learnt was so much that I took two whole months to finish it. The biggest problem I faced was finding references: it took more time to find what I needed than to code. Some LangChain arguments were not in the official documentation, and semantic indexing does not have as much documentation as the lexical approach. What I did was ask someone who had already finished the project or was doing it how they approached it.

### Example usage

To use this RAG, you first need to install all the dependencies as described below, then index the whole corpus. After that, you can ask a question using the search method. This gives you the chunks that may contain the answer to the query. To generate an answer, change *search* to *answer*.

```bash
uv run -m src search "How can I use ChatGPT with vLLM?"
uv run -m src answer "How can I use ChatGPT with vLLM?"
```

```bash

Searching for query: 'How can I use ChatGPT with vLLM?'

Results:
  data/raw/vllm-0.10.1/docs/deployment/frameworks/lobe-chat.md [0:501]
  data/raw/vllm-0.10.1/docs/deployment/frameworks/dstack.md [2738:3170]
  data/raw/vllm-0.10.1/examples/online_serving/openai_chat_completion_client_with_tools_required.py [0:565]
  data/raw/vllm-0.10.1/docs/getting_started/installation/gpu/cuda.inc.md [7384:7894]
  data/raw/vllm-0.10.1/benchmarks/auto_tune/README.md [0:1139]

-------------------------------------------------------------------------------
Searching for query: 'How can I use ChatGPT with vLLM?'
-------------------------------------------------------------------------------
Answer given by the LLM:
-> To use ChatGPT with vLLM, you can start the vLLM server and use the OpenAI Python client library to interact with the server's API.

```

You can also search for an entire dataset. You can find an easy script using make **make search**
