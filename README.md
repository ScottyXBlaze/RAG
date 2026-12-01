*This project has been created as part of the 42 curriculum by nyramana.*

# RAG

> ChatBot isn't enough.

## Description

RAG (Retrieval-augmented generation) is an AI technique that lets LLMs pull information from external data sources before generating an answer. Instead of relying only on its static training data, the model uses retrieved documents or databases to ground its responses in current, private, or domain-specific facts.

It's goal is to introduce us with RAG by building it from the ground up like the chunking method, the indexing strategy, retrieval and more. It uses a specific pipeline which we will talk bellow.

## Instructions

**Makefile:**

- To install the dependecy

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

Before doing anything, make sure that you have enough space to install the model and the librairies. You can also change the cache directory by setting up HF_HOME and UV_CACHE_DIR variable such as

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

- AI was primarly used to understand how certain concepts works like RRF or the llama-cpp-python usage.
- To check for misspelling word in the readme file.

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

I implemented two chunking strategy using *langchain_text_splitters*. It uses the RecursiveCharacterTextSplitter to split a large document into chunks.

The first chunking strategy is the

### Retrieval method

### Performance analysis

### Design decisions

### Challenges faced

### Example usage
