# Special-Track-Module-1
This repository contains all tasks of the Specialisation Track Module 1 in the MSc Applied Computational Life Sciences (ZHAW): a fully local movie recommendation agent built with Python, Ollama, MovieLens, scikit-learn and Streamlit. The focus of this project was on understanding the agent workflow (decide, act, observe, respond) with a visible boundary between what the language model decides and what Python executes. Recommendation quality is therefore secondary.

**How the final agent works.** The language model (`llama3.1:8b`, running locally) is used in exactly two places:

1. **Interpretation:** it turns the user's sentence into a structured request (intent, genre, years, mood, exclusions, or the title and opinion for feedback).
2. **Search:** it chooses which of the two search tools (`filter_movies`, `search_descriptions`) to call and with which arguments, sees the result and may try again (at most 3 turns).

Everything else is plain Python in a fixed order: checking the extracted values against the user's own words, loading stored preferences, ranking, looking up movie details, writing the answer from catalog fields and saving feedback. Every step is recorded in a trace that the app shows. The first versions (Weeks 4 to 8) let the model drive the whole loop, which failed on a CPU-only laptop (hangs, repeated calls, invented movie IDs, skipped tools). The notebooks document this development.

The project runs completely on your own computer and is free to use. It was developed and evaluated on a Windows laptop without GPU (32 GB RAM), where one request takes about 15 to 50 seconds (depending on the exact request).

## Setup

1. Clone the repository and create an environment with Python 3.12 or newer, then install the dependencies

   ```bash
   git clone https://github.com/klaveflo/Special-Track-Module-1.git
   cd Special-Track-Module-1
   conda create -n movie_agent python=3.12
   conda activate movie_agent
   pip install -r requirements.txt
   ```

2. Install [Ollama](https://ollama.com/download), make sure it is running and pull the model (about 4.9 GB). The project was developed and evaluated with `llama3.1:8b`; the model name is set in `MODEL` in `src/agent.py`.

   ```bash
   ollama pull llama3.1:8b
   ```

3. Download MovieLens latest-small (`ml-latest-small.zip`) from <https://grouplens.org/datasets/movielens/> and unzip it into `data/`, so that the files are at `data/ml-latest-small/movies.csv`, `ratings.csv`, `tags.csv` and `links.csv`. The `data/` folder is not part of the repository.

4. Run `notebooks/03_movie_data.ipynb` once. It creates `data/cleaned_movie_data.csv`, the cleaned catalog used by the app and by notebooks 05 to 10.

5. Start the app from the repository root (with the activated environment). It opens in the browser at <http://localhost:8501>.

   ```bash
   streamlit run app.py
   ```

**Using the app.** Ask for a recommendation by genre, years or decades, genres to exclude, or a theme such as a twist ending, for example `A Fantasy movie from the 2000s without horror`. The agent suggests a primary and an alternative movie and explains both with data from the catalog. You can also tell it about a movie you have watched, for example `I disliked The Matrix because it was too dark`, or use the Like and Dislike buttons on a recommendation. Stored likes and dislikes change the ranking of later recommendations and can be removed in the sidebar. The agent does not remember earlier messages, so each message has to be complete. The agent trace next to the results shows every step and whether the model or Python decided it.

**Notebooks.** The weekly notebooks document how the project developed and keep the outputs of their original runs, so they do not need to be run again. Some of them show earlier versions of the agent that differ from the final one in `src/`.

## Structure
```text
Special-Track-Module-1
|
├── app.py                    # Streamlit app
|
├── src/                      # Python modules used by the app and the notebooks
  ├── agent.py                # Final agent: interpret, check, search, memory, rank, details, answer, trace
  ├── catalog.py              # Loads the cleaned catalog once, damped rating score, shared helpers
  ├── tools.py                # Catalog tools (search, filter, details) and the ranking rule
  ├── memory.py               # Local feedback store (likes and dislikes as JSON)
  └── retrieval.py            # Tag-based TF-IDF retrieval: search_descriptions()
|
├── notebooks/                # One Jupyter notebook per week (Weeks 1 to 10), the app is Week 11
|
├── data/                     # Not in the repository, see Setup
  ├── ml-latest-small/        # MovieLens download
  ├── cleaned_movie_data.csv  # Cleaned catalog, created by notebook 03
  ├── movie_text_corpus.csv   # Export of the retrieval text corpus, created by notebook 08 (documentation only)
  └── user_preferences.json   # Stored likes and dislikes, created with the first feedback
|
├── outputs/
  └── eval_runs.json          # Saved agent and baseline runs from the evaluation in notebook 10
|
├── agent_cycle.png           # Diagram of the agent cycle, used in notebook 04
├── weekly_plan.pdf           # Project specification with the weekly tasks
├── presentation.pptx         # Final presentation
|
└── requirements.txt          # Python dependencies with pinned versions
```

---

## Dataset Citation
F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4: 19:1–19:19. https://doi.org/10.1145/2827872
