"""Local movie recommendation agent: Streamlit app. Run from the project root with: streamlit run app.py

Streamlit reruns this whole script on every interaction. Therefore the last result lives in
st.session_state, buttons use on_click callbacks, and slow one-time work is cached with st.cache_resource.
"""
import pandas as pd
import streamlit as st
from ollama import chat

from src.agent import MODEL, run_agent
from src.memory import get_user_preferences, remove_feedback, reset_preferences, save_feedback
from src.retrieval import _get_index

st.set_page_config(page_title="Local Movie Agent", layout="wide")

GITHUB_URL = "https://github.com/klaveflo/Special-Track-Module-1"
DATA_URL = "https://doi.org/10.1145/2827872"


@st.cache_resource(show_spinner="Loading the model into memory...")
def warm_up():
    """Load the model once, so the first request is not slower than the others."""
    chat(model=MODEL, messages=[{"role": "user", "content": "hi"}], options={"num_predict": 1})
    return True


@st.cache_resource(show_spinner="Building the tag search index...")
def warm_up_index():
    """Build the TF-IDF index once, so the first theme request is not slower than the others."""
    try:
        _get_index()
    except FileNotFoundError:
        pass        # without tags.csv only search_descriptions fails, with its own message, as before
    return True


# --- text helpers ---------------------------------------------------------------------------
def year_span(low, high):
    if low and high:
        return str(low) if low == high else f"{low} to {high}"
    return f"from {low}" if low else f"until {high}"


def understood(c):
    """The checked request in plain words (what the agent actually searched for)."""
    parts = []
    if c.get("genre"):
        parts.append(f"genre {c['genre']}")
    if c.get("year_from") or c.get("year_to"):
        parts.append(f"years {year_span(c.get('year_from'), c.get('year_to'))}")
    if c.get("exclude_genres"):
        parts.append("excluding " + ", ".join(c["exclude_genres"]))
    if c.get("mood"):
        parts.append(f"mood '{c['mood']}'")
    return ", ".join(parts) or "no specific constraints"


def reasons(movie, constraints):
    """Why this movie? Every line is checked against the movie's own data. Returns (fits, text) pairs."""
    c = constraints or {}
    lines = [(True, f"Mean rating {movie['mean']:.2f} from {movie['count']} ratings")]
    if c.get("genre"):
        fits = c["genre"] in movie["genres"]
        lines.append((fits, f"{'Has' if fits else 'Does not have'} the requested genre {c['genre']}"))
    if c.get("exclude_genres"):
        hits = [g for g in c["exclude_genres"] if g in movie["genres"]]
        lines.append((not hits, f"Has an excluded genre ({', '.join(hits)})" if hits
                      else f"Has none of the excluded genres ({', '.join(c['exclude_genres'])})"))
    low, high = c.get("year_from"), c.get("year_to")
    if (low or high) and movie["year"] is None:        # a few catalog movies have no release year
        lines.append((False, f"Release year unknown, so the requested years ({year_span(low, high)}) cannot be checked"))
    elif low or high:
        fits = (not low or movie["year"] >= low) and (not high or movie["year"] <= high)
        lines.append((fits, f"Released in {movie['year']}, {'within' if fits else 'outside'} "
                            f"the requested years ({year_span(low, high)})"))
    if movie["tags"]:
        lines.append((True, f"Tagged by MovieLens users: {', '.join(movie['tags'])}"))
    if movie["adjustment"]:
        lines.append((True, f"Your stored feedback changed its rank: {movie['memory_note']}"))
    return lines


def intro():
    return f"""**What this is.** A local movie recommendation agent built on the MovieLens dataset (about 9,700 movies
with user ratings and tags). It suggests a primary and an alternative movie and explains each pick with data from
the catalog.

**How to use it.** Describe what you want to watch: a genre, years, or a theme such as "a Sci-Fi movie from the 1990s"
or "something with a twist ending". You can also tell the agent about a movie you have seen ("I disliked The
Matrix because it was too dark"), or use the Like and Dislike buttons on a card. The agent does not remember
earlier messages, so each message has to be complete. Stored likes and dislikes change the ranking of later
recommendations and can be removed in the sidebar.

**How it works.** A small language model ({MODEL}) only does two things: it turns your sentence into a
structured request, and it chooses which search tool to use. Everything else is plain Python: checking the
request against your own words, applying your stored preferences, ranking, and writing the explanations from
catalog fields. The agent trace on the right lists every step and who decided it.

**Privacy.** Everything runs on this computer through Ollama. No data leaves it."""


# --- actions (callbacks run before the page is redrawn) -----------------------------------------
def queue(prompt):
    st.session_state["pending"] = prompt


def record_feedback(movie_id, sentiment, reason_key):
    save_feedback(movie_id, sentiment, st.session_state.get(reason_key, "").strip() or None)
    st.session_state[reason_key] = ""


def ask(prompt):
    st.session_state["prompt"] = prompt
    with st.spinner("The agent is working. This takes a few seconds, depending on your system."):
        try:
            st.session_state["result"] = run_agent(prompt)
        except Exception as error:                      # for example: Ollama stopped after start
            st.session_state["result"] = None
            st.error(f"The agent could not run: {error}")


# --- page parts ------------------------------------------------------------------------------
def show_card(label, movie, constraints, rated):
    movie_id = movie["movieId"]
    with st.container(border=True):
        st.caption(label.upper())
        st.subheader(f"{movie['title']} ({movie['year']})")
        st.write(", ".join(movie["genres"]))
        left, right = st.columns(2)
        left.metric("Mean rating", f"{movie['mean']:.2f}")
        right.metric("Ratings", movie["count"])
        st.caption("Runtime and plot are not part of the dataset.")
        st.markdown("**Why this movie**")
        for fits, text in reasons(movie, constraints):
            st.markdown(f"- {text}" if fits else f"- **Caveat:** {text}")
        st.markdown("**Your feedback**")
        if movie_id in rated:
            st.caption(f"Stored: you {rated[movie_id]} this movie.")
        reason_key = f"reason_{movie_id}"
        st.text_input("Reason (optional)", key=reason_key)
        like, dislike = st.columns(2)
        like.button("Like", key=f"like_{movie_id}", on_click=record_feedback, args=(movie_id, "like", reason_key))
        dislike.button("Dislike", key=f"dislike_{movie_id}", on_click=record_feedback,
                       args=(movie_id, "dislike", reason_key))


def show_trace(result):
    st.subheader("Agent trace")
    st.caption("Rows marked Model are the model's decisions. Everything else is plain Python.")
    rows = [{"Step": i, "Actor": e["actor"].capitalize(), "Tool": e["tool"], "Result": e["summary"],
             "Status": e["status"]} for i, e in enumerate(result["trace"], 1)]
    if not rows:
        st.caption("No steps were taken.")
        return
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(f"{len(rows)} steps, {result['seconds']} s in total")
    with st.expander("Arguments as sent by the model"):
        st.json([{"tool": e["tool"], "args": e["args"]} for e in result["trace"]])


# --- the app ----------------------------------------------------------------------------------
st.title("Local Movie Recommendation Agent")
with st.expander("About this agent", expanded=True):
    st.markdown(intro())

try:
    warm_up()
except Exception as error:              # a failed call is not cached, so reloading the page tries again
    st.error(f"Cannot reach Ollama ({error}). Start Ollama and reload this page.")
    st.stop()
warm_up_index()

main, side = st.columns([2, 1])

with main:
    with st.form("request"):
        prompt = st.text_input("What would you like to watch?", placeholder="e.g. A highly rated Sci-Fi movie from 1999")
        submitted = st.form_submit_button("Ask the agent")

    pending = st.session_state.pop("pending", None)     # set by the "ask again" button
    if submitted and prompt.strip():
        pending = prompt.strip()
    if pending:
        ask(pending)

    result = st.session_state.get("result")             # kept across reruns, so button clicks do not clear it
    if result:
        st.caption(f"Request: {st.session_state['prompt']}")
        if result["constraints"]:
            st.caption("Understood as: " + understood(result["constraints"]))
        if result["picks"]:
            prefs = get_user_preferences()           # read fresh, so a click on Like shows up immediately
            rated ={m["movieId"]: "liked" for m in prefs["likes"]} | {m["movieId"]: "disliked" for m in prefs["dislikes"]}
            for column, label, movie in zip(st.columns(2), ("Primary", "Alternative"), result["picks"]):
                with column:
                    show_card(label, movie, result["constraints"], rated)
            st.button("Ask again with updated preferences", on_click=queue, args=(st.session_state["prompt"],))
        else:
            st.info(result["answer"])
        for note in result["notes"]:
            st.info(note)

with side:
    if result:
        show_trace(result)
    else:
        st.caption("The agent's steps will appear here.")

with st.sidebar:
    st.header("Your preferences")
    prefs = get_user_preferences()
    for heading, key in (("Liked", "likes"), ("Disliked", "dislikes")):
        st.markdown(f"**{heading}**")
        for m in prefs[key]:
            text_col, button_col = st.columns([3, 2])
            text_col.write(m["title"])
            if m.get("reason"):
                text_col.caption(m["reason"])
            button_col.button("Remove", key=f"remove_{m['movieId']}", on_click=remove_feedback, args=(m["movieId"],))
        if not prefs[key]:
            st.caption("none yet")
    st.button("Reset all preferences", on_click=reset_preferences)

st.divider()
st.caption(f"ZHAW  |  MSc Applied Computational Life Sciences  |  Specialisation Track Module 1  |  "
           f"[GitHub]({GITHUB_URL})  |  [Data]({DATA_URL}): MovieLens latest-small, GroupLens Research",
           text_alignment="center")