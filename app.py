"""Local movie recommendation agent: Streamlit app. Run from the project root with: streamlit run app.py"""
import pandas as pd
import streamlit as st
from ollama import chat

from src.agent import MODEL, run_agent
from src.memory import get_user_preferences, reset_preferences, save_feedback

st.set_page_config(page_title="Local Movie Agent", layout="wide")

EXAMPLES = {
    "Sci-Fi from 1999": "Recommend a highly rated Sci-Fi movie from 1999.",
    "Twist ending": "Something with a twist ending.",
    "Edge case: year 1850": "Recommend a movie from 1850.",
    "Edge case: contradiction": "I want an action movie, but no action.",
}


@st.cache_resource(show_spinner="Loading the model into memory...")
def warm_up():
    """Load the model once, so the first request is not slower than the others."""
    chat(model=MODEL, messages=[{"role": "user", "content": "hi"}], options={"num_predict": 1})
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
    if low or high:
        fits = (not low or movie["year"] >= low) and (not high or movie["year"] <= high)
        lines.append((fits, f"Released in {movie['year']}, {'within' if fits else 'outside'} "
                            f"the requested years ({year_span(low, high)})"))
    if movie["tags"]:
        lines.append((True, f"Tagged by MovieLens users: {', '.join(movie['tags'])}"))
    if movie["adjustment"]:
        lines.append((True, f"Your stored feedback changed its rank: {movie['memory_note']}"))
    return lines


# --- actions (callbacks run before the page is redrawn) -----------------------------------------
def queue(prompt):
    st.session_state["pending"] = prompt


def record_feedback(movie_id, sentiment, reason_key):
    save_feedback(movie_id, sentiment, st.session_state.get(reason_key, "").strip() or None)
    st.session_state[reason_key] = ""


def ask(prompt):
    st.session_state["prompt"] = prompt
    with st.spinner("The agent is working. This takes about 20 seconds on a CPU."):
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
st.caption(f"Model: {MODEL}, running locally via Ollama. Data: MovieLens latest-small.")

try:
    warm_up()
except Exception as error:
    st.error(f"Cannot reach Ollama ({error}). Start Ollama and reload this page.")
    st.stop()

main, side = st.columns([2, 1])

with main:
    with st.form("request"):
        prompt = st.text_input("What would you like to watch?", placeholder="e.g. A highly rated Sci-Fi movie from 1999")
        submitted = st.form_submit_button("Ask the agent")

    pending = st.session_state.pop("pending", None)     # set by the example and "ask again" buttons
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
            prefs = get_user_preferences()
            rated = {m["movieId"]: "liked" for m in prefs["likes"]} | {m["movieId"]: "disliked" for m in prefs["dislikes"]}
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
            st.write(m["title"] + (f" ({m['reason']})" if m.get("reason") else ""))
        if not prefs[key]:
            st.caption("none yet")
    st.button("Reset preferences", on_click=reset_preferences)
    st.header("Examples")
    for label, text in EXAMPLES.items():
        st.button(label, key=f"example_{label}", on_click=queue, args=(text,))