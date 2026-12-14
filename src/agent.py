"""Bounded, stage-gated movie recommendation agent (final version, used by app.py).

Python owns the order of the stages and the final answer. The model only decides:
  1. how to interpret the request (structured output)
  2. which search tools to call and with which arguments
Grounding, memory, ranking, detail lookup and the answer text are plain Python, so the
agent cannot skip them or invent facts. Every action is recorded in a trace.

Why: in Weeks 4-8 the model drove the whole loop and, on a CPU, hung for minutes,
repeated the same call, invented movie IDs and skipped tools. Each guardrail below
answers one of those observed failures.
"""

import json
import re
import time
from typing import Literal

from ollama import chat
from pydantic import BaseModel, ValidationError

from src.catalog import normalize_genre
from src.memory import get_user_preferences, save_feedback
from src.retrieval import search_descriptions
from src.tools import filter_movies, get_movie_details, rank_movies, search_movies

# Model settings and loop limits. The model can call the search tools, but Python controls the order.
MODEL = "llama3.1:8b"
OPTIONS = {"temperature": 0.0, "num_predict": 256}   # no randomness; token cap prevents endless generation
MAX_SEARCH_STEPS = 3   # max model turns in the search stage (a new turn only starts if nothing was found)
MAX_CALLS_PER_TURN = 2  # if one model message contains more tool calls, the rest are ignored
SEARCH_TOOLS = {"filter_movies": filter_movies, "search_descriptions": search_descriptions}  # the only tools the model sees

# Stage 1 (run_agent): turn the user's free text into the structured fields of MovieRequest.
# The model sees the raw text and must answer with JSON that matches the MovieRequest schema.
# The examples target observed failures: a bare title, invented years for "like Star Wars", settings requests.
INTERPRET_PROMPT = (
    "You extract a movie request as JSON. Extract only what the user explicitly says. Do not guess. "
    "intent: 'feedback' if the user talks about a specific movie they have seen, 'recommend' if they want "
    "a movie suggested, 'other' for anything else (greetings, questions about this system, settings). "
    "genre: one movie genre. year_from and year_to: only years or decades the user writes, otherwise leave empty. "
    "mood: themes or style such as 'twist ending' or 'atmospheric'. exclusions: things the user does not want. "
    "maximum_runtime: minutes. ignore_history: true only if the user asks to ignore their past preferences. "
    "title, sentiment, reason: only for feedback; leave sentiment empty if the user gives no opinion. "
    "Examples: 'The Matrix' -> intent feedback, title The Matrix, no sentiment. "
    "'Something like Star Wars' -> intent recommend, mood space opera, no years. "
    "'Reset my preferences' -> intent other."
)

# Stage 2 (collect_candidates): decide which search tool to call and with which arguments.
# The model sees a short text that Python builds from the checked request fields, not the raw user text.
SEARCH_PROMPT = (
    "You find candidate movies for the request. Use filter_movies for genre, years and excluded genres, "
    "and search_descriptions (query = the mood text) for themes or styles. You may call both. "
    "Only pass the parameters you need. If a call returns nothing, relax one constraint and try again."
)


# Structured output of the interpretation stage. Its JSON schema is passed to Ollama as `format=`,
# and Pydantic validates the answer, so a malformed reply is caught instead of crashing later.
class MovieRequest(BaseModel):
    intent: Literal["recommend", "feedback", "other"]
    # Recommendation fields (only for intent == "recommend")
    genre: str | None = None
    year_from: int | None = None
    year_to: int | None = None
    mood: str | None = None
    maximum_runtime: int | None = None
    exclusions: list[str] = []
    ignore_history: bool = False
    # Feedback fields (only for intent == "feedback"). ground() drops the sentiment for a bare title.
    title: str | None = None
    sentiment: Literal["like", "dislike"] | None = None
    reason: str | None = None


# Word lists used by ground() to check the model's years and runtime against the user's own text.
RUNTIME_NOTE = "The catalog has no runtimes, so the runtime requirement was not applied."
RUNTIME_WORDS = re.compile(r"\b(minutes?|mins?|hours?|hrs?|runtime|short|long)\b")
DECADE_WORDS = {"sixties": 1960, "seventies": 1970, "eighties": 1980, "nineties": 1990, "noughties": 2000}


def log(trace, stage, actor, tool, args, summary, status="ok"):
    """Add one trace row. actor is 'model' for model decisions and 'python' for everything else."""
    trace.append({"stage": stage, "actor": actor, "tool": tool, "args": args,
                  "summary": summary, "status": status})


def print_trace(trace):
    for i, e in enumerate(trace, 1):
        print(f"{i:>2}. {e['stage']:<9} {e['actor']:<7} {e['tool']}({e['args']}) "
              f"-> {e['status']}: {e['summary']}")


def format_movies(movies):
    """Compact one-line-per-movie observation for the model (keeps its context small)."""
    return "\n".join(
        f"{m['movieId']} | {m['title']} ({m['year']}) | {', '.join(m['genres'])} "
        f"| mean {m['mean']} (n={m['count']})" for m in movies)


def prepare(req):
    """Map the request onto tool arguments. Returns (args, notes, problem)."""
    notes, mood, genre = [], req.mood, None
    if req.genre:
        try:
            genre = normalize_genre(req.genre)
        except ValueError:
            mood = f"{mood or ''} {req.genre}".strip()
            notes.append(f"'{req.genre}' is not a catalog genre, so it was used as search text.")
    exclude = []
    for item in req.exclusions:
        try:
            exclude.append(normalize_genre(item))
        except ValueError:
            notes.append(f"'{item}' cannot be excluded: the catalog only knows genres.")
    if req.maximum_runtime:          # only reachable when prepare is called without ground (notebook 10)
        notes.append(RUNTIME_NOTE)

    problem = None
    if genre and genre in exclude:
        problem = f"'{genre}' is both requested and excluded."
    elif req.year_from and req.year_to and req.year_from > req.year_to:
        problem = "the start year is later than the end year."
    args = {"genre": genre, "year_from": req.year_from, "year_to": req.year_to,
            "exclude_genres": exclude or None, "mood": mood}
    return args, notes, problem


def years_in_text(text):
    """Years the user could mean: written years (plus or minus 1) and whole decades like '90s' or 'nineties'."""
    years = set()
    for year in re.findall(r"\b(?:1[89]|20)\d\d\b", text):                   # four-digit years 1800-2099
        years |= {int(year) - 1, int(year), int(year) + 1}                   # +-1 allows "after 1999" -> 2000
    starts = [start for word, start in DECADE_WORDS.items() if word in text]
    for century, digit in re.findall(r"\b(\d\d)?(\d)0'?s\b", text):          # 1990s, 90s, '90s, 2000s, 00s
        # A short decade like "90s" has no century: 00s and 10s mean 2000s and 2010s, the rest 1900s.
        starts.append(int(century + digit + "0") if century else (2000 if digit in "01" else 1900) + int(digit) * 10)
    for decade_start in starts:
        years |= set(range(decade_start, decade_start + 10))
    return years


def ground(req, text):
    """Compare what the model extracted with the user's own words. Returns (checked request, notes).
    Years, exclusions and runtime must be backed by the text. Like or dislike is decided by the model,
    except for a message that is nothing but a title."""
    t = text.lower().replace("\u2019", "'")         # typographic apostrophe -> ', so "'90s" and titles match
    notes, changes = [], {}

    # Observed failure: the model invented 1977-1983 for "something like Star Wars".
    allowed_years = years_in_text(t)
    for field in ("year_from", "year_to"):
        value = getattr(req, field)
        if value and value not in allowed_years:
            changes[field] = None
            notes.append(f"The year {value} was not in your request and was ignored.")

    kept = [e for e in req.exclusions if e.lower() in t]
    if kept != req.exclusions:
        changes["exclusions"] = kept
        notes.append("Exclusions that were not in your request were ignored.")

    # The catalog has no runtimes, so a runtime is never used as a filter. The note is added here,
    # so the cleared field also keeps prepare() from adding it a second time.
    changes["maximum_runtime"] = None
    if req.intent == "recommend" and RUNTIME_WORDS.search(t):
        notes.append(RUNTIME_NOTE)

    # The model decides like or dislike (in a test with 22 sentences it beat a Python word list).
    # Its one wrong guess was a bare title: "Good Will Hunting" became 'like' because of "good".
    # So if nothing but the title is left in the message, the sentiment is dropped and the agent asks.
    if req.intent == "feedback" and req.title and req.sentiment:
        rest = t.replace(req.title.lower().replace("\u2019", "'"), " ")
        if not re.search(r"\w", rest):
            changes["sentiment"] = None
            notes.append(f"Your message only names the movie, so the model's guess '{req.sentiment}' was ignored.")
    return req.model_copy(update=changes), notes


def default_search(args):
    """What Python searches for if the model makes no usable call."""
    filters = {k: v for k, v in args.items() if v and k != "mood"}
    if filters or not args["mood"]:
        return "filter_movies", filters          # no filters at all: top-rated movies
    return "search_descriptions", {"query": args["mood"]}


def run_search_tool(name, call_args, found, evidence):
    """Execute one search tool and merge its results into found (by movieId) and evidence (matched tags)."""
    results = SEARCH_TOOLS[name](**call_args)
    for m in results:
        found[m["movieId"]] = m
        if m.get("matched_tags"):
            evidence[m["movieId"]] = m["matched_tags"]
    return results


def collect_candidates(args, trace, chat_fn):
    """Search stage: the model picks the tools, Python executes and guards them."""
    request_text = "Find candidate movies for: " + ", ".join(
        f"{k}={v}" for k, v in args.items() if v)
    messages = [{"role": "system", "content": SEARCH_PROMPT},
                {"role": "user", "content": request_text}]
    found, evidence, seen = {}, {}, set()

    for _ in range(MAX_SEARCH_STEPS):
        msg = chat_fn(model=MODEL, messages=messages, tools=list(SEARCH_TOOLS.values()),
                      options=OPTIONS).message
        messages.append(msg)
        if not msg.tool_calls:
            log(trace, "search", "model", "(stop)", {}, "no further tool call")
            break
        for call in msg.tool_calls[:MAX_CALLS_PER_TURN]:
            name, call_args = call.function.name, dict(call.function.arguments)
            # Repeat guard: the same tool with the same arguments (in any order) runs only once.
            # Observed failure: the model sent the identical call about 20 times in a row.
            key = (name, json.dumps(call_args, sort_keys=True, default=str))
            status = "ok"
            if name not in SEARCH_TOOLS:
                obs, status = f"Tool '{name}' is not available.", "blocked"
            elif key in seen:
                obs, status = "Repeated call blocked. Change the arguments or stop.", "blocked"
            else:
                seen.add(key)
                try:
                    results = run_search_tool(name, call_args, found, evidence)
                    obs = (format_movies(results) + "\nCandidates stored.") if results \
                        else "No results. Relax one constraint and try again."
                except (ValueError, TypeError) as e:     # bad values or unknown argument names
                    obs, status = f"Error: {e}", "error"
            log(trace, "search", "model", name, call_args, obs.splitlines()[0][:80], status)
            # The observation goes back to the model, so it can correct itself in the next turn.
            messages.append({"role": "tool", "tool_name": name, "content": obs})
        if found:
            break                                        # retry only while nothing was found

    if not found and not seen:                           # the model never made a usable call
        name, call_args = default_search(args)
        results = run_search_tool(name, call_args, found, evidence)
        log(trace, "search", "python", name, call_args, f"fallback: {len(results)} movies")
    return found, evidence


def handle_feedback(req, text, trace):
    """Save a like or dislike. The movie ID is always looked up by Python, never typed by the model
    (observed failure: the model saved preferences under invented IDs). text is the user's own message,
    used to pick between movies with the same title. Returns the reply text."""
    if not req.title:
        return "Which movie did you mean? Please include its title, for example: I disliked The Matrix because it was too dark."
    if not req.sentiment:
        return (f"Did you like or dislike {req.title}? Please send your feedback again in one message, "
                f"for example: I liked {req.title} because ...")
    title = re.sub(r"\s*\(\d{4}\)$", "", req.title.strip())     # the model copies "(1997)" into the title
    matches = search_movies(title)
    exact = [m for m in matches if m["title"].lower() == title.lower()]
    chosen = exact or matches          # "The Matrix" matches 3 titles, but only one exactly
    summary = f"{len(chosen)} match(es)"
    # Remakes share a title (307 titles in the catalog), so a year written by the user decides.
    written_years = {int(y) for y in re.findall(r"\b(?:1[89]|20)\d\d\b", text)}
    same_year = [m for m in chosen if m["year"] in written_years]
    if len(chosen) > 1 and same_year:
        summary = f"{len(chosen)} matches, {len(same_year)} from the year in your message ({', '.join(map(str, sorted(written_years)))})"
        chosen = same_year
    log(trace, "feedback", "python", "search_movies", {"query": title}, summary)
    if not chosen:
        return f"I could not find '{title}' in the catalog."
    if len(chosen) > 1:
        options = "; ".join(f"{m['title']} ({m['year']})" for m in chosen)
        example = f"{chosen[0]['title']} ({chosen[0]['year']})"
        return (f"Several movies match '{title}': {options}. I do not remember earlier messages, "
                f"so please send your feedback again with the title and year, for example: I liked {example}.")
    movie = chosen[0]
    saved = save_feedback(movie["movieId"], req.sentiment, req.reason)
    log(trace, "feedback", "python", "save_feedback",
        {"movie_id": movie["movieId"], "sentiment": req.sentiment}, saved["status"])
    return f"Saved: {saved['sentiment']} for {movie['title']} ({movie['year']})."


def build_answer(picks, details, evidence, notes):
    """The final answer is a Python template filled with catalog fields, so it cannot claim anything
    the data does not contain."""
    lines = []
    for label, rec, det in zip(("Primary", "Alternative"), picks, details):
        lines.append(f"{label}: {det['title']} ({det['year']}), ID {det['movieId']}")
        lines.append(f"  Genres: {', '.join(det['genres'])} | mean {det['mean']} from {det['count']} ratings")
        if evidence.get(det["movieId"]):
            lines.append(f"  Matching tags: {', '.join(evidence[det['movieId']])}")
        if rec["preference_adjustment"]:
            lines.append(f"  Memory: {rec['preference_note']}")
    lines += [f"Note: {n}" for n in notes]
    return "\n".join(lines)


def run_agent(user_prompt, chat_fn=chat):
    """Stages: interpret -> ground -> (other | feedback | prepare -> search -> memory -> rank -> details -> answer).

    chat_fn defaults to Ollama's chat. Tests pass a scripted fake instead, so the agent logic
    can be checked without the (slow) real model.
    """
    start, trace, args = time.perf_counter(), [], None

    # Every exit path returns the same dict shape
    def result(answer, movie_ids=(), picks=(), notes=()):
        return {"answer": answer, "movie_ids": list(movie_ids), "picks": list(picks), "notes": list(notes),
                "constraints": args, "trace": trace, "seconds": round(time.perf_counter() - start, 1)}

    try:
        response = chat_fn(model=MODEL, format=MovieRequest.model_json_schema(), options=OPTIONS,
                           messages=[{"role": "system", "content": INTERPRET_PROMPT},
                                     {"role": "user", "content": user_prompt}])
        req = MovieRequest.model_validate_json(response.message.content)
    except ValidationError:
        return result("I could not understand that request. Please rephrase it.")
    log(trace, "interpret", "model", "interpret", {}, req.model_dump_json(exclude_defaults=True))

    req, grounding_notes = ground(req, user_prompt)
    if grounding_notes:
        log(trace, "check", "python", "ground_request", {}, " ".join(grounding_notes))

    if req.intent == "other":
        return result("I can recommend movies or record your feedback on a movie. "
                      "To remove stored preferences, use the sidebar.")
    if req.intent == "feedback":
        return result(handle_feedback(req, user_prompt, trace))

    args, notes, problem = prepare(req)
    notes = grounding_notes + notes
    if problem:
        return result(f"Your request contradicts itself: {problem} Please revise it.")

    found, evidence = collect_candidates(args, trace, chat_fn)
    if not found:
        wanted = ", ".join(f"{k}={v}" for k, v in args.items() if v) or "no constraints"
        return result(f"No movies found for: {wanted}. Please relax or change the request.", notes=notes)

    use_memory = not req.ignore_history
    prefs = None                                         # rank_movies ignores memory when prefs is None
    if use_memory:
        prefs = get_user_preferences()
        log(trace, "memory", "python", "get_user_preferences", {},
            f"{len(prefs['likes'])} likes, {len(prefs['dislikes'])} dislikes")
    else:
        notes.append("Stored preferences were ignored as requested.")
    ranked = rank_movies(list(found), prefs, top_n=5)    # the preferences logged above are the ones used
    log(trace, "rank", "python", "rank_movies", {"n": len(found), "use_memory": use_memory},
        f"{len(ranked)} ranked")
    if not ranked:
        return result("All matching movies are already rated by you. Please try a different request.", notes=notes)

    picks = ranked[:2]                                   # primary and alternative
    details = [get_movie_details(m["movieId"]) for m in picks]
    log(trace, "details", "python", "get_movie_details", {"ids": [d["movieId"] for d in details]},
        "primary and alternative")
    cards = [{**det, "tags": evidence.get(det["movieId"], []), "memory_note": rec["preference_note"],
              "adjustment": rec["preference_adjustment"]} for rec, det in zip(picks, details)]
    return result(build_answer(picks, details, evidence, notes), [d["movieId"] for d in details], cards, notes)