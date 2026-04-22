# IDDS Machine Learning — Agents

## Overview

This project implements **Identity-Driven Discourse Systems (IDDS) 2.1**, a framework for analyzing online discourse (currently Reddit threads) for escalation patterns using a multi-head transformer model.

---

## Components

### RedditClient (`idds/reddit_client.py`)

Fetches Reddit data via PRAW.

- `fetch_thread(url)` — downloads a submission and all its comments (flattened)
- `search_and_fetch(query, subreddit, limit)` — searches r/all (or a given subreddit) and fetches matching threads

**Env vars required:** `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET` (via `.env`)

---

### TextProcessor (`idds/utils.py`)

Wraps a HuggingFace `AutoTokenizer`. Tokenizes raw comment text into padded/truncated tensors (max 128 tokens) ready for the model.

---

### IDDSModel (`idds/model.py`)

A multi-task classifier built on top of any HuggingFace transformer (default: `distilbert-base-uncased`). Uses the CLS token embedding to drive three output heads in parallel:

| Head | Output | Task |
|------|--------|------|
| `state_head` | 8 logits | Discourse state classification (states 1–8) |
| `identity_head` | 3 logits (sigmoid) | Identity activation: Personal / Ideological / Group |
| `flag_head` | 2 logits (sigmoid) | D_flag (Disagreement), MPF_flag (Mass Participation Flag) |

Load fine-tuned weights with `IDDSModel.from_pretrained_weights(model_name, weights_path)`.

---

### IDDSStateMachine (`idds/state_machine.py`)

Implements the IDDS 2.1 escalation probability formula:

```
P(E) = σ( Σ(ω_i · A_i) · D_flag + S · TopicMultiplier )
```

**Discourse States (IDDSState enum):**

| Value | Name |
|-------|------|
| 1 | NEUTRAL |
| 2 | DISAGREEMENT |
| 3 | IDENTITY_ACTIVATION |
| 4 | PERSONALIZATION |
| 5 | AD_HOMINEM |
| 6 | DOGPILE |
| 7 | THREATS_OF_VIOLENCE |
| 8 | OFF_MODEL_VIOLENCE |

**Default identity weights:** Personal=1.5, Ideological=2.0, Group=2.5

`update_state()` — stub for stateful discourse transitions; not yet fully implemented.

---

## Pipeline (`main.py`)

```
Reddit URL / Search Query
        ↓
  RedditClient.fetch_thread()
        ↓
  TextProcessor.preprocess()   ← per comment
        ↓
  IDDSModel.forward()          ← state + identity + flags
        ↓
  IDDSStateMachine.calculate_escalation_probability()
        ↓
  format_report()              ← stdout report
```

**Usage:**
```bash
python main.py --url "https://reddit.com/r/.../comments/..."
python main.py --query "topic keywords"
python main.py --model bert-base-uncased --url "..."
```

---

---

### CorpusBuilder (`fetch_corpus.py`)

Scrapes multi-source training data into `corpus.jsonl` (append mode). Each line is a JSON object:

```json
{"text": "...", "score": 0, "source": "hn", "thread": "..."}
```

**Sources:**

| Source | Function | Notes |
|--------|----------|-------|
| Reddit | `fetch_reddit()` | Reads URLs from `thread_urls.txt` via PRAW |
| Hacker News | `fetch_hn(pages=20)` | Algolia API, 1000 hits/page |
| 4chan | `fetch_4chan()` | Boards: pol, int, v, g, sci — high-escalation examples |
| Wikipedia Talk | `fetch_wikipedia_talk(num_pages=50)` | Recent changes, Talk namespace |
| Stack Overflow | `fetch_stackoverflow(pages=10)` | SE API v2.3, sorted by votes |

**Filtering:** entries shorter than 10 chars or matching `[deleted]`/`[removed]` are dropped.

**Rate limiting:** exponential backoff (3s → 120s) on 429s; configurable per-source `delay`.

**Usage:**
```bash
python fetch_corpus.py
```

Reddit fetch is disabled by default in `main()` — uncomment `fetch_reddit(out)` to enable.

---

## Known Limitations / TODOs

- `IDDSModel` uses random (untrained) weights — needs fine-tuning on labeled discourse data.
- `update_state()` in the state machine is a placeholder; full transition logic is not yet formalized.
- `topic_multiplier` is hardcoded to `1.2` in `main.py`; should be derived from topic sensitivity scores.
- Inference runs comment-by-comment; batching would improve throughput.
- The sensitivity scalar `S` in P(E) is fixed at `1.0`; should map from discourse context.
