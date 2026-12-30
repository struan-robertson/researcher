# Researcher

A Python CLI for ML literature discovery with a persistent local paper library.
The CLI loads and validates research briefs and configuration; it does not perform research yet.
A separate library API provides persistent paper records and managed artefacts.
The system design is in [design.org](design.org).

## Usage

```sh
uv run researcher question.md
uv run researcher ./my-topic/ --max-papers 40 --time-limit 2h
uv run researcher question.md --config ./config.toml
```

Directory input reads its `question.md`.
Question IDs are SHA-256 hashes of the exact UTF-8 file bytes, independent of the file path and configuration overrides.

A research brief can describe the question and relevance criteria in prose.
The search-planning task generates up to ten short keyword queries by default.
It can return fewer when additional queries would only rephrase existing ones.
Set `max_initial_queries` in `config.toml` to change the limit to any positive integer.
Name starting papers anywhere in the brief, for example, “Start with Attention Is All You Need.”
For several papers, you can list titles, DOIs or other references under `## Seed papers`.
The evaluator uses context to distinguish starting papers from background citations and examples.
The CLI does not run search planning yet.

Configuration is read from `$XDG_CONFIG_HOME/researcher/config.toml` only when `XDG_CONFIG_HOME` is set and non-empty.
There is no home-directory fallback.
An unset configuration directory or missing default file uses built-in defaults; an explicitly supplied `--config` file must exist.
CLI options override TOML settings, which override built-in defaults:

```toml
max_papers = 25
time_limit = "1h"
max_initial_queries = 10
```

TOML is loaded into a typed `msgspec` schema, which rejects unknown settings and invalid field types.
`max_papers` must be a positive integer.
`time_limit` accepts a positive number followed by `s`, `m` or `h`, such as `45m` or `0.5h`.

## Model endpoints

The model client supports text-only, non-streaming OpenAI Chat Completions, Anthropic Messages and Gemini `generateContent`.
The CLI does not call it yet.
The default configuration is equivalent to:

```toml
[flash_model]
endpoint = "opencode"
model_id = "deepseek-v4.1-flash"

[evaluator_model]
endpoint = "opencode"
model_id = "mimo-v2.6-pro"

[endpoints.opencode]
api = "openai"
base_url = "https://opencode.ai/inference/go/openai/v1"
credential = "opencode"
api_key_env = "OPENCODE_API_KEY"
quota_scope = "opencode-go"

[endpoints.opencode.headers]
x-opencode-session = "ses_{conversation_id}"
```

The OpenCode defaults require a [Go subscription and a key with model request access](https://opencode.ai/docs/console/go/).
DeepSeek V4.1 Flash also requires **Global** under **Settings → Privacy → Regions** in the OpenCode workspace.
Researcher does not change that setting.

Put API keys in a separate `credentials.toml` next to the selected `config.toml`.
Without `--config`, the default location is `$XDG_CONFIG_HOME/researcher/credentials.toml`, even if `config.toml` does not exist.
For the OpenCode defaults, add this entry to `credentials.toml`:

```toml
opencode = "your-api-key"
```

On POSIX, create the file with owner-only permissions, such as `0600`, before adding the key.
The file contains plaintext keys; keep it out of version control.
Several endpoint profiles can refer to the same named credential.
If the optional `api_key_env` variable is set, it overrides the file key.
For automation, a profile can specify `api_key_env` without a named credential.

To use a different service, configure an endpoint and point one or both model roles at it.
Specifying `endpoints` replaces the default endpoint map, so include every endpoint that either role references.
The API format determines the path appended to `base_url` and the default authentication header:

| `api` | Native `base_url` | Appended path | Default `auth` |
| --- | --- | --- | --- |
| `openai` | `https://api.openai.com/v1` | `/chat/completions` | `bearer` |
| `anthropic` | `https://api.anthropic.com/v1` | `/messages` | `x-api-key` |
| `gemini` | `https://generativelanguage.googleapis.com/v1beta` | `/models/<model_id>:generateContent` | `x-goog-api-key` |

Local OpenAI-compatible servers such as llama.cpp can use `base_url = "http://127.0.0.1:8080/v1"`.
Use HTTPS for remote services so credentials and prompts are encrypted in transit.
Use `auth = "bearer"` where a gateway requires bearer authentication with a different API format.
Set `max_output_tokens` in a model role when a cap is needed; Anthropic Messages requires it.
Chat Completions sends an explicit cap as `max_completion_tokens`; check that your endpoint supports that field before setting it.
Anthropic Messages defaults to `anthropic-version: 2026-10-21`, which an endpoint can override in its headers.
Custom headers support `{conversation_id}`, which the client generates afresh for each model call.
Use the same `quota_scope` value on endpoint profiles that share a documented quota.
Automatic retries do not replay inference requests.

## OpenAlex adapter

The adapter searches works by keyword or title, finds works citing a given OpenAlex work, and looks up individual works by OpenAlex ID, DOI or arXiv ID. It does not write to the library or download PDFs. The CLI does not call it yet.

Supply an [OpenAlex API key](https://help.openalex.org/api/authentication/) and reuse the adapter across requests to share its quota and cooldowns:

```python
import os

import httpx

from researcher.http import HTTPClient
from researcher.openalex import OpenAlex

async with httpx.AsyncClient() as client:
    openalex = OpenAlex(HTTPClient(client), api_key=os.environ["OPENALEX_API_KEY"])
    page = await openalex.search("retrieval augmented generation")
    paper_ids = library.ingest(page.candidates)
    if page.next_cursor is not None:
        next_page = await openalex.search(
            "retrieval augmented generation", cursor=page.next_cursor
        )
        paper_ids += library.ingest(next_page.candidates)
```

Here `library` is a configured `Library`. Use the same query and page size with the returned cursor. A singleton lookup returns `None` for HTTP 404; request failures and incomplete search responses raise `OpenAlexError`.

## arXiv adapter

The adapter searches arXiv by keywords or title and looks up individual papers by arXiv ID. It returns library candidates without writing to storage or downloading PDFs. It requires no API key. The CLI does not call it yet.

Reuse one adapter instance for a run. It keeps requests at least three seconds apart and never has more than one request in flight, including retries:

```python
import httpx

from researcher.arxiv import ArXiv
from researcher.http import HTTPClient
from researcher.storage import Identifier

async with httpx.AsyncClient() as client:
    arxiv = ArXiv(HTTPClient(client))
    page = await arxiv.search("retrieval augmented generation")
    paper_ids = library.ingest(page.candidates)
    if page.next_start is not None:
        next_page = await arxiv.search(
            "retrieval augmented generation", start=page.next_start
        )
        paper_ids += library.ingest(next_page.candidates)
    candidate = await arxiv.get_work(Identifier("arxiv", "1706.03762"))
```

Here `library` is a configured `Library`. Use the same query and page size with `next_start`. The candidate returned by `get_work()` is `None` when arXiv has no matching entry. Request failures, incomplete pages and Atom error responses raise `ArXivError`.

## Semantic Scholar adapter

The adapter requests related-paper recommendations for one seed and enriches known identifiers in batches of up to 500. It does not provide keyword search or PDF locations, and it does not write to the library. The CLI does not call it yet.

An API key is optional. Pass one to send it in the `x-api-key` header. Reuse one adapter instance so recommendations and metadata requests share its one-second minimum interval:

```python
import os

import httpx

from researcher.http import HTTPClient
from researcher.semanticscholar import SemanticScholar
from researcher.storage import Identifier

async with httpx.AsyncClient() as client:
    semantic_scholar = SemanticScholar(
        HTTPClient(client),
        api_key=os.environ.get("SEMANTIC_SCHOLAR_API_KEY"),
    )
    recommendations = await semantic_scholar.recommend(
        Identifier("doi", "10.1000/seed"), limit=50
    )
    paper_ids = library.ingest(recommendations)
    enriched = await semantic_scholar.enrich(
        [
            Identifier("doi", "10.1000/seed"),
            Identifier("arxiv", "1706.03762"),
        ]
    )
    paper_ids += library.ingest(
        [candidate for candidate in enriched if candidate is not None]
    )
```

Here `library` is a configured `Library`. Recommendations are ordered by the provider and are not paginated. `enrich()` returns one item per requested identifier in the same order, with `None` where Semantic Scholar has no record. Recommendation requests retry rate limits and transient failures; batch metadata requests are not replayed because the API does not document replay safety.

## Library API

Pass a sequence of search results to `Library.ingest()` without looking them up or inserting them first.
The library checks normalised identifiers before creating a paper.
It reuses known records, fills missing bibliographic fields and retains snapshots from new providers.
To supply more information about a known paper, pass its library ID in `Candidate.paper_id` and call `ingest()` again.
Use the returned ID because a new identifier can link the paper to an older record.
Ingestion makes no model calls.

At the end of a discovery cycle, call `await library.reconcile()` before screening.
The library uses a SQLite index of title words to find possible duplicates of new or changed papers without loading the entire collection into memory.
It queues the pairs in SQLite before asking the flash model about them one at a time.
A merge redirects queued comparisons to the surviving paper.
If a model request fails, the pair stays in the queue for the next run.
The library reuses decisions that two papers are distinct across briefs until the evidence for either paper changes.
Filling a missing abstract or author list can prompt another comparison, but a new PDF location alone cannot.

For example, given a configured model client `models`:

```python
from researcher.library import Library
from researcher.storage import Candidate, Identifier, Storage
from researcher.tasks import ModelTasks

with Storage() as storage:
    library = Library(storage, ModelTasks(storage, models))
    results = [
        Candidate(identifiers=(Identifier("arxiv", "2301.12345v2"),)),
        Candidate(identifiers=(Identifier("doi", "10.48550/arXiv.2301.12345"),)),
    ]
    ids = library.ingest(results)
    assert ids[0] == ids[1]
    redirects = await library.reconcile()
```

`ingest()` returns a tuple of library IDs in the same order as the results.
The first result stores `2301.12345v2`, `2301.12345` and the article DOI `10.48550/arxiv.2301.12345`.
The second result matches that DOI, so the same library ID appears twice.
All arXiv versions share this DOI. A publisher DOI, if supplied, is stored separately.
If a result links two records by identifier, ingestion merges them even if the flash model previously judged them distinct.
Supply only identifiers for the work itself, never the identifiers of papers it cites.
`reconcile()` maps IDs removed during that pass to their final survivors.
If the pass is interrupted, completed merges persist but the next call only reports merges made during that call.

### Storage

`Storage()` uses `platformdirs` to select the per-user data directory containing `library.sqlite3` and `artefacts/<sha256>`.
On Linux, this is `$XDG_DATA_HOME/researcher`, or the standard XDG default `~/.local/share/researcher` when no valid data directory is set.
This data-directory fallback does not change configuration-file loading above.
Use `Storage(path)` to select a custom directory for tests or deliberate overrides.
The CLI does not open the library yet.

Use the ID returned by `ingest()` to attach an artefact to the paper:

```python
from researcher.library import Library
from researcher.storage import (
    ArtefactRole,
    Candidate,
    Identifier,
    SourceSnapshot,
    Storage,
)
from researcher.tasks import ModelTasks

with Storage() as storage:
    library = Library(storage, ModelTasks(storage, models))
    result = Candidate(
        identifiers=(Identifier("arxiv", "2301.12345v2"),),
        source=SourceSnapshot(
            provider="arxiv",
            metadata={"version": "v2"},
            pdf_locations=("https://arxiv.example/pdf/2301.12345v2",),
            url="https://arxiv.example/abs/2301.12345v2",
        ),
    )
    (paper_id,) = library.ingest([result])
    artefact_id = storage.add_artefact_bytes(
        paper_id,
        b"Extracted paper text",
        role=ArtefactRole.EXTRACTED_TEXT,
        media_type="text/plain",
    )
    artefact = storage.get_artefact(artefact_id)
    assert artefact is not None
    text = artefact.path.read_text(encoding="utf-8")
```

The library stores ordered author names, identifiers, paper sources and citation edges, with explicit monotonic enrichment promotion.
Author names use per-paper rows indexed for name-based lookup, without shared person identities.
`Paper.authors` remains an ordered tuple in returned values.
`storage.paper_sources(paper_id)` returns a `PaperSource` for each provider, with the paper ID, retrieval time and a `SourceSnapshot`.
Read the provider name, metadata, URL and ordered PDF locations from `source.snapshot`.
SQLite stores PDF locations as ordered child rows of the source; provider-specific metadata remains JSON because its contents are not used for SQL filtering.
Metadata-only sources have no location rows and return an empty location tuple.
Ingestion keeps the first snapshot from each provider, including its URL and PDF locations.
Alternative PDF locations remain recorded even when they are not downloaded.
Compact metadata stays in SQLite; PDFs, extracted text and full OpenReview discussion snapshots use managed artefacts.
Artefacts belong directly to papers, with at most one main PDF and one extracted-text artefact per paper, plus multiple supplementary artefacts.
Acquisition selects one usable main PDF and uses other PDF locations only as fallbacks.
`storage.paper_artefacts(paper_id)` returns `ArtefactLink` objects.
The link records the role, source and URL for that paper, while `link.artefact` describes the file, which several papers can share.
Use `storage.add_artefact_file()` to import a local file without changing the original.
The store manages temporary files internally before publishing artefacts under their content hashes.
`storage.find_possible_duplicates(paper_id)` returns a tuple of `DuplicatePair` objects.
Each pair contains two `PaperSummary` values, with the older library record first.

`storage.merge_papers(first_id, second_id)` combines two records already known to describe the same work.
Unlike identifier matching during ingestion, this direct call raises `LibraryError` if the records were judged distinct.
The first ID survives and its records win conflicts, including cached decisions, main documents and source snapshots from the same provider.
The merge transfers non-conflicting references and removes the second ID in one transaction.

### Cached decisions

Use `record_question()` to store a loaded brief by its content hash and `question_text()` to retrieve it.
`record_screening()` and `record_assessment()` retain the first completed result for each brief and paper, including rejections.
`get_screening()` and `get_assessment()` return `None` when no result is stored.
The evaluator must supply both an explanation and a suggested PDF filename for every approval.
Rejections retain neither field.
`decision_counts()` reports how many distinct questions checked and approved a paper at each of the two stages.

## Development

Use system Python 3.15:

```sh
uv sync --python /usr/bin/python3.15
uv run researcher --help
uv run researcher --version
```

The package also supports `uv run python -m researcher --help`.

Run checks:

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv build
```
