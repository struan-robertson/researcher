import asyncio
import json
from collections.abc import Awaitable, Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest

from researcher.config import (
    DEFAULT_MAX_INITIAL_QUERIES,
    EndpointSettings,
    ModelSettings,
    Settings,
)
from researcher.http import HTTPClient
from researcher.library import ArtefactRole, Library
from researcher.models import ModelClient, ModelError
from researcher.question import Question
from researcher.tasks import (
    ASSESSMENT_PROMPT_VERSION,
    SCREENING_PROMPT_VERSION,
    AssessmentResult,
    ModelTasks,
    SearchPlan,
    TaskError,
)

_ENDPOINT = "relay"
_HANDLER = Callable[[httpx.Request], httpx.Response | Awaitable[httpx.Response]]

BRIEF = "# Question\n\nWhich sparse-routing methods hold accuracy at scale?\n"
TEXT = "Full extracted text of the retained paper. TEXT-SENTINEL repeated prose."
EXPLANATION = "Directly measures held-out accuracy for sparse routing at scale."


@pytest.fixture(autouse=True)
def api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RELAY_KEY", "relay-key")


@pytest.fixture
def library(tmp_path: Path) -> Iterator[Library]:
    with Library(tmp_path / "library") as library:
        yield library


class Recorder:
    """Mock transport that returns queued replies and records each request."""

    def __init__(self, *replies: str | httpx.Response) -> None:
        self.replies = list(replies)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, httpx.Response):
            return reply
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": reply},
                    }
                ]
            },
        )


def _settings() -> Settings:
    return Settings(
        endpoints={
            _ENDPOINT: EndpointSettings(
                api="openai",
                base_url="https://relay.test/v1",
                api_key_env="RELAY_KEY",
            )
        },
        flash_model=ModelSettings(_ENDPOINT, "flash-model"),
        evaluator_model=ModelSettings(_ENDPOINT, "eval-model"),
    )


def run(
    library: Library,
    handler: _HANDLER,
    action: Callable[[ModelTasks], Awaitable[Any]],
) -> Any:
    async def main() -> Any:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as session:
            models = ModelClient(HTTPClient(session, total_timeout=30.0), _settings())
            return await action(ModelTasks(library, models))

    return asyncio.run(main())


def request_payload(request: httpx.Request) -> dict[str, Any]:
    """Return the JSON data of the single user message in a request body."""
    body = json.loads(request.content)
    [turn] = [m for m in body["messages"] if m["role"] == "user"]
    data = json.loads(turn["content"])
    assert isinstance(data, dict)
    return data


def request_system(request: httpx.Request) -> str:
    body = json.loads(request.content)
    [turn] = [m for m in body["messages"] if m["role"] == "system"]
    return turn["content"]


def record_question(library: Library, question_id: str = "q1") -> str:
    library.record_question(Question(question_id, BRIEF, Path("question.md")))
    return question_id


def record_brief(library: Library, text: str, question_id: str = "q1") -> str:
    library.record_question(Question(question_id, text, Path("question.md")))
    return question_id


def add_text_paper(
    library: Library,
    *,
    title: str = "Sparse routing at scale",
    abstract: str = "A study of sparse routing accuracy.",
    authors: tuple[str, ...] = ("Ada Lovelace",),
    published: str = "2023-05-01",
    text: bytes = TEXT.encode(),
) -> str:
    paper_id = library.add_paper(
        title=title, abstract=abstract, authors=authors, published=published
    )
    library.add_artefact_bytes(
        paper_id,
        text,
        role=ArtefactRole.EXTRACTED_TEXT,
        media_type="text/plain",
        source="arxiv",
    )
    return paper_id


def add_approved_paper(
    library: Library,
    question_id: str,
    title: str,
    *,
    explanation: str = EXPLANATION,
) -> str:
    paper_id = add_text_paper(library, title=title)
    library.record_assessment(
        question_id,
        paper_id,
        True,
        model_id="eval-model",
        prompt_version=ASSESSMENT_PROMPT_VERSION,
        explanation=explanation,
        pdf_filename=None,
    )
    return paper_id


def test_prompt_versions_are_nonblank_strings() -> None:
    for version in (SCREENING_PROMPT_VERSION, ASSESSMENT_PROMPT_VERSION):
        assert isinstance(version, str)
        assert version.strip()


def test_same_work_sends_retained_metadata_and_versions(library: Library) -> None:
    first = library.add_paper(
        title="Attention Is All You Need",
        abstract="A transformer architecture.",
        authors=("Ashish Vaswani", "Noam Shazeer"),
        published="2017-06-12",
    )
    second = library.add_paper(
        title="Attention Is All You Need",
        abstract="The transformer, camera ready.",
        authors=("A. Vaswani",),
        published="2017-06-12",
    )
    library.record_source(first, "arxiv", {"id": "1706.03762", "version": "v5"})
    library.record_source(
        second,
        "openreview",
        {
            "forum": "forum-1",
            "revision": "v3",
            "decision": "Accept (poster)",
            "venue": "Synthetic Conference 2024",
        },
    )
    recorder = Recorder('{"same_work": true}')

    assert run(library, recorder, lambda tasks: tasks.same_work(first, second)) is True

    [request] = recorder.requests
    body = json.loads(request.content)
    assert body["model"] == "flash-model"
    payload = request_payload(request)
    assert set(payload) == {"first", "second"}
    assert payload["first"] == {
        "title": "Attention Is All You Need",
        "authors": ["Ashish Vaswani", "Noam Shazeer"],
        "published": "2017-06-12",
        "abstract": "A transformer architecture.",
        "versions": [{"provider": "arxiv", "label": "version", "value": "v5"}],
    }
    assert payload["second"]["versions"] == [
        {"provider": "openreview", "label": "revision", "value": "v3"}
    ]
    # Publication evidence belongs to assessment, not duplicate detection.
    assert "Accept (poster)" not in json.dumps(payload)
    assert "brief" not in payload
    system = request_system(request)
    assert "research criteria" in system
    assert "do not search" in system


def test_same_work_requires_both_papers(library: Library) -> None:
    paper_id = library.add_paper(title="Known paper")
    recorder = Recorder('{"same_work": false}')

    with pytest.raises(TaskError, match="paper not found: missing"):
        run(library, recorder, lambda tasks: tasks.same_work(paper_id, "missing"))

    assert recorder.requests == []


@pytest.mark.parametrize(
    "reply",
    [
        '{"same_work": 1}',
        '{"same_work": "true"}',
        '{"same_work": true, "reason": "same title"}',
        '```json\n{"same_work": true}\n```',
        '{"same_work": true} The two records match.',
        "[]",
    ],
)
def test_same_work_rejects_unusable_replies(library: Library, reply: str) -> None:
    first = library.add_paper(title="First paper")
    second = library.add_paper(title="First paper")
    recorder = Recorder(reply)

    with pytest.raises(TaskError) as caught:
        run(library, recorder, lambda tasks: tasks.same_work(first, second))

    message = str(caught.value)
    assert "did not match the required JSON object" in message
    assert reply not in message
    assert "malformed" not in message
    assert caught.value.__cause__ is None
    assert len(recorder.requests) == 1


def test_screening_sends_brief_and_basic_metadata_only(library: Library) -> None:
    question_id = record_question(library)
    paper_id = library.add_paper(
        title="Sparse routing at scale",
        abstract="A study of sparse routing accuracy.",
        authors=("Ada Lovelace",),
        published="2023-05-01",
    )
    library.record_source(
        paper_id,
        "openreview",
        {"decision": "Accept (poster)", "venue": "Synthetic Conference 2024"},
    )
    library.add_artefact_bytes(
        paper_id,
        TEXT.encode(),
        role=ArtefactRole.EXTRACTED_TEXT,
        media_type="text/plain",
    )
    library.add_artefact_bytes(
        paper_id, b"%PDF-1.7 PDF-SENTINEL", role=ArtefactRole.PDF
    )
    recorder = Recorder('{"passed": true}')

    assert run(library, recorder, lambda tasks: tasks.screen(question_id, paper_id))

    [request] = recorder.requests
    assert json.loads(request.content)["model"] == "flash-model"
    payload = request_payload(request)
    assert set(payload) == {"brief", "paper"}
    assert payload["brief"] == BRIEF
    assert payload["paper"] == {
        "title": "Sparse routing at scale",
        "authors": ["Ada Lovelace"],
        "published": "2023-05-01",
        "abstract": "A study of sparse routing accuracy.",
    }
    body = request.content.decode()
    assert "TEXT-SENTINEL" not in body
    assert "PDF-SENTINEL" not in body
    assert "Accept (poster)" not in body


def test_screening_allows_an_absent_abstract(library: Library) -> None:
    question_id = record_question(library)
    paper_id = library.add_paper(title="Citation-only record")
    recorder = Recorder('{"passed": false}')

    assert not run(library, recorder, lambda tasks: tasks.screen(question_id, paper_id))

    payload = request_payload(recorder.requests[0])
    assert payload["paper"] == {"title": "Citation-only record"}


def test_screening_requires_a_nonblank_title(library: Library) -> None:
    question_id = record_question(library)
    blank = library.add_paper(title="   ", abstract="No usable title.")
    absent = library.add_paper(abstract="No title at all.")
    recorder = Recorder('{"passed": true}', '{"passed": true}')

    def screen(paper_id: str) -> bool:
        return run(library, recorder, lambda tasks: tasks.screen(question_id, paper_id))

    for paper_id in (blank, absent):
        with pytest.raises(TaskError, match="no title to screen"):
            screen(paper_id)

    assert recorder.requests == []


def test_screening_requires_the_brief(library: Library) -> None:
    paper_id = library.add_paper(title="Known paper")
    recorder = Recorder('{"passed": true}')

    with pytest.raises(TaskError, match="question not found: missing"):
        run(library, recorder, lambda tasks: tasks.screen("missing", paper_id))

    assert recorder.requests == []


@pytest.mark.parametrize(
    "reply",
    ['{"passed": 0}', '{"passed": true, "reason": "relevant"}', '{"passed": true} ok'],
)
def test_screening_rejects_unusable_replies(library: Library, reply: str) -> None:
    question_id = record_question(library)
    paper_id = library.add_paper(title="Known paper")
    recorder = Recorder(reply)

    with pytest.raises(TaskError, match="did not match the required JSON object"):
        run(library, recorder, lambda tasks: tasks.screen(question_id, paper_id))

    assert len(recorder.requests) == 1


def test_assessment_sends_retained_evidence_and_supplements(library: Library) -> None:
    question_id = record_question(library)
    paper_id = add_text_paper(library)
    library.record_source(
        paper_id,
        "openreview",
        {
            "forum": "forum-1",
            "submission_number": 17,
            "publication_status": "Published",
            "peer_review_status": "Peer reviewed",
            "venue": "Synthetic Conference 2024",
            "decision": "Accept (poster)",
            "reviews": [{"rating": 8}],
        },
    )
    library.record_source(
        paper_id,
        "openalex",
        {
            "id": "W000000001",
            "venue": {"display_name": "Raw venue object"},
            "publication_status": "  ",
        },
    )
    library.add_artefact_bytes(
        paper_id,
        json.dumps({"notes": [{"review": "SUPPLEMENT-SENTINEL"}]}).encode(),
        role=ArtefactRole.SUPPLEMENTARY,
        media_type="application/json",
        source="openreview",
    )
    library.add_artefact_bytes(
        paper_id,
        b"meta-review text",
        role=ArtefactRole.SUPPLEMENTARY,
        media_type="text/plain; charset=utf-8",
        source="openreview",
    )
    library.add_artefact_bytes(
        paper_id,
        b"%PDF-1.7 PDF-SENTINEL",
        role=ArtefactRole.PDF,
        media_type="application/pdf",
    )
    library.add_artefact_bytes(
        paper_id,
        b"\x00BINARY-SENTINEL",
        role=ArtefactRole.SUPPLEMENTARY,
        media_type="application/octet-stream",
    )
    recorder = Recorder(
        '{"surface": true, "explanation": "Strong match.",'
        ' "pdf_filename": "Sparse routing at scale.pdf"}'
    )

    result = run(library, recorder, lambda tasks: tasks.assess(question_id, paper_id))

    assert result == AssessmentResult(
        surface=True,
        explanation="Strong match.",
        pdf_filename="Sparse routing at scale.pdf",
    )
    [request] = recorder.requests
    assert json.loads(request.content)["model"] == "eval-model"
    payload = request_payload(request)
    assert set(payload) == {
        "brief",
        "paper",
        "publication_evidence",
        "text",
        "supplementary",
    }
    assert payload["brief"] == BRIEF
    assert payload["text"] == TEXT
    assert payload["publication_evidence"] == [
        {"provider": "openreview", "label": "publication_status", "value": "Published"},
        {
            "provider": "openreview",
            "label": "peer_review_status",
            "value": "Peer reviewed",
        },
        {
            "provider": "openreview",
            "label": "venue",
            "value": "Synthetic Conference 2024",
        },
        {"provider": "openreview", "label": "decision", "value": "Accept (poster)"},
    ]
    # The library orders artefacts by content hash, so compare by content.
    assert {
        supplement["text"]: supplement for supplement in payload["supplementary"]
    } == {
        '{"notes": [{"review": "SUPPLEMENT-SENTINEL"}]}': {
            "source": "openreview",
            "media_type": "application/json",
            "text": '{"notes": [{"review": "SUPPLEMENT-SENTINEL"}]}',
        },
        "meta-review text": {
            "source": "openreview",
            "media_type": "text/plain; charset=utf-8",
            "text": "meta-review text",
        },
    }
    body = request.content.decode()
    assert "PDF-SENTINEL" not in body
    assert "BINARY-SENTINEL" not in body
    assert "submission_number" not in body
    assert "W000000001" not in body
    assert "research criteria" in request_system(request)
    # The task layer returns results without recording decisions.
    assert library.get_assessment(question_id, paper_id) is None
    assert library.decision_counts(paper_id).assessed == 0


def test_assessment_requires_retained_extracted_text(library: Library) -> None:
    question_id = record_question(library)
    paper_id = library.add_paper(title="Metadata only")
    recorder = Recorder('{"surface": false}')

    with pytest.raises(TaskError, match="no retained extracted text"):
        run(library, recorder, lambda tasks: tasks.assess(question_id, paper_id))

    assert recorder.requests == []


def test_assessment_requires_nonblank_extracted_text(library: Library) -> None:
    question_id = record_question(library)
    paper_id = add_text_paper(library, text=b" \n\t ")
    recorder = Recorder('{"surface": false}')

    with pytest.raises(TaskError, match="extracted text is blank"):
        run(library, recorder, lambda tasks: tasks.assess(question_id, paper_id))

    assert recorder.requests == []


def test_assessment_rejects_unreadable_extracted_text(library: Library) -> None:
    question_id = record_question(library)
    paper_id = add_text_paper(library, text=b"\xff\xfe not UTF-8")
    recorder = Recorder('{"surface": false}')

    with pytest.raises(TaskError, match="not valid UTF-8"):
        run(library, recorder, lambda tasks: tasks.assess(question_id, paper_id))

    assert recorder.requests == []


def test_assessment_rejects_an_unreadable_supplement(library: Library) -> None:
    question_id = record_question(library)
    paper_id = add_text_paper(library)
    library.add_artefact_bytes(
        paper_id,
        b"\xff\xfe corrupt supplement",
        role=ArtefactRole.SUPPLEMENTARY,
        media_type="application/json",
        source="openreview",
    )
    recorder = Recorder('{"surface": false}')

    with pytest.raises(TaskError, match="not valid UTF-8"):
        run(library, recorder, lambda tasks: tasks.assess(question_id, paper_id))

    assert recorder.requests == []


@pytest.mark.parametrize(
    "reply",
    [
        '{"surface": true, "pdf_filename": "Paper.pdf"}',
        '{"surface": true, "explanation": "   ", "pdf_filename": "Paper.pdf"}',
        '{"surface": "yes", "explanation": "Relevant.", "pdf_filename": "Paper.pdf"}',
        '{"surface": true, "explanation": "Relevant.", "pdf_filename": "Paper.pdf",'
        ' "score": 8}',
        '{"surface": true, "explanation": "Relevant.", "pdf_filename": "Paper.pdf"}'
        " trailing",
    ],
)
def test_assessment_rejects_unusable_replies(library: Library, reply: str) -> None:
    question_id = record_question(library)
    paper_id = add_text_paper(library)
    recorder = Recorder(reply)

    with pytest.raises(TaskError):
        run(library, recorder, lambda tasks: tasks.assess(question_id, paper_id))

    assert len(recorder.requests) == 1
    assert library.get_assessment(question_id, paper_id) is None


@pytest.mark.parametrize(
    "reply",
    [
        '{"surface": false, "explanation": "Not relevant to the brief."}',
        '{"surface": false, "pdf_filename": "paper.pdf"}',
    ],
)
def test_assessment_rejects_content_on_a_rejection(
    library: Library, reply: str
) -> None:
    question_id = record_question(library)
    paper_id = add_text_paper(library)
    recorder = Recorder(reply)

    with pytest.raises(TaskError, match="rejected the paper but carried"):
        run(library, recorder, lambda tasks: tasks.assess(question_id, paper_id))

    assert len(recorder.requests) == 1


@pytest.mark.parametrize(
    "reply",
    [
        '{"surface": true, "explanation": "Relevant."}',
        '{"surface": true, "explanation": "Relevant.", "pdf_filename": "   "}',
        '{"surface": true, "explanation": "Relevant.", "pdf_filename": null}',
    ],
)
def test_assessment_requires_a_filename_on_approval(
    library: Library, reply: str
) -> None:
    question_id = record_question(library)
    paper_id = add_text_paper(library)
    recorder = Recorder(reply)

    with pytest.raises(TaskError, match="without a PDF filename"):
        run(library, recorder, lambda tasks: tasks.assess(question_id, paper_id))

    assert library.get_assessment(question_id, paper_id) is None


@pytest.mark.parametrize("reply", ['{"surface": false}', '\n  {"surface": false}\n'])
def test_assessment_returns_a_rejection(library: Library, reply: str) -> None:
    question_id = record_question(library)
    paper_id = add_text_paper(library)
    recorder = Recorder(reply)

    result = run(library, recorder, lambda tasks: tasks.assess(question_id, paper_id))

    assert result == AssessmentResult(surface=False)


def test_assessment_requires_the_brief(library: Library) -> None:
    paper_id = add_text_paper(library)
    recorder = Recorder('{"surface": false}')

    with pytest.raises(TaskError, match="question not found: missing"):
        run(library, recorder, lambda tasks: tasks.assess("missing", paper_id))

    assert recorder.requests == []


def test_model_errors_propagate_unchanged(library: Library) -> None:
    question_id = record_question(library)
    paper_id = add_text_paper(library)
    recorder = Recorder(httpx.Response(500, text="server error"))

    with pytest.raises(ModelError) as caught:
        run(library, recorder, lambda tasks: tasks.assess(question_id, paper_id))

    assert not isinstance(caught.value, TaskError)
    assert len(recorder.requests) == 1
    assert library.get_assessment(question_id, paper_id) is None


def test_cancellation_propagates(library: Library) -> None:
    question_id = record_question(library)
    paper_id = add_text_paper(library)

    def handler(request: httpx.Request) -> httpx.Response:
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        run(library, handler, lambda tasks: tasks.assess(question_id, paper_id))

    assert library.get_assessment(question_id, paper_id) is None


def test_allocation_uses_approvals_in_caller_order(library: Library) -> None:
    question_id = record_question(library)
    first = add_approved_paper(library, question_id, "First approved paper")
    second = add_approved_paper(
        library, question_id, "Second approved paper", explanation="Weaker match."
    )
    recorder = Recorder('{"weights": [7, 2]}')

    weights = run(
        library,
        recorder,
        lambda tasks: tasks.allocate_attention(question_id, [second, first]),
    )

    assert weights == (7, 2)
    [request] = recorder.requests
    assert json.loads(request.content)["model"] == "eval-model"
    payload = request_payload(request)
    assert set(payload) == {"brief", "papers"}
    assert payload["brief"] == BRIEF
    assert [paper["title"] for paper in payload["papers"]] == [
        "Second approved paper",
        "First approved paper",
    ]
    assert [paper["explanation"] for paper in payload["papers"]] == [
        "Weaker match.",
        EXPLANATION,
    ]
    assert "research criteria" in request_system(request)


def test_allocation_accepts_an_empty_shortlist_without_a_stored_brief(
    library: Library,
) -> None:
    question_id = "missing"
    recorder = Recorder()

    assert (
        run(library, recorder, lambda tasks: tasks.allocate_attention(question_id, []))
        == ()
    )
    assert recorder.requests == []


def test_allocation_requires_approved_papers(library: Library) -> None:
    question_id = record_question(library)
    approved = add_approved_paper(library, question_id, "Approved paper")
    rejected = add_text_paper(library, title="Rejected paper")
    library.record_assessment(
        question_id,
        rejected,
        False,
        model_id="eval-model",
        prompt_version=ASSESSMENT_PROMPT_VERSION,
    )
    unassessed = add_text_paper(library, title="Unassessed paper")
    recorder = Recorder('{"weights": [1, 1]}', '{"weights": [1, 1]}')

    def allocate(paper_id: str) -> tuple[int, ...]:
        return run(
            library,
            recorder,
            lambda tasks: tasks.allocate_attention(question_id, [approved, paper_id]),
        )

    for paper_id in (rejected, unassessed):
        with pytest.raises(TaskError, match="not approved"):
            allocate(paper_id)

    with pytest.raises(TaskError, match="paper not found"):
        allocate("missing")

    assert recorder.requests == []


def test_allocation_rejects_repeated_paper_ids(library: Library) -> None:
    question_id = record_question(library)
    paper_id = add_approved_paper(library, question_id, "Approved paper")
    recorder = Recorder('{"weights": [1, 1]}')

    with pytest.raises(TaskError, match="repeated paper ID"):
        run(
            library,
            recorder,
            lambda tasks: tasks.allocate_attention(question_id, [paper_id, paper_id]),
        )

    assert recorder.requests == []


@pytest.mark.parametrize(
    ("reply", "detail"),
    [
        ('{"weights": [3]}', "one weight per paper: 1 for 2"),
        ('{"weights": [3, 2, 1]}', "one weight per paper: 3 for 2"),
        ('{"weights": [3, -2]}', "negative weight"),
        ('{"weights": [0, 0]}', "total more than zero"),
        ('{"weights": [3.5, 2]}', "did not match the required JSON object"),
        ('{"weights": [3, 2], "total": 5}', "did not match the required JSON object"),
    ],
)
def test_allocation_rejects_unusable_weights(
    library: Library, reply: str, detail: str
) -> None:
    question_id = record_question(library)
    paper_ids = [
        add_approved_paper(library, question_id, "First approved paper"),
        add_approved_paper(library, question_id, "Second approved paper"),
    ]
    recorder = Recorder(reply)

    with pytest.raises(TaskError, match=detail):
        run(
            library,
            recorder,
            lambda tasks: tasks.allocate_attention(question_id, paper_ids),
        )

    assert len(recorder.requests) == 1


def numbered_queries(count: int) -> list[str]:
    """Return ``count`` distinct provider-neutral queries."""
    return [f"search phrase {n}" for n in range(1, count + 1)]


def plan_reply(queries: Sequence[str], seeds: Sequence[str] = ()) -> str:
    """Return a search planning reply carrying the given queries and seeds."""
    return json.dumps({"queries": list(queries), "seeds": list(seeds)})


def test_plan_search_sends_full_brief_unchanged_including_fences(
    library: Library,
) -> None:
    brief = (
        "# Question\n\n"
        "Which sparse-routing methods hold accuracy at scale?\n\n"
        "## Scope\n\n"
        "Compare mixture-of-experts routing with dense baselines.\n"
        "Background: Shazeer et al. (2017) is cited but not designated.\n\n"
        "```text\n"
        "## Seed papers\n"
        "- DOI: 10.1000/example\n"
        "```\n\n"
        "## Seed papers   \n\n"
        "- DOI: 10.1000/xyz\n"
        "- Attention Is All You Need\n"
    )
    question_id = record_brief(library, brief)
    queries = ["sparse routing accuracy", "mixture of experts", *numbered_queries(8)]
    recorder = Recorder(
        plan_reply(queries, ["DOI: 10.1000/xyz", "Attention Is All You Need"])
    )

    result = run(library, recorder, lambda tasks: tasks.plan_search(question_id))

    assert result == SearchPlan(
        queries=tuple(queries),
        seeds=("DOI: 10.1000/xyz", "Attention Is All You Need"),
    )
    assert isinstance(result.queries, tuple)
    assert isinstance(result.seeds, tuple)
    with pytest.raises(AttributeError):
        result.queries = ()  # type: ignore[misc]
    [request] = recorder.requests
    assert json.loads(request.content)["model"] == "eval-model"
    payload = request_payload(request)
    assert payload == {"brief": brief}
    system = request_system(request)
    assert (
        "Generate up to 10 distinct, complementary keyword queries covering the "
        "research brief." in system
    )
    assert (
        "Each query should have a reasonable prospect of retrieving relevant papers "
        "that the others would miss." in system
    )
    assert (
        "Use fewer queries when additional searches would merely rephrase existing "
        "ones." in system
    )
    assert "Do not attempt to fill the available quota." in system
    assert "Return at least one query." in system
    assert "provider-neutral" in system
    assert "one to six" not in system


def test_plan_search_prompt_describes_seed_intent(library: Library) -> None:
    question_id = record_question(library)
    recorder = Recorder(plan_reply(numbered_queries(1)))

    run(library, recorder, lambda tasks: tasks.plan_search(question_id))

    system = request_system(recorder.requests[0]).lower()
    assert "starting papers" in system
    assert "prose" in system
    assert "title" in system
    assert "doi" in system
    assert "seed papers" in system
    assert "fenced" in system
    assert "identifier and copy it exactly" in system
    assert "capitalisation" in system
    assert "per seed" in system
    assert "invent" in system
    assert "incidental" in system
    assert "examples" in system
    assert "background" in system
    assert "empty" in system


def test_plan_search_defaults_to_ten_maximum_queries(library: Library) -> None:
    question_id = record_question(library)
    queries = numbered_queries(10)
    recorder = Recorder(plan_reply(queries))

    result = run(library, recorder, lambda tasks: tasks.plan_search(question_id))

    assert DEFAULT_MAX_INITIAL_QUERIES == 10
    assert result.queries == tuple(queries)
    system = request_system(recorder.requests[0])
    assert "Generate up to 10 distinct, complementary keyword queries" in system
    assert len(recorder.requests) == 1


@pytest.mark.parametrize(
    ("max_queries", "returned"),
    [(10, 1), (10, 4), (10, 10), (12, 1), (12, 12), (3, 2)],
)
def test_plan_search_accepts_up_to_the_configured_maximum(
    library: Library, max_queries: int, returned: int
) -> None:
    question_id = record_question(library)
    queries = numbered_queries(returned)
    recorder = Recorder(plan_reply(queries))

    result = run(
        library,
        recorder,
        lambda tasks: tasks.plan_search(question_id, max_queries=max_queries),
    )

    assert result.queries == tuple(queries)
    system = request_system(recorder.requests[0])
    assert (
        f"Generate up to {max_queries} distinct, complementary keyword queries"
        in system
    )
    assert len(recorder.requests) == 1


def test_plan_search_rejects_an_empty_query_list(library: Library) -> None:
    question_id = record_question(library)
    recorder = Recorder(plan_reply([]))

    with pytest.raises(TaskError, match="at least one query: 0"):
        run(library, recorder, lambda tasks: tasks.plan_search(question_id))

    assert len(recorder.requests) == 1


@pytest.mark.parametrize("max_queries", [3, 10, 12])
def test_plan_search_trims_excess_queries_in_order(
    library: Library, max_queries: int
) -> None:
    question_id = record_question(library)
    queries = numbered_queries(max_queries + 2)
    recorder = Recorder(plan_reply([*queries, "", queries[0]]))

    result = run(
        library,
        recorder,
        lambda tasks: tasks.plan_search(question_id, max_queries=max_queries),
    )

    assert result.queries == tuple(queries[:max_queries])
    assert len(recorder.requests) == 1


@pytest.mark.parametrize("count", [0, -1])
def test_plan_search_rejects_a_nonpositive_maximum_query_count(
    library: Library, count: int
) -> None:
    recorder = Recorder(plan_reply(numbered_queries(1)))

    # The limit is rejected before the brief is read, so no question is needed.
    with pytest.raises(
        TaskError, match=f"maximum query count must be positive: {count}"
    ):
        run(
            library,
            recorder,
            lambda tasks: tasks.plan_search("missing", max_queries=count),
        )

    assert recorder.requests == []


def test_plan_search_preserves_query_wording_and_accepts_literal_seeds(
    library: Library,
) -> None:
    brief = (
        "# Question\n\n"
        "How do sparse routers scale?\n\n"
        "## Seed papers\n"
        "10.1000/xyz\n"
        "Attention Is All You Need\n"
    )
    question_id = record_brief(library, brief)
    queries = ["  Sparse   routing  ", "Mixture of Experts", *numbered_queries(8)]
    recorder = Recorder(
        plan_reply(queries, ["10.1000/xyz", "Attention Is All You Need"])
    )

    result = run(library, recorder, lambda tasks: tasks.plan_search(question_id))

    assert result.queries == tuple(
        ["Sparse   routing", "Mixture of Experts", *numbered_queries(8)]
    )
    assert result.seeds == ("10.1000/xyz", "Attention Is All You Need")
    assert request_payload(recorder.requests[0]) == {"brief": brief}


def test_plan_search_requires_the_brief(library: Library) -> None:
    recorder = Recorder(plan_reply(numbered_queries(10)))

    with pytest.raises(TaskError, match="question not found: missing"):
        run(library, recorder, lambda tasks: tasks.plan_search("missing"))

    assert recorder.requests == []


def test_plan_search_accepts_an_empty_seed_list(library: Library) -> None:
    brief = (
        "# Question\n\n"
        "Which sparse-routing methods hold accuracy at scale?\n\n"
        "Background: Smith et al. (2021), DOI 10.5555/incidental.\n"
    )
    question_id = record_brief(library, brief)
    recorder = Recorder(plan_reply(numbered_queries(10)))

    result = run(library, recorder, lambda tasks: tasks.plan_search(question_id))

    assert result.seeds == ()
    assert request_payload(recorder.requests[0]) == {"brief": brief}


def test_plan_search_accepts_prose_designated_seeds_without_a_heading(
    library: Library,
) -> None:
    brief = (
        "# Question\n\n"
        "How do sparse routers scale?\n\n"
        "Start from Attention Is All You Need (DOI: 10.1000/xyz) and 10.1000/abc.\n"
    )
    question_id = record_brief(library, brief)
    seeds = ["Attention Is All You Need", "DOI: 10.1000/xyz"]
    recorder = Recorder(plan_reply(numbered_queries(10), seeds))

    result = run(library, recorder, lambda tasks: tasks.plan_search(question_id))

    assert result.seeds == tuple(seeds)
    assert request_payload(recorder.requests[0]) == {"brief": brief}


def test_plan_search_accepts_a_cleaned_up_seed_title(library: Library) -> None:
    brief = "Start with ‘attention is   all you need’."
    question_id = record_brief(library, brief)
    recorder = Recorder(
        plan_reply(["transformer attention"], ["Attention Is All You Need"])
    )

    result = run(library, recorder, lambda tasks: tasks.plan_search(question_id))

    assert result.seeds == ("Attention Is All You Need",)


@pytest.mark.parametrize(
    ("seeds", "expected"),
    [
        (["", " \t"], ()),
        (
            [" 10.1000/xyz ", "  ", "\nSparse routing "],
            ("10.1000/xyz", "Sparse routing"),
        ),
    ],
)
def test_plan_search_trims_seeds_and_discards_blanks(
    library: Library, seeds: list[str], expected: tuple[str, ...]
) -> None:
    question_id = record_brief(library, "Start with 10.1000/xyz and Sparse routing.")
    recorder = Recorder(plan_reply(["sparse routers"], seeds))

    result = run(library, recorder, lambda tasks: tasks.plan_search(question_id))

    assert result.seeds == expected
    assert result.queries == ("sparse routers",)


@pytest.mark.parametrize(
    ("reply", "detail"),
    [
        ('{"queries": "sparse routing", "seeds": []}', "did not match"),
        (
            json.dumps({"queries": numbered_queries(10), "seeds": "none"}),
            "did not match",
        ),
        (json.dumps({"queries": numbered_queries(10)}), "did not match"),
        (
            json.dumps({"queries": numbered_queries(10), "seeds": [], "notes": ""}),
            "did not match",
        ),
        ('{"queries": [1], "seeds": []}', "did not match"),
        (plan_reply([]), "at least one query: 0"),
        (plan_reply([*numbered_queries(9), "   "]), "blank query"),
        (
            plan_reply(["Sparse Routing", "sparse   routing", *numbered_queries(8)]),
            "repeated query",
        ),
    ],
)
def test_plan_search_rejects_unusable_replies(
    library: Library, reply: str, detail: str
) -> None:
    question_id = record_question(library)
    recorder = Recorder(reply)

    with pytest.raises(TaskError, match=detail):
        run(library, recorder, lambda tasks: tasks.plan_search(question_id))

    assert len(recorder.requests) == 1
