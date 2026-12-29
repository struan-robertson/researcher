"""Public paper library: identifier ingestion and duplicate reconciliation."""

from collections.abc import Mapping, Sequence
from dataclasses import replace

from researcher.identity import expanded_identifiers, metadata_matches
from researcher.storage import Candidate, Storage
from researcher.tasks import ModelTasks


class Library:
    """Coordinate ingestion and reconciliation over durable paper storage."""

    def __init__(self, storage: Storage, tasks: ModelTasks) -> None:
        self._storage = storage
        self._tasks = tasks

    def ingest(self, records: Sequence[Candidate]) -> tuple[str, ...]:
        """Retain a batch of candidates using identifiers alone.

        Returns one surviving paper ID per input, in input order, after merging
        multiple owners within the batch. No bibliographic comparison or model
        call runs here.
        """
        prepared = [
            (candidate, expanded_identifiers(candidate.identifiers))
            for candidate in records
        ]
        redirect: dict[str, str] = {}
        resolved: list[str] = []
        for candidate, expanded in prepared:
            local_id = (
                None
                if candidate.paper_id is None
                else _current(candidate.paper_id, redirect)
            )
            resolution = self._storage.retain_candidate(
                replace(candidate, identifiers=expanded, paper_id=local_id)
            )
            for absorbed in resolution.absorbed:
                redirect[absorbed] = resolution.paper_id
            resolved.append(resolution.paper_id)
        return tuple(_current(paper_id, redirect) for paper_id in resolved)

    async def reconcile(self) -> dict[str, str]:
        """Compare queued duplicate pairs and return absorbed paper redirects.

        New or changed papers are shortlisted and queued before the first model
        call. Pending comparisons drain one at a time; each decision updates its
        queue row or merges transactionally, so failures and cancellation leave
        remaining work intact. After a merge, any paper marked dirty is
        shortlisted immediately, before the next model call.
        """
        redirect: dict[str, str] = {}
        self._queue_new_comparisons()
        while pair := self._storage.peek_pending_comparison():
            first_id, second_id = pair
            if await self._tasks.same_work(first_id, second_id):
                survivor = self._storage.merge_papers(first_id, second_id)
                redirect[second_id] = survivor
                self._queue_new_comparisons()
            else:
                self._storage.record_distinct(first_id, second_id)
        return {
            absorbed: _current(absorber, redirect)
            for absorbed, absorber in redirect.items()
        }

    def _queue_new_comparisons(self) -> None:
        for paper_id in self._storage.pending_paper_ids():
            pairs = [
                pair
                for pair in self._storage.find_possible_duplicates(paper_id)
                if pair.exact_title or metadata_matches(pair.first, pair.second)
            ]
            self._storage.queue_comparisons(paper_id, pairs)


def _current(paper_id: str, redirect: Mapping[str, str]) -> str:
    while paper_id in redirect:
        paper_id = redirect[paper_id]
    return paper_id
