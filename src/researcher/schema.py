"""SQLite schema and shared storage vocabularies."""

from enum import StrEnum

SCHEMA_VERSION = 1


class EnrichmentLevel(StrEnum):
    """The highest completeness level a paper has reached."""

    DISCOVERY = "discovery"
    SCREENING_READY = "screening_ready"
    ASSESSMENT_READY = "assessment_ready"
    READING_READY = "reading_ready"


class ArtefactRole(StrEnum):
    """How a retained artefact is used as an input."""

    PDF = "pdf"
    EXTRACTED_TEXT = "extracted_text"
    SUPPLEMENTARY = "supplementary"


# A paper selects one main PDF and reuses its extracted text; anything else is
# supplementary. The database enforces the limit on the two main roles.
_MAIN_ROLES = (ArtefactRole.PDF, ArtefactRole.EXTRACTED_TEXT)


def _schema() -> tuple[str, ...]:
    levels = ", ".join(f"'{level.value}'" for level in EnrichmentLevel)
    roles = ", ".join(f"'{role.value}'" for role in ArtefactRole)
    main_roles = ", ".join(f"'{role.value}'" for role in _MAIN_ROLES)
    return (
        f"""
        CREATE TABLE papers (
            paper_id TEXT PRIMARY KEY,
            title TEXT,
            title_tokens TEXT NOT NULL DEFAULT '',
            title_word_count INTEGER NOT NULL DEFAULT 0
                CHECK (title_word_count >= 0),
            abstract TEXT,
            published TEXT,
            enrichment_level TEXT NOT NULL
                DEFAULT '{EnrichmentLevel.DISCOVERY.value}'
                CHECK (enrichment_level IN ({levels})),
            needs_reconciliation INTEGER NOT NULL DEFAULT 1
                CHECK (needs_reconciliation IN (0, 1)),
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """,
        """
        CREATE INDEX papers_pending ON papers (needs_reconciliation)
            WHERE needs_reconciliation = 1
        """,
        """
        CREATE INDEX papers_title_tokens ON papers (title_tokens)
            WHERE title_tokens <> ''
        """,
        """
        CREATE TABLE paper_title_words (
            paper_id TEXT NOT NULL REFERENCES papers (paper_id)
                ON DELETE CASCADE,
            word TEXT NOT NULL,
            PRIMARY KEY (paper_id, word)
        ) WITHOUT ROWID
        """,
        """
        CREATE INDEX paper_title_words_word
            ON paper_title_words (word, paper_id)
        """,
        """
        CREATE TABLE paper_authors (
            paper_id TEXT NOT NULL REFERENCES papers (paper_id)
                ON DELETE CASCADE,
            position INTEGER NOT NULL CHECK (position >= 0),
            name TEXT NOT NULL,
            PRIMARY KEY (paper_id, position)
        )
        """,
        """
        CREATE INDEX paper_authors_name ON paper_authors (name)
        """,
        """
        CREATE TABLE external_identifiers (
            namespace TEXT NOT NULL,
            value TEXT NOT NULL,
            paper_id TEXT NOT NULL REFERENCES papers (paper_id)
                ON DELETE CASCADE,
            created_at TEXT NOT NULL,
            PRIMARY KEY (namespace, value)
        )
        """,
        """
        CREATE INDEX external_identifiers_paper
            ON external_identifiers (paper_id)
        """,
        """
        CREATE TABLE paper_sources (
            paper_id TEXT NOT NULL REFERENCES papers (paper_id)
                ON DELETE CASCADE,
            provider TEXT NOT NULL,
            metadata TEXT NOT NULL CHECK (json_valid(metadata)),
            url TEXT,
            retrieved_at TEXT NOT NULL,
            PRIMARY KEY (paper_id, provider)
        )
        """,
        """
        CREATE TABLE paper_pdf_locations (
            paper_id TEXT NOT NULL,
            provider TEXT NOT NULL,
            position INTEGER NOT NULL CHECK (position >= 0),
            url TEXT NOT NULL,
            PRIMARY KEY (paper_id, provider, position),
            FOREIGN KEY (paper_id, provider)
                REFERENCES paper_sources (paper_id, provider)
                ON DELETE CASCADE
                ON UPDATE CASCADE
        )
        """,
        """
        CREATE TABLE citations (
            citing_paper_id TEXT NOT NULL REFERENCES papers (paper_id)
                ON DELETE CASCADE,
            cited_paper_id TEXT NOT NULL REFERENCES papers (paper_id)
                ON DELETE CASCADE,
            source TEXT,
            url TEXT,
            discovered_at TEXT NOT NULL,
            PRIMARY KEY (citing_paper_id, cited_paper_id),
            CHECK (citing_paper_id <> cited_paper_id)
        )
        """,
        """
        CREATE INDEX citations_cited ON citations (cited_paper_id)
        """,
        """
        CREATE TABLE paper_comparisons (
            first_id TEXT NOT NULL REFERENCES papers (paper_id)
                ON DELETE CASCADE,
            second_id TEXT NOT NULL REFERENCES papers (paper_id)
                ON DELETE CASCADE,
            status TEXT NOT NULL CHECK (status IN ('pending', 'distinct')),
            PRIMARY KEY (first_id, second_id),
            CHECK (first_id < second_id)
        )
        """,
        """
        CREATE INDEX paper_comparisons_second ON paper_comparisons (second_id)
        """,
        """
        CREATE INDEX paper_comparisons_pending ON paper_comparisons (status)
            WHERE status = 'pending'
        """,
        """
        CREATE TABLE artefacts (
            artefact_id TEXT PRIMARY KEY,
            byte_size INTEGER NOT NULL CHECK (byte_size >= 0),
            media_type TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """,
        f"""
        CREATE TABLE paper_artefacts (
            paper_id TEXT NOT NULL REFERENCES papers (paper_id)
                ON DELETE CASCADE,
            artefact_id TEXT NOT NULL REFERENCES artefacts (artefact_id),
            role TEXT NOT NULL CHECK (role IN ({roles})),
            created_at TEXT NOT NULL,
            source TEXT,
            url TEXT,
            PRIMARY KEY (paper_id, artefact_id, role)
        )
        """,
        f"""
        CREATE UNIQUE INDEX paper_artefacts_single_main_role
            ON paper_artefacts (paper_id, role)
            WHERE role IN ({main_roles})
        """,
        """
        CREATE TABLE questions (
            question_id TEXT NOT NULL PRIMARY KEY,
            text TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE screening_decisions (
            question_id TEXT NOT NULL REFERENCES questions (question_id)
                ON DELETE CASCADE,
            paper_id TEXT NOT NULL REFERENCES papers (paper_id)
                ON DELETE CASCADE,
            passed INTEGER NOT NULL CHECK (passed IN (0, 1)),
            model_id TEXT NOT NULL,
            prompt_version TEXT NOT NULL,
            PRIMARY KEY (question_id, paper_id)
        )
        """,
        """
        CREATE INDEX screening_decisions_paper
            ON screening_decisions (paper_id)
        """,
        """
        CREATE TABLE assessment_decisions (
            question_id TEXT NOT NULL REFERENCES questions (question_id)
                ON DELETE CASCADE,
            paper_id TEXT NOT NULL REFERENCES papers (paper_id)
                ON DELETE CASCADE,
            surface INTEGER NOT NULL CHECK (surface IN (0, 1)),
            model_id TEXT NOT NULL,
            prompt_version TEXT NOT NULL,
            explanation TEXT,
            pdf_filename TEXT,
            PRIMARY KEY (question_id, paper_id),
            CHECK (
                (surface = 0
                    AND explanation IS NULL
                    AND pdf_filename IS NULL)
                OR (surface = 1
                    AND explanation IS NOT NULL
                    AND length(trim(explanation, char(32, 9, 10, 13))) > 0)
            )
        )
        """,
        """
        CREATE INDEX assessment_decisions_paper
            ON assessment_decisions (paper_id)
        """,
    )


SCHEMA = _schema()
