"""Day 1 unit and integration tests for dataset cleaning, index building, and retrieval."""

from __future__ import annotations

import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.retrieve import BookIndex, l2_normalize, retrieve_books
from scripts.build_index import build_index_files, clean_books_dataframe, parse_genres


class KeywordTestEmbedder:
    """Deterministic local embedder over a small vocabulary for unit tests."""

    _VOCAB = (
        "fantasy",
        "magic",
        "cozy",
        "dragon",
        "habit",
        "psychology",
        "productivity",
        "space",
        "scifi",
        "mystery",
        "detective",
    )

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        rows: list[np.ndarray] = []
        for text in texts:
            lowered = text.lower()
            vec = np.array(
                [1.0 if token in lowered else 0.0 for token in self._VOCAB],
                dtype=np.float32,
            )
            rows.append(l2_normalize(vec))
        return np.vstack(rows)


class TestCsvCleaningAndGenres(unittest.TestCase):
    def test_parse_genres_handles_list_string_and_csv(self) -> None:
        self.assertEqual(
            parse_genres("['Fantasy', 'Cozy', 'fantasy']"),
            ["Fantasy", "Cozy"],
        )
        self.assertEqual(
            parse_genres("Sci-Fi, Space Opera, sci-fi"),
            ["Sci-Fi", "Space Opera"],
        )
        self.assertEqual(parse_genres(float("nan")), [])

    def test_clean_books_dataframe_drops_junk_and_duplicates(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "Book": "Legends & Lattes",
                    "Author": "Travis Baldree",
                    "Genres": "['Fantasy', 'Cozy']",
                    "Description": "A cozy fantasy story about an orc opening a coffee shop with magic.",
                },
                {
                    "Book": "legends & lattes",
                    "Author": "travis baldree",
                    "Genres": "['Fantasy']",
                    "Description": "Duplicate row that should be dropped cleanly by deduplication.",
                },
                {
                    "Book": "Empty Desc",
                    "Author": "Someone",
                    "Genres": "['Fiction']",
                    "Description": "N/A",
                },
                {
                    "Book": "Too Short",
                    "Author": "Someone",
                    "Genres": "['Fiction']",
                    "Description": "Short.",
                },
            ]
        )
        records = clean_books_dataframe(df)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].title, "Legends & Lattes")
        self.assertEqual(records[0].genres, ["Fantasy", "Cozy"])

    def test_clean_books_dataframe_requires_title_author_description(self) -> None:
        df = pd.DataFrame([{"Book": "Only Title", "Author": "Author"}])
        with self.assertRaises(ValueError):
            clean_books_dataframe(df)


class TestBuildIndexAndRetrieval(unittest.TestCase):
    def test_build_and_retrieve_books(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "Book": "Legends & Lattes",
                    "Author": "Travis Baldree",
                    "Genres": "['Fantasy', 'Cozy']",
                    "Description": "A cozy fantasy story filled with gentle magic and warmth.",
                },
                {
                    "Book": "Atomic Habits",
                    "Author": "James Clear",
                    "Genres": "['Self Help', 'Psychology']",
                    "Description": "Practical psychology of building good habit systems and productivity.",
                },
                {
                    "Book": "Project Hail Mary",
                    "Author": "Andy Weir",
                    "Genres": "['Sci-Fi', 'Space']",
                    "Description": "An astronaut wakes up alone in deep space trying to solve a scifi crisis.",
                },
            ]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            csv_path = tmp_path / "books.csv"
            df.to_csv(csv_path, index=False)

            embedder = KeywordTestEmbedder()
            vectors_path, metadata_path, count = build_index_files(
                csv_path,
                tmp_path,
                embedder=embedder,
            )
            self.assertEqual(count, 3)

            index = BookIndex.load(vectors_path, metadata_path)
            hits = retrieve_books(
                index,
                embedder,
                "a cozy fantasy book with magic",
                preferred_genres=["Fantasy"],
                min_similarity=0.2,
            )
            self.assertGreaterEqual(len(hits), 1)
            self.assertEqual(hits[0].book.title, "Legends & Lattes")

            no_match = retrieve_books(
                index,
                embedder,
                "culinary baking sourdough",
                min_similarity=0.25,
            )
            self.assertEqual(no_match, [])

            similar_hits = retrieve_books(
                index,
                embedder,
                "habit psychology productivity",
                similar_to="Atomic Habits",
                min_similarity=0.2,
            )
            self.assertTrue(all(hit.book.title != "Atomic Habits" for hit in similar_hits))


class TestFastApiHealth(unittest.TestCase):
    def test_health_and_genres_endpoints(self) -> None:
        with TestClient(app) as client:
            health_res = client.get("/health")
            self.assertEqual(health_res.status_code, 200)
            self.assertEqual(health_res.json(), {"status": "ok"})

            genres_res = client.get("/api/genres")
            self.assertEqual(genres_res.status_code, 200)
            self.assertIn("genres", genres_res.json())
            self.assertGreater(len(genres_res.json()["genres"]), 0)

            page_res = client.get("/")
            self.assertEqual(page_res.status_code, 200)
            self.assertIn("Folio", page_res.text)
            self.assertEqual(page_res.headers.get("x-content-type-options"), "nosniff")


if __name__ == "__main__":
    unittest.main()
