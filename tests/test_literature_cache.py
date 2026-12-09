# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from utils.literature_cache import LiteratureCache, LiteratureCacheError


class LiteratureCacheTests(unittest.TestCase):
    def test_persists_values_across_instances_including_empty_successes(self):
        with self.subTest("structured value"):
            directory = self.root / "structured"
            fetch = Mock(return_value={"papers": [{"title": "Cached"}]})
            first = LiteratureCache(directory)
            self.assertEqual(first.get_or_fetch("openalex", {"query": "topic"}, fetch),
                             {"papers": [{"title": "Cached"}]})

            second_fetch = Mock(side_effect=AssertionError("cache should be used"))
            second = LiteratureCache(directory)
            self.assertEqual(second.get_or_fetch("openalex", {"query": "topic"}, second_fetch),
                             {"papers": [{"title": "Cached"}]})
            fetch.assert_called_once_with()
            second_fetch.assert_not_called()

        empty_directory = self.root / "empty"
        empty_fetch = Mock(return_value=[])
        self.assertEqual(
            LiteratureCache(empty_directory).get_or_fetch("openalex", {}, empty_fetch), []
        )
        cached_empty_fetch = Mock(side_effect=AssertionError("empty result should be cached"))
        self.assertEqual(
            LiteratureCache(empty_directory).get_or_fetch("openalex", {}, cached_empty_fetch), []
        )
        cached_empty_fetch.assert_not_called()

    def test_refresh_bypasses_reads_and_clear_removes_only_schema_files(self):
        directory = self.root / "cache"
        initial = LiteratureCache(directory)
        initial.get_or_fetch("provider", {"query": "one"}, lambda: {"value": 1})
        refreshed = LiteratureCache(directory, refresh=True)
        self.assertEqual(
            refreshed.get_or_fetch("provider", {"query": "one"}, lambda: {"value": 2}),
            {"value": 2},
        )
        cache_file = next(directory.glob("literature-cache-v1-*.json"))
        self.assertEqual(
            initial.get_or_fetch("provider", {"query": "one"}, lambda: {"value": 3}),
            {"value": 2},
        )

        unrelated = directory / "other.json"
        malformed_cache_name = directory / ("literature-cache-v1-" + "a" * 63 + ".json")
        unrelated.write_text("unrelated", encoding="utf-8")
        malformed_cache_name.write_text("unrelated", encoding="utf-8")
        initial.clear()

        self.assertTrue(directory.is_dir())
        self.assertTrue(unrelated.exists())
        self.assertTrue(malformed_cache_name.exists())
        self.assertFalse(cache_file.exists())
        self.assertEqual(
            initial.get_or_fetch("provider", {"query": "one"}, lambda: {"value": 3}),
            {"value": 3},
        )

    def test_namespace_and_parameters_isolate_entries(self):
        cache = LiteratureCache(self.root / "cache")
        calls = []

        def fetch(label):
            def result():
                calls.append(label)
                return label
            return result

        self.assertEqual(
            cache.get_or_fetch("openalex", {"query": "same", "filters": {"year": 2024}},
                               fetch("a")),
            "a",
        )
        self.assertEqual(
            cache.get_or_fetch("openalex", {"filters": {"year": 2024}, "query": "same"},
                               fetch("unused")),
            "a",
        )
        self.assertEqual(cache.get_or_fetch("semantic-scholar", {"query": "same"}, fetch("b")),
                         "b")
        self.assertEqual(cache.get_or_fetch("openalex", {"query": "different"}, fetch("c")), "c")
        self.assertEqual(
            cache.get_or_fetch(
                "openalex", {"query": "same", "filters": {"year": 2024}}, fetch("unused")
            ),
            "a",
        )
        self.assertEqual(calls, ["a", "b", "c"])

    def test_fetch_exceptions_are_not_cached(self):
        cache = LiteratureCache(self.root / "cache")
        attempts = 0

        def fail_once():
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("fetch failed")
            return {"ok": True}

        with self.assertRaisesRegex(RuntimeError, "fetch failed"):
            cache.get_or_fetch("provider", {"query": "topic"}, fail_once)
        self.assertEqual(
            cache.get_or_fetch("provider", {"query": "topic"}, fail_once), {"ok": True}
        )
        self.assertEqual(attempts, 2)

    def test_failed_atomic_write_cleans_up_temporary_file(self):
        directory = self.root / "cache"
        cache = LiteratureCache(directory)

        with patch("utils.literature_cache.os.replace", side_effect=OSError("write failed")):
            with self.assertRaisesRegex(OSError, "write failed"):
                cache.get_or_fetch("provider", {}, lambda: {"ok": True})

        self.assertEqual(list(directory.iterdir()), [])
        self.assertEqual(
            cache.get_or_fetch("provider", {}, lambda: {"ok": True}), {"ok": True}
        )

    def test_corrupt_json_and_invalid_version_or_key_raise_explicit_error(self):
        directory = self.root / "cache"
        cache = LiteratureCache(directory)
        cache.get_or_fetch("provider", {"query": "topic"}, lambda: {"ok": True})
        entry_path = next(directory.glob("literature-cache-v1-*.json"))
        valid_entry = json.loads(entry_path.read_text(encoding="utf-8"))

        for malformed_entry in (
            "{",
            json.dumps({**valid_entry, "version": True}),
            json.dumps({**valid_entry, "key": "not-a-key"}),
            json.dumps({**valid_entry, "key": "0" * 64}),
            json.dumps({"version": 1, "key": valid_entry["key"]}),
        ):
            with self.subTest(entry=malformed_entry):
                entry_path.write_text(malformed_entry, encoding="utf-8")
                with self.assertRaises(LiteratureCacheError):
                    cache.get_or_fetch(
                        "provider", {"query": "topic"},
                        Mock(side_effect=AssertionError("corrupt cache must not be ignored")),
                    )

    def test_cache_hits_are_freshly_decoded_and_mutations_do_not_persist(self):
        directory = self.root / "cache"
        first = LiteratureCache(directory)
        value = first.get_or_fetch("provider", {}, lambda: {"items": ["original"]})
        value["items"].append("caller mutation")

        second = LiteratureCache(directory)
        cached = second.get_or_fetch(
            "provider", {}, Mock(side_effect=AssertionError("cache should be used"))
        )
        self.assertEqual(cached, {"items": ["original"]})
        cached["items"].append("another mutation")
        self.assertEqual(
            LiteratureCache(directory).get_or_fetch(
                "provider", {}, Mock(side_effect=AssertionError("cache should be used"))
            ),
            {"items": ["original"]},
        )

    def setUp(self):
        self._temporary_directory = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self._temporary_directory.cleanup)
        self.root = Path(self._temporary_directory.name)


if __name__ == "__main__":
    unittest.main()
