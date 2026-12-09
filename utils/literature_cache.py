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

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Callable


_CACHE_VERSION = 1
_CACHE_FILE_PATTERN = re.compile(r"literature-cache-v1-([0-9a-f]{64})\.json\Z")


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant: {value}")


class LiteratureCacheError(ValueError):
    """A literature cache entry is corrupt or does not match its cache key."""


class LiteratureCache:
    """Persist JSON-serializable literature lookup results in a local directory."""

    def __init__(self, directory: Path | str, refresh: bool = False):
        self.directory = Path(directory)
        self.refresh = refresh

    def get_or_fetch(
        self,
        namespace: str,
        parameters: dict,
        fetch: Callable[[], Any],
    ) -> Any:
        if not isinstance(namespace, str):
            raise TypeError("namespace must be a string")
        if not isinstance(parameters, dict):
            raise TypeError("parameters must be a dictionary")

        canonical_parameters = json.dumps(
            parameters,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        key_material = json.dumps(
            {
                "version": _CACHE_VERSION,
                "namespace": namespace,
                "parameters": json.loads(canonical_parameters),
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        key = hashlib.sha256(key_material.encode("utf-8")).hexdigest()
        cache_path = self.directory / f"literature-cache-v1-{key}.json"

        if not self.refresh and cache_path.exists():
            return self._read_entry(cache_path, key)

        value = fetch()
        encoded_value = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        # Return the same JSON-compatible shape that a subsequent cache hit returns.
        decoded_value = json.loads(encoded_value)
        self._write_entry(cache_path, key, encoded_value)
        return decoded_value

    def clear(self) -> None:
        """Delete this cache's schema-named JSON files without removing its directory."""
        if not self.directory.is_dir():
            return
        for path in self.directory.iterdir():
            if _CACHE_FILE_PATTERN.fullmatch(path.name) and path.is_file():
                path.unlink()

    @staticmethod
    def _read_entry(path: Path, expected_key: str) -> Any:
        try:
            with path.open("r", encoding="utf-8") as cache_file:
                entry = json.load(cache_file, parse_constant=_reject_json_constant)
        except (ValueError, UnicodeDecodeError) as error:
            raise LiteratureCacheError(f"Corrupt literature cache entry: {path.name}") from error

        if not isinstance(entry, dict) or set(entry) != {"version", "key", "value"}:
            raise LiteratureCacheError(f"Invalid literature cache entry shape: {path.name}")
        version = entry["version"]
        if type(version) is not int or version != _CACHE_VERSION:
            raise LiteratureCacheError(f"Invalid literature cache version: {path.name}")
        key = entry["key"]
        if (
            not isinstance(key, str)
            or re.fullmatch(r"[0-9a-f]{64}", key) is None
            or key != expected_key
        ):
            raise LiteratureCacheError(f"Invalid literature cache key: {path.name}")
        try:
            json.dumps(entry["value"], allow_nan=False)
        except (TypeError, ValueError) as error:
            raise LiteratureCacheError(f"Invalid literature cache value: {path.name}") from error
        return entry["value"]

    def _write_entry(self, path: Path, key: str, encoded_value: str) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        encoded_entry = json.dumps(
            {"version": _CACHE_VERSION, "key": key, "value": json.loads(encoded_value)},
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        temporary_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.directory,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = temporary_file.name
                temporary_file.write(encoded_entry)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            os.replace(temporary_path, path)
        finally:
            if temporary_path is not None:
                try:
                    os.unlink(temporary_path)
                except FileNotFoundError:
                    pass
