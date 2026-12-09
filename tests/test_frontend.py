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

import datetime
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch


class FrontendTests(unittest.TestCase):
    def test_simultaneous_runs_get_separate_directories_and_outputs(self):
        from frontend.frontend_utils import create_run_directory

        with tempfile.TemporaryDirectory() as directory, patch(
            "frontend.frontend_utils.datetime"
        ) as clock:
            clock.now.return_value = datetime.datetime(2026, 12, 9, 12, 0)
            with ThreadPoolExecutor(max_workers=2) as executor:
                runs = list(executor.map(create_run_directory, [directory, directory]))
            first, second = map(Path, runs)
            self.assertNotEqual(first, second)
            (first / "final_paper.pdf").write_bytes(b"first run")
            (second / "final_paper.pdf").write_bytes(b"second run")
            self.assertEqual((first / "final_paper.pdf").read_bytes(), b"first run")
            self.assertEqual((second / "final_paper.pdf").read_bytes(), b"second run")


if __name__ == "__main__":
    unittest.main()
