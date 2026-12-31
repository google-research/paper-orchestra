# SPDX-License-Identifier: Apache-2.0
"""Local Studio API regression tests. Never call a paid model."""

import unittest
import tempfile
import subprocess
from pathlib import Path
import sys
import time
from unittest.mock import patch
from starlette.testclient import TestClient
import studio


class StudioTests(unittest.TestCase):
    def test_local_job_lifecycle(self):
        original = subprocess.Popen
        fake = (
            "from pathlib import Path; import sys; p=Path(sys.argv[1]); "
            "(p/'outline.json').write_text('{}'); "
            "(p/'literature_agent_output').mkdir(); "
            "(p/'literature_agent_output'/'citation_map.json').write_text('{\"ref\":{}}'); "
            "(p/'latex_writeup').mkdir(); "
            "(p/'latex_writeup'/'raw_draft_paper.tex').write_text('Test'); "
            "(p/'content_refinement_workdir').mkdir(); "
            "(p/'content_refinement_workdir'/'final_refined_paper.tex').write_text('Test'); "
            "import fitz; d=fitz.open(); page=d.new_page(); "
            "page.insert_text((72,72),'Test PDF'); d.save(p/'final_paper.pdf'); "
            "print('Studio usage: input=45 output=57')"
        )

        def mock_spawn(cmd, **kw):
            dest = cmd[cmd.index("--output_dir") + 1]
            return original([sys.executable, "-c", fake, dest], **kw)

        h = {"X-Studio-Token": studio.TOKEN, "Origin": "http://127.0.0.1:8511"}
        data = {
            "title": "Synthetic Studio test",
            "idea": "A synthetic research idea for testing.",
            "experimental": "Synthetic measurements only, no real data.",
            "template": "cvpr2025",
            "model": studio.MODEL,
            "plotting": False,
            "consent": True,
            "figures": [],
        }
        with (
            tempfile.TemporaryDirectory(prefix="paperstudio-test-") as tmp,
            patch.object(studio, "RUNS", Path(tmp)),
        ):
            with TestClient(studio.app, base_url="http://127.0.0.1:8511") as client:
                self.assertEqual(client.get("/").status_code, 200)
                self.assertEqual(client.get("/api/runs").status_code, 403)
                self.assertEqual(client.get("/api/runs", headers=h).json(), [])
                self.assertEqual(
                    client.post(
                        "/api/runs", json={**data, "consent": False}, headers=h
                    ).status_code,
                    400,
                )
                bad_headers = {**h, "Origin": "https://example.org"}
                self.assertEqual(
                    client.post(
                        "/api/runs", json=data, headers=bad_headers
                    ).status_code,
                    403,
                )
                with patch("studio.subprocess.Popen", mock_spawn):
                    r = client.post("/api/runs", json=data, headers=h)
                self.assertEqual(r.status_code, 201, r.text)
                id = r.json()["id"]
                for _ in range(50):
                    r = client.get("/api/runs/" + id, headers=h).json()
                    if r["status"] != "running":
                        break
                    time.sleep(0.15)
                self.assertEqual(r["status"], "finished", r)
                self.assertEqual(r["stages"], [True] * 4)
                self.assertEqual(r["references"], 1)
                self.assertEqual(
                    (r["input_tokens"], r["output_tokens"], r["calls"]), (45, 57, 1)
                )
                self.assertEqual(
                    client.get(f"/api/runs/{id}/artifact/final").status_code, 403
                )
                self.assertTrue(
                    client.get(
                        f"/api/runs/{id}/artifact/final?token={studio.TOKEN}"
                    ).content.startswith(b"%PDF")
                )
                self.assertTrue(
                    client.get(
                        f"/api/runs/{id}/artifact/zip?token={studio.TOKEN}"
                    ).content.startswith(b"PK")
                )

    def test_validation(self):
        data = {
            "title": "Test",
            "idea": "A synthetic research idea for testing.",
            "experimental": "Synthetic experimental results for testing.",
            "template": "iclr2025",
            "model": studio.MODEL,
            "consent": True,
            "figures": [],
        }
        self.assertEqual(studio.validate(data)[0], "Test")
        for invalid in [
            {"model": "unknown"},
            {"template": "../outside"},
            {"consent": False},
            {"figures": [{"name": "../escape.png", "caption": "test", "data": "eA=="}]},
        ]:
            with self.assertRaises(ValueError):
                studio.validate({**data, **invalid})


if __name__ == "__main__":
    unittest.main()
