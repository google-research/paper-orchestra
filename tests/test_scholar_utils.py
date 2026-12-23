import unittest
from unittest.mock import patch

from utils.scholar_utils import s2_title_search


class ScholarUtilsTest(unittest.TestCase):
    def setUp(self):
        s2_title_search.cache_clear()

    def tearDown(self):
        s2_title_search.cache_clear()

    @patch("utils.scholar_utils.requests.get")
    def test_title_search_caches_identical_queries(self, mock_get):
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = {
            "data": [
                {
                    "title": "Attention Is All You Need",
                    "year": 2017,
                    "publicationDate": "2017-06-12",
                    "authors": [{"name": "A. Vaswani"}],
                    "abstract": "A test abstract",
                }
            ]
        }

        first = s2_title_search("Attention Is All You Need", 2017, "2025-12")
        second = s2_title_search("Attention Is All You Need", 2017, "2025-12")

        self.assertEqual(first, second)
        mock_get.assert_called_once()


if __name__ == "__main__":
    unittest.main()
