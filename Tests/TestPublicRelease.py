"""Credential scanner checks use synthetic values and never print matches."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location(
    'release_check', Path(__file__).resolve().parents[1] / 'Scripts/check-public-release.py'
)
release_check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release_check)


class PublicReleaseTests(unittest.TestCase):
    def test_detects_locations_without_disclosing_values(self):
        value = 'sk-' + 'a' * 48
        matches = list(release_check.find_credentials('example\n' + value))
        self.assertEqual(matches, [(2, 'API key')])
        self.assertNotIn(value, repr(matches))

    def test_documents_and_placeholders_do_not_match(self):
        self.assertEqual(list(release_check.find_credentials('YOUR_API_KEY\ncom.example.Nuvex')), [])

    def test_private_key_header(self):
        header = '-----BEGIN ' + 'PRIVATE KEY-----'
        self.assertEqual(list(release_check.find_credentials(header)), [(1, 'private key')])


if __name__ == '__main__':
    unittest.main()
