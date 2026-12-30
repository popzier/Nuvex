"""Exercise download policy without fetching model files or contacting the hosts."""
import importlib.util
import json
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory

spec = importlib.util.spec_from_file_location(
    'model_licenses', Path(__file__).resolve().parents[1] / 'Scripts/check-model-licenses.py')
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)


class ModelLicenses(unittest.TestCase):
    def setUp(self):
        self.catalog = json.loads(policy.CATALOG.read_text())
        self.notice = (policy.ROOT / 'MODEL_LICENSES.md').read_text()
        self.license = policy.LICENSE.read_bytes()

    def check(self):
        policy.check(self.catalog, self.notice, self.license)

    def test_reviewed_catalog(self):
        self.check()

    def test_unreviewed_base_with_apache_label(self):
        self.catalog[0].update(title='Qwen2.5-Coder-3B-Instruct',
                               baseModel='https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct')
        with self.assertRaisesRegex(ValueError, 'Unreviewed base'):
            self.check()

    def test_restricted_quantization_and_missing_attribution(self):
        shard = self.catalog[0]['files'][-1]
        shard['license'] = 'qwen-research'
        with self.assertRaisesRegex(ValueError, 'unapproved publisher or license'):
            self.check()
        del shard['license']
        with self.assertRaises(KeyError):
            self.check()

    def test_mixed_shard_substitution(self):
        shard = self.catalog[0]['files'][-1]
        original = shard['url']
        for url in (original.replace('huggingface.co', 'example.org'),
                    original.split('/resolve/')[0] + '/resolve/main/other.gguf',
                    original.replace('/resolve/', '/resolve/../')):
            with self.subTest(url=url), self.assertRaises(ValueError):
                shard['url'] = url
                self.check()

    def test_stale_documentation_or_checksum(self):
        self.catalog[-1]['files'][0]['sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'MODEL_LICENSES'):
            self.check()

    def test_catalog_with_missing_shard(self):
        self.catalog[0]['files'].pop()
        with self.assertRaisesRegex(ValueError, 'shard count'):
            self.check()

    def test_missing_bundled_license(self):
        with TemporaryDirectory() as folder:
            app = Path(folder)
            (app / 'Weights.json').write_bytes(policy.CATALOG.read_bytes())
            with self.assertRaisesRegex(ValueError, 'Apache-2.0.txt'):
                policy.check_bundle(app, 'ios')

    def test_truncated_license(self):
        self.license = self.license[:100]
        with self.assertRaisesRegex(ValueError, 'modified Apache'):
            self.check()


if __name__ == '__main__':
    unittest.main()
