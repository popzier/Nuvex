"""Artifact sanitation must preserve measurements, pixels and executable bytes."""
import importlib.util
import json
from pathlib import Path
import struct
import unittest
import zlib

spec = importlib.util.spec_from_file_location(
    'sanitizer', Path(__file__).resolve().parents[1] / 'Scripts/sanitize-release-data.py'
)
san = importlib.util.module_from_spec(spec)
spec.loader.exec_module(san)


def chunk(kind, payload):
    return struct.pack('>I', len(payload)) + kind + payload + struct.pack('>I', zlib.crc32(kind + payload) & 0xffffffff)


def archive(code, strings):
    command_size = 72 + 2 * 80
    start = 32 + command_size
    def section(name, size, offset):
        return struct.pack('<16s16sQQIIIIIIII', name, b'__TEXT', 0, size, offset, 0, 0, 0, 0, 0, 0, 0)
    command = struct.pack('<II16sQQQQiiII', 0x19, command_size, b'', 0, 0, 0, 0, 7, 7, 2, 0)
    command += section(b'__text', len(code), start)
    command += section(b'__cstring', len(strings), start + len(code))
    body = struct.pack('<IiiIIIII', 0xfeedfacf, 0x100000c, 0, 1, 1, command_size, 0, 0)
    body += command + code + strings
    header = b'unit.o/'.ljust(16) + b'0'.ljust(12) + b'0'.ljust(6) + b'0'.ljust(6)
    header += b'100644'.ljust(8) + str(len(body)).encode().ljust(10) + b'`\n'
    return b'!<arch>\n' + header + body + (b'\n' if len(body) % 2 else b'')


class ReleaseSanitizerTests(unittest.TestCase):
    def test_export_preserves_python_example_strings(self):
        spec = importlib.util.spec_from_file_location(
            'export_source', Path(__file__).resolve().parents[1] / 'Scripts/export-source.py'
        )
        exporter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(exporter)
        source = "label = 'Apple Development: <DEVELOPER>'\napp = 'com.private.Nuvex'\n"
        updated = exporter.public_namespace(source, 'com.private')
        compile(updated, '<export test>', 'exec')
        self.assertIn("'Apple Development: <DEVELOPER>'", updated)
        self.assertIn("'com.example.Nuvex'", updated)

    def test_text_retains_json_and_measurements(self):
        home = '/' + 'Users/test-user'
        source = json.dumps({'path': home + '/project/file', 'bundle': 'com.private.Nuvex', 'rate': 63.12}) + '\r\n'
        updated, counts = san.sanitize_text(source, 'com.private')
        self.assertEqual(json.loads(updated)['rate'], 63.12)
        self.assertEqual(json.loads(updated)['path'], '<HOME>/project/file')
        self.assertEqual(json.loads(updated)['bundle'], 'com.example.Nuvex')
        self.assertTrue(updated.endswith('\r\n'))
        self.assertEqual(counts, {'home_path': 1, 'application_namespace': 1})

    def test_copyright_credit_is_preserved(self):
        source = 'Copyright Author <author@example.org>'
        self.assertEqual(san.sanitize_text(source, 'com.private')[0], source)

    def test_png_only_removes_metadata(self):
        signature = b'\x89PNG\r\n\x1a\n'
        ihdr = chunk(b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 6, 0, 0, 0))
        idat = chunk(b'IDAT', zlib.compress(b'\x00\xff\x00\x00\xff'))
        iend = chunk(b'IEND', b'')
        source = signature + ihdr + chunk(b'tEXt', b'Author\x00private') + idat + iend
        updated, counts = san.strip_png_metadata(source)
        self.assertEqual(updated, signature + ihdr + idat + iend)
        self.assertEqual(counts, {'tEXt': 1})
        with self.assertRaises(ValueError):
            san.strip_png_metadata(source[:-1] + bytes([source[-1] ^ 1]))

    def test_archive_changes_only_permitted_strings(self):
        path = b'/' + b'Users/test-user/source/model.cpp\x00'
        code = bytes.fromhex('c0035fd6')
        source = archive(code, path)
        updated, counts = san.sanitize_archive(source)
        self.assertEqual(len(updated), len(source))
        self.assertIn(code, updated)
        self.assertNotIn(path, updated)
        self.assertEqual(counts, {'diagnostic_path': 1})
        self.assertEqual(san.sanitize_archive(updated)[0], updated)

    def test_archive_rejects_changes_in_executable_section(self):
        path = b'/' + b'Users/test-user/source/model.cpp\x00'
        with self.assertRaisesRegex(ValueError, 'outside verified'):
            san.sanitize_archive(archive(path, b'safe\x00'))


if __name__ == '__main__':
    unittest.main()
