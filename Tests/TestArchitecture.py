"""Keep portable APIs, Apple adapters, app code and target source lists separate."""
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('target_sources', ROOT / 'Scripts/source-files.py')
source_files = importlib.util.module_from_spec(spec)
spec.loader.exec_module(source_files)


class ArchitectureTests(unittest.TestCase):
    def test_inference_api_has_no_platform_or_backend_imports(self):
        for path in (ROOT / 'Core/Inference/Sources/NuvexInference').glob('*.swift'):
            imports = re.findall(r'^import (\w+)', path.read_text(), re.MULTILINE)
            self.assertEqual(imports, ['Foundation'], str(path.relative_to(ROOT)))
        for path in (ROOT / 'Core/Apple').glob('*.swift'):
            imports = re.findall(r'^import (\w+)', path.read_text(), re.MULTILINE)
            self.assertFalse({'SwiftUI', 'UIKit', 'AppKit', 'llama'}.intersection(imports), str(path))

    def test_native_engine_stays_in_backend(self):
        imports = [p.relative_to(ROOT).as_posix() for base in ['Apps', 'Core', 'Backends']
                   for p in (ROOT / base).rglob('*.swift')
                   if '.build' not in p.relative_to(ROOT).parts and re.search(r'^import llama\b', p.read_text(), re.MULTILINE)]
        self.assertEqual(imports, ['Backends/LlamaCpp/Apple/LlamaCppBackend.swift'])
        self.assertIn('private let engine: any InferenceBackend', (ROOT / 'Apps/iOS/LocalChat.swift').read_text())

    def test_ios_project_matches_source_manifest(self):
        self.check_project('ios', 'Apps/iOS/Nuvex.xcodeproj')

    def test_macos_project_matches_source_manifest(self):
        self.check_project('macos', 'Apps/macOS/NuvexMac.xcodeproj')

    def check_project(self, platform, relative_path):
        project = ROOT / relative_path
        data = json.loads(subprocess.check_output(
            ['plutil', '-convert', 'json', '-o', '-', str(project / 'project.pbxproj')]))
        objects = data['objects']
        scheme = ET.parse(project / 'xcshareddata/xcschemes' / (project.stem + '.xcscheme'))
        runnable = scheme.find('./LaunchAction/BuildableProductRunnable/BuildableReference')
        self.assertIsNotNone(runnable)
        self.assertEqual(runnable.get('ReferencedContainer'), 'container:' + project.name)
        target = objects[runnable.get('BlueprintIdentifier')]
        self.assertEqual(target['productType'], 'com.apple.product-type.application')
        self.assertEqual(runnable.get('BuildableName'), objects[target['productReference']]['path'])

        parents = {child: key for key, value in objects.items() for child in value.get('children', [])}
        def resolve(key):
            obj = objects[key]
            path = obj.get('path', '')
            if obj.get('sourceTree') == 'SOURCE_ROOT' or key not in parents:
                return project.parent / path
            return resolve(parents[key]) / path
        actual = set()
        configs = objects[target['buildConfigurationList']]['buildConfigurations']
        for key in configs + target['buildPhases']:
            obj = objects[key]
            if obj['isa'] == 'XCBuildConfiguration':
                for setting, value in obj['buildSettings'].items():
                    if setting.split('[')[0] in {'INFOPLIST_FILE', 'CODE_SIGN_ENTITLEMENTS', 'SWIFT_OBJC_BRIDGING_HEADER'}:
                        path = (project.parent / value).resolve()
                        self.assertTrue(path.is_file(), str(path))
            if obj['isa'] == 'PBXResourcesBuildPhase':
                for entry in obj['files']:
                    path = resolve(objects[entry]['fileRef']).resolve()
                    self.assertTrue(path.exists(), str(path))
            if obj['isa'] == 'PBXSourcesBuildPhase':
                for entry in obj['files']:
                    path = resolve(objects[entry]['fileRef']).resolve()
                    self.assertTrue(path.is_file(), str(path))
                    actual.add(str(path.relative_to(ROOT)))
        self.assertEqual(actual, set(source_files.sources(platform)))

    def test_platform_roots_and_shared_resources_exist(self):
        for platform in ['iOS', 'macOS', 'Windows', 'Android']:
            self.assertTrue((ROOT / 'Apps' / platform).is_dir())
        self.assertTrue((ROOT / 'Core/AgentRuntime/Generated/PiAgent.js').is_file())
        self.assertTrue((ROOT / 'Core/Resources/Weights.json').is_file())
        for path in (ROOT / 'Core/Contracts').glob('*.schema.json'):
            schema = json.loads(path.read_text())
            self.assertEqual(schema['$schema'], 'https://json-schema.org/draft/2020-12/schema')


if __name__ == '__main__':
    unittest.main()
