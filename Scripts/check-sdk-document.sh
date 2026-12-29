#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .build/sdk-document
swiftc -module-cache-path .build/sdk-document/ModuleCache Core/Apple/SDKDocument.swift \
  Tests/SDKDocumentTests.swift -o .build/sdk-document/tests
.build/sdk-document/tests
