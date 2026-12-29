import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';

// Resolve paths from this file so builds also work outside AgentRuntime's cwd.
await build({ absWorkingDir: fileURLToPath(new URL('.', import.meta.url)),
  entryPoints: ['index.js'], bundle: true, platform: 'browser', format: 'iife', target: 'es2020',
  alias: { '@mariozechner/pi-ai': fileURLToPath(new URL('./pi-ai-local.js', import.meta.url)) },
  banner: { js: `if (typeof structuredClone === 'undefined') globalThis.structuredClone = value => JSON.parse(JSON.stringify(value));
  if (typeof TextEncoder === 'undefined') globalThis.TextEncoder = class {
    encode(text = '') { const bytes = unescape(encodeURIComponent(text)); return Uint8Array.from(bytes, c => c.charCodeAt(0)); }
  };` },
  outfile: './Generated/PiAgent.js', legalComments: 'eof' });
