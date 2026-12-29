import { runAgentLoop } from './node_modules/@mariozechner/pi-agent-core/dist/agent-loop.js';
import { AssistantMessageEventStream } from './pi-ai-local.js';
let sequence = 0;
const waiting = new Map();
function native(kind, payload) {
  return new Promise((resolve, reject) => {
    const id = ++sequence;
    waiting.set(id, { resolve, reject });
    nativeRequest(JSON.stringify({ id, kind, payload }));
  });
}
const properties = {
  sections: { type: 'array', items: { type: 'string' }, description: 'SDK chapter IDs from the native SDK index' },
  path: { type: 'string', description: 'Relative HTML filename, e.g. index.html' },
  content: { type: 'string' }, oldText: { type: 'string' }, newText: { type: 'string' }
};
const definitions = [
  ['read_sdk', 'Load native SDK chapters before using their APIs', ['sections']],
  ['list_files', 'List saved HTML files', []],
  ['read_file', 'Read an HTML file', ['path']],
  ['write_file', 'Create or replace an HTML file. Include inline CSS and JavaScript.', ['path', 'content']],
  ['edit_file', 'Replace one unique exact substring in an HTML file', ['path', 'oldText', 'newText']]
];
function assistant(content, stopReason = 'stop') {
  return { role: 'assistant', api: 'local', provider: 'local', model: 'gguf', content,
    stopReason, timestamp: Date.now(), usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0,
      totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } } };
}
function parse(text) {
  let clean = text.replace(/<think>[\s\S]*?<\/think>/g, '').trim();
  clean = clean.replace(/^```(?:json)?\s*/, '').replace(/\s*```$/, '');
  const obj = JSON.parse(clean);
  if (typeof obj.tool === 'string' && obj.arguments && typeof obj.arguments === 'object') {
    return assistant([{ type: 'toolCall', id: 'call-' + (++sequence), name: obj.tool, arguments: obj.arguments }], 'toolUse');
  }
  if (typeof obj.answer === 'string' && obj.answer.trim()) return assistant([{ type: 'text', text: obj.answer }]);
  throw new Error('Expected a tool call or an answer JSON object');
}
globalThis.PiNative = {
  resolve(id, result) {
    const pending = waiting.get(id); if (!pending) return;
    waiting.delete(id);
    if (result.error) pending.reject(new Error(result.error)); else pending.resolve(result.value);
  },
  async run(question, saved) {
    const messages = Array.isArray(saved) ? saved : [];
    let rounds = 0;
    const tools = definitions.map(([name, description, required]) => ({ name, label: name, description,
      parameters: { type: 'object', properties: Object.fromEntries(required.map(k => [k, properties[k]])), required, additionalProperties: false },
      async execute(id, args) {
        const text = await native('tool', { name, args });
        return { content: [{ type: 'text', text }], details: {} };
      }
    }));
    const streamFn = async (model, context) => {
      const stream = new AssistantMessageEventStream();
      (async () => {
        try {
          if (++rounds > 12) throw new Error('达到 12 轮工具预算，请继续对话');
          let message;
          for (let attempt = 0; attempt < 2; attempt++) {
            const text = await native('infer', { context, repair: attempt > 0 });
            try { message = parse(text); break; } catch (e) { if (attempt) throw e; }
          }
          stream.push({ type: 'done', reason: message.stopReason, message }); stream.end(message);
        } catch (e) {
          const message = assistant([], 'error'); message.errorMessage = String(e.message || e);
          stream.push({ type: 'error', reason: 'error', error: message }); stream.end(message);
        }
      })();
      return stream;
    };
    try {
      const added = await runAgentLoop([{ role: 'user', content: question, timestamp: Date.now() }],
        { systemPrompt: 'You build self-contained HTML pages. Use tools to save files, normally index.html. Read existing files before editing. Inline CSS/JS; no external resources. Only claim success after successful writes. Reply in Chinese.', messages, tools },
        { model: { id: 'gguf', provider: 'local', api: 'local' }, convertToLlm: m => m },
        async event => { if (event.type === 'tool_execution_start') await native('status', { text: event.toolName }); },
        undefined, streamFn);
      await native('done', { messages: [...messages, ...added] });
    } catch (e) { await native('failed', { error: String(e.message || e) }); }
  }
};
