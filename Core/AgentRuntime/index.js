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
  script: { type: 'string', description: 'Async browser self-test of the user-requested gameplay and rules. Return {passed:true,...evidence}; throw or return {passed:false} on failure.' },
  startLine: { type: 'integer', description: 'First line to read, starting at 1' },
  lineCount: { type: 'integer', description: 'Number of lines to read' },
  base64: { type: 'string', description: 'Base64 binary asset data' },
  name: { type: 'string', description: 'API skill ID: native-app-sdk or native-game-sdk' },
  sections: { type: 'array', items: { type: 'string' }, description: 'SDK chapter IDs from the native SDK index' },
  path: { type: 'string', description: 'Project-relative path, e.g. src/main.js' },
  content: { type: 'string' }, oldText: { type: 'string' }, newText: { type: 'string' }
};
const definitions = [
  ['read_skill', 'Read an app or game creation API skill', ['name']],
  ['read_sdk', 'Load native SDK chapters before using their APIs', ['sections']],
  ['run_game', 'Run the game and return module, runtime and rendering errors', []],
  ['write_asset', 'Write a binary asset into the game project', ['path','base64']],
  ['delete_file', 'Delete a file from the game project', ['path']],
  ['list_files', 'List project files', []],
  ['read_file', 'Read a project text file', ['path']],
  ['write_file', 'Create or replace a project text file. Paths may include folders for game projects.', ['path', 'content']],
  ['edit_file', 'Replace one unique exact substring in a project text file', ['path', 'oldText', 'newText']]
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
  async run(question, saved, gameProject = false) {
    const messages = Array.isArray(saved) ? saved : [];
    let rounds = 0;
    const tools = definitions.map(([name, description, required]) => {
      if (gameProject && name === 'run_game') required = ['script'];
      return { name, label: name, description,
      parameters: { type: 'object', properties: Object.fromEntries([...required,...(name === 'read_file' ? ['startLine','lineCount'] : name === 'run_game' ? ['script'] : [])].map(k => [k, properties[k]])), required, additionalProperties: false },
      async execute(id, args) {
        const text = await native('tool', { name, args });
        return { content: [{ type: 'text', text }], details: {} };
      }
    }; });
    const streamFn = async (model, context) => {
      const stream = new AssistantMessageEventStream();
      (async () => {
        try {
          if (++rounds > (gameProject ? 40 : 12)) throw new Error('已达到本轮工具预算，可继续对话完成项目');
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
        { systemPrompt: gameProject ? 'Create or edit a browser JavaScript game project using HTML, CSS, ES modules and Three.js. Use project tools freely. Run and repair the game with run_game before claiming completion. Reply in Chinese.' : 'You build self-contained HTML pages. Use tools to save files, normally index.html. Read existing files before editing. Inline CSS/JS; no external resources. Only claim success after successful writes. Reply in Chinese.', messages, tools },
        { model: { id: 'gguf', provider: 'local', api: 'local' }, convertToLlm: m => m },
        async event => { if (event.type === 'tool_execution_start') await native('status', { text: event.toolName }); },
        undefined, streamFn);
      await native('done', { messages: [...messages, ...added] });
    } catch (e) { await native('failed', { error: String(e.message || e) }); }
  }
};
