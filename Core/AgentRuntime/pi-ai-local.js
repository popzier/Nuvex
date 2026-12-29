// Keep pi's event stream and argument validation; native Swift supplies inference.
export { EventStream, AssistantMessageEventStream } from './node_modules/@mariozechner/pi-ai/dist/utils/event-stream.js';
export { validateToolArguments } from './node_modules/@mariozechner/pi-ai/dist/utils/validation.js';
export function streamSimple() { throw new Error('Native local inference is required'); }
