import { readFileSync } from 'node:fs';

function inspect(path) {
  const data = JSON.parse(readFileSync(path, 'utf8'));
  const assistants = (data.messages || []).filter((message) => message.role === 'assistant');
  const withReason = assistants.filter((message) => message.reasoning_content);
  console.log(JSON.stringify({
    path,
    assistants: assistants.length,
    withReason: withReason.length,
    reasonChars: withReason.reduce((sum, message) => sum + String(message.reasoning_content).length, 0),
    sampleKeys: assistants[0] ? Object.keys(assistants[0]) : [],
    lastAssistantKeys: assistants.at(-1) ? Object.keys(assistants.at(-1)) : [],
  }));
}

inspect('/tmp/tw-3506-known.json');
inspect('/tmp/tw-chain-rebuild/tw-3506-request.json');
inspect('/tmp/tw-chain-rebuild/tw-3505-request.json');
