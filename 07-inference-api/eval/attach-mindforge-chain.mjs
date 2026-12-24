/**
 * Add MindForge tool schemas and prompt snippets to rebuilt TotalWar requests.
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { Client } from '@modelcontextprotocol/client';
import { StdioClientTransport } from '@modelcontextprotocol/client/stdio';
import { mindforgeTransportOptions, mindforgeToolDefinition } from '/app/lib/mindforge-tools.mjs';
import { parametersForMcpTool } from '/app/lib/mcp-schema-typebox.mjs';

const CHAIN_DIR = '/tmp/tw-chain-rebuild';
const REQUEST_IDS = [3498, 3499, 3500, 3501, 3502, 3503, 3504, 3505, 3506];
const MEMORY_GUIDELINES = [
  'MindForge is the local SQLite memory shared by coding agents.',
  'Save durable preferences with memory_add and recall them with memory_search.',
  'Pass use_embedding false. This install has full-text and fuzzy search, not a vector model.',
];

async function listMindforgeTools() {
  const transport = new StdioClientTransport(mindforgeTransportOptions());
  const client = new Client({ name: 'rebuild-chain', version: '0.0.1' });
  await client.connect(transport);
  const listed = await client.listTools();
  await client.close();
  return Array.isArray(listed?.tools) ? listed.tools : [];
}

function insertMindforgePrompt(prompt, tools) {
  const snippetLines = tools.map((tool) => {
    const def = mindforgeToolDefinition(tool, async () => ({ content: [] }));
    return `- ${def.name}: ${def.promptSnippet}`;
  });
  const marker = '\n\nIn addition to the tools above, you may have access to other custom tools depending on the project.';
  if (!prompt.includes(marker)) {
    throw new Error('system prompt is missing the custom-tools marker');
  }
  let next = prompt.replace(marker, `\n${snippetLines.join('\n')}${marker}`);
  const guidelineMarker = '\n- Be concise in your responses';
  if (!next.includes(guidelineMarker)) {
    throw new Error('system prompt is missing the guideline marker');
  }
  const guidelineLines = MEMORY_GUIDELINES.map((line) => `- ${line}`).join('\n');
  next = next.replace(guidelineMarker, `\n${guidelineLines}${guidelineMarker}`);
  return next;
}

function attachMindforge(requestDir, defs) {
  const request = JSON.parse(readFileSync(join(requestDir, 'request.json'), 'utf8'));
  const existing = new Set(request.tools.map((tool) => tool.function.name));
  for (const def of defs) {
    const name = String(def?.name || '').trim();
    if (!name || existing.has(name)) continue;
    request.tools.push({
      type: 'function',
      function: {
        name,
        description: String(def?.description || '').trim() || `MindForge ${name}`,
        parameters: parametersForMcpTool(def?.inputSchema),
      },
    });
    existing.add(name);
  }
  const prompt = insertMindforgePrompt(readFileSync(join(requestDir, 'system-prompt.txt'), 'utf8'), defs);
  request.messages[0].content = prompt;
  writeFileSync(join(requestDir, 'system-prompt.txt'), prompt);
  writeFileSync(join(requestDir, 'request.json'), JSON.stringify(request));
  return request;
}

const defs = await listMindforgeTools();
if (defs.length < 1) {
  throw new Error('MindForge returned no tools');
}

for (const requestId of REQUEST_IDS) {
  const requestDir = join(CHAIN_DIR, String(requestId));
  const request = attachMindforge(requestDir, defs);
  writeFileSync(join(CHAIN_DIR, `tw-${requestId}-request.json`), JSON.stringify(request));
  const assistants = request.messages.filter((message) => message.role === 'assistant');
  console.log(JSON.stringify({
    id: requestId,
    tools: request.tools.length,
    messages: request.messages.length,
    reasoningMessages: request.messages.filter((message) => message.reasoning_content).length,
    assistants: assistants.length,
    memoryAdd: request.tools.some((tool) => tool.function.name === 'memory_add'),
    bytes: JSON.stringify(request).length,
  }));
}
process.exit(0);
