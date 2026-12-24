/**
 * Add MindForge tool schemas and prompt snippets to the rebuilt 3506 request.
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { Client } from '@modelcontextprotocol/client';
import { StdioClientTransport } from '@modelcontextprotocol/client/stdio';
import { mindforgeTransportOptions, mindforgeToolDefinition } from '/app/lib/mindforge-tools.mjs';
import { parametersForMcpTool } from '/app/lib/mcp-schema-typebox.mjs';

const OUT_DIR = '/tmp/tw-3506-rebuild';
const MEMORY_GUIDELINES = [
  'MindForge is the local SQLite memory shared by coding agents.',
  'Save durable preferences with memory_add and recall them with memory_search.',
  'Pass use_embedding false. This install has full-text and fuzzy search, not a vector model.',
];

async function listMindforgeTools() {
  const transport = new StdioClientTransport(mindforgeTransportOptions());
  const client = new Client({ name: 'rebuild-3506', version: '0.0.1' });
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

const defs = await listMindforgeTools();
if (defs.length < 1) {
  throw new Error('MindForge returned no tools');
}
const request = JSON.parse(readFileSync(`${OUT_DIR}/request.json`, 'utf8'));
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
const prompt = insertMindforgePrompt(readFileSync(`${OUT_DIR}/system-prompt.txt`, 'utf8'), defs);
request.messages[0].content = prompt;
writeFileSync(`${OUT_DIR}/system-prompt.txt`, prompt);
writeFileSync(`${OUT_DIR}/request.json`, JSON.stringify(request));
const summary = JSON.parse(readFileSync(`${OUT_DIR}/summary.json`, 'utf8'));
summary.tools = request.tools.length;
summary.hasMindforge = request.tools.some((tool) => tool.function.name === 'memory_add');
summary.mindforgeTools = defs.length;
summary.systemPromptChars = prompt.length;
summary.toolNames = request.tools.map((tool) => tool.function.name);
writeFileSync(`${OUT_DIR}/summary.json`, JSON.stringify(summary, null, 2));
console.log(JSON.stringify({
  mindforgeTools: defs.length,
  tools: request.tools.length,
  systemPromptChars: prompt.length,
  memoryAdd: summary.hasMindforge,
}, null, 2));
process.exit(0);
