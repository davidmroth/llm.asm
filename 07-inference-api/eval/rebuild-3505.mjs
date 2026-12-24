/**
 * Rebuild TotalWar request 3505 from a truncated copy of the Pi session.
 * Does not prompt, continue, or abort the live chat.
 */
import { mkdirSync, readFileSync, writeFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import {
  createAgentSession,
  DefaultResourceLoader,
  SessionManager,
  ModelRuntime,
  SettingsManager,
} from '@earendil-works/pi-coding-agent';
import { convertToLlm } from '/app/node_modules/@earendil-works/pi-coding-agent/dist/core/messages.js';
import { convertMessages } from '/app/node_modules/@earendil-works/pi-coding-agent/node_modules/@earendil-works/pi-ai/dist/api/openai-completions.js';
import { warmPlaywrightBridge, getCdpEndpoint } from '/app/lib/playwright-bridge.mjs';
import { warmHarnessBridge, getCachedHarnessTools } from '/app/lib/harness-bridge.mjs';
import {
  activeToolNamesForHost,
  createToolHostExtension,
  createWorkspaceToolClassifier,
} from '/app/lib/tool-host.mjs';
import { toolHostInstructions } from '/app/lib/tool-host-instructions.mjs';
import { createModelCapabilityGuardExtension } from '/app/lib/model-capability-guard.mjs';
import { createCatalogModelExtension } from '/app/lib/catalog-model-request.mjs';
import { createReplyChannelExtension } from '/app/lib/reply-channel.mjs';
import { createAgentSpeakingStyleExtension } from '/app/lib/speaking-style.mjs';
import { createConversationPlanPromptExtension, buildConversationPlanStateBlock } from '/app/extensions/conversation-plan/prompt.mjs';
import { SessionPlanRepository } from '/app/extensions/conversation-plan/repository.mjs';
import { SessionPlanFeedbackRepository } from '/app/extensions/conversation-plan/feedback-repository.mjs';
import { PlanFeedbackService } from '/app/extensions/conversation-plan/feedback-service.mjs';
import { createRequestIdentityExtension } from '/app/lib/request-identity.mjs';
import { createConversationCorrelationExtension } from '/app/lib/conversation-correlation.mjs';
import { localTimePromptLine, wakeTurnSystemPrompt } from '/app/lib/wake-intent.mjs';

const PI_ROOT = '/app';
const AGENT_DIR = '/data/mobilecode/pi/agent';
const WORK_DIR = '/data/projects/TotalWar Clone';
const SOURCE_SESSION =
  '/data/mobilecode/pi/sessions/2026-12-23T18-18-15-274Z_01a2a420-136a-7043-a505-e5335c358e19.jsonl';
const OUT_DIR = '/tmp/tw-3505-rebuild';
const SESSIONS_DIR = join(OUT_DIR, 'sessions');
const TRUNCATED_SESSION = join(SESSIONS_DIR, 'truncated.jsonl');
const KEEP_THROUGH_LINE = 264;
const CRASH_MS = 1798105392333;
const CONVERSATION_ID = '01a2a420-136a-7043-a505-e5335c358e19';

const BROWSER_TOOLS_EXTENSION = join(PI_ROOT, 'extensions', 'browser-tools.ts');
const HARNESS_TOOLS_EXTENSION = join(PI_ROOT, 'extensions', 'harness-tools.ts');
const MINDFORGE_TOOLS_EXTENSION = join(PI_ROOT, 'extensions', 'mindforge.js');
const WAKE_TOOLS_EXTENSION = join(PI_ROOT, 'extensions', 'wake-tools.ts');
const TODO_TOOLS_EXTENSION = join(PI_ROOT, 'extensions', 'conversation-todos', 'extension.ts');
const PLAN_TOOLS_EXTENSION = join(PI_ROOT, 'extensions', 'conversation-plan', 'extension.ts');
const TURN_OUTCOME_EXTENSION = join(PI_ROOT, 'extensions', 'turn-outcome', 'extension.ts');
const HELP_REQUEST_EXTENSION = join(PI_ROOT, 'extensions', 'help-request', 'extension.ts');
const SESSION_HISTORY_EXTENSION = join(PI_ROOT, 'extensions', 'session-history', 'extension.ts');
const EDIT_COMPAT_EXTENSION = join(PI_ROOT, 'extensions', 'edit-compat.ts');
const STRICT_TOOL_ARGUMENTS_EXTENSION = join(PI_ROOT, 'extensions', 'strict-tool-arguments.ts');
const COMPACTION_BUDGET_EXTENSION = join(PI_ROOT, 'extensions', 'compaction-budget.ts');
const NERVOUS_SYSTEM_EXTENSION = join(PI_ROOT, 'extensions', 'nervous-system', 'extension.ts');
const ENABLE_PLAYWRIGHT_MCP = true;
const CDP_ENDPOINT = getCdpEndpoint();

const isWorkspaceTool = createWorkspaceToolClassifier([
  BROWSER_TOOLS_EXTENSION,
  EDIT_COMPAT_EXTENSION,
  HARNESS_TOOLS_EXTENSION,
]);

function truncateSessionCopy() {
  mkdirSync(SESSIONS_DIR, { recursive: true });
  const lines = readFileSync(SOURCE_SESSION, 'utf8').split('\n');
  const kept = lines.slice(0, KEEP_THROUGH_LINE);
  writeFileSync(TRUNCATED_SESSION, kept.join('\n') + '\n');
}

function appendIfExists(opts, path, extraPrompt) {
  if (!existsSync(path)) return;
  opts.additionalExtensionPaths = [...(opts.additionalExtensionPaths || []), path];
  if (extraPrompt) {
    opts.appendSystemPrompt = [...(opts.appendSystemPrompt || []), extraPrompt];
  }
}

async function createResourceLoader(sessionManager, catalogModel) {
  const settingsManager = SettingsManager.create(WORK_DIR, AGENT_DIR);
  const speakingStyleRef = { value: '' };
  const framed = JSON.parse(process.env.PI_FRAMED_REPLY_MODELS || '[]');
  const opts = {
    cwd: WORK_DIR,
    agentDir: AGENT_DIR,
    settingsManager,
    extensionFactories: [
      createAgentSpeakingStyleExtension(() => speakingStyleRef.value),
      createConversationPlanPromptExtension(sessionManager),
      createRequestIdentityExtension(),
      createReplyChannelExtension(framed),
      createCatalogModelExtension(catalogModel),
      createConversationCorrelationExtension({
        acceptsConversationId: () => true,
      }),
      createModelCapabilityGuardExtension({
        capabilitiesForModel: () => ({
          capabilities: { vision: true, toolCalling: true, streaming: true },
        }),
      }),
      createToolHostExtension({
        toolHostForModel: () => 'pi',
        capabilitiesForModel: () => ({
          capabilities: { vision: true, toolCalling: true, streaming: true },
        }),
        isWorkspaceTool,
        instructionsFor: (toolHost, capabilities) =>
          toolHostInstructions(toolHost, {
            browserToolsAvailable: ENABLE_PLAYWRIGHT_MCP,
            cdpEndpoint: CDP_ENDPOINT,
            harnessToolsAvailable: getCachedHarnessTools().some((tool) => tool.name === 'send_file_to_user'),
            capabilities,
          }),
      }),
    ],
  };
  appendIfExists(opts, BROWSER_TOOLS_EXTENSION);
  appendIfExists(opts, HARNESS_TOOLS_EXTENSION);
  appendIfExists(
    opts,
    WAKE_TOOLS_EXTENSION,
    'Scheduling: use set_wake / list_wakes / cancel_wake for delayed follow-ups in this same chat. ' +
      'Prefer cron (5-field crontab) on set_wake — e.g. */5 * * * * or 0 * * * *; delaySeconds for relative waits. ' +
      'Cron hours are America/Chicago wall clock, not UTC. ' +
      'Never bash sleep, while-true polls, or long wait loops — those freeze the UI. ' +
      'After set_wake succeeds, end your turn. ' +
      'If it reports schedules already pending, cancel_wake the one this replaces, or pass keepExisting true only when the jobs are different.',
  );
  appendIfExists(opts, TODO_TOOLS_EXTENSION);
  appendIfExists(
    opts,
    PLAN_TOOLS_EXTENSION,
    'Plan mode: a plan is a document, not chat text. Use a plan for lengthy answers the user is likely to review and respond to piece by piece (a design, proposal, comparison, audit, or multi-section explanation with tables or diagrams), not only for implementation work: in the plan viewer the user can comment on any paragraph, list item, table cell, row, or column, mermaid diagram, to-do, or decision and send that feedback in one batch. Keep short, direct answers in chat. For an answer that is not implementation work, todos are the follow-up actions the user can approve and decisions record the scope and constraints the user has already set. Call update_conversation_plan as a structured tool call with operation replace, including title, body (narrative markdown and mermaid, not the checklist), todos (complete list of text + status), and decisions (complete list of label + detail). First replace creates the card; every later replace updates that same card in place — never ask the user or app to republish. When a CONVERSATION PLAN STATE block is present, treat it as authoritative for visibility and content. Never print the plan or JSON text for it. Do not use CreatePlan or createPlan. Do not write a docs markdown file and send_file_to_user it — that is only a download chip. When the user asks to build the published plan, call operation exit, then implement the to-dos in order and replace each status as it finishes. All other tools remain available.',
  );
  appendIfExists(
    opts,
    TURN_OUTCOME_EXTENSION,
    'Turn outcome: call report_turn_outcome exactly once near the end of every user turn, before the final response. Report success only when the current request is complete and include concrete evidence; otherwise report failure with an actionable reason.',
  );
  appendIfExists(
    opts,
    HELP_REQUEST_EXTENSION,
    'When you are stuck, or told you are repeating and may not have noticed, call report_help with workingOn (what you are working on), difficulty (what is stuck), and need (what you need from the user). That call is what the user sees. Do not put the request only in chat text. After it succeeds, stop calling tools.',
  );
  appendIfExists(
    opts,
    SESSION_HISTORY_EXTENSION,
    'Session history: if earlier turns in this chat were compacted and you need exact details from earlier messages, call search_session_history or read_session_history. Do not inspect ~/.pi or /data/mobilecode/pi from bash.',
  );
  appendIfExists(opts, COMPACTION_BUDGET_EXTENSION);
  appendIfExists(opts, NERVOUS_SYSTEM_EXTENSION);
  appendIfExists(opts, EDIT_COMPAT_EXTENSION);
  appendIfExists(opts, STRICT_TOOL_ARGUMENTS_EXTENSION);
  appendIfExists(
    opts,
    MINDFORGE_TOOLS_EXTENSION,
    'Long-term memory is MindForge, a local SQLite store shared by coding agents. Use memory_add to save durable preferences and memory_search to recall them. Pass use_embedding false.',
  );
  const loader = new DefaultResourceLoader(opts);
  await loader.reload();
  return { loader, settingsManager };
}

function convertTools(tools) {
  return tools.map((tool) => ({
    type: 'function',
    function: {
      name: tool.name,
      description: tool.description,
      parameters: tool.parameters,
    },
  }));
}

function sanitizeAsmMessages(messages) {
  return messages.map((message) => {
    const clean = { role: message.role };
    if (message.content !== undefined) clean.content = message.content;
    if (message.reasoning_content !== undefined) clean.reasoning_content = message.reasoning_content;
    if (message.tool_calls !== undefined) clean.tool_calls = message.tool_calls;
    if (message.tool_call_id !== undefined) clean.tool_call_id = message.tool_call_id;
    return clean;
  });
}

function applyTurnSystemPrompt(session, sessionManager) {
  let prompt = session.systemPrompt || '';
  prompt = wakeTurnSystemPrompt({
    systemPrompt: prompt,
    clock: localTimePromptLine(CRASH_MS),
    prompt: '',
    pending: { known: false, reminders: [] },
  });
  const planRepository = new SessionPlanRepository(sessionManager);
  const plan = planRepository.getPlan();
  const feedback = new PlanFeedbackService(
    planRepository,
    new SessionPlanFeedbackRepository(sessionManager),
  );
  const stateBlock = buildConversationPlanStateBlock(plan, feedback.getOpenComments());
  prompt = `${prompt}\n\n${stateBlock}`.trim();
  prompt = `${prompt}\n\n${toolHostInstructions('pi', {
    browserToolsAvailable: ENABLE_PLAYWRIGHT_MCP,
    cdpEndpoint: CDP_ENDPOINT,
    harnessToolsAvailable: getCachedHarnessTools().some((tool) => tool.name === 'send_file_to_user'),
    capabilities: { vision: true, toolCalling: true, streaming: true },
  })}`.trim();
  return { prompt, planMode: plan?.mode || null, planTitle: plan?.title || null };
}

async function waitForMindforge(session) {
  const deadline = Date.now() + 15000;
  while (Date.now() < deadline && !session.getAllTools().some((tool) => tool.name === 'memory_add')) {
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
}

async function main() {
  mkdirSync(OUT_DIR, { recursive: true });
  truncateSessionCopy();
  await warmPlaywrightBridge();
  await warmHarnessBridge();

  const modelRuntime = await ModelRuntime.create({
    modelsPath: join(AGENT_DIR, 'models.json'),
    authPath: join(AGENT_DIR, 'auth.json'),
    refreshOnCreate: false,
  });
  const sessionManager = SessionManager.open(TRUNCATED_SESSION, SESSIONS_DIR, WORK_DIR);
  const catalogModel = { id: 'local/qwen3.8-flash-next' };
  const { loader, settingsManager } = await createResourceLoader(sessionManager, catalogModel);
  const { session } = await createAgentSession({
    cwd: WORK_DIR,
    agentDir: AGENT_DIR,
    modelRuntime,
    sessionManager,
    settingsManager,
    resourceLoader: loader,
    noTools: 'builtin',
  });

  const localModel = modelRuntime.getModel('local', 'qwen3.8-flash-next');
  if (!localModel) {
    throw new Error('local/qwen3.8-flash-next is missing from ModelRuntime');
  }
  await session.setModel(localModel);
  await waitForMindforge(session);

  const caps = { toolCalling: true };
  session.setActiveToolsByName(
    activeToolNamesForHost('pi', session.getAllTools(), isWorkspaceTool, caps),
  );

  const context = sessionManager.buildSessionContext();
  const llmMessages = convertToLlm(context.messages);
  const { prompt, planMode, planTitle } = applyTurnSystemPrompt(session, sessionManager);
  const activeNames = new Set(
    activeToolNamesForHost('pi', session.getAllTools(), isWorkspaceTool, caps),
  );
  const activeTools = session.getAllTools().filter((tool) => activeNames.has(tool.name));
  const model = session.model;
  const openaiMessages = convertMessages(
    model,
    { systemPrompt: prompt, messages: llmMessages, tools: activeTools },
    {
      supportsStore: false,
      supportsStrictMode: false,
      supportsDeveloperRole: false,
      supportsReasoningEffort: false,
      supportsUsageInStreaming: true,
      maxTokensField: 'max_tokens',
      requiresToolResultName: false,
      requiresAssistantAfterToolResult: false,
      requiresThinkingAsText: false,
      requiresReasoningContentOnAssistantMessages: false,
    },
  );
  const request = {
    model: 'qwen3.8-flash-next',
    conversation_id: CONVERSATION_ID,
    messages: sanitizeAsmMessages(openaiMessages),
    tools: convertTools(activeTools),
    stream: true,
    stream_options: { include_usage: true },
    max_tokens: model.maxTokens || 16384,
  };

  const summary = {
    sessionFile: sessionManager.getSessionFile(),
    thinkingLevel: context.thinkingLevel,
    model: context.model,
    sessionModel: session.model
      ? { provider: session.model.provider, id: session.model.id, api: session.model.api, reasoning: session.model.reasoning, maxTokens: session.model.maxTokens }
      : null,
    contextMessages: context.messages.length,
    llmMessages: llmMessages.length,
    openaiMessages: openaiMessages.length,
    tools: activeTools.length,
    hasMindforge: activeTools.some((tool) => tool.name === 'memory_add'),
    toolNames: activeTools.map((tool) => tool.name),
    systemPromptChars: prompt.length,
    idleSystemPromptChars: (session.systemPrompt || '').length,
    planMode,
    planTitle,
    lastRole: openaiMessages.at(-1)?.role,
    lastToolCallId: openaiMessages.at(-1)?.tool_call_id || null,
    reasoningMessages: request.messages.filter((message) => message.reasoning_content).length,
    clock: localTimePromptLine(CRASH_MS),
  };
  writeFileSync(join(OUT_DIR, 'summary.json'), JSON.stringify(summary, null, 2));
  writeFileSync(join(OUT_DIR, 'system-prompt.txt'), prompt);
  writeFileSync(join(OUT_DIR, 'request.json'), JSON.stringify(request));
  writeFileSync(join(OUT_DIR, 'messages.json'), JSON.stringify(openaiMessages, null, 2));
  console.log(JSON.stringify(summary, null, 2));
  process.exit(0);
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
