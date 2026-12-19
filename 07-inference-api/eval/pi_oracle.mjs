/**
 * Isolated MobileCode/Pi execution oracle for the ASM Flash Next harness.
 *
 * Imports the unchanged MobileCode `edit-args.mjs` and `strict-tool-arguments.mjs`
 * modules alongside `@earendil-works/pi-coding-agent` file tool definitions,
 * executes requests inside a disposable workspace, and emits JSON results on stdout.
 *
 * Zero edits to MobileCode/Pi are made.
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import { createRequire } from 'node:module';

const PI_LIB_DIR = process.env.PI_LIB_DIR || '/pi-src/lib';
const PI_NODE_MODULES = process.env.PI_NODE_MODULES || '/app/node_modules';

async function loadPiModules() {
  const editArgsUrl = new URL(`file://${path.join(PI_LIB_DIR, 'edit-args.mjs')}`);
  const strictArgsUrl = new URL(`file://${path.join(PI_LIB_DIR, 'strict-tool-arguments.mjs')}`);
  const sdkPkg = path.join(PI_NODE_MODULES, '@earendil-works/pi-coding-agent/dist/index.js');
  const [{ prepareEditCompat }, { argumentTextIsExecutable }, sdk] = await Promise.all([
    import(editArgsUrl.href),
    import(strictArgsUrl.href),
    import(`file://${sdkPkg}`),
  ]);
  return {
    prepareEditCompat,
    argumentTextIsExecutable,
    createEditToolDefinition: sdk.createEditToolDefinition,
    createWriteToolDefinition: sdk.createWriteToolDefinition,
    createReadToolDefinition: sdk.createReadToolDefinition,
  };
}

function extractText(result) {
  if (!result || !Array.isArray(result.content)) return '';
  return result.content
    .filter((part) => part && part.type === 'text' && typeof part.text === 'string')
    .map((part) => part.text)
    .join('\n');
}

function isResultError(result) {
  return Boolean(result?.details?.isError || result?.isError);
}

async function runSingle(mods, req) {
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'asm-pi-oracle-'));
  try {
    const relPath = req.file_path || '';
    const absTarget = relPath ? path.join(tmpDir, relPath) : '';
    if (typeof req.initial_content === 'string' && relPath) {
      await fs.mkdir(path.dirname(absTarget), { recursive: true });
      await fs.writeFile(absTarget, req.initial_content, 'utf8');
    }

    const calls = Array.isArray(req.calls) ? req.calls : [];
    const stepResults = [];
    let lastError = null;
    let lastOutput = '';
    let lastAction = 'none';

    for (const call of calls) {
      const toolName = String(call.name || '');
      const rawArgs = typeof call.raw_arguments === 'string' ? call.raw_arguments : null;
      if (rawArgs !== null && !mods.argumentTextIsExecutable(rawArgs)) {
        lastAction = 'blocked_incomplete_json';
        lastError = 'Tool arguments were cut off before they formed complete JSON, so the tool did not run.';
        stepResults.push({ tool: toolName, ok: false, is_error: true, error: lastError });
        continue;
      }
      let args = call.arguments;
      if (args === undefined && rawArgs !== null) {
        args = JSON.parse(rawArgs);
      }

      if (toolName === 'read') {
        lastAction = 'read';
        const read = mods.createReadToolDefinition(tmpDir);
        try {
          const res = await read.execute('oracle-read', args, undefined, undefined, { cwd: tmpDir });
          const text = extractText(res);
          const err = isResultError(res);
          lastOutput = text;
          if (err) lastError = text;
          stepResults.push({ tool: 'read', ok: !err, is_error: err, text });
        } catch (exc) {
          lastError = exc instanceof Error ? exc.message : String(exc);
          stepResults.push({ tool: 'read', ok: false, is_error: true, error: lastError });
        }
        continue;
      }

      if (toolName === 'write') {
        lastAction = 'write';
        const write = mods.createWriteToolDefinition(tmpDir);
        try {
          const targetPath = args?.path ?? args?.file_path;
          const content = args?.content ?? args?.contents;
          if (typeof targetPath !== 'string' || typeof content !== 'string') {
            lastError = 'write requires path and content strings';
            stepResults.push({ tool: 'write', ok: false, is_error: true, error: lastError });
            continue;
          }
          const res = await write.execute('oracle-write', { path: targetPath, content }, undefined, undefined, { cwd: tmpDir });
          const text = extractText(res);
          const err = isResultError(res);
          lastOutput = text;
          if (err) lastError = text;
          stepResults.push({ tool: 'write', ok: !err, is_error: err, text });
        } catch (exc) {
          lastError = exc instanceof Error ? exc.message : String(exc);
          stepResults.push({ tool: 'write', ok: false, is_error: true, error: lastError });
        }
        continue;
      }

      if (toolName === 'edit') {
        const prepared = mods.prepareEditCompat(args);
        if (prepared.result) {
          lastAction = 'edit_rejected';
          const text = extractText(prepared.result);
          lastError = text;
          lastOutput = text;
          stepResults.push({ tool: 'edit', ok: false, is_error: true, error: text, rejected_by: 'edit-compat' });
          continue;
        }
        const plan = prepared.plan;
        if (plan.action === 'edit') {
          lastAction = 'edit';
          const edit = mods.createEditToolDefinition(tmpDir);
          try {
            const res = await edit.execute('oracle-edit', { path: plan.path, edits: plan.edits }, undefined, undefined, { cwd: tmpDir });
            const text = extractText(res);
            const err = isResultError(res);
            lastOutput = text;
            if (err) lastError = text;
            stepResults.push({ tool: 'edit', ok: !err, is_error: err, text });
          } catch (exc) {
            lastError = exc instanceof Error ? exc.message : String(exc);
            stepResults.push({ tool: 'edit', ok: false, is_error: true, error: lastError });
          }
        } else if (plan.action === 'write') {
          lastAction = 'write_via_edit';
          const write = mods.createWriteToolDefinition(tmpDir);
          try {
            const res = await write.execute('oracle-write', { path: plan.path, content: plan.content }, undefined, undefined, { cwd: tmpDir });
            const text = extractText(res);
            const err = isResultError(res);
            lastOutput = text;
            if (err) lastError = text;
            stepResults.push({ tool: 'edit', ok: !err, is_error: err, text });
          } catch (exc) {
            lastError = exc instanceof Error ? exc.message : String(exc);
            stepResults.push({ tool: 'edit', ok: false, is_error: true, error: lastError });
          }
        }
        continue;
      }

      lastAction = 'unknown_tool';
      lastError = `unknown tool: ${toolName}`;
      stepResults.push({ tool: toolName, ok: false, is_error: true, error: lastError });
    }

    let finalContent = null;
    if (absTarget) {
      try {
        finalContent = await fs.readFile(absTarget, 'utf8');
      } catch {
        finalContent = null;
      }
    }

    return {
      ok: stepResults.length > 0 && stepResults.every((s) => s.ok),
      executed_action: lastAction,
      is_error: stepResults.some((s) => s.is_error),
      error_message: lastError,
      final_content: finalContent,
      output_text: lastOutput,
      details: { steps: stepResults },
    };
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true });
  }
}

async function main() {
  const chunks = [];
  for await (const chunk of process.stdin) chunks.push(chunk);
  const input = JSON.parse(Buffer.concat(chunks).toString('utf8'));
  const mods = await loadPiModules();
  if (Array.isArray(input.batch)) {
    const results = [];
    for (const req of input.batch) {
      results.push(await runSingle(mods, req));
    }
    process.stdout.write(JSON.stringify({ results }) + '\n');
    return;
  }
  const result = await runSingle(mods, input);
  process.stdout.write(JSON.stringify(result) + '\n');
}

main().catch((err) => {
  process.stderr.write(String(err?.stack || err) + '\n');
  process.exit(1);
});
