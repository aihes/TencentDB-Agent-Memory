/** Native OpenAI Responses API proxy with Agent Memory injection and L0 capture. */

import type { Context } from "hono";
import { apiKeyToKeyId, extractBearerToken, uuidv7 } from "./opik.js";
import { verifyUserKey } from "./auth.js";
import { extractSpaceIdFromPath, tryReportCreditFromPath } from "./credit-reporter.js";
import { isModelInPricing, resolveModelId } from "./pricing.js";
import { hasCostGuardMarker } from "./routes/whitelist.js";
import { resolveForwardTarget, resolveSessionKey } from "./guard-adapter.js";
import { inspectAndRecord } from "./identity.js";
import { countHumanTurns } from "./turnSeq.js";
import { OpenAIAdapter } from "./injection/adapters/openai.js";
import { OpenAIResponsesAdapter } from "./injection/adapters/openai-responses.js";
import type { AgentContextMetadata, AssetCapabilityFlags } from "./injection/types.js";
import { TdaiClient } from "./tdai/client.js";
import { deriveTdaiIdentity } from "./tdai/identity.js";
import { extractLatestUserMessage, recordTdaiTurn } from "./tdai/recorder.js";
import { trackWrite, withL0Retry } from "./tdai/pending-writes.js";
import type { TdaiIdentity, TdaiMessage } from "./tdai/types.js";
import { isExtractionAllowed, logExtractionSkipped } from "./extraction-gate.js";
import type { ProxyConfig } from "./types.js";

const SKIP_REQUEST_HEADERS = new Set(["host", "content-length", "transfer-encoding", "connection"]);
const SKIP_RESPONSE_HEADERS = new Set(["content-encoding", "content-length", "transfer-encoding", "connection"]);
const TOOL_ITEM_TYPES = new Set([
  "function_call",
  "custom_tool_call",
  "computer_call",
  "local_shell_call",
  "shell_call",
  "mcp_call",
]);
const MAX_TRACKED_TURNS = 10_000;

interface PendingUserTurn {
  message: TdaiMessage;
  updatedAt: number;
}

export interface ResponsesTerminal {
  responseId: string;
  status: string;
  text: string;
  hasToolCall: boolean;
  usage: Record<string, unknown> | null;
}

const pendingUserTurns = new Map<string, PendingUserTurn>();
const recordedResponseIds = new Set<string>();

export async function handleResponses(c: Context, config: ProxyConfig): Promise<Response> {
  const traceId = uuidv7();
  const authHeader = c.req.header("authorization") ?? c.req.header("Authorization") ?? "";
  const apiKey = extractBearerToken(authHeader);
  const spaceId = extractSpaceIdFromPath(c.req.path) ?? "";
  const verified = await verifyUserKey(apiKey, spaceId);
  if (verified.rejected) {
    return c.json({ error: { message: verified.rejectReason ?? "Authentication failed", type: "authentication_error" } }, 401);
  }

  let body: Record<string, unknown>;
  try {
    body = await c.req.json<Record<string, unknown>>();
  } catch {
    return c.json({ error: { message: "Invalid JSON body", type: "invalid_request_error" } }, 400);
  }

  const requestedModel = typeof body.model === "string" ? body.model : "unknown";
  if (!isModelInPricing(config.creditPricing, requestedModel)) {
    return c.json({
      error: {
        message: `Model '${requestedModel}' is not a registered display name in the credit pricing table`,
        type: "invalid_request_error",
        code: "model_not_found",
      },
    }, 400);
  }
  const modelId = resolveModelId(config.creditPricing, requestedModel);
  if (typeof body.model === "string" && modelId !== requestedModel) body.model = modelId;

  const isStream = body.stream === true;
  const pathParts = c.req.path.split("/").filter(Boolean);
  const agentFromPath = pathParts[0] && !["v1", "proxy", "skill-bridge", "memory-bridge"].includes(pathParts[0])
    ? pathParts[0]
    : undefined;
  const agentSource = agentFromPath ?? "codex";
  const reqHeaders: Record<string, string> = {};
  const lcHeaders: Record<string, string> = {};
  for (const [key, value] of c.req.raw.headers.entries()) {
    reqHeaders[key] = value;
    lcHeaders[key.toLowerCase()] = value;
  }
  inspectAndRecord("POST", c.req.path, reqHeaders, body, agentSource);

  const userId = verified.userId
    || c.req.header("x-user-id")
    || c.req.header("x-cb-user-id")
    || c.req.header("x-tdai-user-token")
    || "";
  const keyId = userId || (apiKey ? apiKeyToKeyId(apiKey) : "unknown");
  const { resolveConversationId } = await import("./session/session-key.js");
  const conversationId = resolveConversationId(c);
  const sessionKey = conversationId ?? resolveSessionKey(config, lcHeaders, c.req.path, body, keyId);
  const turnKey = `${keyId}:${sessionKey}`;

  const adapterMetadata: AgentContextMetadata = {
    protocol: "openai-responses",
    traceId,
    keyId,
    modelId,
    stream: isStream,
    agentSource,
    userId: userId || "anonymous",
    spaceId,
    sessionKey,
    requestPath: c.req.path,
  };
  let sessionMessages = responsesToOpenAIMessages(body, adapterMetadata);
  const currentUserMessage = extractLatestUserMessage(sessionMessages);
  if (conversationId && currentUserMessage) rememberPendingUserTurn(turnKey, currentUserMessage);

  let sessionInfo: Record<string, unknown> | null | undefined;
  let assetCapabilities: AssetCapabilityFlags | undefined;
  let injectionSkipped = !conversationId;

  if (config.sessionInit?.enabled && conversationId) {
    try {
      const { getSessionStore, handleSessionInit, parsePresetIdentity } = await import("./session/index.js");
      const { getMetadataClient } = await import("./meta/client.js");
      const store = getSessionStore();
      const metadataClient = getMetadataClient(config.coreSkill, spaceId, apiKey);
      const presetIdentity = parsePresetIdentity(config.sessionInit, lcHeaders);
      const compositeKey = `${agentSource}:${sessionKey}`;
      const identity = { userId: userId || "anonymous", agentSource, sessionId: sessionKey, spaceId };
      // Codex sends a rich item history even on its first HTTP request. The
      // generic history-scan recovery treats that as an existing conversation
      // and one-shot bypasses session initialization. A validated header preset
      // is deterministic, so prefer current-process state and let the normal
      // init path validate/register the preset instead of scanning prompt text.
      const recovered = await store.getOrRecover(compositeKey, identity, {
        metadataClient,
        // A complete header preset is sufficient identity evidence. Passing an
        // empty history keeps L2 recovery and repo identity binding, while
        // preventing the generic prompt-history scanner from bypassing init.
        messages: presetIdentity ? [] : sessionMessages,
      });

      let initResult;
      if (recovered?.status === "initialized") {
        const { injectSessionContextWithToggles } = await import("./session/context-injector.js");
        initResult = {
          intercepted: false,
          messages: recovered.bypassed
            ? sessionMessages
            : injectSessionContextWithToggles(
                sessionMessages,
                recovered.agentDetail ?? null,
                recovered.taskDetail ?? null,
                config.sessionInit,
                sessionKey,
              ),
          sessionInfo: recovered.sessionInfo,
          agentDetail: recovered.agentDetail,
          taskDetail: recovered.taskDetail,
          bypassed: recovered.bypassed,
          justRegistered: false,
        };
      } else {
        const initMessages = presetIdentity
          ? compactSessionInitMessages(sessionMessages)
          : sessionMessages;
        initResult = await handleSessionInit(
          sessionKey,
          userId || null,
          initMessages,
          config.sessionInit,
          store,
          { stream: isStream, modelId, protocol: "openai" },
          agentSource,
          metadataClient,
          apiKey,
          spaceId,
          presetIdentity,
        );
      }

      if (initResult.intercepted) {
        return c.json({
          error: {
            message:
              "The Responses endpoint cannot render an interactive session form. " +
              "Configure x-team-id, x-agent-id, and x-task-id headers for this Codex provider.",
            type: "invalid_request_error",
            code: "responses_session_identity_required",
          },
        }, 409);
      }

      if (initResult.bypassed) injectionSkipped = true;
      if (initResult.messages) {
        sessionMessages = initResult.messages;
        body = applySessionMessagesToResponses(body, sessionMessages);
      }
      sessionInfo = initResult.sessionInfo as Record<string, unknown> | null | undefined;

      const { restoreSessionSpaceId } = await import("./session/restore-space-id.js");
      restoreSessionSpaceId(sessionInfo, spaceId);

      if (!initResult.bypassed && sessionInfo) {
        try {
          const { fetchAssetCapabilities } = await import("./tdai/capabilities.js");
          assetCapabilities = await fetchAssetCapabilities({
            endpoint: config.tdai.endpoint,
            apiKey: config.tdai.apiKey,
            serviceId: config.tdai.serviceId,
            serviceIdOverride: spaceId,
            userId: (sessionInfo as { user_id?: string }).user_id,
            userKey: apiKey || null,
            timeoutMs: config.tdai.memory.timeoutMs,
          });
        } catch (error) {
          console.warn("[responses] asset capability lookup failed:", error instanceof Error ? error.message : String(error));
        }
      }

      if (
        !initResult.bypassed
        && initResult.justRegistered
        && sessionInfo
        && config.injection?.enabled
        && (config.injection.injectors?.length ?? 0) > 0
      ) {
        try {
          const injection = await import("./injection/index.js");
          await injection.prewarmFromConfig(config, {
            keyId: sessionKey,
            userId: userId || "anonymous",
            agentSource,
            spaceId,
            sessionInfo: sessionInfo as unknown as import("./session/types.js").SessionInfo,
            agentDetail: initResult.agentDetail ?? null,
            taskDetail: initResult.taskDetail ?? null,
            assetCapabilities,
            callerUserKey: apiKey || undefined,
          });
        } catch (error) {
          console.warn("[responses] injection prewarm failed:", error instanceof Error ? error.message : String(error));
        }
      }
    } catch (error) {
      console.error("[responses] session initialization failed:", error instanceof Error ? error.message : String(error));
      injectionSkipped = true;
      sessionInfo = undefined;
    }
  }

  const tdaiClient = assetCapabilities?.chat_memory === false ? null : createTdaiClient(config, spaceId);
  const tdaiIdentity = injectionSkipped
    ? null
    : deriveTdaiIdentity({
        sessionInfo,
        userId: userId || null,
        sessionKey,
        userKey: apiKey || undefined,
      });

  if (!injectionSkipped && config.injection?.enabled && config.injection.injectors.length > 0) {
    try {
      const { getInjectionPipeline } = await import("./injection/index.js");
      const turnSeq = countHumanTurns(sessionMessages, "openai");
      body = await getInjectionPipeline(config).process(body, {
        ...adapterMetadata,
        turnSeq,
        custom: sessionInfo
          ? { session: sessionInfo, assetCapabilities, userKey: apiKey || undefined }
          : undefined,
      });
      sessionMessages = responsesToOpenAIMessages(body, adapterMetadata);
    } catch (error) {
      console.warn("[responses] context injection failed; forwarding original request:", error instanceof Error ? error.message : String(error));
    }
  }

  const agentUpstream = agentFromPath ? config.upstream.agents?.[agentFromPath] : undefined;
  const effectiveApiKey = agentUpstream ? (agentUpstream.apiKey ?? "") : config.upstream.apiKey;
  const target = await resolveForwardTarget(config, {
    keyId: turnKey,
    messages: sessionMessages,
    protocol: "openai",
    hasTools: Array.isArray(body.tools) && body.tools.length > 0,
    body,
    modelId,
    defaultUpstreamUrl: agentUpstream?.url ?? config.upstream.url,
    requestPath: "/v1/responses",
    headers: lcHeaders,
    traceId,
    startTime: new Date().toISOString(),
    spaceId,
    useGuard: config.costGuard.markerOptIn ? hasCostGuardMarker(c.req.path) : false,
    agentName: agentFromPath,
  });

  const upstreamBody = target.bodyOverrides ? { ...body, ...target.bodyOverrides } : body;
  const upstreamHeaders = buildUpstreamHeaders(c, target.authHeaders, effectiveApiKey, sessionKey);
  const forwardTimeoutMs = config.server.forwardTimeoutMs ?? 600_000;
  let upstreamResponse: Response;
  try {
    upstreamResponse = await fetch(target.url, {
      method: "POST",
      headers: upstreamHeaders,
      body: JSON.stringify(upstreamBody),
      ...(forwardTimeoutMs > 0 ? { signal: AbortSignal.timeout(forwardTimeoutMs) } : {}),
    });
  } catch (error) {
    console.error("[responses] upstream request failed:", error instanceof Error ? error.message : String(error));
    return c.json({ error: { message: "Upstream request failed", type: "api_error" } }, 502);
  }

  const responseHeaders = copyResponseHeaders(upstreamResponse.headers);
  if (isStream && upstreamResponse.body) {
    const [clientStream, tapStream] = upstreamResponse.body.tee();
    void consumeResponsesSse(tapStream).then((terminal) => {
      if (terminal) {
        handleTerminalSideEffects({
          terminal,
          turnKey,
          fallbackUserMessage: currentUserMessage,
          client: tdaiClient,
          identity: tdaiIdentity,
          config,
          requestPath: c.req.path,
          modelId: target.model,
          upstreamUrl: target.url,
        });
      }
    }).catch((error) => {
      console.warn("[responses] SSE tap failed:", error instanceof Error ? error.message : String(error));
    });
    return new Response(clientStream, { status: upstreamResponse.status, headers: responseHeaders });
  }

  const responseText = await upstreamResponse.text();
  if (upstreamResponse.ok) {
    try {
      const payload = JSON.parse(responseText) as Record<string, unknown>;
      const terminal = extractResponsesTerminal(payload);
      handleTerminalSideEffects({
        terminal,
        turnKey,
        fallbackUserMessage: currentUserMessage,
        client: tdaiClient,
        identity: tdaiIdentity,
        config,
        requestPath: c.req.path,
        modelId: target.model,
        upstreamUrl: target.url,
      });
    } catch {
      // Preserve a successful non-JSON upstream response unchanged.
    }
  }
  return new Response(responseText, { status: upstreamResponse.status, headers: responseHeaders });
}

export function responsesToOpenAIMessages(
  body: Record<string, unknown>,
  metadata: AgentContextMetadata,
): Record<string, unknown>[] {
  const parsed = new OpenAIResponsesAdapter().parse(body, metadata);
  const serialized = new OpenAIAdapter().serialize(parsed);
  return Array.isArray(serialized.messages)
    ? serialized.messages as Record<string, unknown>[]
    : [];
}

export function extractResponsesTerminal(response: Record<string, unknown>): ResponsesTerminal {
  const output = Array.isArray(response.output) ? response.output as Record<string, unknown>[] : [];
  return {
    responseId: typeof response.id === "string" ? response.id : "",
    status: typeof response.status === "string" ? response.status : "",
    text: extractOutputText(output),
    hasToolCall: output.some((item) => TOOL_ITEM_TYPES.has(String(item.type ?? ""))),
    usage: isRecord(response.usage) ? response.usage : null,
  };
}

export async function consumeResponsesSse(stream: ReadableStream<Uint8Array>): Promise<ResponsesTerminal | null> {
  const reader = stream.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  let deltaText = "";
  let hasToolCall = false;
  let terminal: ResponsesTerminal | null = null;

  const processLine = (line: string): void => {
    const trimmed = line.trim();
    if (!trimmed.startsWith("data:")) return;
    const data = trimmed.slice(5).trim();
    if (!data || data === "[DONE]") return;
    let event: Record<string, unknown>;
    try {
      event = JSON.parse(data) as Record<string, unknown>;
    } catch {
      return;
    }
    const eventType = String(event.type ?? "");
    if (eventType === "response.output_text.delta" && typeof event.delta === "string") {
      deltaText += event.delta;
    }
    if ((eventType === "response.output_item.added" || eventType === "response.output_item.done") && isRecord(event.item)) {
      hasToolCall ||= TOOL_ITEM_TYPES.has(String(event.item.type ?? ""));
    }
    if (eventType === "response.completed" && isRecord(event.response)) {
      terminal = extractResponsesTerminal(event.response);
      if (!terminal.text) terminal.text = deltaText;
      terminal.hasToolCall ||= hasToolCall;
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    pending += decoder.decode(value, { stream: true });
    let newline = pending.indexOf("\n");
    while (newline >= 0) {
      processLine(pending.slice(0, newline).replace(/\r$/, ""));
      pending = pending.slice(newline + 1);
      newline = pending.indexOf("\n");
    }
  }
  pending += decoder.decode();
  if (pending) processLine(pending);
  return terminal;
}

function applySessionMessagesToResponses(
  body: Record<string, unknown>,
  messages: Record<string, unknown>[],
): Record<string, unknown> {
  const system = messages.find((message) => message.role === "system");
  if (!system) return body;
  const text = extractMessageText(system.content);
  return text ? { ...body, instructions: text } : body;
}

function compactSessionInitMessages(messages: Record<string, unknown>[]): Record<string, unknown>[] {
  const system = messages.find((message) => message.role === "system");
  let latestUser: Record<string, unknown> | undefined;
  for (let index = messages.length - 1; index >= 0; index--) {
    if (messages[index]?.role === "user") {
      latestUser = messages[index];
      break;
    }
  }
  return [system, latestUser].filter((message): message is Record<string, unknown> => !!message);
}

function extractMessageText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content.map((part) => {
    if (!isRecord(part)) return "";
    return typeof part.text === "string" ? part.text : typeof part.content === "string" ? part.content : "";
  }).filter(Boolean).join("\n");
}

function extractOutputText(output: Record<string, unknown>[]): string {
  const parts: string[] = [];
  for (const item of output) {
    if (item.type !== "message" || !Array.isArray(item.content)) continue;
    for (const content of item.content as Record<string, unknown>[]) {
      if ((content.type === "output_text" || content.type === "text") && typeof content.text === "string") {
        parts.push(content.text);
      }
    }
  }
  return parts.join("");
}

function rememberPendingUserTurn(key: string, message: TdaiMessage): void {
  if (pendingUserTurns.size >= MAX_TRACKED_TURNS && !pendingUserTurns.has(key)) {
    const oldest = [...pendingUserTurns.entries()].sort((a, b) => a[1].updatedAt - b[1].updatedAt)[0]?.[0];
    if (oldest) pendingUserTurns.delete(oldest);
  }
  pendingUserTurns.set(key, { message, updatedAt: Date.now() });
}

function handleTerminalSideEffects(args: {
  terminal: ResponsesTerminal;
  turnKey: string;
  fallbackUserMessage: TdaiMessage | null;
  client: TdaiClient | null;
  identity: TdaiIdentity | null;
  config: ProxyConfig;
  requestPath: string;
  modelId: string;
  upstreamUrl: string;
}): void {
  const { terminal } = args;
  if (terminal.status !== "completed" || terminal.hasToolCall || !terminal.text.trim()) return;
  if (terminal.responseId && recordedResponseIds.has(terminal.responseId)) return;
  if (terminal.responseId) {
    if (recordedResponseIds.size >= MAX_TRACKED_TURNS) recordedResponseIds.clear();
    recordedResponseIds.add(terminal.responseId);
  }

  const pending = pendingUserTurns.get(args.turnKey)?.message ?? args.fallbackUserMessage;
  pendingUserTurns.delete(args.turnKey);
  if (args.client && args.identity && pending && isExtractionAllowed(args.config, "tdai-memory")) {
    trackWrite(withL0Retry(() => recordTdaiTurn(args.client!, args.identity, pending, terminal.text)))
      .catch((error) => console.error("[responses] L0 write failed:", error));
  } else if (!isExtractionAllowed(args.config, "tdai-memory")) {
    logExtractionSkipped(args.config, "tdai-memory", args.identity?.sessionId);
  }

  void tryReportCreditFromPath(
    args.config.creditReport,
    args.requestPath,
    terminal.usage,
    args.config.creditPricing,
    args.modelId,
    args.upstreamUrl,
  ).catch((error) => console.warn("[responses] credit report failed:", error));
}

function buildUpstreamHeaders(
  c: Context,
  targetHeaders: Record<string, string> | null,
  effectiveApiKey: string,
  sessionKey: string,
): Record<string, string> {
  const headers: Record<string, string> = {};
  for (const [key, value] of c.req.raw.headers.entries()) {
    if (!SKIP_REQUEST_HEADERS.has(key.toLowerCase())) headers[key] = value;
  }
  headers["content-type"] = "application/json";
  if (effectiveApiKey && !targetHeaders) headers.authorization = `Bearer ${effectiveApiKey}`;
  for (const [key, value] of Object.entries(targetHeaders ?? {})) headers[key] = value;
  if (sessionKey) headers["x-vertex-ai-session-id"] = sessionKey;
  return headers;
}

function copyResponseHeaders(source: Headers): Headers {
  const headers = new Headers();
  for (const [key, value] of source.entries()) {
    if (!SKIP_RESPONSE_HEADERS.has(key.toLowerCase())) headers.set(key, value);
  }
  return headers;
}

function createTdaiClient(config: ProxyConfig, spaceId: string): TdaiClient | null {
  if (!config.tdai.enabled || !config.tdai.memory.enabled || !config.tdai.endpoint) return null;
  return new TdaiClient({
    enabled: config.tdai.enabled && config.tdai.memory.enabled,
    endpoint: config.tdai.endpoint,
    apiKey: config.tdai.apiKey,
    serviceId: spaceId || config.tdai.serviceId,
    writeL0: config.tdai.memory.writeL0,
    recallL1: config.tdai.memory.recallL1,
    injectL2L3: config.tdai.memory.injectL2L3,
    l1Limit: config.tdai.memory.l1Limit,
    l2Limit: config.tdai.memory.l2Limit,
    timeoutMs: config.tdai.memory.timeoutMs,
  });
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
