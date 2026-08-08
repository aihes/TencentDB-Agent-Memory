/** OpenAI Responses API adapter with lossless typed-item preservation. */

import type { ProtocolAdapter } from "./interface.js";
import type {
  AgentContext,
  AgentContextMetadata,
  AgentTool,
  ContextBlock,
  ContextMessage,
  MessageRole,
} from "../types.js";

const PASSTHROUGH_TOOLS = "__responses_passthrough_tools";

interface IndexedRawTool {
  index: number;
  value: Record<string, unknown>;
}

export class OpenAIResponsesAdapter implements ProtocolAdapter {
  readonly protocol = "openai-responses" as const;

  parse(body: Record<string, unknown>, metadata: AgentContextMetadata): AgentContext {
    const messages: ContextMessage[] = [];
    if (body.instructions !== undefined && body.instructions !== null) {
      messages.push({
        role: "system",
        blocks: this.parseInstructions(body.instructions),
        metadata: { responsesSource: "instructions" },
      });
    }

    if (typeof body.input === "string") {
      messages.push({
        role: "user",
        blocks: [{ type: "text", content: body.input }],
        metadata: { responsesSource: "input_string" },
      });
    } else if (Array.isArray(body.input)) {
      for (const item of body.input) messages.push(this.parseItem(item));
    }

    const requestParams: Record<string, unknown> = {};
    for (const [key, value] of Object.entries(body)) {
      if (key !== "instructions" && key !== "input" && key !== "tools") {
        requestParams[key] = value;
      }
    }

    let tools: AgentTool[] | undefined;
    if (Array.isArray(body.tools)) {
      tools = [];
      const passthrough: IndexedRawTool[] = [];
      body.tools.forEach((raw, index) => {
        const tool = raw as Record<string, unknown>;
        if (tool.type === "function" && typeof tool.name === "string") {
          tools!.push({
            name: tool.name,
            description: typeof tool.description === "string" ? tool.description : "",
            parameters: isRecord(tool.parameters) ? tool.parameters : {},
            metadata: { responsesRawTool: tool, responsesToolIndex: index },
          });
        } else {
          passthrough.push({ index, value: tool });
        }
      });
      requestParams[PASSTHROUGH_TOOLS] = passthrough;
    }

    return { messages, tools, requestParams, metadata };
  }

  serialize(ctx: AgentContext): Record<string, unknown> {
    const requestParams = { ...ctx.requestParams };
    const passthrough = Array.isArray(requestParams[PASSTHROUGH_TOOLS])
      ? requestParams[PASSTHROUGH_TOOLS] as IndexedRawTool[]
      : [];
    delete requestParams[PASSTHROUGH_TOOLS];

    const systemText = ctx.messages
      .filter((message) => message.role === "system")
      .flatMap((message) => message.blocks)
      .filter((block) => block.type === "text")
      .map((block) => block.content)
      .filter(Boolean)
      .join("\n\n");

    const input = ctx.messages
      .filter((message) => message.role !== "system")
      .map((message) => this.serializeMessage(message));

    const body: Record<string, unknown> = { ...requestParams, input };
    if (systemText) body.instructions = systemText;

    const indexedTools: IndexedRawTool[] = [...passthrough];
    for (const tool of ctx.tools ?? []) {
      const raw = isRecord(tool.metadata?.responsesRawTool)
        ? tool.metadata.responsesRawTool as Record<string, unknown>
        : {};
      const index = typeof tool.metadata?.responsesToolIndex === "number"
        ? tool.metadata.responsesToolIndex
        : Number.MAX_SAFE_INTEGER;
      indexedTools.push({
        index,
        value: {
          ...raw,
          type: "function",
          name: tool.name,
          description: tool.description,
          parameters: tool.parameters,
        },
      });
    }
    if (indexedTools.length > 0) {
      body.tools = indexedTools.sort((a, b) => a.index - b.index).map((entry) => entry.value);
    }
    return body;
  }

  private parseInstructions(raw: unknown): ContextBlock[] {
    if (typeof raw === "string") return [{ type: "text", content: raw }];
    if (Array.isArray(raw)) return raw.map((part) => this.parseContentPart(part, "system"));
    return [{ type: "custom", content: JSON.stringify(raw), metadata: { responsesRawPart: raw } }];
  }

  private parseItem(raw: unknown): ContextMessage {
    const item = isRecord(raw) ? raw : { type: "unknown", value: raw };
    const type = typeof item.type === "string" ? item.type : "message";

    if (type === "message") {
      const role = normalizeRole(item.role);
      const content: ContextBlock[] = Array.isArray(item.content)
        ? item.content.map((part) => this.parseContentPart(part, role))
        : typeof item.content === "string"
          ? [{ type: "text", content: item.content }]
          : [];
      return {
        role,
        blocks: content,
        metadata: { responsesSource: "item", responsesRawItem: item },
      };
    }

    if (type === "function_call" || type === "custom_tool_call") {
      return {
        role: "assistant",
        blocks: [{
          type: "tool_use",
          content: JSON.stringify({
            name: item.name ?? "unknown",
            arguments: item.arguments ?? item.input ?? "",
          }),
          metadata: {
            tool_id: item.call_id ?? item.id ?? "",
            responsesItemType: type,
            responsesRawItem: item,
          },
        }],
        metadata: { responsesSource: "item", responsesRawItem: item },
      };
    }

    if (type === "function_call_output" || type === "custom_tool_call_output") {
      return {
        role: "tool",
        blocks: [{
          type: "tool_result",
          content: typeof item.output === "string" ? item.output : JSON.stringify(item.output ?? ""),
          metadata: {
            tool_use_id: item.call_id ?? item.id ?? "",
            responsesItemType: type,
            responsesRawItem: item,
          },
        }],
        metadata: { responsesSource: "item", responsesRawItem: item },
      };
    }

    return {
      role: "assistant",
      blocks: [{
        type: "custom",
        content: JSON.stringify(item),
        metadata: { responsesRawItem: item, original_type: type },
      }],
      metadata: {
        responsesSource: "item",
        responsesRawItem: item,
        responsesPreserveOnly: true,
      },
    };
  }

  private parseContentPart(raw: unknown, role: MessageRole): ContextBlock {
    const part = isRecord(raw) ? raw : { type: "unknown", value: raw };
    const type = typeof part.type === "string" ? part.type : "text";
    if (["input_text", "output_text", "text"].includes(type)) {
      return {
        type: "text",
        content: typeof part.text === "string" ? part.text : "",
        metadata: { responsesPartType: type, responsesRawPart: part },
      };
    }
    if (type === "input_image") {
      return {
        type: "image",
        content: typeof part.image_url === "string"
          ? part.image_url
          : typeof part.file_id === "string" ? part.file_id : "",
        metadata: { responsesPartType: type, responsesRawPart: part },
      };
    }
    return {
      type: "custom",
      content: JSON.stringify(part),
      metadata: { responsesPartType: type, responsesRawPart: part, responsesRole: role },
    };
  }

  private serializeMessage(message: ContextMessage): Record<string, unknown> {
    const rawItem = isRecord(message.metadata?.responsesRawItem)
      ? message.metadata.responsesRawItem as Record<string, unknown>
      : {};
    if (message.metadata?.responsesPreserveOnly === true) return { ...rawItem };

    const toolUse = message.blocks.find((block) => block.type === "tool_use");
    if (toolUse) {
      const parsed = safeJson(toolUse.content);
      return {
        ...rawItem,
        type: toolUse.metadata?.responsesItemType ?? rawItem.type ?? "function_call",
        call_id: toolUse.metadata?.tool_id ?? rawItem.call_id ?? rawItem.id ?? "",
        name: parsed.name ?? rawItem.name ?? "unknown",
        arguments: parsed.arguments ?? rawItem.arguments ?? "",
      };
    }

    const toolResult = message.blocks.find((block) => block.type === "tool_result");
    if (toolResult) {
      return {
        ...rawItem,
        type: toolResult.metadata?.responsesItemType ?? rawItem.type ?? "function_call_output",
        call_id: toolResult.metadata?.tool_use_id ?? rawItem.call_id ?? rawItem.id ?? "",
        output: toolResult.content,
      };
    }

    const content = message.blocks.map((block) => this.serializeContentPart(block, message.role));
    return {
      ...rawItem,
      type: "message",
      role: message.role,
      content,
    };
  }

  private serializeContentPart(block: ContextBlock, role: MessageRole): Record<string, unknown> {
    const raw = isRecord(block.metadata?.responsesRawPart)
      ? block.metadata.responsesRawPart as Record<string, unknown>
      : {};
    if (block.type === "text") {
      return {
        ...raw,
        type: block.metadata?.responsesPartType ?? (role === "assistant" ? "output_text" : "input_text"),
        text: block.content,
      };
    }
    if (block.type === "image") {
      return { ...raw, type: "input_image", image_url: raw.image_url ?? block.content };
    }
    if (Object.keys(raw).length > 0) return { ...raw };
    return { type: "input_text", text: block.content };
  }
}

function normalizeRole(raw: unknown): MessageRole {
  return raw === "assistant" || raw === "system" || raw === "tool" ? raw : "user";
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function safeJson(value: string): Record<string, unknown> {
  try {
    const parsed = JSON.parse(value);
    return isRecord(parsed) ? parsed : {};
  } catch {
    return {};
  }
}
