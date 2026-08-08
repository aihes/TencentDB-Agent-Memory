import { describe, expect, it } from "vitest";
import { OpenAIResponsesAdapter } from "../openai-responses.js";
import type { AgentContextMetadata } from "../../types.js";

const metadata: AgentContextMetadata = {
  protocol: "openai-responses",
  traceId: "trace-1",
  keyId: "key-1",
  modelId: "model-1",
  stream: true,
  agentSource: "codex",
};

describe("OpenAIResponsesAdapter", () => {
  it("preserves typed items and non-function tools while injecting text", () => {
    const adapter = new OpenAIResponsesAdapter();
    const body = {
      model: "gpt-test",
      instructions: "base instructions",
      input: [
        { type: "message", role: "user", content: [{ type: "input_text", text: "hello" }] },
        { type: "reasoning", id: "rs_1", encrypted_content: "opaque" },
        { type: "function_call", id: "fc_1", call_id: "call_1", name: "lookup", arguments: "{}" },
        { type: "function_call_output", call_id: "call_1", output: "done" },
      ],
      tools: [
        { type: "web_search", search_context_size: "medium" },
        { type: "function", name: "lookup", description: "Lookup", parameters: { type: "object" }, strict: true },
      ],
      stream: true,
    };

    const context = adapter.parse(body, metadata);
    context.messages.find((message) => message.role === "system")!.blocks.push({
      type: "text",
      content: "memory context",
    });
    context.messages.find((message) => message.role === "user")!.blocks.unshift({
      type: "text",
      content: "remember this",
    });

    const output = adapter.serialize(context);
    expect(output.instructions).toBe("base instructions\n\nmemory context");
    expect(output).not.toHaveProperty("__responses_passthrough_tools");
    expect(output.input).toContainEqual({ type: "reasoning", id: "rs_1", encrypted_content: "opaque" });
    expect(output.input).toContainEqual(expect.objectContaining({ type: "function_call", call_id: "call_1" }));
    expect(output.input).toContainEqual(expect.objectContaining({ type: "function_call_output", call_id: "call_1", output: "done" }));
    expect(output.tools).toEqual([
      { type: "web_search", search_context_size: "medium" },
      expect.objectContaining({ type: "function", name: "lookup", strict: true }),
    ]);
    const user = (output.input as Record<string, unknown>[])[0];
    expect(user.content).toEqual([
      { type: "input_text", text: "remember this" },
      { type: "input_text", text: "hello" },
    ]);
  });
});
