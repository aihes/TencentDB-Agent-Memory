import { describe, expect, it } from "vitest";
import { consumeResponsesSse, extractResponsesTerminal } from "../responsesHandler.js";

describe("Responses terminal parsing", () => {
  it("extracts final output without reasoning content", () => {
    const terminal = extractResponsesTerminal({
      id: "resp_1",
      status: "completed",
      output: [
        { type: "reasoning", summary: [{ type: "summary_text", text: "private reasoning" }] },
        { type: "message", role: "assistant", content: [{ type: "output_text", text: "final answer" }] },
      ],
      usage: { input_tokens: 10, output_tokens: 2 },
    });
    expect(terminal).toEqual({
      responseId: "resp_1",
      status: "completed",
      text: "final answer",
      hasToolCall: false,
      usage: { input_tokens: 10, output_tokens: 2 },
    });
  });

  it("detects tool-only responses so they are not written to L0", () => {
    const terminal = extractResponsesTerminal({
      id: "resp_2",
      status: "completed",
      output: [{ type: "function_call", call_id: "call_1", name: "lookup", arguments: "{}" }],
    });
    expect(terminal.hasToolCall).toBe(true);
    expect(terminal.text).toBe("");
  });

  it("parses chunk-split SSE and falls back to output deltas", async () => {
    const encoder = new TextEncoder();
    const chunks = [
      "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hello \"}\n\n" +
        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"wor",
      "ld\"}\n\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_3\",\"status\":\"completed\",\"output\":[]}}\n\n",
    ];
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        chunks.forEach((chunk) => controller.enqueue(encoder.encode(chunk)));
        controller.close();
      },
    });
    await expect(consumeResponsesSse(stream)).resolves.toEqual({
      responseId: "resp_3",
      status: "completed",
      text: "hello world",
      hasToolCall: false,
      usage: null,
    });
  });
});
