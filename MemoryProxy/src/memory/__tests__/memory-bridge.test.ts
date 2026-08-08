import { describe, expect, it } from "vitest";

import { extractMemorySearchItems } from "../memory-bridge.js";

describe("extractMemorySearchItems", () => {
  it("accepts atomic search data.items", () => {
    expect(extractMemorySearchItems(JSON.stringify({
      data: { items: [{ id: "atomic-1", content: "remembered" }] },
    }))).toEqual([{ id: "atomic-1", content: "remembered" }]);
  });

  it("accepts conversation search data.messages", () => {
    expect(extractMemorySearchItems(JSON.stringify({
      data: { messages: [{ id: "message-1", role: "user", content: "LANTERN-4827" }] },
    }))).toEqual([{ id: "message-1", role: "user", content: "LANTERN-4827" }]);
  });
});
