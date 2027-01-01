import { describe, expect, it } from "vitest";
import { createSSEParser } from "../api/sse.js";

const stream =
  'event: run_started\ndata: {"type":"run_started","run_id":"r1"}\n\n' +
  ": ping\n\n" +
  'event: token\ndata: {"type":"token","text":"Hello\\nworld"}\n\n' +
  'event: done\ndata: {"type":"done"}\n\n';

describe("SSE parser", () => {
  it("handles any chunk split and skips keep-alive comments", () => {
    for (let size = 1; size <= stream.length; size += 7) {
      const feed = createSSEParser();
      const events = [];
      for (let i = 0; i < stream.length; i += size) events.push(...feed(stream.slice(i, i + size)));
      expect(events.map((e) => e.type)).toEqual(["run_started", "token", "done"]);
      expect(events[1].text).toBe("Hello\nworld");
    }
  });

  it("accepts CRLF line endings and skips malformed data", () => {
    const feed = createSSEParser();
    const events = feed('data: {"type":"a"}\r\n\r\ndata: {broken\n\ndata: {"type":"b"}\n\n');
    expect(events.map((e) => e.type)).toEqual(["a", "b"]);
  });
});
