// Reads the POST /api/chat Server-Sent Events stream. EventSource only supports GET, so this
// uses fetch() + a ReadableStream and parses the SSE framing itself.

export class ChatHttpError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

// Incremental SSE parser: feed it text chunks in any split, get back complete events.
// Blocks are separated by a blank line; lines starting with ":" are keep-alive comments.
export function createSSEParser() {
  let buffer = "";
  return function feed(chunk) {
    buffer += chunk.replace(/\r\n/g, "\n");
    const events = [];
    let idx;
    while ((idx = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      const data = block
        .split("\n")
        .filter((line) => line.startsWith("data:"))
        .map((line) => line.slice(5).replace(/^ /, ""))
        .join("\n");
      if (!data) continue; // comment-only block (ping)
      try {
        events.push(JSON.parse(data));
      } catch {
        // a malformed event is skipped rather than ending the stream
      }
    }
    return events;
  };
}

export async function streamChat({ question, game, signal, onEvent }) {
  const res = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(game ? { question, game } : { question }),
    signal,
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail)) detail = body.detail.map((d) => d.msg).join("; ");
    } catch {
      /* keep the generic message */
    }
    throw new ChatHttpError(res.status, detail);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  const feed = createSSEParser();
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    for (const ev of feed(decoder.decode(value, { stream: true }))) onEvent(ev);
  }
  for (const ev of feed(decoder.decode() + "\n\n")) onEvent(ev);
}
