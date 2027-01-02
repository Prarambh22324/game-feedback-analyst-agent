// Turns the agent's answer text into a small, safe structure for React to render.
// It never produces HTML: model output can quote review text, so nothing here is ever
// passed to dangerouslySetInnerHTML. Supported: paragraphs, "-"/"*"/"1." lists, "#" headings,
// **bold**, *italic*, and [#123] citations.

const INLINE = /\*\*([^*]+)\*\*|\*([^*\s][^*]*?)\*|\[#(\d+)\]/g;

export function parseInline(text) {
  const parts = [];
  let last = 0;
  for (const m of text.matchAll(INLINE)) {
    if (m.index > last) parts.push({ type: "text", text: text.slice(last, m.index) });
    if (m[1] !== undefined) parts.push({ type: "bold", text: m[1] });
    else if (m[2] !== undefined) parts.push({ type: "italic", text: m[2] });
    else parts.push({ type: "cite", id: Number(m[3]) });
    last = m.index + m[0].length;
  }
  if (last < text.length) parts.push({ type: "text", text: text.slice(last) });
  return parts;
}

export function parseAnswer(text) {
  const blocks = [];
  let list = null;
  const flushList = () => {
    if (list) blocks.push(list);
    list = null;
  };
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (!line) {
      flushList();
      continue;
    }
    const heading = line.match(/^#{1,6}\s+(.*)$/);
    const bullet = line.match(/^[-*•]\s+(.*)$/);
    const numbered = line.match(/^(\d+)[.)]\s+(.*)$/);
    if (heading) {
      flushList();
      blocks.push({ type: "heading", parts: parseInline(heading[1]) });
    } else if (bullet || numbered) {
      const ordered = Boolean(numbered);
      if (!list || list.ordered !== ordered) {
        flushList();
        // Keep the model's own numbering: items split by blank lines would otherwise each
        // restart at 1, and a ranked list would show every item as #1.
        list = { type: "list", ordered, items: [], start: numbered ? Number(numbered[1]) : 1 };
      }
      list.items.push(parseInline(bullet ? bullet[1] : numbered[2]));
    } else {
      flushList();
      blocks.push({ type: "paragraph", parts: parseInline(line) });
    }
  }
  flushList();
  return blocks;
}

export function citedIds(text) {
  return [...new Set([...text.matchAll(/\[#(\d+)\]/g)].map((m) => Number(m[1])))];
}
