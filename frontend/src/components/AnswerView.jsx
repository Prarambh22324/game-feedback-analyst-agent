import { citedIds, parseAnswer } from "../lib/answer.js";

// Citations show as small numbered chips ([1], [2] ...) in order of first use; the full
// review IDs are listed under the answer. Clicking either opens the review.
function Inline({ parts, numbers, onCite }) {
  return parts.map((p, i) => {
    if (p.type === "bold") return <strong key={i}>{p.text}</strong>;
    if (p.type === "italic") return <em key={i}>{p.text}</em>;
    if (p.type === "cite") {
      return (
        <button
          key={i}
          type="button"
          className="cite-chip"
          title={`Open review #${p.id}`}
          aria-label={`Source ${numbers.get(p.id)}: review ${p.id}`}
          onClick={() => onCite(p.id)}
        >
          {numbers.get(p.id)}
        </button>
      );
    }
    return <span key={i}>{p.text}</span>;
  });
}

export default function AnswerView({ text, citations, onCite }) {
  const ids = citedIds(text);
  const numbers = new Map(ids.map((id, i) => [id, i + 1]));
  const blocks = parseAnswer(text);
  const removed = citations?.removed ?? [];
  const uncited = citations?.uncited_sentences ?? [];
  const ver = citations?.verification ?? null;
  const dropped = ver?.removed ?? [];
  const unsupported = ver?.unsupported_claims ?? [];
  // Shown only when the figures check finds a mismatch: it catches about half of the errors it
  // looks for, so a clean result is not presented as "verified".
  const figureIssues = citations?.figures?.issues ?? [];
  // One quoted sentence can carry several issues (a list item out of order with three
  // others): show each sentence once, with its issues under it.
  const figureGroups = [];
  for (const f of figureIssues) {
    const sentence = f.sentence.replace(/\*\*?/g, "");
    const group = figureGroups.find((g) => g.sentence === sentence);
    if (group) group.details.push(f.detail);
    else figureGroups.push({ sentence, details: [f.detail] });
  }
  const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

  return (
    <div className="answer">
      {blocks.map((b, i) => {
        if (b.type === "heading")
          return (
            <h4 key={i}>
              <Inline parts={b.parts} numbers={numbers} onCite={onCite} />
            </h4>
          );
        if (b.type === "list") {
          const Tag = b.ordered ? "ol" : "ul";
          return (
            <Tag key={i} start={b.ordered && b.start !== 1 ? b.start : undefined}>
              {b.items.map((parts, j) => (
                <li key={j}>
                  <Inline parts={parts} numbers={numbers} onCite={onCite} />
                </li>
              ))}
            </Tag>
          );
        }
        return (
          <p key={i}>
            <Inline parts={b.parts} numbers={numbers} onCite={onCite} />
          </p>
        );
      })}

      {ids.length > 0 && (
        <div className="sources">
          <span className="label">Sources</span>
          {ids.map((id) => (
            <button key={id} type="button" className="source-link" onClick={() => onCite(id)}>
              <span className="cite-chip static">{numbers.get(id)}</span> #{id}
            </button>
          ))}
        </div>
      )}

      {figureIssues.length > 0 && (
        <details className="figures-note" open>
          <summary>
            ⚠ {figureIssues.length} {figureIssues.length === 1 ? "mismatch" : "mismatches"} with
            the tools&apos; rankings or numbers
          </summary>
          <p>
            The answer states these differently from the tool output of this run. The tool output
            is what the numbers and rankings are computed from, so trust it over the wording.
          </p>
          {figureGroups.map((g, i) => (
            <div key={i} className="figures-group">
              <p className="figures-sentence">“{g.sentence}”</p>
              <ul>
                {g.details.map((d, j) => (
                  <li key={j}>{d}</li>
                ))}
              </ul>
            </div>
          ))}
        </details>
      )}

      {(ver || removed.length > 0 || uncited.length > 0) && (
        <details className="evidence-note">
          <summary>
            {[
              ver &&
                (ver.error
                  ? "Citations not verified"
                  : `${ver.supported} of ${plural(ver.checked, "citation")} verified`),
              dropped.length > 0 && `${dropped.length} removed as unsupported`,
              removed.length > 0 &&
                `${removed.length} invalid citation${removed.length > 1 ? "s" : ""} removed`,
              uncited.length > 0 &&
                `${uncited.length} sentence${uncited.length > 1 ? "s" : ""} without a citation`,
            ]
              .filter(Boolean)
              .join(" · ")}
          </summary>
          {ver && (
            <p>
              {ver.error
                ? `The citation check could not run (${ver.error}), so the citations below were not checked against their reviews.`
                : "Each citation was checked by the model against the review it points to. The check is a model judgement, and it can be wrong."}
            </p>
          )}
          {dropped.length > 0 && (
            <>
              <p>These citations were removed because the review does not support the sentence:</p>
              <ul>
                {dropped.map((d, i) => (
                  <li key={i}>
                    #{d.review_id}: “{d.claim}”
                  </li>
                ))}
              </ul>
            </>
          )}
          {unsupported.length > 0 && (
            <>
              <p>No cited review supports these sentences, so treat them as unverified:</p>
              <ul>
                {unsupported.map((s, i) => (
                  <li key={i}>{s}</li>
                ))}
              </ul>
            </>
          )}
          {removed.length > 0 && (
            <p>
              The model cited review IDs that no tool returned in this run, so they were removed:{" "}
              {removed.map((id) => `#${id}`).join(", ")}.
            </p>
          )}
          {uncited.length > 0 && (
            <>
              <p>These sentences talk about players but cite no review or statistic:</p>
              <ul>
                {uncited.map((s, i) => (
                  <li key={i}>{s}</li>
                ))}
              </ul>
            </>
          )}
        </details>
      )}
    </div>
  );
}
