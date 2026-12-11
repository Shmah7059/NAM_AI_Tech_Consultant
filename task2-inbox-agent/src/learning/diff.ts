import type { DiffHunk, StructuredDiff } from "../schemas/inbox.js";

function tokenizeWords(text: string): string[] {
  const normalized = text.replace(/\r\n/g, "\n").trim();
  if (!normalized) return [];
  return normalized.split(/\s+/);
}

/**
 * Computes word-level normalized Levenshtein edit distance in [0, 1].
 * Chosen over byte-level distance so reformatting/line-wrapping alone doesn't
 * inflate diff magnitude, while every changed word counts proportionally.
 * Corpus threshold `<= 0.08` permits minor punctuation/greeting tweaks (<= ~5 words
 * in a 65-word reply) while treating substantive additions or rewrites as non-unchanged.
 */
export function computeNormalizedEditDistance(originalText: string, finalText: string): number {
  const a = tokenizeWords(originalText);
  const b = tokenizeWords(finalText);
  if (a.length === 0 && b.length === 0) return 0;
  const maxLen = Math.max(a.length, b.length);
  if (maxLen === 0) return 0;

  // Bound extreme inputs while staying exact for typical customer emails.
  const wordsA = a.slice(0, 400);
  const wordsB = b.slice(0, 400);
  const m = wordsA.length;
  const n = wordsB.length;

  let prev = new Int32Array(n + 1);
  let curr = new Int32Array(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;

  for (let i = 1; i <= m; i++) {
    curr[0] = i;
    const wi = wordsA[i - 1] ?? "";
    for (let j = 1; j <= n; j++) {
      const cost = wi === (wordsB[j - 1] ?? "") ? 0 : 1;
      const del = (prev[j] ?? 0) + 1;
      const ins = (curr[j - 1] ?? 0) + 1;
      const sub = (prev[j - 1] ?? 0) + cost;
      curr[j] = Math.min(del, ins, sub);
    }
    const tmp = prev;
    prev = curr;
    curr = tmp;
  }
  const dist = prev[n] ?? maxLen;
  return Number(Math.min(1, dist / Math.max(m, n)).toFixed(4));
}

export function computeStructuredDiff(
  originalSubject: string,
  originalBody: string,
  finalSubject: string,
  finalBody: string
): StructuredDiff {
  const origCombined = `Subject: ${originalSubject.trim()}\n${originalBody.trim()}`;
  const finalCombined = `Subject: ${finalSubject.trim()}\n${finalBody.trim()}`;

  const linesA = origCombined.split(/\r?\n/);
  const linesB = finalCombined.split(/\r?\n/);
  const m = linesA.length;
  const n = linesB.length;

  // Classic LCS DP over trimmed lines for concise human-readable structured hunks.
  const dp: number[][] = Array.from({ length: m + 1 }, () => new Array<number>(n + 1).fill(0));
  for (let i = m - 1; i >= 0; i--) {
    const row = dp[i];
    const nextRow = dp[i + 1];
    if (!row || !nextRow) continue;
    for (let j = n - 1; j >= 0; j--) {
      if (linesA[i] === linesB[j]) {
        row[j] = (nextRow[j + 1] ?? 0) + 1;
      } else {
        row[j] = Math.max(nextRow[j] ?? 0, row[j + 1] ?? 0);
      }
    }
  }

  const hunks: DiffHunk[] = [];
  let i = 0;
  let j = 0;
  let addedLines = 0;
  let removedLines = 0;
  while (i < m && j < n) {
    if (linesA[i] === linesB[j]) {
      hunks.push({ kind: "equal", text: linesA[i] ?? "" });
      i++;
      j++;
    } else if ((dp[i + 1]?.[j] ?? 0) >= (dp[i]?.[j + 1] ?? 0)) {
      hunks.push({ kind: "removed", text: linesA[i] ?? "" });
      removedLines++;
      i++;
    } else {
      hunks.push({ kind: "added", text: linesB[j] ?? "" });
      addedLines++;
      j++;
    }
  }
  while (i < m) {
    hunks.push({ kind: "removed", text: linesA[i] ?? "" });
    removedLines++;
    i++;
  }
  while (j < n) {
    hunks.push({ kind: "added", text: linesB[j] ?? "" });
    addedLines++;
    j++;
  }

  const normalizedEditDistance = computeNormalizedEditDistance(origCombined, finalCombined);
  const summaryLines = hunks
    .filter((h) => h.kind !== "equal")
    .slice(0, 8)
    .map((h) => `${h.kind === "added" ? "+" : "-"} ${h.text.slice(0, 120)}`);

  return {
    hunks,
    added_lines: addedLines,
    removed_lines: removedLines,
    normalized_edit_distance: normalizedEditDistance,
    summary:
      summaryLines.length > 0
        ? summaryLines.join("\n")
        : "(No line differences; draft approved as written.)",
  };
}
