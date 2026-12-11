import { existsSync, readFileSync, readdirSync } from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it } from "vitest";
import { JsonlEmailSourceAdapter } from "../src/adapters/emailSource.js";
import { OPENAPI_CONTRACT_META } from "../src/clients/task1.generated.js";
import { Task1HttpError, Task1RestClient } from "../src/clients/task1Client.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const TASK2_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

const servers: http.Server[] = [];

afterEach(async () => {
  while (servers.length > 0) {
    const srv = servers.pop();
    if (srv) {
      await new Promise<void>((resolve) => {
        srv.close(() => {
          resolve();
        });
      });
    }
  }
});

describe("Corpus integrity, cross-task boundary, and OpenAPI client contract", () => {
  it("loads 62 emails split strictly into 25 train, 15 dev, and 22 holdout covering all required categories", () => {
    const corpusPath = path.join(TASK2_ROOT, "emails", "corpus.jsonl");
    expect(existsSync(corpusPath)).toBe(true);
    const adapter = new JsonlEmailSourceAdapter(corpusPath);
    const all = adapter.loadMessages();

    expect(all.length).toBe(62);
    expect(all.filter((e) => e.split === "train").length).toBe(25);
    expect(all.filter((e) => e.split === "dev").length).toBe(15);
    expect(all.filter((e) => e.split === "holdout").length).toBe(22);

    const ids = new Set(all.map((e) => e.email_id));
    const msgIds = new Set(all.map((e) => e.message_id));
    expect(ids.size).toBe(all.length);
    expect(msgIds.size).toBe(all.length);

    const intents = new Set(all.map((e) => e.gold.intent));
    for (const required of [
      "how_to",
      "new_project",
      "quote",
      "refund",
      "cancellation",
      "billing_dispute",
      "complaint",
      "bug_report",
      "feature_request",
      "status_followup",
      "account_access",
      "legal",
      "security",
      "spam",
      "auto_reply",
      "vague",
    ]) {
      expect(intents.has(required as never), `Missing corpus intent ${required}`).toBe(true);
    }

    const languages = new Set(all.map((e) => e.gold.language));
    expect(languages.has("es")).toBe(true);
    expect(languages.has("hi")).toBe(true);
  });

  it("matches contracts/task1.openapi.yaml operations with zero cross-task Python imports", () => {
    const yamlText = readFileSync(path.join(REPO_ROOT, "contracts", "task1.openapi.yaml"), "utf-8");
    const opMatches = [...yamlText.matchAll(/operationId:\s*([A-Za-z0-9_]+)/g)].map((m) => m[1]);
    const generatedOpIds = OPENAPI_CONTRACT_META.operations.map((o) => o.operationId);
    expect(generatedOpIds).toEqual(opMatches);

    // Ensure strict decoupling: zero references to task1-knowledge-brain source modules in Task 2 src/.
    const walkTs = (dir: string): string[] => {
      const files: string[] = [];
      for (const entry of readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) files.push(...walkTs(full));
        else if (entry.name.endsWith(".ts")) files.push(full);
      }
      return files;
    };
    for (const file of walkTs(path.join(TASK2_ROOT, "src"))) {
      const srcText = readFileSync(file, "utf-8");
      expect(srcText).not.toContain("task1-knowledge-brain");
      expect(srcText).not.toMatch(/from\s+app\./);
    }
  });

  it("executes Task1RestClient retries on 503, parses FreshnessResponse skipped status, and surfaces Task1HttpError on 401", async () => {
    let searchAttempts = 0;
    const srv = http.createServer((req, res) => {
      const url = req.url ?? "";
      if (url === "/v1/health") {
        res.writeHead(200, { "Content-Type": "application/json", "X-Request-ID": "h1" });
        res.end(
          JSON.stringify({
            status: "ok",
            service: "task1-knowledge-brain",
            version: "0.1.0",
            kb_snapshot_at: "2026-12-11T00:00:00Z",
            request_id: "h1",
          })
        );
        return;
      }
      if (req.headers["x-api-key"] !== "good-key") {
        res.writeHead(401, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            error: { code: "unauthorized", message: "Invalid X-API-Key", request_id: "u1", details: null },
          })
        );
        return;
      }
      if (url === "/v1/search") {
        searchAttempts++;
        if (searchAttempts === 1) {
          res.writeHead(503, { "Content-Type": "application/json" });
          res.end(
            JSON.stringify({
              error: { code: "upstream_unavailable", message: "Transient overload", request_id: "s1", details: null },
            })
          );
          return;
        }
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            query: "ssl",
            passages: [],
            total: 0,
            kb_snapshot_at: "2026-12-11T00:00:00Z",
            request_id: "s2",
          })
        );
        return;
      }
      if (url === "/v1/freshness") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            kb_snapshot_at: "2026-12-11T00:00:00Z",
            last_sync_at: "2026-12-11T00:00:00Z",
            last_sync_status: "skipped",
            counts: { active_articles: 20, removed_articles: 0, failed_pages: 0, images: 4, chunks: 24 },
            last_run: {
              run_id: "sync-1",
              started_at: "2026-12-11T00:00:00Z",
              finished_at: "2026-12-11T00:00:01Z",
              added: 0,
              updated: 0,
              removed: 0,
              status: "skipped",
              notes: "Skipped by baseline guard.",
            },
            history: [],
            failed_pages: [],
            request_id: "f1",
          })
        );
        return;
      }
      res.writeHead(404).end();
    });

    await new Promise<void>((resolve) => {
      srv.listen(0, "127.0.0.1", () => {
        resolve();
      });
    });
    servers.push(srv);
    const addr = srv.address();
    const port = typeof addr === "object" && addr ? addr.port : 0;
    const baseUrl = `http://127.0.0.1:${String(port)}`;

    const client = new Task1RestClient({ baseUrl, apiKey: "good-key", maxAttempts: 2 });
    const h = await client.getHealth("h1");
    expect(h.status).toBe("ok");

    const s = await client.searchKb("ssl");
    expect(s.total).toBe(0);
    expect(searchAttempts).toBe(2);

    const f = await client.getFreshness();
    expect(f.last_sync_status).toBe("skipped");

    const badClient = new Task1RestClient({ baseUrl, apiKey: "wrong-key", maxAttempts: 1 });
    await expect(badClient.searchKb("ssl")).rejects.toThrow(Task1HttpError);
  });
});
