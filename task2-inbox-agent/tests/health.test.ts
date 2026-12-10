import os from "node:os";
import path from "node:path";
import { mkdtempSync, rmSync } from "node:fs";
import { afterEach, describe, expect, it } from "vitest";
import { loadConfig } from "../src/config.js";
import { buildApp } from "../src/index.js";

const tempDirs: string[] = [];

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) rmSync(dir, { recursive: true, force: true });
  }
});

describe("Task 2 health and startup config", () => {
  it("returns ok on GET /health and echoes X-Request-ID", async () => {
    const tmpDir = mkdtempSync(path.join(os.tmpdir(), "task2-health-"));
    tempDirs.push(tmpDir);
    const config = loadConfig({ ...process.env, DATA_DIR: tmpDir });
    const app = buildApp(config);

    const res = await app.inject({
      method: "GET",
      url: "/health",
      headers: { "x-request-id": "req-ts-001" },
    });

    expect(res.statusCode).toBe(200);
    expect(res.headers["x-request-id"]).toBe("req-ts-001");
    expect(res.json()).toEqual({
      status: "ok",
      service: "task2-inbox-agent",
      version: "0.1.0",
      request_id: "req-ts-001",
    });
    await app.close();
  });

  it("rejects invalid startup config with Zod", () => {
    expect(() =>
      loadConfig({ ...process.env, TASK1_API_KEY: "   " })
    ).toThrow();
    expect(() =>
      loadConfig({ ...process.env, MAX_SPEND_INR: "-10" })
    ).toThrow();
  });
});
