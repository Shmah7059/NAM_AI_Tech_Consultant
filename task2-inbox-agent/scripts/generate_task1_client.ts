/**
 * OpenAPI-to-TypeScript + Zod client codegen for Task 1 Knowledge Brain (`contracts/task1.openapi.yaml`).
 * Why: Keeps Task 2 strictly decoupled from Task 1 Python code and fails fast if OpenAPI changes.
 */
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

interface YamlObject {
  [key: string]: YamlValue;
}
type YamlValue = string | number | boolean | null | YamlValue[] | YamlObject;

interface YamlLine {
  indent: number;
  text: string;
}

function stripInlineComment(line: string): string {
  let inSingle = false;
  let inDouble = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === "'" && !inDouble) inSingle = !inSingle;
    else if (ch === '"' && !inSingle) inDouble = !inDouble;
    else if (ch === "#" && !inSingle && !inDouble && (i === 0 || line[i - 1] === " ")) {
      return line.slice(0, i).trimEnd();
    }
  }
  return line.trimEnd();
}

function parseScalar(raw: string): YamlValue {
  const s = raw.trim();
  if (s === "" || s === "null" || s === "~") return null;
  if (s === "true") return true;
  if (s === "false") return false;
  if ((s.startsWith('"') && s.endsWith('"')) || (s.startsWith("'") && s.endsWith("'"))) {
    return s.slice(1, -1);
  }
  if (s.startsWith("[") && s.endsWith("]")) {
    const inner = s.slice(1, -1).trim();
    if (!inner) return [];
    return inner.split(",").map((part) => parseScalar(part));
  }
  if (/^-?\d+(\.\d+)?$/.test(s)) return Number(s);
  return s;
}

function parseYamlSubset(rawYaml: string): YamlObject {
  const rawLines = rawYaml.split(/\r?\n/);
  const lines: YamlLine[] = [];
  for (let idx = 0; idx < rawLines.length; idx++) {
    const cleaned = stripInlineComment(rawLines[idx] ?? "");
    if (!cleaned.trim()) continue;
    const indent = cleaned.length - cleaned.trimStart().length;
    lines.push({ indent, text: cleaned.trim() });
  }

  let cursor = 0;

  function parseBlock(minIndent: number): YamlValue {
    const current = lines[cursor];
    if (!current || current.indent < minIndent) return {};
    if (current.text.startsWith("- ")) {
      const arr: YamlValue[] = [];
      const arrIndent = current.indent;
      while (cursor < lines.length) {
        const item = lines[cursor];
        if (!item || item.indent < arrIndent) break;
        if (item.indent > arrIndent || !item.text.startsWith("- ")) break;
        const afterDash = item.text.slice(2).trim();
        cursor++;
        if (!afterDash) {
          arr.push(parseBlock(arrIndent + 1));
        } else {
          const kvIdx = findUnquotedColon(afterDash);
          if (kvIdx !== -1) {
            const obj: YamlObject = {};
            const k = unquoteKey(afterDash.slice(0, kvIdx).trim());
            const vRaw = afterDash.slice(kvIdx + 1).trim();
            if (vRaw === "" || vRaw === ">") {
              obj[k] = vRaw === ">" ? readFolded(arrIndent + 3) : parseBlock(arrIndent + 3);
            } else {
              obj[k] = parseScalar(vRaw);
            }
            const next = lines[cursor];
            if (next && next.indent > arrIndent) {
              const tail = parseBlock(arrIndent + 1);
              if (typeof tail === "object" && tail !== null && !Array.isArray(tail)) {
                Object.assign(obj, tail);
              }
            }
            arr.push(obj);
          } else {
            arr.push(parseScalar(afterDash));
          }
        }
      }
      return arr;
    }

    const obj: YamlObject = {};
    const objIndent = current.indent;
    while (cursor < lines.length) {
      const line = lines[cursor];
      if (!line || line.indent < objIndent) break;
      if (line.indent > objIndent || line.text.startsWith("- ")) break;
      const colonIdx = findUnquotedColon(line.text);
      if (colonIdx === -1) {
        cursor++;
        continue;
      }
      const key = unquoteKey(line.text.slice(0, colonIdx).trim());
      const rest = line.text.slice(colonIdx + 1).trim();
      cursor++;
      if (rest === ">") {
        obj[key] = readFolded(objIndent + 1);
      } else if (rest === "") {
        const peek = lines[cursor];
        if (peek && peek.indent > objIndent) {
          obj[key] = parseBlock(objIndent + 1);
        } else {
          obj[key] = {};
        }
      } else {
        obj[key] = parseScalar(rest);
      }
    }
    return obj;
  }

  function readFolded(minIndent: number): string {
    const parts: string[] = [];
    while (cursor < lines.length) {
      const line = lines[cursor];
      if (!line || line.indent < minIndent) break;
      parts.push(line.text);
      cursor++;
    }
    return parts.join(" ");
  }

  const parsed = parseBlock(0);
  if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
    throw new Error("Root OpenAPI YAML document must be an object");
  }
  return parsed;
}

function unquoteKey(key: string): string {
  if ((key.startsWith('"') && key.endsWith('"')) || (key.startsWith("'") && key.endsWith("'"))) {
    return key.slice(1, -1);
  }
  return key;
}

function findUnquotedColon(s: string): number {
  let inSingle = false;
  let inDouble = false;
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (ch === "'" && !inDouble) inSingle = !inSingle;
    else if (ch === '"' && !inSingle) inDouble = !inDouble;
    else if (ch === ":" && !inSingle && !inDouble) {
      const next = s[i + 1];
      if (next === undefined || next === " ") return i;
    }
  }
  return -1;
}

function asObj(val: YamlValue | undefined): YamlObject {
  if (typeof val === "object" && val !== null && !Array.isArray(val)) return val;
  return {};
}

function asArray(val: YamlValue | undefined): YamlValue[] {
  return Array.isArray(val) ? val : [];
}

function refSchemaName(ref: string): string {
  const parts = ref.split("/");
  return parts[parts.length - 1] ?? ref;
}

function schemaToZod(
  schema: YamlObject,
  definedNames: Set<string>,
  knownEnums?: Map<string, string[]>
): string {
  if (typeof schema["$ref"] === "string") {
    return `${refSchemaName(schema["$ref"])}Schema`;
  }
  const oneOf = asArray(schema["oneOf"]);
  if (oneOf.length > 0) {
    const arms = oneOf.map((arm) => {
      const armObj = asObj(arm);
      if (armObj["type"] === "null") return "z.null()";
      return schemaToZod(armObj, definedNames, knownEnums);
    });
    if (arms.length === 2 && arms.includes("z.null()")) {
      const inner = arms.find((a) => a !== "z.null()") ?? "z.unknown()";
      return `${inner}.nullable()`;
    }
    return `z.union([${arms.join(", ")}])`;
  }

  const enumVals = asArray(schema["enum"]);
  if (enumVals.length > 0) {
    const nonNull = enumVals.filter((v): v is string => typeof v === "string");
    const hasNull = enumVals.some((v) => v === null) || (Array.isArray(schema["type"]) && schema["type"].includes("null"));
    if (nonNull.length > 0) {
      const base = `z.enum([${nonNull.map((v) => JSON.stringify(v)).join(", ")}])`;
      if (knownEnums && nonNull.length > 0) {
        knownEnums.set(JSON.stringify(nonNull), nonNull);
      }
      return hasNull ? `${base}.nullable()` : base;
    }
  }

  const rawType = schema["type"];
  const typeList = Array.isArray(rawType)
    ? rawType.filter((t): t is string => typeof t === "string")
    : typeof rawType === "string"
      ? [rawType]
      : ["object"];
  const isNullable = typeList.includes("null");
  const primaryType = typeList.find((t) => t !== "null") ?? "string";

  let expr = "z.unknown()";
  if (primaryType === "string") {
    expr = "z.string()";
    if (typeof schema["minLength"] === "number") {
      expr += `.min(${String(schema["minLength"])})`;
    }
    if (typeof schema["maxLength"] === "number") {
      expr += `.max(${String(schema["maxLength"])})`;
    }
  } else if (primaryType === "integer" || primaryType === "number") {
    expr = primaryType === "integer" ? "z.number().int()" : "z.number()";
    if (typeof schema["minimum"] === "number") expr += `.min(${String(schema["minimum"])})`;
    if (typeof schema["maximum"] === "number") expr += `.max(${String(schema["maximum"])})`;
  } else if (primaryType === "boolean") {
    expr = "z.boolean()";
  } else if (primaryType === "array") {
    const itemExpr = schemaToZod(asObj(schema["items"]), definedNames, knownEnums);
    expr = `z.array(${itemExpr})`;
  } else if (primaryType === "object") {
    const props = asObj(schema["properties"]);
    const propEntries = Object.entries(props);
    if (propEntries.length === 0) {
      expr = "z.record(z.string(), z.unknown())";
    } else {
      const reqSet = new Set(asArray(schema["required"]).filter((r): r is string => typeof r === "string"));
      const fields = propEntries.map(([propKey, propVal]) => {
        const propObj = asObj(propVal);
        let fieldExpr = schemaToZod(propObj, definedNames, knownEnums);
        if (propObj["default"] !== undefined) {
          fieldExpr += `.default(${JSON.stringify(propObj["default"])})`;
        } else if (!reqSet.has(propKey)) {
          fieldExpr += ".optional()";
        }
        return `  ${propKey}: ${fieldExpr},`;
      });
      const strictSuffix = schema["additionalProperties"] === false ? ".strict()" : "";
      expr = `z.object({\n${fields.join("\n")}\n})${strictSuffix}`;
    }
  }

  return isNullable ? `${expr}.nullable()` : expr;
}

export function generateTask1ClientFromOpenApi(openApiPath: string, outputPath: string): void {
  const rawYaml = readFileSync(openApiPath, "utf-8");
  const doc = parseYamlSubset(rawYaml);
  const info = asObj(doc["info"]);
  const paths = asObj(doc["paths"]);
  const schemas = asObj(asObj(doc["components"])["schemas"]);

  const operations: Array<{
    operationId: string;
    method: string;
    routePath: string;
    requiresAuth: boolean;
  }> = [];
  for (const [routePath, pathItemVal] of Object.entries(paths)) {
    const pathItem = asObj(pathItemVal);
    for (const method of ["get", "post", "put", "patch", "delete"]) {
      const opVal = pathItem[method];
      if (!opVal) continue;
      const op = asObj(opVal);
      const opId =
        typeof op["operationId"] === "string" ? op["operationId"] : `${method}_${routePath}`;
      const sec = op["security"];
      const requiresAuth = !(Array.isArray(sec) && sec.length === 0);
      operations.push({
        operationId: opId,
        method: method.toUpperCase(),
        routePath,
        requiresAuth,
      });
    }
  }

  const schemaNames = new Set(Object.keys(schemas));
  const schemaBlocks: string[] = [];
  for (const [name, defVal] of Object.entries(schemas)) {
    const zodBody = schemaToZod(asObj(defVal), schemaNames);
    schemaBlocks.push(`export const ${name}Schema = ${zodBody};\nexport type ${name} = z.infer<typeof ${name}Schema>;`);
  }

  const banner = [
    "// AUTO-GENERATED BY scripts/generate_task1_client.ts FROM contracts/task1.openapi.yaml.",
    "// Do not hand-edit generated schemas; re-run `npm run gen:client` if contracts/task1.openapi.yaml changes.",
    "",
  ].join("\n");

  const opMetaJson = JSON.stringify(operations, null, 2);

  const clientMethods = `
export interface Task1GeneratedClientOptions {
  baseUrl: string;
  apiKey: string;
  timeoutMs?: number;
  maxAttempts?: number;
  fetchFn?: typeof fetch;
}

export class Task1HttpError extends Error {
  readonly statusCode: number;
  readonly code: string;
  readonly requestId: string;
  readonly details: Record<string, unknown> | null;

  constructor(options: {
    statusCode: number;
    code: string;
    message: string;
    requestId: string;
    details?: Record<string, unknown> | null;
  }) {
    super(options.message);
    this.name = "Task1HttpError";
    this.statusCode = options.statusCode;
    this.code = options.code;
    this.requestId = options.requestId;
    this.details = options.details ?? null;
  }
}

export const OPENAPI_CONTRACT_META = {
  title: ${JSON.stringify(typeof info["title"] === "string" ? info["title"] : "Task 1 Knowledge Brain API")},
  version: ${JSON.stringify(typeof info["version"] === "string" ? info["version"] : "1.0.0")},
  operations: ${opMetaJson},
} as const;

export class Task1GeneratedClient {
  private readonly baseUrl: string;
  private readonly apiKey: string;
  private readonly timeoutMs: number;
  private readonly maxAttempts: number;
  private readonly fetchFn: typeof fetch;

  constructor(options: Task1GeneratedClientOptions) {
    this.baseUrl = options.baseUrl.replace(/\\/+$/, "");
    this.apiKey = options.apiKey;
    this.timeoutMs = options.timeoutMs ?? 15000;
    this.maxAttempts = Math.max(1, options.maxAttempts ?? 3);
    this.fetchFn = options.fetchFn ?? fetch;
  }

  private async requestJson<S extends z.ZodTypeAny>(options: {
    method: "GET" | "POST";
    path: string;
    schema: S;
    body?: unknown;
    requiresAuth?: boolean;
    requestId?: string;
  }): Promise<z.output<S>> {
    let lastError: unknown;
    for (let attempt = 0; attempt < this.maxAttempts; attempt++) {
      try {
        const headers: Record<string, string> = {
          Accept: "application/json",
        };
        if (options.requiresAuth !== false) {
          headers["X-API-Key"] = this.apiKey;
        }
        if (options.requestId) {
          headers["X-Request-ID"] = options.requestId;
        }
        const init: RequestInit = {
          method: options.method,
          headers,
          signal: AbortSignal.timeout(this.timeoutMs),
        };
        if (options.body !== undefined) {
          headers["Content-Type"] = "application/json";
          init.body = JSON.stringify(options.body);
        }

        const resp = await this.fetchFn(\`\${this.baseUrl}\${options.path}\`, init);
        const text = await resp.text();
        const rawJson: unknown = text ? JSON.parse(text) : {};

        if (!resp.ok) {
          const parsedErr = ErrorResponseSchema.safeParse(rawJson);
          const errObj = new Task1HttpError({
            statusCode: resp.status,
            code: parsedErr.success ? parsedErr.data.error.code : "upstream_unavailable",
            message: parsedErr.success
              ? parsedErr.data.error.message
              : \`Task 1 HTTP \${String(resp.status)}\`,
            requestId: parsedErr.success ? parsedErr.data.error.request_id : options.requestId ?? "",
            details: parsedErr.success ? (parsedErr.data.error.details ?? null) : null,
          });
          if ([429, 502, 503, 504].includes(resp.status) && attempt + 1 < this.maxAttempts) {
            await new Promise((resolve) => setTimeout(resolve, 150 * 2 ** attempt));
            lastError = errObj;
            continue;
          }
          throw errObj;
        }

        return options.schema.parse(rawJson) as z.output<S>;
      } catch (err) {
        lastError = err;
        if (err instanceof Task1HttpError) throw err;
        if (attempt + 1 < this.maxAttempts) {
          await new Promise((resolve) => setTimeout(resolve, 150 * 2 ** attempt));
          continue;
        }
      }
    }
    throw lastError instanceof Error ? lastError : new Error(String(lastError));
  }

  async getHealth(requestId?: string): Promise<HealthResponse> {
    return this.requestJson({
      method: "GET",
      path: "/v1/health",
      schema: HealthResponseSchema,
      requiresAuth: false,
      ...(requestId !== undefined ? { requestId } : {}),
    });
  }

  async askKnowledgeBrain(payload: z.input<typeof AskRequestSchema>, requestId?: string): Promise<AskResponse> {
    const validatedBody = AskRequestSchema.parse(payload);
    return this.requestJson({
      method: "POST",
      path: "/v1/ask",
      body: validatedBody,
      schema: AskResponseSchema,
      ...(requestId !== undefined ? { requestId } : {}),
    });
  }

  async searchKnowledgeBrain(
    payload: z.input<typeof SearchRequestSchema>,
    requestId?: string
  ): Promise<SearchResponse> {
    const validatedBody = SearchRequestSchema.parse(payload);
    return this.requestJson({
      method: "POST",
      path: "/v1/search",
      body: validatedBody,
      schema: SearchResponseSchema,
      ...(requestId !== undefined ? { requestId } : {}),
    });
  }

  async getArticleById(id: string, requestId?: string): Promise<ArticleResponse> {
    return this.requestJson({
      method: "GET",
      path: \`/v1/articles/\${encodeURIComponent(id)}\`,
      schema: ArticleResponseSchema,
      ...(requestId !== undefined ? { requestId } : {}),
    });
  }

  async getFreshness(requestId?: string): Promise<FreshnessResponse> {
    return this.requestJson({
      method: "GET",
      path: "/v1/freshness",
      schema: FreshnessResponseSchema,
      ...(requestId !== undefined ? { requestId } : {}),
    });
  }

  async listExpertTasks(
    status?: "open" | "answered" | "needs_review",
    requestId?: string
  ): Promise<ExpertTaskListResponse> {
    const query = status ? \`?status=\${encodeURIComponent(status)}\` : "";
    return this.requestJson({
      method: "GET",
      path: \`/v1/expert-tasks\${query}\`,
      schema: ExpertTaskListResponseSchema,
      ...(requestId !== undefined ? { requestId } : {}),
    });
  }

  async createExpertTask(
    payload: z.input<typeof CreateExpertTaskRequestSchema>,
    requestId?: string
  ): Promise<ExpertTaskResponse> {
    const validatedBody = CreateExpertTaskRequestSchema.parse(payload);
    return this.requestJson({
      method: "POST",
      path: "/v1/expert-tasks",
      body: validatedBody,
      schema: ExpertTaskResponseSchema,
      ...(requestId !== undefined ? { requestId } : {}),
    });
  }

  async getExpertTask(id: string, requestId?: string): Promise<ExpertTaskResponse> {
    return this.requestJson({
      method: "GET",
      path: \`/v1/expert-tasks/\${encodeURIComponent(id)}\`,
      schema: ExpertTaskResponseSchema,
      ...(requestId !== undefined ? { requestId } : {}),
    });
  }

  async answerExpertTask(
    id: string,
    payload: z.input<typeof AnswerExpertTaskRequestSchema>,
    requestId?: string
  ): Promise<AnswerExpertTaskResponse> {
    const validatedBody = AnswerExpertTaskRequestSchema.parse(payload);
    return this.requestJson({
      method: "POST",
      path: \`/v1/expert-tasks/\${encodeURIComponent(id)}/answer\`,
      body: validatedBody,
      schema: AnswerExpertTaskResponseSchema,
      ...(requestId !== undefined ? { requestId } : {}),
    });
  }
}
`;

  const fullSource = [
    banner,
    'import { z } from "zod";',
    "",
    ...schemaBlocks,
    clientMethods.trim(),
    "",
  ].join("\n\n");

  mkdirSync(path.dirname(outputPath), { recursive: true });
  writeFileSync(outputPath, fullSource, "utf-8");
}

const isEntrypoint =
  process.argv[1] !== undefined &&
  path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));

if (isEntrypoint) {
  const here = path.dirname(fileURLToPath(import.meta.url));
  const repoRoot = path.resolve(here, "..", "..");
  const openApiPath = path.join(repoRoot, "contracts", "task1.openapi.yaml");
  const outputPath = path.join(here, "..", "src", "clients", "task1.generated.ts");
  generateTask1ClientFromOpenApi(openApiPath, outputPath);
  console.log(`Generated typed Task 1 client: ${outputPath}`);
}
