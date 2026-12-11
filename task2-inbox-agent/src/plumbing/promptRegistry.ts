import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { z } from "zod";

export class PromptRegistryError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "PromptRegistryError";
  }
}

const PromptVersionMetaSchema = z.object({
  file: z.string().min(1),
  created_at: z.string().min(1),
  changelog: z.string().min(1),
});

const PromptDefinitionSchema = z.object({
  active_version: z.string().min(1),
  description: z.string().min(1),
  versions: z.record(z.string(), PromptVersionMetaSchema),
});

const RegistrySchema = z.object({
  schema_version: z.string().min(1),
  prompts: z.record(z.string(), PromptDefinitionSchema),
});

export interface LoadedPrompt {
  name: string;
  version: string;
  changelog: string;
  createdAt: string;
  outputSchema: string;
  template: string;
  sha256: string;
  render(variables: Record<string, string>): string;
}

function splitFrontmatter(raw: string, filePath: string): { meta: Record<string, string>; body: string } {
  if (!raw.startsWith("---")) {
    throw new PromptRegistryError(`Prompt file missing frontmatter: ${filePath}`);
  }
  const secondMarker = raw.indexOf("---", 3);
  if (secondMarker === -1) {
    throw new PromptRegistryError(`Malformed frontmatter in prompt: ${filePath}`);
  }
  const headerBlock = raw.slice(3, secondMarker).trim();
  const body = raw.slice(secondMarker + 3).trim();
  const meta: Record<string, string> = {};
  for (const line of headerBlock.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const colon = trimmed.indexOf(":");
    if (colon === -1) {
      throw new PromptRegistryError(`Malformed frontmatter line in ${filePath}: ${trimmed}`);
    }
    const key = trimmed.slice(0, colon).trim();
    const val = trimmed.slice(colon + 1).trim();
    meta[key] = val;
  }
  return { meta, body };
}

export class PromptRegistry {
  private readonly promptsDir: string;
  private readonly registryPath: string;
  private readonly activeOverrides = new Map<string, string>();

  constructor(promptsDir: string, initialOverrides?: Record<string, string>) {
    this.promptsDir = promptsDir;
    this.registryPath = path.join(promptsDir, "registry.json");
    if (initialOverrides) {
      this.setActiveOverrides(initialOverrides);
    }
  }

  setActiveOverrides(overrides: Record<string, string>): void {
    this.activeOverrides.clear();
    for (const [k, v] of Object.entries(overrides)) {
      if (v.trim()) this.activeOverrides.set(k, v.trim());
    }
  }

  setActiveVersion(name: string, version: string): void {
    this.loadPrompt(name, version);
    this.activeOverrides.set(name, version);
  }

  getActiveVersion(name: string): string {
    return this.loadPrompt(name).version;
  }

  listPromptMetadata(): Array<{
    name: string;
    active_version: string;
    default_version: string;
    description: string;
    versions: Record<string, { file: string; created_at: string; changelog: string }>;
  }> {
    if (!existsSync(this.registryPath)) {
      throw new PromptRegistryError(`Prompt registry not found: ${this.registryPath}`);
    }
    const rawRegistry: unknown = JSON.parse(readFileSync(this.registryPath, "utf-8"));
    const registry = RegistrySchema.parse(rawRegistry);
    return Object.entries(registry.prompts).map(([name, defn]) => ({
      name,
      active_version: this.activeOverrides.get(name) ?? defn.active_version,
      default_version: defn.active_version,
      description: defn.description,
      versions: defn.versions,
    }));
  }

  loadPrompt(name: string, version?: string): LoadedPrompt {
    if (!existsSync(this.registryPath)) {
      throw new PromptRegistryError(`Prompt registry not found: ${this.registryPath}`);
    }
    const rawRegistry: unknown = JSON.parse(readFileSync(this.registryPath, "utf-8"));
    const registry = RegistrySchema.parse(rawRegistry);
    const defn = registry.prompts[name];
    if (!defn) {
      throw new PromptRegistryError(`Unknown prompt '${name}' in registry`);
    }
    const targetVersion = version ?? this.activeOverrides.get(name) ?? defn.active_version;
    const verMeta = defn.versions[targetVersion];
    if (!verMeta) {
      throw new PromptRegistryError(`Version '${targetVersion}' not found for prompt '${name}'`);
    }

    const promptPath = path.join(this.promptsDir, verMeta.file);
    if (!existsSync(promptPath)) {
      throw new PromptRegistryError(`Prompt file missing on disk: ${promptPath}`);
    }
    const rawText = readFileSync(promptPath, "utf-8");
    const { meta, body } = splitFrontmatter(rawText, promptPath);
    if (meta["name"] !== name || meta["version"] !== targetVersion) {
      throw new PromptRegistryError(
        `Frontmatter mismatch in ${promptPath}: expected ${name}@${targetVersion}`
      );
    }
    const sha256 = createHash("sha256").update(rawText, "utf-8").digest("hex");
    return {
      name,
      version: targetVersion,
      changelog: verMeta.changelog,
      createdAt: verMeta.created_at,
      outputSchema: meta["output_schema"] ?? "",
      template: body,
      sha256,
      render(variables: Record<string, string>): string {
        let out = body;
        for (const [k, v] of Object.entries(variables)) {
          out = out.replaceAll(`{{${k}}}`, v);
        }
        return out;
      },
    };
  }
}
