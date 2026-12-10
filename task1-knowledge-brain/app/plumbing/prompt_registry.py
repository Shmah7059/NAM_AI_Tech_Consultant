from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml
from pydantic import BaseModel


class PromptRegistryError(ValueError):
    """Raised when a prompt registry entry or prompt version file is invalid."""


class PromptVersionMeta(BaseModel):
    """Changelog and relative path for one prompt version."""

    file: str
    created_at: str
    changelog: str


class PromptDefinition(BaseModel):
    """Registry definition for a named prompt across versions."""

    active_version: str
    description: str
    versions: dict[str, PromptVersionMeta]


class PromptRegistrySchema(BaseModel):
    """Root schema for prompts/registry.json."""

    schema_version: str
    prompts: dict[str, PromptDefinition]


class LoadedPrompt(BaseModel):
    """Loaded versioned prompt ready for deterministic variable substitution."""

    name: str
    version: str
    changelog: str
    created_at: str
    output_schema: str
    template: str
    sha256: str

    def render(self, variables: dict[str, str]) -> str:
        rendered = self.template
        for key, value in variables.items():
            rendered = rendered.replace(f"{{{{{key}}}}}", value)
        return rendered


def _split_frontmatter(raw: str, path: Path) -> tuple[dict[str, str], str]:
    if not raw.startswith("---"):
        raise PromptRegistryError(f"Prompt file missing YAML frontmatter: {path}")
    parts = raw.split("---", 2)
    if len(parts) < 3:
        raise PromptRegistryError(f"Malformed YAML frontmatter in prompt: {path}")
    parsed = yaml.safe_load(parts[1]) or {}
    if not isinstance(parsed, dict):
        raise PromptRegistryError(f"Prompt frontmatter must be a mapping: {path}")
    meta = {str(k): str(v) for k, v in parsed.items()}
    return meta, parts[2].strip()


class PromptRegistry:
    """Loads versioned markdown prompts from prompts/registry.json."""

    def __init__(self, prompts_dir: Path) -> None:
        self.prompts_dir = prompts_dir
        self.registry_path = prompts_dir / "registry.json"

    def load_registry(self) -> PromptRegistrySchema:
        if not self.registry_path.exists():
            raise PromptRegistryError(f"Prompt registry not found: {self.registry_path}")
        raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
        return PromptRegistrySchema.model_validate(raw)

    def load_prompt(self, name: str, version: str | None = None) -> LoadedPrompt:
        registry = self.load_registry()
        if name not in registry.prompts:
            raise PromptRegistryError(f"Unknown prompt '{name}' in registry")
        defn = registry.prompts[name]
        target_version = version or defn.active_version
        if target_version not in defn.versions:
            raise PromptRegistryError(
                f"Version '{target_version}' not found for prompt '{name}'"
            )
        ver_meta = defn.versions[target_version]
        prompt_path = self.prompts_dir / ver_meta.file
        if not prompt_path.exists():
            raise PromptRegistryError(f"Prompt file missing on disk: {prompt_path}")

        raw_text = prompt_path.read_text(encoding="utf-8")
        frontmatter, body = _split_frontmatter(raw_text, prompt_path)
        if frontmatter.get("name") != name or frontmatter.get("version") != target_version:
            raise PromptRegistryError(
                f"Frontmatter mismatch in {prompt_path}: expected {name}@{target_version}"
            )
        digest = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
        return LoadedPrompt(
            name=name,
            version=target_version,
            changelog=ver_meta.changelog,
            created_at=ver_meta.created_at,
            output_schema=frontmatter.get("output_schema", ""),
            template=body,
            sha256=digest,
        )
