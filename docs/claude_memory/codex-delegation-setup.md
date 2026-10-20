---
name: codex-delegation-setup
description: Codex plugin is installed and logged in; tasks can be delegated (codex:codex-rescue agent or codex-companion task); project config pins gpt-6-astra / high / fast
metadata:
  node_type: memory
  type: reference
  originSessionId: 5d7cefe4-2aed-4081-b311-40031020aa9f
  modified: 2026-10-14T18:53:04.060Z
---

Set up 2026-10-14 at the user's request.

- Delegation works through the Codex plugin: the `codex:codex-rescue` agent, or `node C:/Users/arche/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs task ...` (setup/status/result/cancel also available). Codex CLI 0.162.1, ChatGPT login.
- The user wants Codex runs on **gpt-6-astra, reasoning effort high, service_tier fast**. These are in the project file `.codex/config.toml`; the repo was added as trusted in the user-level `~/.codex/config.toml` (`[projects.'c:\users\arche\documents\tower-challenge'] trust_level = "trusted"`, user-approved), otherwise Codex ignores the project file and falls back to the global default (gpt-6.1-sol, priority).
- Command execution: Codex's Windows "elevated" sandbox fails to provision on this machine (ACL refresh blocked while the Codex desktop app holds node_repl.exe), so any sandboxed run cannot execute commands. The plugin always passes an explicit sandbox (read-only or workspace-write) and overrides the project's `sandbox_mode`. For tasks that must run commands or SSH, call the CLI directly: `codex exec -s danger-full-access --skip-git-repo-check -o <last_msg.md> - < brief.md` (user approved full access on 2026-10-14; put explicit scope limits in the brief).
- How to verify which model a run used: the newest `~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl` records `"model"` and `"effort"`; a fast-tier run did not record `service_tier` in the session file (a priority run did). The Codex binary documents that GPT-6 Astra supports fast mode (no latency SLA; not with EU data residency).
