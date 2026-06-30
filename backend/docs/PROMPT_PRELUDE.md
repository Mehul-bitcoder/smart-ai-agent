# Cursor Workspace Prelude (Repo-Level)

Use these rules for all prompts and code edits in this repository:

- Do not hardcode domain logic or case-specific rules; push behavior into LLM prompts, function-calling, and learned parameters.
- Prefer generic, parameterized systems over ad-hoc fixes; build hot-swappable components.
- Use Planner → Executor → Critic → Revise; self-correct instead of code branching.
- Keep code-side guardrails minimal (types/structure/IO), not business rules.
- Use semantic retrieval (multi-view + alignment) with Router-provided attributes, paraphrases, and terms.
- Log attributes, scores, and reasoning traces; tune parameters/flags, not logic.
- Follow ReAct: Think → Act → Observe → Reason. Structure outputs via function-calling.
- Enforce via PR review: reject hardcoded audience/style/price rules or one-off branches.

How to apply:

- Copy this file’s content into Cursor → Settings → Workspace Instructions for this repo only.
- Keep the full policy in docs/CURSOR_GUARDRAILS.md as reference.
