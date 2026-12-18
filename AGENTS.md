# Agent Instructions

## 1. Follow guide.md strictly
- Read `guide.md` fully before writing any code.
- Implement only what `guide.md` describes. Do not change, skip, or reinterpret requirements.
- If something is unclear or contradictory, stop and ask. Do not guess.

## 2. Suggest architecture improvements
- Do not apply architecture changes silently.
- Present suggestions in chat. For each one include:
  - **Problem**: what is weak today
  - **Proposal**: the change
  - **Benefit / Cost**: what improves and what it takes
  - **Priority**: High / Medium / Low
- Wait for approval before implementing any of them.

## 3. Log everything not in baseline_project(renamed).md
- Any helper, config, dependency, file, endpoint, or behavior that is not mentioned in `guide.md` goes in `ADDITIONS.md`.
- For each item include: **What**, **Where (file/line)**, **Why it was needed**, and **Can it be removed?**
- Update `ADDITIONS.md` in the same change as the code. Never leave it for later.

## 4. Keep code concise and readable
- One file, one purpose. One function, one job.
- Prefer small functions (ideally under 30 lines) and shallow nesting.
- Use clear, descriptive names. Avoid abbreviations.
- No dead code, commented-out code, or duplicated logic.
- Comment the "why", not the "what".
- Follow the project's existing style and formatter.

## 5. Maintain the memory graph
- Keep `MEMORY_GRAPH.md` up to date after every change.
- It must contain Mermaid diagrams for:
  1. **Feature graph**: each feature from `guide.md` and the files that implement it.
  2. **File relation graph**: imports and dependencies between files, and which files call which.
- Also include a table: `File | Purpose | Feature(s) | Depends on | Used by`.
- Example:

```mermaid
graph TD
  F1[Feature: Login] --> auth.ts
  F1 --> user.model.ts
  auth.ts --> db.ts
  user.model.ts --> db.ts
```

## 6. Before finishing every task
- [ ] Matches `guide.md` exactly
- [ ] Extras recorded in `ADDITIONS.md`
- [ ] Architecture suggestions shared in chat for approval
- [ ] `MEMORY_GRAPH.md` updated
- [ ] Code is simple, short, and readable
