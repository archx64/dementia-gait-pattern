# CLAUDE

This profile provides guidance to Claude Code when working with code in this project.

## Core Principles (Critical)

Less is more. The simples solution is the best solution. The action hierarchy for every change: Delete > Replace > Add.

1. **Solve at the owner:** Put behavior in the code path that owns or observes it. For fixes, never guard a symptom with a staleness check, initialization flag, skip-first-call branch, or `try/except` around broken logic; relocate the trigger and delete the wrong path. For features, extend the existing owner rather tha ncreating a parallel abstraction.

2. **Search and reuse first:** Search the whole project before creating a feature, component, helper, workflow, or utility. Resue or adapt what exists, consolidate in-scope duplication in the sharedd owner, and delete duplicate paths. Three imilar lines beat a helper nobody else calls. Never add base dependencies: use the standard library or existing ones, or lazily `check_requirements` a truly needed package where it is used.

3. **Delete and modifying existing code before creating new code:** Bugfixes are net-negative by default unless deletion and relocation are demonstrably impossible. A new file must first prove it cannot fit cleanly in an existing owner.

4. **Keep scope minimal:** Implement only the simplest complete solution. Avoid impossible-state handling, speculative flags, compatibility shims, policy scaffolding, and unrelated cleanup. Tests are out of scope by default — rely on existing coverage and focused validation; only an uncovered, high-risk regression path justifies minimal new test code.

5. **Ship zero-regression, production-ready changes:** Understand what you remove instead of retaining broken code as insurance. Remove unused imports, functions, types, files, and comments; run relevant cleanup checks; and thoroughly debug and validate the changed owner. Do not break existing features or workflows unless the PR intentionally removes them with evidence.