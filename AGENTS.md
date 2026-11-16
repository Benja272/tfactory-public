# Repository Guidelines

All project rules, conventions, and documentation live in **CLAUDE.md**. This file exists for skill-sync tooling.

## Skills Reference

### Auto-invoke Skills

When performing these actions, ALWAYS invoke the corresponding skill FIRST:

| Action | Skill |
|--------|-------|
| After creating/modifying a skill | `skill-sync` |
| Creating charts, HTML reports, or Jinja2 templates | `tfactory-visualization` |
| Creating or modifying a trading strategy class | `tfactory-strategy` |
| Critiquing changes before merge | `pr-reviewer` |
| Deciding whether to close or retire a strategy idea | `tfactory-strategy-research` |
| Diagnosing why a strategy fails validation | `tfactory-strategy-research` |
| Iterating on a strategy hypothesis | `tfactory-strategy-research` |
| Local code review of a diff | `pr-reviewer` |
| Preparing a held-out look | `tfactory-strategy-research` |
| Regenerate AGENTS.md Auto-invoke tables (sync.sh) | `skill-sync` |
| Reviewing a PR or branch changes | `pr-reviewer` |
| Running or configuring validation layers | `tfactory-validation` |
| Troubleshoot why a skill is missing from AGENTS.md auto-invoke | `skill-sync` |
| Turning a trading idea into a strategy | `tfactory-strategy-research` |
| Working with returns data, equity curves, or performance metrics | `tfactory-log-returns` |
| Writing unit or integration tests | `tfactory-testing` |
