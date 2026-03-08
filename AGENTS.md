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
| Regenerate AGENTS.md Auto-invoke tables (sync.sh) | `skill-sync` |
| Running or configuring validation layers | `tfactory-validation` |
| Troubleshoot why a skill is missing from AGENTS.md auto-invoke | `skill-sync` |
| Working with returns data, equity curves, or performance metrics | `tfactory-log-returns` |
| Writing unit or integration tests | `tfactory-testing` |
