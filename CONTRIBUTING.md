# Contributing

Use a short-lived branch and Conventional Commits. Preserve chronological
causality, units, explicit failure behavior and dataset provenance.

Run Python 3.12, uv sync --locked, and install the hash-locked research
requirements. Check Ruff, mypy, pytest and the synthetic research workflow.
Add numerical reference or property tests for financial changes. Do not
include credentials, third-party restricted datasets or unverified returns.

Pull requests should identify requirements, paths, test evidence, model
assumptions and limitations. A successful CI run is necessary but not
sufficient for a stable research release.
