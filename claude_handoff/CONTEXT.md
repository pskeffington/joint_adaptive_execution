# Claude context handoff — P02

Baseline: 43c66521ad647b961db307354bebca6cbbcbb942 (main, 2026-12-24).
Source: pskeffington/adaptive-harness @ 437016c3569e9b08a9e75acfdc04d7701eb39603.
Inventory: 90 tracked files; 88 manifest entries; 0 destination blob mismatches. This is a tree comparison, not execution validation.

## Architecture
P01 semantic_compilation owns semantic decomposition and task contracts. P02 owns constrained adaptive policy selection, capability-aware routing, resource admission, scheduling, execution and feedback. P03 owns independent verification and release authorization. Context and inference profiling are shared telemetry, not independent decision authorities. Existing compiler and verifier modules are compatibility components pending boundary reconciliation; do not delete them or treat them as P01/P03 replacements.

## Current state
Adaptive Harness Python implementation, SQL migrations, schemas and test suites are present. No root packaging manifest or lockfile is present in the baseline. AegisMesh, router and profiler integrations are not present. Migration manifest status is partial_import_unvalidated. No destination tests have been run in this handoff.

## Claude operating instructions
Act as principal adaptive systems and distributed execution engineer. Work from manually uploaded source snapshots and contracts only. You have no Git or cluster access; do not attempt clone, pull, push, commit, merge or deployment. Return changed files or patches, exact commands and actual logs; at milestone boundaries return a runnable archive and SHA-256 manifest. Preserve source provenance and licenses. Exclude credentials, private infrastructure and sensitive data. Do not weaken tests or fabricate results.

## Milestone sequence
- P02-M01: reconcile source inventory, licenses, security and missing files.
- P02-M02: establish reproducible Adaptive Harness baseline; inspect imports and upstream packaging before proposing a root manifest; execute existing tests and record failures.
- P02-M03: integrate routing and scheduling after screened source and contracts are supplied; enforce capability and resource constraints, idempotency, durable admission and bounded retries.
- P02-M04: reconcile profiling units, timestamps, correlation IDs, feedback provenance and missing observations.
- P02-M05: unify execution interfaces and dependencies; preserve P01/P03 boundaries; version contracts and test compatibility.
- P02-M06: independent build, regression, recovery, security and performance qualification; compare fixed baseline against adaptive policies on held-out seeds; report quality, latency, token and cost tradeoffs with uncertainty.

## Initial assignment
Start with M01/M02 only. Inventory supplied files against migration/adaptive-harness.json; identify missing dependencies, packaging and fixtures. If source is absent, report BLOCKED and return a gap ledger rather than inventing implementation. Establish baseline using upstream-supported commands; candidate fallback is PYTHONPATH=src python -m unittest discover -s tests -t . only if test framework inspection supports it. Preserve all failures. Return dependency manifest proposal, baseline report, changed files and exact evidence. Do not begin M03 until baseline is accepted and routing/scheduling source supplied.

## Baseline file inventory
- LICENSES/adaptive-harness.txt
- README.md
- migration/adaptive-harness.json
- src/adaptive_harness/__init__.py
- src/adaptive_harness/__main__.py
- src/adaptive_harness/adapters.py
- src/adaptive_harness/api.py
- src/adaptive_harness/aqc.py
- src/adaptive_harness/canonical.py
- src/adaptive_harness/classes.py
- src/adaptive_harness/cli.py
- src/adaptive_harness/compiler.py
- src/adaptive_harness/config.py
- src/adaptive_harness/controller.py
- src/adaptive_harness/drift.py
- src/adaptive_harness/engine.py
- src/adaptive_harness/evidence.py
- src/adaptive_harness/failures.py
- src/adaptive_harness/features.py
- src/adaptive_harness/feedback.py
- src/adaptive_harness/gate.py
- src/adaptive_harness/learner.py
- src/adaptive_harness/lifecycle.py
- src/adaptive_harness/linalg.py
- src/adaptive_harness/mcp.py
- src/adaptive_harness/memory.py
- src/adaptive_harness/migrations/001_initial.sql
- src/adaptive_harness/migrations/002_experience_v2.sql
- src/adaptive_harness/model.py
- src/adaptive_harness/monitors.py
- src/adaptive_harness/offline.py
- src/adaptive_harness/openapi.py
- src/adaptive_harness/planning.py
- src/adaptive_harness/policy.py
- src/adaptive_harness/reward.py
- src/adaptive_harness/runtime.py
- src/adaptive_harness/sandbox.py
- src/adaptive_harness/scheduler.py
- src/adaptive_harness/schema.py
- src/adaptive_harness/schemas/aqc/ambiguity-object.schema.json
- src/adaptive_harness/schemas/aqc/atomic-task.schema.json
- src/adaptive_harness/schemas/aqc/capability-requirement.schema.json
- src/adaptive_harness/schemas/aqc/common.schema.json
- src/adaptive_harness/schemas/aqc/compiled-query.schema.json
- src/adaptive_harness/schemas/aqc/constraint-object.schema.json
- src/adaptive_harness/schemas/aqc/context-object.schema.json
- src/adaptive_harness/schemas/aqc/dependency-object.schema.json
- src/adaptive_harness/schemas/aqc/entity-object.schema.json
- src/adaptive_harness/schemas/aqc/execution-package.schema.json
- src/adaptive_harness/schemas/aqc/intent-object.schema.json
- src/adaptive_harness/schemas/aqc/optimization-record.schema.json
- src/adaptive_harness/schemas/aqc/provenance-record.schema.json
- src/adaptive_harness/schemas/aqc/query-object.schema.json
- src/adaptive_harness/schemas/aqc/requirement-object.schema.json
- src/adaptive_harness/schemas/aqc/resource-estimate.schema.json
- src/adaptive_harness/schemas/aqc/validation-record.schema.json
- src/adaptive_harness/schemas/candidate-request.schema.json
- src/adaptive_harness/schemas/experience.schema.json
- src/adaptive_harness/schemas/feedback-request.schema.json
- src/adaptive_harness/schemas/harness-config.schema.json
- src/adaptive_harness/schemas/operator-request.schema.json
- src/adaptive_harness/schemas/policy.schema.json
- src/adaptive_harness/schemas/rollback-request.schema.json
- src/adaptive_harness/schemas/task-request.schema.json
- src/adaptive_harness/schemas/task.schema.json
- src/adaptive_harness/simulator.py
- src/adaptive_harness/store.py
- src/adaptive_harness/task.py
- src/adaptive_harness/telemetry.py
- src/adaptive_harness/text.py
- src/adaptive_harness/tools.py
- src/adaptive_harness/verify.py
- tests/__init__.py
- tests/fixtures/mcp_server.py
- tests/integration/__init__.py
- tests/integration/test_adapter.py
- tests/integration/test_api.py
- tests/integration/test_aqc.py
- tests/integration/test_mcp.py
- tests/recovery/__init__.py
- tests/recovery/test_lifecycle.py
- tests/regression/__init__.py
- tests/regression/test_regressions.py
- tests/regression/test_review_findings.py
- tests/security/__init__.py
- tests/security/test_security.py
- tests/support.py
- tests/unit/__init__.py
- tests/unit/test_contracts.py
- tests/unit/test_learning.py

Thank you, Claude, for maintaining reproducibility and independent acceptance boundaries.
