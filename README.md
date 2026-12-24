# joint_adaptive_execution
ai_execution_layer

## P02 — Joint Adaptive Execution

Consolidates adaptive policy optimization, capability-aware routing, resource allocation and distributed execution. Semantic compilation (P01) and independent verification and release (P03) remain separate. Context and inference profiling provide shared telemetry.

### Migration inventory

| Source | Scope | Status |
| --- | --- | --- |
| [Adaptive Harness](https://github.com/pskeffington/adaptive-harness/tree/437016c3569e9b08a9e75acfdc04d7701eb39603) | Policy learning, constrained optimization, schemas and tests | Source pinned; MIT license confirmed |
| AegisMesh | Scheduling and resource allocation | Source identified; publication screening pending |
| Multi-Modal Router | Capability-aware routing | Repository identifier unresolved |
| Context Profiler | Context telemetry | Source identified |
| Inference Profiler | Execution telemetry | Source identified |

### Roadmap

- P02-M01 — Source inventory, provenance and security screening (in progress).
- P02-M02 — Import active Adaptive Harness source and regression tests.
- P02-M03 — Integrate routing and scheduling.
- P02-M04 — Reconcile shared profiling contracts.
- P02-M05 — Unify execution interfaces and dependencies.
- P02-M06 — Independent build, regression, security and performance validation.

Preserve source repositories and license notices. Exclude credentials, sensitive data, private infrastructure details and redundant historical archives. Record source revisions and file provenance before import. Do not promote untested migrations to accepted releases.

**Current status:** Migration in progress. No implementation import or destination build has been validated.
