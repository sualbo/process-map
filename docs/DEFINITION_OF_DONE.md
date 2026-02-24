# Definition of Done (DoD)

A change is **DONE** only if all are true:

- ✅ `make test` passes
- ✅ `make typecheck` passes
- ✅ `make lint` passes
- ✅ `make eval` passes
- ✅ Public API contracts remain compatible OR versioned (OpenAPI/JSON schema updated)
- ✅ New behavior has tests
- ✅ Observability updated (logs/metrics notes in docs if applicable)
- ✅ No secrets in repo/logs; threat model considered

No exceptions.
