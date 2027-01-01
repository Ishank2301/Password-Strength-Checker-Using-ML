# Password label explorer engineering roadmap

[Application and setup](README.md)

## Current scope

The public client derives six counts from a fictional printable-ASCII example. The hosted FastAPI classifier consumes counts only. The local TF-IDF pipelines and `api/app.py` have different input contracts and stay outside the public service.

The phases below are planned. Each exit check must pass before the next phase. Performance thresholds are proposed release criteria.

## Phase 1 · Immediate hardening and technical debt

**Constrain the request to counts**

- [x] `service.py` checks six numeric ranges. Require integers, reject extra fields and validate the relationships among length, lowercase, uppercase, digits, other characters and distinct count. Mirror these rules in the release build.
- [x] In `client/app.js`, put cancellation and result clearing inside the input handler. The current unbraced assignment clears the result at setup time. Verify that editing a completed example removes its previous label.

**Exit check** — Using fictional examples only, test that the request body contains six counts and no source string. Reject inconsistent counts and extra fields. Clear must remove text, cancel the active request and prevent any delayed response from repainting.

**Phase 1 verification** — Enforced integer counts and cross-field constraints and cleared delayed results after edits. Source and packaged contracts, API smoke tests and live Chrome.

## Phase 2 · Production infrastructure and CI/CD

**Separate local research from the public service**

- [x] Convert `Dockerfile.service` to a multi-stage build. Copy only the counts model, client, Python service and runtime dependencies. Exclude training data, notebooks, serialized pipelines and the separate local application from the Docker build context.
- [x] Add Docker Compose profiles for a disposable writable activity store and an immutable release. Run Ruff, `python test_service.py` with HTTPX, the tests in `tests/test_pipeline.py` and a browser network-payload assertion in GitHub Actions.

**Exit check** — Inspect the output of `prepare_release.py` before Vercel preview. Verify SQLite reads, no input persistence and no local raw-input endpoint. Roll back the entire release if any unexpected payload or file is detected.

**Phase 2 delivery** — See [container release](README.md#container-release) for reproducible checks, deployment gates and rollback.

## Phase 3 · Observability and benchmarking

**Measure label fidelity and privacy**

- [ ] Emit structured route, status, release version, elapsed time and a bounded error category. Exclude original strings, feature vectors, request bodies and per-request predictions. Test sanitization with fictional fixtures.
- [ ] Compare the exported classifier with `train_browser.py` on a fixed fictional count fixture. Report label agreement, confusion by dataset label and p95 latency. Keep these metrics separate from any claim about real-world password security.

**Exit check** — Require identical labels across JSON and SQLite paths for the reference fixture. Fail CI if captured logs or request metadata reveal the fictional source string.

## Phase 4 · Advanced feature expansion

**Explain the model boundary**

- [ ] Display the six computed fields locally before submission and provide a count-entry alternative. Explain that many different examples can have identical features and therefore the same dataset label.
- [ ] Add an accessible reset action and a concise notice about what leaves the device. Keep the local research API off the public origin. Do not prompt for actual credentials.

**Exit check** — In a browser test, compare two fictional examples with equal counts. The network payloads and labels must match, and closing or resetting the view must leave no example in browser storage.
