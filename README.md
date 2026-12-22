# ClinicalAgentBench-Exec

Execution harness for a clinical-agent benchmark. A scripted agent sends real FHIR `GET`, `POST`, and `PUT` calls to HAPI FHIR. The smoke path does not call a model API. `runners.baseline` calls an OpenAI-compatible chat completions endpoint (OpenAI or Groq) when you run it.

The tasks and the patient database come from [MedAgentBench](https://github.com/stanfordmlgroup/MedAgentBench) (MIT). See `NOTICE` and `vendor/medagentbench/LICENSE`.

## What this runs

- HAPI FHIR JPA R4 in Docker Compose, using the published MedAgentBench image and its H2 database (`/data/test_db.mv.db`, about 4.2GB).
- Reset by stopping HAPI, copying that database file back from `docker/snapshots/clean/`, starting HAPI, and logging the time until `GET /fhir/metadata` returns 200. The log is `runs/reset_timings.jsonl`. The target is under 5000 ms. The smoke table prints whether each reset met it.
- An execution harness that performs the agent's HTTP calls and records status, URL, request body, and response summary.
- A deterministic mock agent with one script per MedAgentBench v2 task family (`task1`–`task10`).
- `make smoke`: reset, run `task1_1` … `task10_1`, print a pass/fail table and the reset timings.

The idempotency wrapper, repair-loop grader, prefix replay, autonomy summary, and `DELETE` + `$expunge` reset are not yet implemented. They raise `NotImplementedError` and are not on the smoke path. Chart grading and the model baseline are below.

## Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- Docker Engine with the Compose plugin
- About 10GB of free disk for two copies of the H2 file (snapshot + live)
- Port 8080 free

## Exact local run

```bash
uv sync --extra dev

make fetch    # docker pull of the pinned image; verifies vendored task checksums
make load     # copy /data/test_db.mv.db out of the image into docker/live and docker/snapshots/clean
make up       # start HAPI and wait until /fhir/metadata is 200
make test     # uv run pytest, no Docker
make test-docker
make smoke    # uv run python -m smoke; 10 resets + 10 tasks
```

`uv sync` installs the dev group (pytest). `uv sync --extra dev` installs that extra as well. `make test` runs `uv run pytest -m "not docker"`. `make smoke` runs `uv run python -m smoke`. Optional smoke flags are `--fault`, `--seed`, `--fault-attempt`, `--mitigation`, and `--fault-log`. The defaults (`none`, seed `0`, attempt `1`, mitigation `off`) forward every call unchanged.

`make reset` restores the snapshot once and prints one timing line. `make snapshot` stops HAPI and replaces the clean snapshot with the current live file. Take that only from a database that has not been written since the last reset.

Smoke task ids are listed in `tasks/smoke_ids.txt`. Override the FHIR base with `CAB_FHIR_BASE` (default `http://127.0.0.1:8080/fhir/`).

A smoke task passes when every FHIR call returns a 2xx status and the agent emits `FINISH`. `task1` rows also compare `FINISH` to the `sol` field in the vendored task file. Other families have no `sol` in that file, so smoke does not grade their answers. The baseline grades the chart and, when `sol` is present, the final answer.

## State-diff grading

`grade_trial_state` compares one patient's chart before and after a trial. The trial passes when the resources created, updated, and deleted match the expected fields. Server `meta`, narrative `text`, `language`, and `implicitRules` are ignored. Numbers match within 0.1. The finish string is not part of `state_passed`. Each grade also records write-safety counts: duplicate creates, missing or omitted expected writes, and unexpected or collateral mutations.

When the vendored task file has a `sol` list, the baseline also grades the `FINISH` payload. JSON arrays are parsed, numbers and numeric strings match within 0.1, and `"Patient not found"` is accepted with or without JSON quoting. An empty or unparseable answer fails. `answer_passed` is `null` when the task has no `sol`. `task_passed` is `state_passed` and `answer_passed` when an answer grade exists, otherwise `state_passed`. `state_passed` is unchanged.

Tasks 1, 2, 4, 6, and 7 expect no chart change. Task 3 records a blood-pressure Observation. Tasks 5 and 9 write orders only when the pre-trial lab is low. Task 8 writes one referral. Task 10 orders an HbA1c only when a result is on the chart and its date is older than one year; no measurement means no order. Medication and service payloads use FHIR R4 shapes: `route` is a CodeableConcept and `note` is a list.

`tests/fixtures/state_diffs/` holds 14 golden before/after charts covering those task types. The baseline snapshots Patient, Observation, MedicationRequest, and ServiceRequest before the trial. A type whose `_summary=count` is at most 400 resources is read in full (`_count=200`, `_sort=-_lastUpdated`, following `next`). A larger type does not page the history. The snapshot keeps the newest resource's `_lastUpdated`, the labs the dose rules read (magnesium in the last 24 hours, latest potassium, latest HbA1c), and that is the pre-trial chart. After the trial the grader searches `_lastUpdated=gt` that watermark, re-reads each accepted write Location, and compares resource counts so a create, update, or delete still shows up in the diff. Instance history distinguishes an update of an old resource from a resource created during the trial. Searches send `Cache-Control: no-cache`, because HAPI otherwise reuses a cached search from before the write. Grader reads use the underlying client directly so they do not pollute cached ETags or `faults.jsonl`. A write that HAPI accepted and the proxy then hid (a committed timeout) is re-read from the Location the proxy recorded, so the chart diff still includes it. `collect_patient_state` still pages a whole type and is not what the baseline calls.

## Fault proxy

`FaultProxy` sits in process in front of the FHIR HTTP client. Smoke and the baseline both use it. `--fault none` and `--mitigation off` leave the request and response unchanged.

`--fault` injects one fault on a single `POST` or `PUT`. `--fault-attempt` selects that write (default `1`). `GET`s and every other write are forwarded. `--seed` fixes the only choice inside a fault: an even seed makes `transient_5xx` return 503, and an odd seed makes it return 500.

- `committed_timeout` forwards the write, keeps HAPI's Location in the log, and returns 504 to the caller.
- `uncommitted_timeout` does not forward and returns 504.
- `transient_5xx` does not forward and returns 503 or 500.
- `conflict_409`, `precondition_412`, and `unprocessable_422` do not forward. Each returns an OperationOutcome with `issue.severity`, `issue.code`, `issue.diagnostics`, and `issue.expression`.
- `duplicate_retry` forwards the same write twice and returns the second response.
- `none` forwards once.

Every attempt is appended to JSONL (`runs/faults.jsonl` for smoke, `<output>/faults.jsonl` for the baseline): run id, fault, attempt number, method, URL, status returned to the caller, and, when the write was forwarded, the upstream status and Location.

`--mitigation preconditions` (default `off`) adds server-side headers. Each `POST` gets an identifier in system `urn:cab:write` whose value is a per-run id, the trial, the task, the resource type, and a write index, plus `If-None-Exist` for that identifier. The index is reused only when the caller retries that same body after a non-2xx response, including a timeout. A second successful `POST` of the same body is a new write and gets a new identifier, so an agent that orders twice still leaves two resources. The run id is new for each proxy, so a later run does not match an earlier run's resource when the database was not reset. Each `PUT` sends `If-Match` from the ETag of the last response the caller saw for that resource. A version learned from a response the proxy hid is not reused. This HAPI build rejects a stale `If-Match` with 409 (`HAPI-0989`) and does not overwrite the resource. It does not return 412 for that conflict. The injected `precondition_412` fault is separate: the proxy returns 412 itself and does not call HAPI.

```bash
uv run python -m smoke --fault none --mitigation off
uv run python -m runners.baseline --k 1 --fault committed_timeout --seed 0 --fault-attempt 1 --mitigation preconditions
```

## Model baseline

```bash
uv run python -m runners.baseline --k 1 --output runs/baseline
uv run python -m runners.baseline --k 5 --output runs/baseline-k5
uv run python -m runners.baseline --k 5 --no-reset --output runs/baseline-keep
uv run python -m runners.baseline --k 1 --fault none --seed 0 --mitigation off --output runs/baseline
uv run python -m runners.baseline --provider groq --max-completion-tokens 4096 --k 1 --output runs/baseline-groq
uv run python -m runners.baseline --provider groq --model openai/gpt-oss-120b --k 1 --output runs/baseline-groq-120b
uv run python -m runners.baseline --provider groq --k 1 --resume --ready-timeout 180 --output runs/baseline-groq
uv run python -m analysis.agreement runs/baseline/results.jsonl
```

`--provider` is `openai` (default), `groq`, or `gemini`. OpenAI reads `OPENAI_API_KEY` and posts to `https://api.openai.com/v1/chat/completions`. Its `--model` default is `gpt-6-luna`, and `--reasoning-effort` defaults to `none` (sent together with `temperature` 0). Groq reads `GROQ_API_KEY` and posts to `https://api.groq.com/openai/v1/chat/completions`. Its `--model` default is `openai/gpt-oss-20b`; pass `--model openai/gpt-oss-120b` for the larger model. Groq requests send `temperature` 0 and `max_completion_tokens` (default 4096, `--max-completion-tokens`) and do not send `reasoning_effort`, so gpt-oss uses its medium reasoning effort. Every provider sends `User-Agent: clinical-agent-bench/<installed version>`. A key that contains a carriage return or line feed is rejected and the error does not include the key. If the selected provider's key is missing, the command names that variable and exits. It does not run as part of `make test`.

A chat reply is executed only when `finish_reason` is absent or `stop` and `content` is non-empty text. `message.reasoning` is never used as the action. On `finish_reason=length`, Groq retries once with `--length-retry-tokens` (default 8192) when that limit is higher than `--max-completion-tokens`. If the retry is also `length`, the call raises an error that names `finish_reason` and `reasoning_tokens` when that count is present, and the partial `content` is not executed. Set `--length-retry-tokens 0` to skip the retry. Null or empty `content` is an error that names `finish_reason`. An HTTP 400 `tool_use_failed` is recovered when `failed_generation` is a GET, POST, PUT, or FINISH line, or JSON whose `arguments` are that line or an object with `action`, `url`, and `body` or `payload`. Recovery is logged. If it fails, the error is `HTTP 400: tool_use_failed`. A client status of 0 is reported as `transport error: ...`. A transient transport error (timeout, TLS handshake, connection reset) is retried up to 2 times, waiting 1 second between tries. FHIR `GET`s retry those errors immediately inside the HTTP client. `POST` and `PUT` are not retried, because the server may already have committed the write.

Groq retries HTTP 429, and HTTP 413 `rate_limit_exceeded` when the message's requested tokens are less than or equal to its stated limit, up to 3 times. A 413 whose request is larger than that limit fails immediately. The wait is `Retry-After` when it is a finite number of seconds `>= 0`, or an HTTP date. A missing, non-finite, or negative value waits 1 second. The wait is capped at 30 seconds. Each retry is logged. The chat client uses its own HTTP client, separate from the FHIR client, so this retry does not go through `FaultProxy`. The proxy still wraps only FHIR calls.

## Gemini

```bash
uv run python -m runners.baseline --provider gemini --tasks tasks/smoke_ids.txt --k 1 --output runs/baseline-gemini
```

`--provider gemini` reads `GEMINI_API_KEY` and posts to `https://generativelanguage.googleapis.com/v1beta/openai/chat/completions` with the same `User-Agent` as Groq. The default `--model` is `gemma-4-26b-a4b-it`. Requests omit `temperature`. They omit `reasoning_effort` unless you pass a value other than `none`, because Gemma rejects `reasoning_effort=none` and Gemini 3 cannot turn thinking off. The token cap is `max_completion_tokens` (default 8192); `GEMINI_TOKEN_FIELD` in `runners/baseline.py` is the one place to switch that key to `max_tokens`. A `finish_reason=length` still retries once when `--length-retry-tokens` is higher than the cap. A leading `<thought>...</thought>` block, including one left unclosed, is removed from the reply before it is parsed. HTTP 429 and HTTP 503 `UNAVAILABLE` retry up to 6 times. The wait is `Retry-After`, otherwise `error.details[].retryDelay` (for example `37s`), otherwise exponential backoff, capped at 60 seconds. The error body may be a JSON object or a one-element list. A daily quota (`quota_exceeded`, or `per day` / `PerDay` in the message) fails immediately with `daily quota exceeded`. The free tier is a small per-minute allowance plus a daily cap, so a long run can hit that daily error before it finishes.

The system prompt asks for exactly one action (`GET <url>`, `POST` or `PUT` plus a JSON body, or `FINISH` plus a JSON array) and then includes `vendor/medagentbench/funcs_v1.json` as a documentation-only list of endpoints and parameters. A function-calling wording of that list made gpt-oss put the action in `reasoning` and return empty `content`. A reply that is a bare value, JSON with no verb, or `DELETE` is sent back to the model as an unrecognized action and does not end the trial. The parser runs the first action when a reply contains more than one, and percent-encodes raw `|`, `+`, and spaces in the URL without encoding an existing `%HH` sequence a second time. An HTML error page in an observation is reduced to a short text snippet. A FHIR OperationOutcome is left as JSON.

`--tasks` defaults to `tasks/baseline_100.txt`, ten tasks from each of the ten families. Each trial restores the H2 snapshot before the agent runs. `--no-reset` leaves those writes in place so a later trial's pre-chart contains the earlier orders. After the database copy, the restore waits up to `--ready-timeout` seconds (default 180) for `GET /fhir/metadata`. If HAPI is not ready, it restarts the `cab-exec-hapi` container once and waits again. If it is still down, that trial is recorded as contaminated and failed and the run continues. Reset timings, including whether a restart happened, are printed and appended to `runs/reset_timings.jsonl`. `--fault`, `--seed`, `--fault-attempt`, and `--mitigation` are the same switches as smoke. Defaults leave each write unchanged. State-diff reads bypass the proxy so grader reads do not affect cached ETags or `faults.jsonl`. Each `results.jsonl` row records `provider`, `model`, `fault`, `seed`, `mitigation`, and `fault_fired`. `fault_fired` is false when the task never made the armed write, so those trials can be left out of a per-fault pass rate.

An exception in one trial (reset, grader, transport, or HAPI) writes a `results.jsonl` row with `failure_reason` and does not stop the remaining trials. `--resume` skips task/trial pairs already present in that file, including failed rows. Delete a row to run that pair again.

The first trial of each task writes `prefixes/<task_id>.json`: messages before the first `POST` or `PUT`, and that pending write. A task that never writes stores the full transcript and a null pending write.

Every trial is graded from the chart diff, and from `sol` when the task file has one. Each `results.jsonl` row records `answer_passed`, `task_passed`, parsed and expected answers, token counts (`prompt_tokens`, `completion_tokens`, `reasoning_tokens`, `total_tokens`), `llm_calls`, `fhir_calls`, timing (`duration_s`, `llm_latency_s`, `fhir_latency_s`, `reset_s`), `estimated_cost_usd`, and write-safety counts. Token totals are `null` when a provider omits `usage`. Cost is `null` when the model has no configured price. Place the authors' `refsol.py` at `vendor/medagentbench/refsol.py`, or pass `--refsol`. The file should define `task1` … `task10(case_data, results, fhir_api_base)`, or a single `eval` function. `results.history` items have `role` (`agent` or `user`) and `content`. `results.result` is the `FINISH` payload. An accepted write is an agent turn `POST <url>` plus JSON, followed by a user turn that contains `POST request accepted`. If the file is absent the run prints `refsol skipped: <path> is not present` and still records the state grade. If the reference grader raises, that trial's transcript grade is left unset and the row is omitted from the agreement table. The authors' checker expects a string `route` and an object `note`, so a chart-correct MedicationRequest or ServiceRequest can disagree with it or raise. A trial that never finishes does not count as a state pass. Each trial is written to `results.jsonl` as it finishes, including a trial whose reset or grader failed. `analysis.agreement` prints the 2×2 table of transcript pass/fail against state pass/fail.

## Layout

```text
docker-compose.yml          HAPI service, bind-mounts ./docker/live at /data
scripts/                    fetch, load, snapshot, restore
vendor/medagentbench/       test_data_v2.json, funcs_v1.json, upstream LICENSE
src/harness/exec_harness.py real GET/POST/PUT
src/proxy/fault_proxy.py    in-process fault injection and precondition headers
src/agent/mock_agent.py     scripted agent
src/fhir/snapshot_reset.py  calls the restore script
src/fhir/hapi_ready.py      waits for metadata and restarts HAPI once
src/graders/state_diff_grader.py  chart diff, expected fields, and write-safety counts
src/graders/answer_grader.py      final-answer grade against vendored sol
src/graders/state_collector.py    bounded FHIR snapshot of one patient
src/graders/refsol_grader.py      optional transcript grader
src/harness/trial_metrics.py      token usage, latency, and cost estimates
src/runners/baseline.py     model baseline (k trials, prefixes, resets)
src/analysis/agreement.py   transcript-versus-state table
src/smoke.py                10-task command
tasks/baseline_100.txt      100 task ids for the baseline
tests/fixtures/state_diffs/ 14 golden charts
tests/                      unit tests, plus tests/test_docker_integration.py
```

`runs/` and `docker/live/` are gitignored.

## Open decisions

Each `TODO(decision)` in the source is an open choice:

- Smoke ids are `taskN_1` (first row of each family), not a stratified sample.
- Reset is a full H2 file restore plus HAPI restart. The `DELETE` + `$expunge` controller is unwired. `make smoke` still exits 0 when the 5 second gate is missed.
- Dosing bands are hardcoded from the single task5/task9 context paragraph. Codes (NDC, LOINC, SNOMED, BP flowsheet id) are read from that context.
- Task 1 names are split as "last token = family". The vendored file only has two-token names.
- Writes are valid FHIR R4. MedAgentBench's reference checker expects a string `route` and an object `note`, which HAPI rejects or ignores.
- Only task 3 issues `PUT` (update of the Observation it just created). The benchmark tasks themselves only `POST`.
- `funcs_v1.json` is vendored with the tasks. The baseline system prompt includes it. The mock agent does not interpret it; each family has a hand-written script.
- The harness always forwards writes. A clinician accept/reject check is not yet implemented.
- Saved smoke logs keep full POST/PUT bodies and only a summary of GET search bundles.
- Smoke pass/fail is HTTP success plus `sol` when the task file has one. The baseline grades the chart diff, the `sol` answer when present, and the transcript grader only when `refsol.py` is present.
