# Implementation Report: Chat History Persistence on Cloud Bigtable

**Branch:** `feat/chat-history-bigtable` (on top of upstream `a6d8d54`)
**Date:** 2026-07-09
**Status:** Core feature implemented and tested (unit + mocked integration). Not yet run against a Bigtable emulator or live instance. Changes are uncommitted in the working tree.
**Planning docs:** `ChatHistoryIdeas/{product-doc,design-doc,implementation-plan,python-plan}.md`

---

## What was built

Opt-in automatic chat history persistence for the Gemini SDK, per the design doc. One config object on the client turns it on; every chat turn (including streaming and automatic-function-calling intermediates) is persisted asynchronously to a `ChatHistoryStore`, with Cloud Bigtable as the production backend and an in-memory store for tests.

```python
from google import genai
from google.genai.history import ChatHistoryConfig, BigtableConfig

client = genai.Client(
    api_key=...,
    chat_history=ChatHistoryConfig(
        store=BigtableConfig(project_id='my-proj', instance_id='my-inst'),
    ),
)
chat = client.chats.create(model='gemini-2.5-pro', user_id='user-42')
chat.send_message('hello')          # persisted in the background
print(chat.id)                      # auto-generated chat id

chat2 = client.chats.resume(chat.id)          # later / another process
client.chats.list(user_id='user-42')          # newest first
client.chats.get_history(chat.id)             # as list[Content]
client.chats.delete(chat.id)
client.chats.flush()                          # drain before process exit
```

All APIs have async twins on `client.aio.chats` (`resume`/`get_history`/`list`/`delete` are coroutines there).

## New files — `google/genai/history/`

| File | Responsibility |
|---|---|
| `_config.py` | `ChatHistoryConfig` (store, `failure_mode`, `on_error`, queue bound) and `BigtableConfig` (project/instance/table, `auto_provision`, `retention`, app profile) |
| `_errors.py` | `ChatHistoryError` and subclasses (`SetupError`, `PersistenceError`, `ChatNotFoundError`) |
| `_record.py` | Vendor-neutral `TurnRecord` (schema_version 1): `Content` ⇄ record serialization. Neutral mappings for text / function_call / function_response / file refs / small inline blobs; lossless `vendor_ext` fallback for everything else (thoughts, executable code, multi-field parts). Oversized inline blobs (> 1 MB) become typed placeholders with sha256 + length |
| `_keys.py` | Row-key scheme: `t#{chat_id}#{index:012d}` turn rows, `c#{chat_id}` meta, `m#{user_id}#{rev_created_ts}#{chat_id}` user index; prefix-range helpers |
| `_store.py` | `ChatHistoryStore` ABC (async), `ChatMeta`, and `InMemoryChatHistoryStore` |
| `_bigtable.py` | `BigtableChatHistoryStore`: async data client (`BigtableDataClientAsync`) for reads/writes (`bulk_mutate_rows`, prefix-range `read_rows`), sync admin client (in a worker thread) for idempotent table provisioning with GC rules from `retention`; actionable setup errors (exact `gcloud`/`cbt` commands); lazy imports so the base SDK has no Bigtable dependency |
| `_recorder.py` | `HistoryRecorder`: dedicated background thread + event loop; fire-and-forget `submit` with bounded pending set, failure routing to `on_error`; `run_sync`/`run_async` bridges for read APIs; `flush`/`close` |
| `_manager.py` | `ChatHistoryManager` (owns store + recorder per client, provisioning-once, read APIs sync/async) and `_ChatHistorySession` (per-chat binding: chat id, turn counter, failure state, fail-open/fail-closed semantics) |

## Modified files

- **`google/genai/chats.py`** — the hook seam. `_BaseChat` accepts an optional `history_session`; `record_history()` (the single choke point all four send paths funnel through) notifies the session after appending. `Chat`/`AsyncChat` gain an `id` property. `Chats`/`AsyncChats` gain `chat_id`/`user_id` on `create()` plus `resume`/`get_history`/`list`/`delete`/`flush`, guarded by a clear `ChatHistorySetupError` when persistence isn't configured. The inference path is untouched when the feature is off.
- **`google/genai/client.py`** — `chat_history=` kwarg on `Client`, documented; one `ChatHistoryManager` per client, shared with `AsyncClient` so `client.chats` and `client.aio.chats` persist to the same store.
- **`pyproject.toml`** — `bigtable` optional extra (`google-cloud-bigtable>=2.30.0`).

## Tests — `google/genai/tests/history/` (50 tests, all passing)

- `test_keys.py` (8) — key round-trips, chronological/newest-first ordering properties, user isolation, `#` rejection, prefix-end edge cases (0xff).
- `test_record.py` (14) — round-trips through stored bytes for text, function call/response, file refs, small inline blobs; oversized-blob placeholder with sha256; thought/executable-code via `vendor_ext`; empty model turns; `is_valid` flag; newer-schema and foreign-vendor rejection.
- `test_recorder.py` (6) — submit/flush, failure routing to callbacks (never the caller), queue-full drop + report, sync/async bridges, drain-on-close.
- `test_bigtable_store.py` (9) — the store against a faked `TableAsync` that applies real `SetCell`/`DeleteAllFromRow` mutations and honors real `ReadRowsQuery` row ranges over sorted keys, so the actual key scheme and scan logic are exercised: write/read round-trips, start-index reads, chat isolation (`chat1` vs `chat10`), meta round-trip, per-user newest-first listing, stable index rows across updates, full delete, provisioning gating/idempotence.
- `test_chat_persistence.py` (13) — mocked integration through **real `Chat`/`AsyncChat` objects** with a canned-response `Models` fake: sync + async send, streaming (persisted history mirrors comprehensive history), automatic-function-calling intermediates, resume in a "new process" with correct index continuation, invalid-turn persistence with curated-history re-derivation on resume, list/delete, developer-supplied chat ids, fail-open (dead store never breaks the chat; errors reach `on_error`), fail-closed (raises `ChatHistoryPersistenceError`, passes when healthy), and no-op behavior when persistence is unconfigured.

**Regression check:** `tests/chats` + `tests/client` produce identical results with and without this change (191 passed, 28 skipped, 80 errors). The 80 errors are pre-existing environment constraints — replay-based tests requiring an API key/replay files — verified by running the same suites on a stashed clean tree.

## Design decisions and deviations from the design doc

1. **User-index row keyed by `created_at` instead of `updated_at`** (design doc §3.2 proposed reverse-*updated* keys with lazy cleanup). A stable key means updates overwrite one index row instead of accumulating one per turn — simpler and correct; listing is newest-*created*-first. Flagged for Track B review if recency-of-activity ordering is required.
2. **Fail-closed is flush-inline.** In `"closed"` mode the hook flushes the write queue before returning, so the failing `send_message` itself raises (design doc allowed next-call semantics). Serialization failures in closed mode also raise immediately. In async apps this blocks the caller's loop briefly — noted as a Track B discussion point.
3. **Neutral part records carry the raw Gemini sub-dump** (e.g. `blob_ref` includes both a neutral `uri` and the exact `file_data` dump) — guarantees lossless round-trip while keeping cross-vendor readability.
4. **Delete uses per-row `DeleteAllFromRow` mutations** (scan keys, bulk delete) rather than the admin `DropRowRange` — keeps deletion on the data client/IAM plane; fine at chat scale.
5. **Provisioning uses the legacy sync admin client** in a worker thread (`asyncio.to_thread`) — the stable admin surface in `google-cloud-bigtable` 2.x; runs once per process.
6. **Restored history uses base `Content`** (not the `UserContent` convenience subclass the SDK builds for live input) — identical fields and behavior; tests compare canonical dumps.

## Known gaps / next steps

Ordered by priority. Recommended sequence: emulator validation first (fully
local, de-risks everything else), then flush/lifecycle hardening, then the
Track B review with the async fail-closed question attached; the remaining
items slot in behind whichever of those surfaces work.

### 1. The Bigtable store has never touched real Bigtable (highest priority)

The store is tested against a fake `TableAsync` that applies real mutation
objects and honors real row-range queries, so the key scheme and scan logic
are genuinely exercised — but a fake cannot catch wire serialization, the
admin client's actual provisioning behavior, auth flows, app-profile
handling, timeout/retry behavior under latency, or `bulk_mutate_rows`
partial-failure semantics (`MutationsExceptionGroup` is never produced by
the fake). Closing this is a two-step ladder:

1. **Emulator run** (`gcloud beta emulators bigtable` or Docker; the store
   already honors `BIGTABLE_EMULATOR_HOST`) — needs nothing but a local
   machine; roughly an hour including fixing whatever it surfaces.
2. **Live smoke test** against a 1-node dev instance with real IAM —
   validates provisioning under both admin and least-privilege roles, and
   allows a Key Visualizer check of row-key distribution.

Until this runs, the Bigtable layer should be treated as "designed and
unit-verified," not "working."

### 2. Fail-closed mode blocks the event loop in async apps

In `"closed"` mode the hook calls `recorder.flush(timeout=60)` — a
*thread-blocking* wait — from inside `record_history`, which in the async
client runs on the application's event loop. There is no deadlock (the
recorder runs on its own thread, so the write completes), but every other
coroutine in the app stalls until it does: acceptable for sync apps, wrong
for async ones. The fix is an async-aware session path that awaits the
flush, which requires making the `record_history` hook async-capable —
touching exactly the seam the SDK owners must sign off on. Raise in the
Track B review together with deviations 1–2 above.

### 3. Durability edges around process exit and partial failure

- **Lifecycle:** the recorder thread is a daemon and nothing public calls
  `manager.close()`. A process that exits without `chats.flush()` silently
  loses buffered tail writes. The guide documents `flush()`; the robust fix
  is wiring the manager into the client's close/`__exit__` story plus a
  best-effort `atexit` drain.
- **Retries:** the recorder does not retry; it relies entirely on the
  Bigtable client's built-in retry policy. Probably sufficient (the client
  retries idempotent mutations) — verify during emulator/live testing.
- **Partial batch failure:** if some mutations in a `bulk_mutate_rows`
  batch land and others fail, the write is reported failed but landed rows
  persist. Writes are idempotent per row key (same turn index → same key),
  so a retry converges — but in open mode nothing performs that retry; the
  turn is dropped and reported. A dead-letter/retry queue is the eventual
  answer if reliability targets demand it.

### 4. Feature completeness against the design doc

- **GCS offload (`blob_bucket`):** oversized inline media becomes a typed
  placeholder (mime type, size, sha256) instead of being uploaded to GCS by
  reference; the config field does not exist yet. Straightforward to add
  (optional `google-cloud-storage` dep + upload in the serialization path)
  but introduces another auth/IAM surface — deferred deliberately.
- **Pagination:** the design doc promised `get_history(page_size=...)`;
  the implementation reads full histories in one scan and `list()` returns
  everything. Fine for typical chats, wrong for thousand-turn agent
  transcripts. The row-key design already supports it (range continuation
  from the last key) — API-surface work, not schema work.
- **`ChatMeta.title`:** stored, never set. Cheap win: default to a snippet
  of the first user message so `list()` results are displayable.

### 5. Observability and the latency guarantee

Logging (`google_genai.history`) and `on_error` exist, but none of the
design doc's counters (turns_persisted, persist_failures, queue_depth,
flush_latency) — a production app cannot see a slowly failing store except
via warnings. Separately, the core promise (≈ 0 added `send_message`
latency) is true by construction — the hook only enqueues — but the plan's
benchmark test *asserting* it is unwritten, so a future change could put
I/O on the hot path undetected. Both items are small.

### 6. Longer-horizon items

- **Golden-file conformance suite (roadmap M0):** not built. The
  serialization tests are programmatic round-trips, which verify
  Python↔Python fidelity but do not pin the byte format — and pinned bytes
  are what keeps future Node/Go/Java ports byte-compatible. Before any
  second-language port starts, representative conversations with exact
  serialized bytes must be checked in as goldens.
- **Concurrent writers** to one chat id remain last-writer-wins per turn
  index, by design. A real fix (e.g., `check_and_mutate_row` guards) costs
  a round-trip per turn; only worth it if a concrete use case demands it.
- **Track B itself:** none of this has been reviewed by the GenAI SDK
  owners or the Bigtable client team. Open items from `python-plan.md`:
  hook-seam sign-off, the `google.genai.history` namespace, emulator tests
  in upstream CI, Preview labeling — plus deviations 1–2 and the async
  fail-closed question (§2 above). The PR-train split (schema → store →
  recorder → hooks → docs) exists so reviewers can approve stable parts
  while debating contentious ones.

## How to run

```bash
cd python-genai
.venv/bin/python -m pytest google/genai/tests/history/ -q   # 50 passed
```
