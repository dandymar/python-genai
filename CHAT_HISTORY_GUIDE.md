# Chat History Persistence — Developer Guide (Preview)

Automatically save every Gemini chat conversation to Cloud Bigtable — no
schema design, no storage code. Enable it with one config object on the
client, and every turn (user messages, model responses, function calls,
streaming output) is persisted in the background under a unique chat id.
Later, resume the conversation from any process, list a user's chats, or
render past conversations in your app.

> **Status: Preview.** APIs may change. Currently supports the Gemini API
> (this SDK) with Cloud Bigtable as the storage backend.

---

## 1. Prerequisites

You need:

1. **A Google Cloud project** with the Bigtable APIs enabled:

   ```bash
   gcloud services enable bigtable.googleapis.com bigtableadmin.googleapis.com
   ```

2. **A Cloud Bigtable instance.** A 1-node instance is plenty to start:

   ```bash
   gcloud bigtable instances create chat-history \
     --display-name="Chat history" \
     --cluster-config=id=chat-history-c1,zone=us-central1-b,nodes=1
   ```

   > Bigtable nodes bill hourly. For local development without a GCP
   > project, use the emulator instead — see [§8](#8-local-development-with-the-emulator).

3. **Application Default Credentials** on the machine running your app:

   ```bash
   gcloud auth application-default login
   ```

   Bigtable auth is independent of your Gemini API key — the SDK uses ADC
   for storage and your API key for inference.

4. **IAM permissions** for the identity your app runs as:

   | Mode | Required role |
   |---|---|
   | Reads/writes (always) | `roles/bigtable.user` on the instance |
   | Auto-provisioning (default) | table-creation rights, e.g. `roles/bigtable.admin` on the instance |

   Production setups typically pre-create the table and drop the admin
   role — see [§7](#7-locked-down-environments-pre-provisioning).

## 2. Installation

The Bigtable backend ships as an optional extra:

```bash
pip install "google-genai[bigtable]"
```

## 3. Enable persistence

Pass `chat_history=` when constructing the client:

```python
from google import genai
from google.genai.history import ChatHistoryConfig, BigtableConfig

client = genai.Client(
    api_key=YOUR_GEMINI_API_KEY,
    chat_history=ChatHistoryConfig(
        store=BigtableConfig(
            project_id="my-gcp-project",
            instance_id="chat-history",
        ),
    ),
)
```

That's the entire setup. On first use the SDK creates the history table
(default name `gemini_chat_history`) with the right column families, then
persists every chat created through `client.chats` or `client.aio.chats`.

## 4. Everyday usage

### Create a chat and let it save automatically

```python
chat = client.chats.create(model="gemini-2.5-pro", user_id="user-42")
response = chat.send_message("Hello!")
print(chat.id)   # auto-generated chat id, e.g. '0ad23b28...' — store this
```

- `user_id` (optional) groups chats for listing — use your end-user or
  tenant id. No `#` characters.
- `chat_id` (optional) lets you supply your own id (e.g. a ticket number):
  `client.chats.create(model=..., chat_id="ticket-1234")`.
- Persistence is asynchronous: `send_message` returns at full speed and
  writes land in the background.
- Streaming and automatic function calling are persisted too — the saved
  history always mirrors `chat.get_history()`.

### Resume a conversation (any process, any machine)

```python
chat = client.chats.resume(chat_id)
chat.send_message("Where were we?")   # continues with full context
```

`resume()` restores the model and, when it was serializable, the original
generation config. Override with `client.chats.resume(chat_id, config=...)`
— required if the original config held Python callables (e.g. function
tools), which cannot be stored.

### Show history in your app UI

```python
for content in client.chats.get_history(chat_id):
    print(content.role, content.parts[0].text)
```

### List a user's chats (newest first) and delete

```python
for meta in client.chats.list(user_id="user-42"):
    print(meta.chat_id, meta.model, meta.turn_count, meta.updated_at_us)

client.chats.delete(chat_id)   # removes turns, metadata, and index entries
```

### Async

Everything exists on `client.aio.chats`; the read APIs are coroutines:

```python
chat = client.aio.chats.create(model="gemini-2.5-pro", user_id="user-42")
await chat.send_message("Hello!")
chat = await client.aio.chats.resume(chat_id)
metas = await client.aio.chats.list(user_id="user-42")
```

### Flush before exit (serverless / short-lived processes)

Writes are buffered in the background. In Cloud Functions / Cloud Run jobs
or any process that exits right after the last message, drain the queue
before returning:

```python
client.chats.flush(timeout=10.0)   # returns False if it timed out
```

## 5. Configuration reference

```python
ChatHistoryConfig(
    store=BigtableConfig(
        project_id="my-gcp-project",     # required
        instance_id="chat-history",      # required
        table_id="gemini_chat_history",  # default shown
        app_profile_id=None,             # optional Bigtable app profile
        auto_provision=True,             # create table on first use
        retention=timedelta(days=365),   # optional GC max-age policy
    ),
    failure_mode="open",                 # "open" (default) or "closed"
    on_error=my_callback,                # optional error observer
    max_pending_writes=1024,             # background queue bound
)
```

### Failure modes

- **`"open"` (default):** a storage outage never breaks your chat. Failed
  writes are reported to `on_error` (or logged under the
  `google_genai.history` logger) and the conversation continues in memory.
- **`"closed"`:** for audit/compliance workloads. Each `send_message`
  waits for its history write to land and raises
  `ChatHistoryPersistenceError` if it can't be persisted — the
  conversation cannot advance past an unsaved turn.

```python
def on_history_error(exc: Exception) -> None:
    metrics.count("chat_history_failures")   # called off-thread; don't raise

ChatHistoryConfig(store=..., on_error=on_history_error)
```

### Retention

`retention=timedelta(days=N)` becomes a Bigtable garbage-collection
max-age policy at table-creation time, so old turns age out server-side.
Applies only when the SDK creates the table (`auto_provision=True`); for
pre-created tables, set GC policy yourself (§7).

## 6. What gets stored (and where)

One Bigtable table holds all chats, with your chat id in the row key:

| Row | Key pattern | Contents |
|---|---|---|
| Turn | `t#{chat_id}#{turn_index}` | one conversation turn: content JSON, role, timestamp |
| Chat metadata | `c#{chat_id}` | model, config, user id, timestamps, turn count |
| User index | `m#{user_id}#{reverse_ts}#{chat_id}` | listing index, newest first |

Turns are stored in a versioned, vendor-neutral JSON record (`schema_version: 1`),
documented for reading from your own tools (`cbt`, BigQuery federation).
Inspect your data anytime:

```bash
cbt -project my-gcp-project -instance chat-history read gemini_chat_history prefix=t#CHAT_ID#
```

Inline media ≤ 1 MB is stored inline; larger inline blobs are replaced with
a typed placeholder (mime type, size, sha256) rather than stored — pass
file references (`file_data` / GCS URIs) for large media. All data stays in
**your** project and instance; CMEK and other instance-level controls apply
transparently.

## 7. Locked-down environments (pre-provisioning)

If your production identity shouldn't hold table-creation rights, create
the table once out-of-band and disable auto-provisioning:

```bash
cbt -project my-gcp-project -instance chat-history createtable gemini_chat_history \
  "families=turn:maxversions=1,meta:maxversions=1"
```

```python
BigtableConfig(..., auto_provision=False)
```

The app identity then needs only `roles/bigtable.user`. Setup problems
raise `ChatHistorySetupError` with the exact command to fix them.

## 8. Local development with the emulator

No GCP project needed — the SDK honors the standard emulator variable:

```bash
gcloud beta emulators bigtable start &   # or the Docker image
export BIGTABLE_EMULATOR_HOST=localhost:8086
python your_app.py                        # any project/instance ids work
```

For unit tests without an emulator, inject the in-memory store:

```python
from google.genai.history import ChatHistoryConfig, InMemoryChatHistoryStore

client = genai.Client(
    api_key="test", chat_history=ChatHistoryConfig(store=InMemoryChatHistoryStore())
)
```

Any custom backend works the same way: implement `ChatHistoryStore` and
pass an instance as `store=`.

## 9. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ChatHistorySetupError: ... requires the google-cloud-bigtable package` | Install the extra: `pip install "google-genai[bigtable]"` |
| `ChatHistorySetupError: instance ... was not found` | Create the instance (§1) or fix `project_id`/`instance_id` |
| `ChatHistorySetupError: Missing permission to create the history table` | Grant table-creation rights, or pre-create the table and set `auto_provision=False` (§7) |
| `ChatHistorySetupError: Chat history persistence is not configured` | You called `resume`/`list`/`delete` (or passed `chat_id`/`user_id`) on a client constructed without `chat_history=` |
| `ChatNotFoundError` | Unknown chat id — it was never persisted, was deleted, or points at a different table/instance |
| Last turns missing after process exit | Call `client.chats.flush()` before exiting (§4) |
| `chat.id` is `None` | The client was constructed without `chat_history=`; persistence is per-client |
| Warnings from `google_genai.history` logger | Fail-open writes are being dropped — check Bigtable availability/IAM; attach `on_error` for structured handling |

## 10. Current Preview limitations

- Oversized *inline* media (> 1 MB) is stored as a placeholder, not
  offloaded to GCS yet — pass file references for large media.
- Configs containing Python callables (e.g. function tools) can't be
  stored; pass `config=` explicitly on `resume()`.
- One writer per chat id at a time: concurrent processes writing the same
  chat id follow last-writer-wins per turn.
- `list()` orders by chat creation time, not last activity.
