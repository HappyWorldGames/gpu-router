# gpu-router

**English** | [Русский](README.ru.md)

A queueing proxy for one shared GPU (or an APU with shared memory) that hosts both **ComfyUI** and **llama.cpp** (`llama-server` in router mode). It hands the GPU to one service at a time, unloads the models of whichever service gives way, and shows on a web page who is using the GPU right now.

A single Go binary with only two library dependencies.

> **Note:** the status page is available in English and Russian (detected from the browser, switchable in the page footer). Log messages are currently in Russian.

## Why

If ComfyUI and llama.cpp keep their models in the same video memory (especially on an APU such as the Radeon 780M, where "VRAM" is the same physical RAM as system memory), running both at once ends in OOM, freezes, and processes killed by the kernel. Clients such as Open WebUI or n8n know nothing about this and send requests whenever they like.

gpu-router sits between the clients and the services and fixes that:

- requests that need the GPU are lined up in a **FIFO queue** instead of running simultaneously;
- before the GPU goes to the other service, the previous one is **unloaded** (softly, through its API), and if it does not give the memory back, its processes are **killed**;
- it watches **system RAM** and keeps the machine from reaching the kernel OOM killer;
- it draws a **status page**: GPU usage, service health, and generation speed in tokens per second.

## Features

- **Request queue** for ComfyUI (`/prompt`) and llama.cpp (any POST that can start a generation). Service paths (`/props`, `/models`, `/tokenize`, `/slots`, and so on) go straight through, bypassing the queue.
- **GPU hand-over:** ComfyUI is freed through `/interrupt` + `/free`, llama through `/models/unload`. If memory is still not released after `release_timeout`, the unit's processes get `SIGKILL`.
- **Per-process VRAM accounting** from the kernel's `fdinfo` (AMD, Intel, no external tools) or via `nvidia-smi`. Service processes are found through their systemd units.
- **Parallel requests to llama.cpp:** the number of slots (`parallel`) is read from your `models.ini`. Details below.
- **Memory protection:** warnings, waiting for RAM to recover before a task, and emergency stop when memory is critically low. While the GPU is idle, a model is not evicted that easily.
- **Queue-aware timeouts:** a stuck request is aborted only if someone is actually waiting behind it.
- **Idle unload** for ComfyUI (configurable).
- **Status page** for a home-server landing page: who holds the GPU, how many requests are running, memory, tokens per second, service availability.
- **Queue view and control:** the page lists every task (running, switching, waiting, queued) with its model, client address, request size and waiting time, and lets you remove a task from the queue or stop a running llama request.

## How it works

```
 Open WebUI, n8n, ...                      browser
        │                                     │
        ▼                                     ▼
  :8080  llama proxy                   :8188  ComfyUI proxy
        └──────────── gpu-router ─────────────┘
          queue · VRAM accounting · unloading · watchdog
        │                                     │
        ▼                                     ▼
  :8180  llama-server (router)         :8288  ComfyUI

  :8190  /api/status  → status page (through Caddy or directly)
```

Clients switch to the proxy ports (`8080` and `8188`); the services themselves move to different ports (`8180` and `8288`).

How a single task is processed:

1. The task joins the queue (`queue.max_size`; waiting is limited by `queue.wait_timeout`).
2. When its turn comes, the proxy prepares the GPU: it waits for ComfyUI to finish its current generation, unloads the competitor's models, checks that memory was really released (taking `residual_mb` into account), and waits for enough free RAM (`gpu.min_available_mb`).
3. The request is proxied to the backend. llama's response is streamed through; for ComfyUI the proxy waits for the generation to finish.
4. Every `gpu.watchdog_interval` seconds a watchdog checks whether both services hold memory at once (for example, someone talked to a backend directly) and evicts the one that should not be there.

## Requirements

- Linux with systemd (service processes are identified by their cgroup).
- Go 1.21+ to build.
- ComfyUI and llama.cpp (`llama-server` in router mode with a `models.ini`), running as systemd units.
- Permission to read `/proc/<pid>/fdinfo` of the services' processes and to signal them: run as root, or as the same user as the services.
- VRAM data source: AMD/Intel work through `fdinfo` (main testing: AMD Radeon 780M APU). There is an `nvidia-smi` mode for NVIDIA, but verify it on your own card.

## Quick start

### 1. Build

```bash
go mod tidy
go build -o gpu-router .
```

### 2. Move the services to other ports

The proxy takes the familiar ports, so the services must listen elsewhere. For example, in their units: ComfyUI on `8288`, llama-server on `8180`. Put these values into `comfyui.port` and `llama.port`.

### 3. Config

```bash
cp config.example.yaml config.yaml
```

Make sure to check:

- `comfyui.unit` and `llama.unit`: the names of your systemd units (`systemctl list-units | grep -i comfy`);
- backend ports and proxy ports;
- `proxy.listen_host`: by default it listens on all interfaces and **the proxy has no authentication of its own**, so block ports `8080`/`8188` from the outside network with a firewall;
- `comfyui.residual_mb` and `llama.residual_mb`: how much memory a service may keep after unloading. Tune them from the `residual N MB` log line.

Every option is described in the comments of `config.example.yaml` (a Russian-commented copy is in `config.example.ru.yaml`).

### 4. Run

```bash
./gpu-router config.yaml
```

For permanent use, take the unit from `deploy/gpu-router.service`:

```bash
sudo install -D gpu-router /opt/gpu-router/gpu-router
sudo install -m 600 config.yaml /opt/gpu-router/config.yaml
sudo cp deploy/gpu-router.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now gpu-router
```

### 5. Point the clients at the proxy

Open WebUI, n8n and everything else should use `:8080` (llama) and `:8188` (ComfyUI), not the services directly. Direct access to the backends bypasses the queue; the watchdog will notice and resolve the conflict, but it is more reliable not to rely on that.

## Parallel requests to llama.cpp

By default llama gets one request at a time. If a model in `models.ini` has `parallel` greater than 1, the proxy lets that many requests run on the already loaded model at once.

```yaml
llama:
  models_ini: "/path/to/models.ini"
```

Rules:

- A request joins the running ones only if it targets the same model (the `model` field in its body) and a slot is free. Otherwise it waits.
- A request for a different model, and any ComfyUI task, waits until all running llama requests finish. Queue order is preserved, so ComfyUI does not starve.
- `parallel` comes from the model's section, or from `[*]` if absent. The keys `parallel`, `np` and `n-parallel` are recognised. Invalid values and `-1` (auto) count as 1.
- The file is read once when the proxy starts. After editing `models.ini`, restart llama.cpp and gpu-router together: llama.cpp itself applies `parallel` only on (re)start.

Keep in mind that without `kv-unified`, `ctx-size` is split between the slots, so each request gets a smaller context. Check `total_slots` and the slot context size in your build's `/props`.

## Context cache on disk

When ComfyUI takes the GPU the model is unloaded and the dialog's KV cache is lost; a long agent context then has to be processed again. With `persist.enabled` the proxy saves the slot to disk before the unload and restores it before the first request of the same dialog.

- **The body field `persist.param` (default `gpu_cache`) switches it on** for a request; in Open WebUI set it in the model's *custom parameters* (value `1`, `true` or anything; `0`, `false`, `off` and empty mean off). The proxy removes the field before the request reaches llama. No field means nothing is saved or restored for that request.
- **The dialog key is the chat id.** Open WebUI sends it in the `X-OpenWebUI-Chat-Id` header when it runs with `ENABLE_FORWARD_USER_INFO_HEADERS=true` (`persist.key_header`, `off` to ignore it). Without that header a non-flag value of the field is the key, so an agent can name its dialogs: `agent-main`, `agent-sub1`. A flag value (`1`, `true`) with no header gives no key and a log line.
- **When it saves:** when the model is unloaded, when another model is requested, and when a request with another key (or without a key) is about to overwrite the slot. Never after idle time. Contexts shorter than `min_tokens` are skipped, and a snapshot is not rewritten if the dialog grew by less than `min_growth_tokens`.
- **When it restores:** before the first request after the model loads or the key changes, and only if the start of the dialog (system prompt without digits + first user message), the model settings (file, `ctx-size`, cache types, `parallel`) and the model file size all match.
- Slots are called **directly on the model's child process** (the router loses the query string of a forwarded POST). Its port and `--slot-save-path` are read from `status.args` in `GET /models`, so the model needs `slot-save-path` in `models.ini` and the proxy must be able to read, write and delete in that directory. Files are `gpuproxy-<model>__<key>.<ns>.bin` plus a `.json`, mode 600, one generation per dialog; the directory is capped by `max_dir_gb`.
- **Limits:** models with `parallel = 1` and a `slot-save-path` only (others are skipped with a log line); `persist.models` is an optional whitelist, empty or `*` means every model that passes those checks; if llama is killed by MemGuard the cache is already gone and cannot be saved; models with `mmproj`/MTP are not verified. The status page shows the key in the queue row, a "Cache on disk" block with the snapshots and the latest events.

## Authentication for llama.cpp (Bearer key)

If `llama-server` runs with `--api-key`, the proxy has to present that key. There are two separate settings:

```yaml
llama:
  api_key: "file:/etc/gpu-router/llama.key"   # the key the proxy uses towards llama-server
proxy:
  llama_require_key: false                    # require a key from the proxy's own clients?
  llama_api_keys: []                          # optional extra keys for clients
```

- **`llama.api_key`** is added to every request the proxy sends to llama-server: its own calls (model list, unload), forwarded client requests, and the reverse proxy for everything else. It is **never sent to ComfyUI** and never written to the log. Use `file:/path` (a file with mode 600, first line is the key), `env:NAME` (an environment variable), or the key itself. If the file or variable cannot be read, the proxy **refuses to start** instead of silently running without a key.
- **`proxy.llama_require_key`** decides whether clients of the proxy must authenticate. While it is `false`, the proxy lets everyone who can reach its port in and adds its own key, so llama-server's protection rests on a firewall alone (the log and the status page point this out). When it is `true`, a client must send `Authorization: Bearer <key>` with `llama.api_key` or one of `proxy.llama_api_keys`; otherwise it gets an OpenAI-style `401` **before the queue**, so an unauthenticated request can never occupy it or make the proxy unload ComfyUI. Comparison is constant-time, and refused attempts are logged at most once per 10 seconds without the key.
- **Separate client keys:** give each client (Open WebUI, an agent, n8n) its own key in `llama_api_keys` and revoke one without touching llama-server. The proxy always forwards its own `llama.api_key` to llama-server, whatever key the client used.
- **What stays public**, as in llama-server itself: `/health`, CORS preflight (`OPTIONS`), and the static files of the web UI (GET requests outside the API paths). Everything else, including `/v1/models`, `/props` and `/slots`, needs the key.
- If llama-server answers `401`, the log says so (once a minute) and the status page shows "llama-server rejects the proxy key", pointing at `llama.api_key`.

Do not put the key into a file you commit. `*.key` and `config.yaml` are in `.gitignore`.

## Memory protection and timeouts

| Option | What it does |
|---|---|
| `gpu.min_available_mb`, `gpu.mem_wait` | Before a task, waits for available RAM to rise above the threshold (up to `mem_wait` seconds), then proceeds at its own risk. The log lists the heaviest processes. |
| `gpu.critical_available_mb` | If available RAM stays below the threshold for two consecutive samples, the proxy stops whoever holds the GPU: softly first, then `SIGKILL` on the unit after ~4 s without improvement. Faster and more targeted than the kernel OOM killer. |
| `gpu.critical_idle_available_mb` | The same, but while there is no task and the queue is empty. The model is not evicted until memory falls below this threshold (default: half of the critical one; `-1` = never evict while idle). |
| `gpu.kill_on_leak` | `false` = only log, never kill. |
| `queue.task_timeout` | Ceiling for one task. Fires only if someone is waiting behind it. |
| `queue.exec_idle_timeout` | No data from the backend for this many seconds: abort the request. Also only if someone is waiting. For long contexts set it generously: processing a 90k-token prompt can stay silent for minutes. |
| `queue.comfy_idle_timeout` | Maximum ComfyUI generation time. |
| `queue.llama_hold` | Keep llama's context cache: after its last request llama holds the GPU this many seconds before handing it to ComfyUI, and its clients' requests may overtake a waiting ComfyUI task. 0 = off. The hold is only applied when llama has **another** client than the one asking for ComfyUI: if an agent requests the generation itself, it waits for the image and sends no llama requests meanwhile, so the GPU is handed over at once (llama's cache is unloaded at the hand-over either way). Clients are told apart by address. |
| `queue.hold_skip_clients` | Addresses/subnets whose ComfyUI requests never wait for the hold (for example an agent host that talks to llama and ComfyUI from different addresses). |
| `queue.comfy_max_wait` | Hard cap on that hold: a ComfyUI task is never delayed by it for longer than this many seconds since it was queued (default 3600; a llama request that is actually running is not interrupted). |
| `gpu.sacrifice` | Process names (prefix match, e.g. `Godot`) that MemGuard stops first when RAM is critically low, before touching llama. Containers, the proxy and the services' own units are never touched. Unsaved work in those programs is lost. |

## Status page

The proxy starts a separate small server (`127.0.0.1:8190` by default) with a single endpoint, `/api/status`, that returns JSON: who holds the GPU, queue length, ComfyUI and llama state, memory, generation speed, service availability. It bypasses the queue and does not write to the log, so polling the page never gets in anyone's way.

`web/index.html` can be served by any web server. A Caddy example is in `deploy/Caddyfile`:

```caddy
home.home {
    handle /api/* {
        reverse_proxy 127.0.0.1:8190
    }
    handle {
        root * /usr/share/caddy   # put web/index.html here
        file_server
    }
}
```

The page polls the status every 2 seconds, loads nothing from external addresses, follows the light/dark theme, and switches between English and Russian (picked from the browser language; the choice is remembered). The service list is set in `dashboard.services` (availability is checked over TCP).

Tokens per second are computed by peeking at llama's response as it passes through (without modifying it): a live rate over a sliding window, and a final figure from the `timings` field of the last chunk. If a client asks for a compressed response, no numbers appear, but proxying is unaffected.

### Why a task waits, memory, and the cache weight

- **Reason for waiting.** A waiting row says why: `llama is keeping the GPU to preserve its context cache` (with the time left until `queue.comfy_max_wait`), `waiting for a free slot of the model`, `waiting for running llama requests to finish`, or `low free RAM`. The llama card also shows how long llama will still hold the GPU for its cache (`queue.llama_hold`).
- **Memory.** Under the memory meters the page draws the free-RAM trend for the last 15 minutes and lists the heaviest processes (marking containers and showing the systemd unit), and each service card shows the RAM its unit's processes hold. Sampling is one pass over `/proc` every 5 seconds.
- **Context in llama's cache.** The llama card lists, per client, how many tokens of context llama holds after its latest request (for example `open-webui  57,200 tokens ≈ 1.1 GiB`). The token count is exact and free: llama-server reports `cache_n + prompt_n + predicted_n` in the `timings` of every response, and the proxy only reads it. The weight is `tokens × KB per token + a fixed part per conversation`, and the proxy cannot measure those itself, so set them in `llama.kv_kb_per_token` and `llama.kv_fixed_mb` (`"*"` for all models, or per model name). The fixed part is the recurrent state of hybrid models (Qwen3.5 and similar) or the sliding-window cache of Gemma. **`tools/kvcalc.py` computes both for every model in your `models.ini`** by reading only the GGUF headers (nothing is loaded, llama-server keeps running): `python3 tools/kvcalc.py --models-ini /path/to/models.ini` prints a table and a ready-to-paste YAML block. It takes the cache types (`cache-type-k/v`) from the same file. Without these settings only tokens are shown. **The formulas underestimate hybrid models:** on Estragon-9B (Qwen3.5-style) the formula gave 17 KB/token and 50 MB, while two real slot saves gave 26.2 KB/token and 247 MB. For models you intend to save, calibrate from real saves instead: `python3 tools/kvcalc.py --fit TOKENS1:BYTES1 TOKENS2:BYTES2 --name MODEL` (`n_saved` and `n_written` come from llama-server's answer to `action=save`, taken at two different context lengths). Entries are per model and client rather than per slot, and they are dropped when the model is unloaded.

### Queue view and removing tasks

The "Queue" block of the status page shows what is going on right now: running requests, a service switch in progress, requests waiting for a free slot, and requests queued behind them. Each row shows the service and model, the client address (taken from `X-Forwarded-For` behind Caddy), the request size (a huge one is usually an agent with a long context) and the waiting time.

- **Remove** takes a waiting or queued task out of the queue. Its client gets `503 request removed from the queue by the administrator` instead of hanging.
- **Stop** (with a confirmation) aborts a running llama request; the generation is cancelled on the backend side.
- **Stop on a running ComfyUI generation** (with a confirmation) asks ComfyUI to interrupt it (`/interrupt` with the `prompt_id`, and removes the prompt from ComfyUI's own queue too) and releases the proxy's slot as soon as ComfyUI is idle, **without unloading its models**, which the next task can reuse. If ComfyUI does not become idle within 30 seconds, the proxy falls back to its usual forced interruption. If ComfyUI does not answer, the page reports an error. A ComfyUI prompt removed from the queue before it started simply never runs: ComfyUI's own page keeps showing it as pending.

**Where a request came from.** Besides the IP address, a row can show a name you give it (`dashboard.clients`: exact addresses or subnets, e.g. `172.17.0.0/16: Docker`), otherwise the host name from reverse DNS (looked up in the background and cached; `resolve_hostnames: false` turns it off), for Docker clients, the container name taken from Docker itself (`dashboard.docker_socket`, read-only, refreshed automatically, so it survives containers being recreated with new addresses; the service user needs access to the socket: run as root or add it to the `docker` group), the application guessed from the `User-Agent` (browser, aiohttp, curl, ...; hover the line to see the full string), and the endpoint if it is not the usual chat one.

**Live text.** With `dashboard.show_text: true` a running llama request also shows the last `text_chars` characters (240 by default) it has generated, updated with every poll; "thinking" output of reasoning models is marked in italics. It is **off by default**: the page has no authentication, so anyone who can open it would see the text of your conversations. The cost is small: the proxy already scans the response stream, and extracting the text adds about 3 µs per streamed chunk (measured with `go test -bench Feed`), against tens of milliseconds between tokens; memory is a few hundred bytes per running request. Nothing is parsed or stored while the option is off. Only streamed responses are shown.

Removal is a `POST /api/queue/cancel` with `{"id": "..."}`, and it requires the headers `Content-Type: application/json` and `X-GPU-Router: 1`, so a page on another site cannot trigger it from your browser. There is still **no authentication**: anyone who can reach the status page over the network can remove tasks. Set `dashboard.allow_cancel: false` to make the page read-only.

## Endpoints

| Address | Purpose |
|---|---|
| `:8188`, `:8080` `/status` | Debug status of the proxy. |
| `127.0.0.1:8190` `/api/status` | JSON for the status page, including the task list. |
| `127.0.0.1:8190` `/api/queue/cancel` | `POST {"id": "..."}`: remove a task from the queue (see above). |

## Logs

Log lines carry tags: `[Start]`/`[Done]` (task started/finished), `[Queue]`, `[Release]`/`[Unload]` (unloading), `[Evict]` (forced eviction), `[MemGuard]`/`[Mem]` (memory), `[Worker]` (timeouts), `[Parallel]` (slots). If something unloaded your model, start with:

```bash
journalctl -u gpu-router | grep -E "MemGuard|Evict|Release|Unload|Worker"
```

`logging.verbose`, `logging.requests` and `logging.mem_trace` control the verbosity.

## Limitations

- No authentication: protect the ports with a firewall.
- Must run on the same machine as the services (it needs `/proc` and systemd).
- Direct access to the backends bypasses the queue.
- Only requests to the same llama model run in parallel.
- Per-process memory as reported by the kernel includes both VRAM and GTT (shared memory).
- Log messages are in Russian for now (the status page is bilingual).

## Development

```bash
go test -race ./...
```

The tests cover `models.ini` parsing, the admission logic for parallel requests (joining, waiting for a slot, another model, ComfyUI, client disconnect), stream parsing for the token counter, and the queue-dependent timeouts. They need neither a GPU nor running services.

## License

Add a `LICENSE` file of your choice.
