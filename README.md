# Chat rate limiter

A standalone Python prototype that gives users a fair share of model capacity and protects a shared provider from repeated or failing requests. The server binds to loopback and uses a deterministic simulator by default. It needs no third-party Python packages or provider account.

## Run the demo

With Python 3.10 or later, run `python app.py`. The server prints separate bearer keys for Alice and Bob. In a second PowerShell window, use Alice's printed key.

```powershell
$aliceKey = Read-Host 'Paste the Alice bearer key'
$endpoint = 'http://127.0.0.1:8000/chat'
$headers = @{ Authorization = "Bearer $aliceKey" }
$body = @{ request_id = 'demo-1'; prompt = 'Hello' } | ConvertTo-Json
Invoke-RestMethod -Uri $endpoint -Method Post -Headers $headers -ContentType 'application/json' -Body $body
```

The first request returns `Echo: Hello`. Repeat the same request ID and exact prompt as Alice within 60 seconds to receive the saved response without another model call. The same ID with a different prompt returns `409 duplicate_request`. Use a fresh ID for each deliberate submission. Use Bob's key to try a separate user allowance.

For the failure demo, submit `simulate:throttle` with a fresh ID. The simulator asks for a one-second pause. The API returns `503` with `Retry-After`; another request submitted during that pause makes no provider call. Submit `simulate:timeout` or `simulate:error` to exercise the failure threshold. Use `simulate:slow` to create overlapping requests.

## Run the two-user load demo

Run `python -B load_demo.py`. It starts its own loopback server, sends a burst from Alice, and reports Bob's success rate and latency, requests that never reached the simulated provider, and recovery during a separate cooldown scenario.

## Try a local Ollama model

With Ollama running and `llama3.2:3b` already installed, start `python app.py --ollama-model llama3.2:3b`. Use the same PowerShell request with the newly printed bearer key. The adapter sends requests to Ollama on `127.0.0.1:11434` and uses a 60-second budget to allow for model loading. The simulator commands above apply to the default mode.

## How it works

- `app.py` authenticates `POST /chat` with a bearer key, validates the request ID and prompt, and checks replay and capacity before calling the model. `provider.py` simulates echo, slow responses, throttles, and failures. `ollama_provider.py` is the optional local model adapter.
- Each user gets 30 admitted requests per minute with a burst capacity of five and one active generation. The server allows two active generations overall.
- One lock covers admission, quota debit, concurrency, duplicate detection, and cooldown state updates. Duplicate IDs are scoped to each user and retained for 60 seconds after a started call ends. Successful responses up to 64 KiB of encoded JSON can be replayed within that window. In-flight, failed, cancelled, and larger responses retain duplicate protection. When history is full, the server rejects new IDs until space is available.
- Explicit throttling pauses shared provider calls immediately. Two consecutive completed timeouts or errors also start a cooldown. The API makes no automatic retries. A disconnect cancels simulator work cooperatively, releases the slot, and leaves provider failure accounting unchanged.

## Verify

Run `python -B -m unittest -v` from this folder. The suite exercises real loopback HTTP with deterministic provider behavior. It covers user fairness, duplicate races, shared capacity, cooldown and recovery, disconnect cleanup, input validation, and reset on restart.

## Results

| Check | Observed result |
| --- | --- |
| Automated suite | 17 tests passed, including slow upstream headers and bodies and preserving throttle information when a caller disconnects. |
| Two-user simulator demo | Bob succeeded on all 4 probes during Alice's flood. The provider received 9 of 61 submissions. Bob's median probe latency was 3.4 ms. |
| Simulator cooldown | Bob's first successful probe came 0.253 s after consecutive provider failures and 1.006 s after an explicit throttle. |
| Live local Ollama smoke test | `llama3.2:3b` returned `READY`. In the final warm run, generation took 199 ms and replay took 16 ms. A changed prompt using the same ID returned `409`. |

Timings are observations from local runs. The live test verified generation and replay. Throttling and deadline behavior were verified with local test fixtures.

## Prototype boundaries

Counters and recent request IDs reset when the process restarts. Chat responses are non-streaming. The socket treats a TCP write half-close as a disconnect, so demo clients should keep both directions open while awaiting a response. An Ollama request may stay active after a client disconnects while the adapter waits for upstream I/O to finish or time out. Hosted-provider quotas, token budgets, and multi-process enforcement are outside this prototype.
