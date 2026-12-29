# Deployment status — 2026-12-14

## SGLang 1.0.0 and DeepSeek-V4.1-Flash-1214 on c02

The service now runs deepseek-ai/DeepSeek-V4.1-Flash-1214 (revision
1589ebaad349c28fa53ee02584ff0b48c1728522), served as `deepseek-v4.1-flash-1214`, on
SGLang 1.0.0. All 85 checkpoint files (510,311,320,090 bytes) were hash-verified
against the Hugging Face LFS/git hashes before first use. The config, tokenizer
and tensor layout are unchanged from 1017, so serving.json only changed the model
path and name. The 1214 DSpark draft head is bundled and loaded.

Stack: SGLang 1.0.0, PyTorch 2.14.1, FlashInfer 0.7.4 / cu130, sglang-kernel
0.4.11, sgl-deep-gemm 0.2.9, deepseek-recipe 0.2.0, transformers 5.19.0, NVIDIA
driver 580.173.10. The pip CUDA wheels are pinned to exact 13.0 versions because a
newer nvvm/crt breaks DeepGEMM's ptxas JIT. SGLang 1.0 JIT links against
`$CUDA_HOME/lib64`, so `CUDA_HOME` points at the CUDA 13.0.3 toolkit in
/scratch_local/user_data/yiming/cuda-13.0. Its component versions match the venv
wheels exactly, and the wheels stay first on LD_LIBRARY_PATH at runtime.

Custom components carried over unchanged: thinking-budget enforcement (1.0.0
still does not enforce `budget_tokens` natively), PDF/text documents, and Exa
search. Offline: 23 document tests, 14 search tests, the native validator
regression and 8 MTI tests passed. Live on the final configuration: 8 standard,
9 reasoning, 9 budget, 2 search and 6 document checks passed. A live probe of
4-way parallel tool calls passed for Anthropic and OpenAI, JSON and streamed,
with no DSML leakage, and effort low/medium/high requests passed. DSpark accept
length was 4.0–5.45 (block 5). Cold first start took about 15 minutes (FlashInfer
autotune and graph capture); warm restarts take about 2 minutes.

Removed: Heretic weights and overlay patch, the 1017 checkpoint, the SGLang
0.5.23 environment, and the ~/cuda-13.3 toolkit. The Heretic code remains but
only supports 1017; keep `checkpoint_patch` unset. Pre-upgrade package freezes
and logs are in `.runs/sglang-upgrade/`. Evidence:
`audit/validation-20261214-143904/`, `audit/reasoning-check-20261214-143910/`,
`audit/thinking-budget-20261214-143923/`,
`audit/search-validation-20261214-143951/`, `audit/documents-20261214-144000/`.

Sections below are historical and describe the 1017 / SGLang 0.5.23 deployment.

## PDF document input on c02

`documents.py` adds Anthropic document support before native request validation.
Both user attachments and documents inside `tool_result.content` expand into
page-aligned extracted text and rendered images. The installed SGLang validator
and multimodal converter then receive their existing text/image block types.
No installed SGLang source files are edited. Ordinary form fields are included
in rendering; scanned pages retain their image even when text extraction is empty.

Base64 PDF, PDF URLs, and UTF-8/plain text sources are supported. Files API IDs
and native citation events are explicitly unsupported. Rendering uses CPU
PDFium 5.15.2 at 144 DPI with bounded page size, a bounded ten-minute memory
cache, and serialized native access off the API event loop. Full local limits
and installation commands are in README.md.

`enable_documents=true` is the only added serving setting. Heretic's 38-tensor
overlay, DSpark block 5, vision, thinking defaults/budgets, endpoint, bearer
credential and the FRPC/GOST route to server port 8312 are retained. Exa query
extraction runs before expansion so document text does not become search input.

Validation: 23 document adapter tests, 14 existing search tests, one native
SGLang validator/converter regression (both attachment placements), and eight
existing checkpoint/swap tests passed. An initial live check passed all six
API cases, and Claude Code Read correctly read the text code, image-only code,
and chart. Final checks after the middleware-order restart passed: all six
PDF API cases, Claude Code Read (including its nested base64 PDF document),
and all eight standard text/vision/tool/SSE checks. The final service is healthy
with PID 2449408. Evidence: `audit/documents-20261112-083619/` and
`audit/validation-20261112-083623/`; configuration/overlay comparison is saved
in `.runs/documents/final.json`.

SGLang's `/v1/messages/count_tokens` accepts normalized document requests but
retains the native estimate, which undercounts vision tokens. Generation
`usage.input_tokens` includes the actual image expansion. This is not full
Anthropic token-counting or citation parity.

## MTI experiment on c02

The experimental `mti.py` adapter ports the entropy-gated guidance in
[MTI](https://arxiv.org/abs/2510.13940v4) to this DeepSeek V4.1/SGLang cache
layout. It reuses prefix KV for a temporary `OUTPUT ERROR` continuation and
restores pending compressor and Engram state before normal generation resumes.
This prototype requires ordinary decoding and synchronous scheduling; DSpark
integration remains further work. Native package files are unchanged.

The requested Maxwell command was run with unchanged agent settings and tasks:
`python -m bench run -c maxwell -a claude-ds -j 5`.

| Configuration | Correct | Wall time | Sum of task durations |
| --- | ---: | ---: | ---: |
| Production DSpark | 5/5 | 23.8 min | 54.5 min |
| Ordinary control | 4/5 | 60.0 min | 165.9 min |
| MTI, entropy 1.5 / guidance 1.5 | 5/5 | 54.0 min | 179.9 min |

MTI solved the ordinary control's timed-out case and used 47.0% fewer reported
output tokens, including thinking and visible output. Its wall time improved
10.0% against ordinary decoding, while summed task durations increased 8.4%.
Production DSpark remains the preferred configuration on correctness and time.
This is one exploratory trial per arm on five tasks, with sampling and native
sparse top-k tie variability; the results do not establish a general accuracy gain.

All eight unit tests and thirteen live validation checks passed, including
temporary-branch comparisons through 8K-token prefixes and concurrent requests.
Synthetic long-prefix checks use a stable sparse top-k tie rule; this helper is
removed before the measured benchmark, which retains native kernels.
See [MTI_EXPERIMENT.md](MTI_EXPERIMENT.md) for per-case results, implementation
limits, pinned author code, source hashes, and retained artifacts.

The exact saved production configuration has been restored. DSpark block size 5
and overlap scheduling are active; MTI is disabled and its environment hook is
absent. OpenAI and Anthropic text smoke checks passed after readiness. The API
credential matches the baseline credential. The existing FRPC process and
server-local port 8312 mapping to c02:18000 are unchanged.

## Exa web search

On 2026-11-01 the user requested adding Exa and restarting the service.
The provided Exa credential is in .secrets/exa-api-key, mode 0600, and is not
part of Git or normal runtime sync. A direct Exa Auto request succeeded with
three results and highlights; provider-reported cost was $0.007.

web_search.py adds basic Anthropic /v1/messages search compatibility using
SGLang's installed ExaClient, with five results, domain filters, a ten-minute
bounded cache, and coalescing for concurrent duplicate searches. It supplies
search evidence to the model rather than implementing Anthropic server-tool
events or dynamic filtering. Ordinary client tools and images are preserved;
requests without server search tools pass through unchanged. Provider failure
returns an explicit 502. The key and query text are not logged by this adapter.

enable_web_search=true is set in serving.json; ds41ctl loads EXA_API_KEY and
registers the adapter only in the API process, without editing package files.
Both API and Exa credentials are redacted from controller output. Existing
API URLs, authentication, and forwarding remain in use.

Validation before restart: all 14 no-network adapter tests passed, Python
compilation and git diff --check passed, and middleware registration succeeded
inside the deployment's CUDA/SGLang environment. Restart was launched; live
search and normal API regression checks are pending readiness.

## c02 migration

The checkpoint and SGLang environment have been migrated from c04 to c02
(10.78.202.30). All 83 checkpoint files (510,311,045,295 bytes) were hash-verified
on c02 at 18:32 PDT on 2026-10-31. The engine became ready at 18:45:40 PDT.
Live checks confirmed four GB200 GPUs with Recovery Action None, API
health, bearer authentication, and OpenAI/Anthropic text inference. The API key
matches c04. c02 uses uv-managed Python 3.11.15 and GCC/G++ 13.
Full c02 vision, reasoning, and explicit-budget validation remains pending.
The older c04 measurements below are historical, not c02 validation results.
No c13 changes were made.

## Running service (as of 2026-10-31; superseded by the 1214 upgrade above)

- c04 (10.78.202.32), four NVIDIA GB200 GPUs; no c13 changes in this deployment.
- Model: deepseek-ai/DeepSeek-V4.1-Flash-1017, revision 1bae0e1088993b9b82de08f59de5be5a34e42170.
- Native checkpoint weights and quantization; no additional weight re-quantization.
- SGLang 0.5.23, PyTorch 2.14.1, FlashInfer 0.7.2 / cu130, NVIDIA driver 580.167.08.
- TP4 / EP4, native dsv4 attention and flashinfer_mxfp4 MoE backend.
- Vision enabled; native OpenAI and Anthropic APIs; automatic reasoning/tool parsers.
- DSpark speculative decoding enabled, block size 5.
- Reasoning defaults updated to thinking ON / max (100); explicit request overrides remain supported. This is separate from speculative decoding.
- FP8 E4M3 KV cache, 1,048,576-token context, bounded decoder SWA replay.
- Selected prefill chunk: 16,384. Static memory fraction: 0.80. Max running requests: 16. Decode graph max batch: 32.
- Scratch-local CUDA/JIT caches; service managed by ds41ctl and tmux.

## Thinking configuration update

The Anthropic endpoint previously treated output_config.effort="max" without an
explicit thinking toggle as non-thinking. Controlled non-streaming and streaming
requests reproduced zero reasoning in that case. Explicit thinking.type="adaptive"
with max produced reasoning blocks. The launcher now supplies native defaults
{"thinking": true, "reasoning_effort": "max"}; live verification passed nine reasoning checks. Returned prompt IDs decode to
Reasoning Effort: 100 and an open thinking header; explicit low decodes to 50.
Explicit off still produces no reasoning. Vision and tool round trips also work
with the new default, including streamed thinking. See
audit/reasoning-check-20261031-154801/ for detailed evidence and the noted
random-image probe limitation.
Claude Code files are unchanged.

## Measured selection

16K is the best of the three tested prefill settings for this long-context workload.
This is a measured choice, not a claim of a globally optimal parameter combination.
Other parameters were fixed across the comparison; DSpark block size was not swept.

Cold first-token latency, seconds (mean of two runs; median across requests within each run):

| Input tokens | Concurrency | 4K chunk | 8K chunk | 16K chunk |
| ---: | ---: | ---: | ---: | ---: |
| 131,072 | 1 | 3.232 | 1.615 | 1.022 |
| 131,072 | 2 | 4.864 | 2.447 | 1.537 |
| 480,000 | 1 | 12.367 | 6.037 | 4.088 |
| 480,000 | 2 | 18.324 | 9.192 | 6.217 |

At 480K tokens, one-user cold TTFT improved from 12.367s to 4.088s.
The selected profile averaged about 0.127s first-token latency and 1.88ms per
output token for a warm repeated 480K prompt with one user. Warm decode results
are broadly similar across profiles and noisy at this sample size; the clear
advantage of 16K is long-prompt prefill latency.

Benchmark conditions: non-thinking pre-tokenized synthetic input IDs through /v1/completions,
256 output tokens, temperature 0, one synchronized wave per point, cold-prefix
and repeated-prefix passes. Input IDs exclude text-tokenization time, so real
chat/coding and vision latency can differ. A warm pass is an attempted prefix
reuse, not a guarantee that every prefix remains cached. No SLA or sustained-load
claim is made from these short runs.

## Acceptance checks

- All 72 tuning requests passed across 48 points (three profiles, two repeats).
- All 114 final acceptance requests passed across 14 points.
- 1,000,000 input tokens tested at concurrency 1 only: cold TTFT 10.212s; repeated-prefix TTFT 0.166s.
- 100K and 200K tokens/request passed at concurrency 4, 8, and 16, cold and repeated-prefix.
- At 16 × 200K, cold median TTFT was 13.296s; the whole wave finished in 26.057s.
- 16 is the configured and tested cap, not a proven hardware maximum; 16 × 500K/1M was not tested.
- All eight text, vision, tool-call/result, and streaming Anthropic validation checks passed.
- Vision validation uses an image-only random code, preventing a text-only answer from passing.
- Final API auth checks: anonymous /v1/models returns 401; authenticated request returns 200.
- All four c04 GPUs report Recovery Action None after the stress test.

A non-fatal upstream metadata-glue graph capture warning falls back to eager
metadata preparation on each rank. Target-verification and draft CUDA graphs
remain enabled; all reported requests succeeded. No engine package source was
patched. The controller redacts credentials and preserves structured access logs.

## Server-local tunnel

- FRPC 0.71.1 runs on c02 through GOST 3.3.0 at 127.0.0.1:18080, with transport TLS enabled.
- Server: ssh.linsyking.com:17000; server port 8312 forwards directly to c02 10.78.202.30:18000.
- The tracked old c04 FRPC process was stopped to release port 8312. c04 is not an intermediate hop.
- c02 FRPC login and proxy registration succeeded at 18:55:47 PDT on 2026-10-31.
- Server-local OpenAI base URL: http://127.0.0.1:8312/v1; Anthropic base URL: http://127.0.0.1:8312.
- API key: unchanged, in .secrets/api-key. Use Authorization: Bearer <key>.
- FRP credentials are preserved in .secrets/frpc.toml; the route now targets c02.
- FRPC was verified against the official release SHA-256 checksum; installation evidence is in .runs/frpc-install/install.json.
- Use ./ds41ctl tunnel-start, tunnel-status, and tunnel-stop. Startup after a machine reboot is manual.
- Server-local access is the intended scope; no firewall rules were changed.

## Files and evidence

- Production entrypoints: ds41ctl and sglang_load.py; tunables in serving.json.
- audit/deployment-validation.json: live settings, versions, authentication and GPU checks.
- audit/validation-20261031-150510/: eight native API/vision/streaming checks.
- audit/performance/: request-level timings, summaries, and comparison.json.
- audit/performance/benchmark-source.tar.gz: reproducible benchmark source/configs, checksum manifest alongside.
- Obsolete comparison/download/engine scripts and old results remain only in verified audit archives.
- Model weights, installed environments, and useful caches were preserved.

See README.md for operation and client instructions.
