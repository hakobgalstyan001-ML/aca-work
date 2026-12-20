# Content Moderation Service (LoRA + vLLM Gateway)

Local end-to-end moderation service built on the [Jigsaw – Agile Community Rules Classification](https://www.kaggle.com/competitions/jigsaw-agile-community-rules) task (`advertising` and `legal` rules). A LoRA adapter fine-tuned on `Qwen/Qwen3-0.6B` is served by `vLLM`, fronted by a Dockerized HTTP gateway with threshold policy and fail-closed error handling.

```text
client -> gateway (Docker, 127.0.0.1:PORT) -> vLLM (172.17.0.1:8001) -> Qwen3-0.6B + LoRA
          approve / review / remove
```

> Training data and course materials are intentionally excluded from this repository. Local gateway code and Docker setup live in [`deploy/`](deploy/).

## Fine-Tuning Setup

- **Base model:** `Qwen/Qwen3-0.6B` (rev `c1899de289a04d12100db370d81485cdf75e47ca`)
- **Method:** LoRA via `peft 0.20.0` (`r=8`, `alpha=32`, `dropout=0.05` on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`)
- **Hardware:** Local `NVIDIA GeForce RTX 4060`
- **Zero-shot baseline (`401` comments, `14.4s`):** `AUC 0.4878` (`advertising: 0.4614`, `legal: 0.5141`)
- **Served adapter (`lr0.0002-ep2-all`, `1,628` comments, `2` epochs, `596s`):** `AUC 0.889` (`advertising: 0.9371`, `legal: 0.8409`)

## Ablation Experiments (`train_clean2`, `2` epochs)

| Model | Data Scope | Comments | LR | Train Time | Mean AUC | Advertising | Legal |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-0.6B` | Both rules | `1,627` | `2e-4` | `1,128s` | **`0.8786`** | `0.9286` | `0.8286` |
| `Qwen3-1.7B` | Both rules | `1,627` | `1e-4` | `1,309s` | `0.8440` | `0.9078` | `0.7802` |
| `Qwen3-1.7B` | `legal` only | `811` | `1e-4` | `526s` | `0.7106` | `0.6389` | `0.7822` |
| `Qwen3-1.7B` | `advertising` only | `816` | `1e-4` | `527s` | `0.7083` | `0.9034` | `0.5133` |
| `Qwen3-0.6B` | `advertising` only | `816` | `1e-4` | `560s` | `0.7063` | `0.9097` | `0.5029` |
| `Qwen3-0.6B` | `legal` only | `811` | `1e-4` | `559s` | `0.6079` | `0.5158` | `0.6999` |

*Takeaway:* Joint multi-task training substantially outperformed single-rule training for both model sizes. `Qwen3-0.6B` beat `1.7B` here, though the learning rates differed (`2e-4` vs `1e-4`), so that comparison is not strictly controlled.

## Serving, Policy & Reliability

- **Decision policy:** `p_yes < 0.30` → `approve`, `p_yes >= 0.80` → `remove`, otherwise `review`. `p_yes` is an uncalibrated score used only to demonstrate routing logic.
- **Load test (`vLLM` local):** `200 / 200` succeeded (`0` errors) at `concurrency=4` in `6.632s` (**`30.16 req/s`**, `p50: 127.0 ms`, `p95: 154.6 ms`). *Caveat: warm repeated advertising prompt with varied suffix; prefix caching may apply.*
- **Failure handling (fail-closed — never silent approve):**
  - Model unavailable → `503` (verified, `0.032s`)
  - Model timeout → `504` (verified, `2.03s`)
  - Malformed model reply → `502` (verified, `0.033s`)
  - Service restart & recovery verified.

## Quick Start

See [`deploy/README.md`](deploy/README.md) for the exact `vLLM` launch command, `.env` variables, and `docker compose up --build -d` setup.
