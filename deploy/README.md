# Moderation gateway (local setup)

Gateway in Docker, model served by vLLM on the same machine (RTX 4060).

```text
client -> gateway (127.0.0.1:PORT) -> vLLM (172.17.0.1:8001) -> Qwen3 + LoRA adapter
          approve / review / remove
```

## Run

1. Start vLLM (adapter in `~/s5/adapter`, API key in `~/s5/model.env`):

```bash
source ~/s5/vllm-venv/bin/activate
set -a; source ~/s5/model.env; set +a
vllm serve Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --host 0.0.0.0 --port 8001 --served-model-name base \
  --enable-lora --lora-modules moderator=$HOME/s5/adapter --max-lora-rank 8 \
  --dtype half --max-model-len 4096 --gpu-memory-utilization 0.6 --max-num-seqs 16 \
  --enforce-eager --generation-config vllm --logprobs-mode processed_logprobs --max-logprobs 2
```

2. Create `.env` from `.env.example` (never commit it): `PORT`, `MODEL_URL=http://172.17.0.1:8001/v1`, `MODEL_KEY`, `GATEWAY_KEY`, thresholds.

3. Start the gateway:

```bash
docker compose up --build -d
docker compose ps
```

## Policy

Below `APPROVE_BELOW` (0.30): approve. At or above `REMOVE_AT` (0.80): remove. Otherwise: review.
`p_yes` is not a calibrated probability of a violation; the thresholds only demonstrate a policy.

## Failures

Model down: 503. Model too slow: 504. Malformed model reply: 502. Never a silent approve.
