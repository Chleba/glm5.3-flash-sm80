#!/usr/bin/env python3
"""Matched OpenAI-compatible prefill & decode benchmark across short and large (1K-16K) contexts.
Never prints or logs API keys or full prompt bodies; stores only aggregate timings, token counts, and recall checks.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import time
import urllib.request
import urllib.error


FILLER_PARAGRAPHS = [
    (
        "Modern datacenter accelerators achieve high matrix multiplication throughput by organizing "
        "streaming multiprocessors into warp schedulers that feed dedicated tensor core pipelines. "
        "Memory bandwidth from high-bandwidth memory stacks often bounds small-batch autoregressive "
        "decoding, whereas large-batch prefill transitions into a compute-bound regime where arithmetic "
        "intensity exceeds the hardware ridge point."
    ),
    (
        "In sparse mixture-of-experts architectures, a learned gating network scores every routed expert "
        "for each token and activates only a compact top-k subset alongside one or more always-on shared "
        "experts. Weight-only integer quantization reduces HBM traffic proportionally while preserving "
        "activation dynamic range in bfloat16 or float16."
    ),
    (
        "Hybrid attention models pair linear recurrent state-space or delta-rule layers with periodic "
        "multi-head latent attention blocks. The recurrent layers maintain fixed-size per-head state "
        "matrices in constant memory, while sparse latent attention compresses keys and values into a "
        "low-rank subspace and selects top-k pooled pages during long-context retrieval."
    ),
    (
        "Speculative decoding accelerates latency-sensitive single-user generation by proposing a short "
        "block of draft tokens with a lightweight auxiliary network and verifying all candidate positions "
        "in parallel through the target model. Greedy verification is mathematically lossless when the "
        "target logits match the single-token baseline."
    ),
]


def build_long_context_prompt(target_tokens: int, needle_code: str, needle_pos_frac: float = 0.55) -> str:
    # ~76.5 tokens per filler entry with GLM-5 tokenizer -> target_tokens / 77 lands right on target!
    n_paras = max(4, int(target_tokens / 77))
    needle_idx = max(1, min(n_paras - 2, int(n_paras * needle_pos_frac)))
    parts = [
        "Below is a long technical telemetry archive divided into numbered log entries. "
        "Read the entire archive carefully, locate the exact CALIBRATION_TOKEN entry, and follow the final instruction.\n\n"
    ]
    for i in range(n_paras):
        p = FILLER_PARAGRAPHS[i % len(FILLER_PARAGRAPHS)]
        parts.append(f"[Entry {i:05d} | Node-{(i * 7) % 16:02d} | Epoch {1000 + i}] {p}\n")
        if i == needle_idx:
            parts.append(
                f"[Entry {i:05d}-SPECIAL] CALIBRATION_TOKEN={needle_code} "
                f"(verified checksum ok; authoritative value for final report).\n"
            )
    parts.append(
        "\nTask: First state the exact CALIBRATION_TOKEN value from the archive above, "
        "then write a concise 4-point technical summary of the recurring architectural themes "
        "described in the entries (HBM bandwidth, MoE routing, hybrid KDA/MLA attention, and speculative decoding)."
    )
    return "".join(parts)


def build_suite():
    return [
        {
            "id": "short_prose_400",
            "category": "short_decode",
            "target_ctx": "~64",
            "max_tokens": 400,
            "needle": None,
            "prompt": (
                "Explain in clear technical detail how NVIDIA Ampere SM80 tensor cores execute "
                "BF16 and weight-only INT4 matrix multiplication, covering warp scheduling, "
                "shared memory bank conflicts, and HBM2e bandwidth limits."
            ),
        },
        {
            "id": "short_code_400",
            "category": "short_decode",
            "target_ctx": "~64",
            "max_tokens": 400,
            "needle": None,
            "prompt": (
                "Write a complete, clean Rust implementation of a bounded lock-free SPSC ring buffer "
                "using std::sync::atomic with try_push, try_pop, len, and unit tests. Output code directly."
            ),
        },
        {
            "id": "short_structured_400",
            "category": "short_decode",
            "target_ctx": "~64",
            "max_tokens": 400,
            "needle": None,
            "prompt": (
                "Output ONLY a valid JSON array of 20 European countries, each object with keys: "
                "\"name\", \"capital\", \"currency\", \"iso2\", \"population_millions\"."
            ),
        },
        {
            "id": "ctx_16k",
            "category": "long_context",
            "target_ctx": "16K",
            "max_tokens": 256,
            "needle": "SM80-ALPHA-16384-Z9",
            "prompt": build_long_context_prompt(16384, "SM80-ALPHA-16384-Z9", 0.55),
        },
        {
            "id": "ctx_64k",
            "category": "long_context",
            "target_ctx": "64K",
            "max_tokens": 256,
            "needle": "SM80-BETA-65536-Q7",
            "prompt": build_long_context_prompt(65536, "SM80-BETA-65536-Q7", 0.55),
        },
        {
            "id": "ctx_128k",
            "category": "long_context",
            "target_ctx": "128K",
            "max_tokens": 256,
            "needle": "SM80-GAMMA-131072-K3",
            "prompt": build_long_context_prompt(131072, "SM80-GAMMA-131072-K3", 0.55),
        },
    ]


def run_streaming_request(base_url: str, model: str, api_key: str, prompt: str, max_tokens: int):
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")

    t_start = time.perf_counter()
    t_first_tok = None
    content_parts = []
    reasoning_parts = []
    usage = None
    chunks_seen = 0

    with urllib.request.urlopen(req, timeout=1200) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                ct = delta.get("content") or ""
                if (rc or ct) and t_first_tok is None:
                    t_first_tok = time.perf_counter()
                if rc:
                    reasoning_parts.append(rc)
                    chunks_seen += 1
                if ct:
                    content_parts.append(ct)
                    chunks_seen += 1

    t_end = time.perf_counter()
    total_s = t_end - t_start
    ttft_s = (t_first_tok - t_start) if t_first_tok is not None else total_s
    decode_s = max(total_s - ttft_s, 1e-6)

    prompt_tokens = int(usage["prompt_tokens"]) if usage and "prompt_tokens" in usage else 0
    completion_tokens = int(usage["completion_tokens"]) if usage and "completion_tokens" in usage else chunks_seen

    prefill_tps = (prompt_tokens / ttft_s) if (prompt_tokens > 0 and ttft_s > 0) else 0.0
    decode_tps = (max(completion_tokens - 1, 0) / decode_s) if completion_tokens > 1 else 0.0
    full_text = "".join(reasoning_parts) + "\n" + "".join(content_parts)

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_ms": ttft_s * 1000.0,
        "decode_ms": decode_s * 1000.0,
        "total_ms": total_s * 1000.0,
        "prefill_tok_per_s": prefill_tps,
        "decode_tok_per_s": decode_tps,
        "full_text": full_text,
        "content_len_chars": len("".join(content_parts)),
        "reasoning_len_chars": len("".join(reasoning_parts)),
    }


def run_concurrency_case(base_url: str, model: str, api_key: str, concurrency: int, max_tokens: int):
    prompts = [
        (
            "Output ONLY a valid JSON array of 16 world capitals with keys: "
            "\"city\", \"country\", \"continent\", \"population_millions\"."
        ),
        (
            "Write a clean Rust implementation of a min-heap priority queue with push, pop, peek, and tests. "
            "Output code directly."
        ),
        (
            "Explain how CUDA warps, shared memory banks, and tensor cores interact on Ampere SM80 GPUs."
        ),
        (
            "Output ONLY a valid JSON array of 16 programming languages with keys: "
            "\"name\", \"year\", \"typing\", \"primary_use\"."
        ),
    ]
    t_wall0 = time.perf_counter()

    def worker(i: int):
        return run_streaming_request(base_url, model, api_key, prompts[i % len(prompts)], max_tokens)

    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(worker, i) for i in range(concurrency)]
        outs = [f.result() for f in futs]

    wall_s = max(time.perf_counter() - t_wall0, 1e-6)
    total_prompt = sum(o["prompt_tokens"] for o in outs)
    total_comp = sum(o["completion_tokens"] for o in outs)
    mean_ttft_ms = sum(o["ttft_ms"] for o in outs) / len(outs)
    max_ttft_ms = max(o["ttft_ms"] for o in outs)
    mean_user_dec_tps = sum(o["decode_tok_per_s"] for o in outs) / len(outs)
    agg_tps = total_comp / wall_s
    return {
        "id": f"concurrency_{concurrency}u_{max_tokens}tok",
        "category": "concurrency",
        "concurrency": concurrency,
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_comp,
        "wall_ms": round(wall_s * 1000.0, 2),
        "mean_ttft_ms": round(mean_ttft_ms, 2),
        "max_ttft_ms": round(max_ttft_ms, 2),
        "mean_user_decode_tok_per_s": round(mean_user_dec_tps, 2),
        "aggregate_tok_per_s": round(agg_tps, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-name", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="glm-5.3-flash")
    ap.add_argument("--api-key-env", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    suite = build_suite()

    # Warmup (short request to capture graphs / stabilize caches)
    print(f"[{args.engine_name}] Running warmup request...", flush=True)
    _ = run_streaming_request(args.base_url, args.model, api_key, "Say OK.", 16)
    print(f"[{args.engine_name}] Warmup complete. Running {len(suite)} single-stream + 2 concurrency cases...", flush=True)

    results = []
    for case in suite:
        print(f"[{args.engine_name}] Running {case['id']} (target_ctx={case['target_ctx']}, max_tokens={case['max_tokens']})...", flush=True)
        r = run_streaming_request(args.base_url, args.model, api_key, case["prompt"], case["max_tokens"])
        needle_hit = None
        if case["needle"] is not None:
            needle_hit = case["needle"] in r["full_text"]
        rec = {
            "id": case["id"],
            "category": case["category"],
            "target_ctx": case["target_ctx"],
            "prompt_tokens": r["prompt_tokens"],
            "completion_tokens": r["completion_tokens"],
            "ttft_ms": round(r["ttft_ms"], 2),
            "decode_ms": round(r["decode_ms"], 2),
            "total_ms": round(r["total_ms"], 2),
            "prefill_tok_per_s": round(r["prefill_tok_per_s"], 2),
            "decode_tok_per_s": round(r["decode_tok_per_s"], 2),
            "needle_found": needle_hit,
            "content_len_chars": r["content_len_chars"],
            "reasoning_len_chars": r["reasoning_len_chars"],
        }
        results.append(rec)
        print(
            f"  -> prompt={rec['prompt_tokens']} tok | comp={rec['completion_tokens']} tok | "
            f"TTFT={rec['ttft_ms']:.1f} ms ({rec['prefill_tok_per_s']:.1f} tok/s) | "
            f"decode={rec['decode_tok_per_s']:.2f} tok/s | needle={rec['needle_found']}",
            flush=True,
        )

    concurrency_results = []
    for c in (2, 4):
        print(f"[{args.engine_name}] Running concurrency test ({c} simultaneous users x 256 tok)...", flush=True)
        cr = run_concurrency_case(args.base_url, args.model, api_key, c, 256)
        concurrency_results.append(cr)
        print(
            f"  -> {c} users | total_comp={cr['total_completion_tokens']} tok in {cr['wall_ms']:.1f} ms | "
            f"agg={cr['aggregate_tok_per_s']:.2f} tok/s | mean_user={cr['mean_user_decode_tok_per_s']:.2f} tok/s | "
            f"mean_TTFT={cr['mean_ttft_ms']:.1f} ms | max_TTFT={cr['max_ttft_ms']:.1f} ms",
            flush=True,
        )

    out_obj = {
        "engine": args.engine_name,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results": results,
        "concurrency": concurrency_results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"[{args.engine_name}] Saved results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
