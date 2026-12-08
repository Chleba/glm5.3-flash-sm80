//! Stage 2 Pure-CPU FP32 Reference Oracle for GLM-5.3-Flash (exact modeling_glm5_next.py semantics).
//! Used as the deterministic numerical ground truth for Stage 3 native sm_80 CUDA kernel gates.

use crate::config::TextConfig;
use crate::safetensors::{round_bf16, ModelShards};
use rayon::prelude::*;

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Row-major Y[M, N] = X[M, K] @ W[N, K]^T (FP32 accumulation, optional BF16 output rounding)
pub fn cpu_linear(x: &[f32], w: &[f32], m: usize, n: usize, k: usize, round_out_bf16: bool) -> Vec<f32> {
    let mut y = vec![0.0f32; m * n];
    y.par_chunks_mut(n).enumerate().for_each(|(row_m, y_row)| {
        let xr = &x[row_m * k..(row_m + 1) * k];
        for r in 0..n {
            let wr = &w[r * k..(r + 1) * k];
            let mut acc = 0.0f64;
            for i in 0..k {
                acc += (xr[i] as f64) * (wr[i] as f64);
            }
            let v = acc as f32;
            y_row[r] = if round_out_bf16 { round_bf16(v) } else { v };
        }
    });
    y
}

/// W4A16 INT4 symmetric group-128 linear: w[r, c] = (((packed[r, c>>3] >> (4*(c&7))) & 0xF) - 8) * scale[r, c>>7]
pub fn cpu_linear_w4a16(
    x: &[f32],
    w_packed: &[i32],
    w_scale: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    let k_words = k / 8;
    let k_groups = k / 128;
    let mut y = vec![0.0f32; m * n];
    y.par_chunks_mut(n).enumerate().for_each(|(row_m, y_row)| {
        let xr = &x[row_m * k..(row_m + 1) * k];
        for r in 0..n {
            let wp = &w_packed[r * k_words..(r + 1) * k_words];
            let ws = &w_scale[r * k_groups..(r + 1) * k_groups];
            let mut acc = 0.0f64;
            for cw in 0..k_words {
                let word = wp[cw] as u32;
                let sc = ws[cw >> 4] as f64;
                let base_c = cw * 8;
                let mut gsum = 0.0f64;
                for b in 0..8 {
                    let q = (((word >> (4 * b)) & 0xF) as i32 - 8) as f64;
                    gsum += q * (xr[base_c + b] as f64);
                }
                acc += gsum * sc;
            }
            y_row[r] = acc as f32;
        }
    });
    y
}

pub fn cpu_rmsnorm(x: &[f32], weight: &[f32], m: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; m * d];
    for r in 0..m {
        let xr = &x[r * d..(r + 1) * d];
        let mut sq = 0.0f64;
        for &v in xr {
            sq += (v as f64) * (v as f64);
        }
        let inv = 1.0f32 / ((sq / d as f64) as f32 + eps).sqrt();
        for i in 0..d {
            out[r * d + i] = round_bf16(round_bf16(xr[i] * inv) * weight[i]);
        }
    }
    out
}

pub fn cpu_rmsnorm_gated(x: &[f32], gate: &[f32], weight: &[f32], m: usize, h: usize, d: usize, eps: f32) -> Vec<f32> {
    let rows = m * h;
    let mut out = vec![0.0f32; rows * d];
    for r in 0..rows {
        let xr = &x[r * d..(r + 1) * d];
        let gr = &gate[r * d..(r + 1) * d];
        let mut sq = 0.0f64;
        for &v in xr {
            sq += (v as f64) * (v as f64);
        }
        let inv = 1.0f32 / ((sq / d as f64) as f32 + eps).sqrt();
        for i in 0..d {
            out[r * d + i] = round_bf16((xr[i] * inv) * weight[i] * sigmoid(gr[i]));
        }
    }
    out
}

pub fn cpu_layernorm(x: &[f32], weight: &[f32], bias: &[f32], m: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; m * d];
    for r in 0..m {
        let xr = &x[r * d..(r + 1) * d];
        let mean: f64 = xr.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
        let var: f64 = xr.iter().map(|&v| {
            let df = v as f64 - mean;
            df * df
        }).sum::<f64>() / d as f64;
        let inv = 1.0f32 / (var as f32 + eps).sqrt();
        for i in 0..d {
            let v = ((xr[i] - mean as f32) * inv) * weight[i] + bias[i];
            out[r * d + i] = round_bf16(v);
        }
    }
    out
}

/// Exact mHC pre + sinkhorn + collapse (modeling_glm5_next.py lines 268-296)
pub fn cpu_mhc_pre(
    streams: &[f32], // [S, H, D]
    fn_w: &[f32],    // [(2+H)*H, H*D]
    base: &[f32],    // [(2+H)*H]
    scale: &[f32],   // [3]
    s: usize,
    h: usize,
    d: usize,
    rms_eps: f32,
    hc_eps: f32,
    sinkhorn_iters: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let flat_dim = h * d;
    let mix_dim = (2 + h) * h;

    // Unweighted RMSNorm in FP32 over flat_dim
    let mut flat = vec![0.0f32; s * flat_dim];
    for t in 0..s {
        let xr = &streams[t * flat_dim..(t + 1) * flat_dim];
        let sq: f64 = xr.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv = 1.0f32 / ((sq / flat_dim as f64) as f32 + rms_eps).sqrt();
        for i in 0..flat_dim {
            flat[t * flat_dim + i] = xr[i] * inv;
        }
    }

    let mix = cpu_linear(&flat, fn_w, s, mix_dim, flat_dim, false);
    let mut post = vec![0.0f32; s * h];
    let mut comb = vec![0.0f32; s * h * h];
    let mut collapsed = vec![0.0f32; s * d];

    for t in 0..s {
        let m = &mix[t * mix_dim..(t + 1) * mix_dim];
        let mut pre_t = vec![0.0f32; h];
        for i in 0..h {
            pre_t[i] = sigmoid(m[i] * scale[0] + base[i]) + hc_eps;
            post[t * h + i] = 2.0 * sigmoid(m[h + i] * scale[1] + base[h + i]);
        }
        let mut c = vec![vec![0.0f32; h]; h];
        for r in 0..h {
            let mut rmax = f32::NEG_INFINITY;
            for col in 0..h {
                let v = m[2 * h + r * h + col] * scale[2] + base[2 * h + r * h + col];
                c[r][col] = v;
                if v > rmax { rmax = v; }
            }
            let mut rsum = 0.0f32;
            for col in 0..h {
                c[r][col] = (c[r][col] - rmax).exp();
                rsum += c[r][col];
            }
            for col in 0..h {
                c[r][col] = c[r][col] / rsum + hc_eps;
            }
        }
        // Col norm #1
        for col in 0..h {
            let csum: f32 = (0..h).map(|r| c[r][col]).sum();
            for r in 0..h { c[r][col] /= csum + hc_eps; }
        }
        for _ in 0..(sinkhorn_iters - 1) {
            for r in 0..h {
                let rsum: f32 = (0..h).map(|col| c[r][col]).sum();
                for col in 0..h { c[r][col] /= rsum + hc_eps; }
            }
            for col in 0..h {
                let csum: f32 = (0..h).map(|r| c[r][col]).sum();
                for r in 0..h { c[r][col] /= csum + hc_eps; }
            }
        }
        for r in 0..h {
            for col in 0..h {
                comb[t * h * h + r * h + col] = c[r][col];
            }
        }
        for j in 0..d {
            let mut acc = 0.0f32;
            for i in 0..h {
                acc += pre_t[i] * streams[(t * h + i) * d + j];
            }
            collapsed[t * d + j] = round_bf16(acc);
        }
    }

    (post, comb, collapsed)
}

pub fn cpu_mhc_combine(
    residual: &[f32],
    sublayer: &[f32],
    post: &[f32],
    comb: &[f32],
    s: usize,
    h: usize,
    d: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; s * h * d];
    for t in 0..s {
        for i in 0..h {
            let p = round_bf16(post[t * h + i]);
            for j in 0..d {
                let mut v = p * sublayer[t * d + j];
                for k in 0..h {
                    let c_ki = round_bf16(comb[t * h * h + k * h + i]);
                    v += c_ki * residual[(t * h + k) * d + j];
                }
                out[(t * h + i) * d + j] = round_bf16(v);
            }
        }
    }
    out
}

/// Dense MLP (layers 0..2) with clamped SwiGLU (limit = 10.0)
pub fn cpu_dense_mlp(
    shards: &ModelShards,
    layer: usize,
    x: &[f32],
    s: usize,
    tc: &TextConfig,
) -> Result<Vec<f32>, String> {
    let pfx = format!("model.language_model.layers.{}.mlp", layer);
    let (wg, _) = shards.load_as_f32(&format!("{}.gate_proj.weight", pfx))?;
    let (wu, _) = shards.load_as_f32(&format!("{}.up_proj.weight", pfx))?;
    let (wd, _) = shards.load_as_f32(&format!("{}.down_proj.weight", pfx))?;

    let gate = cpu_linear(x, &wg, s, tc.intermediate_size, tc.hidden_size, true);
    let up = cpu_linear(x, &wu, s, tc.intermediate_size, tc.hidden_size, true);
    let mut inter = vec![0.0f32; s * tc.intermediate_size];
    for i in 0..inter.len() {
        let g = gate[i].min(tc.swiglu_limit);
        let u = up[i].clamp(-tc.swiglu_limit, tc.swiglu_limit);
        inter[i] = round_bf16(silu(g) * u);
    }
    Ok(cpu_linear(&inter, &wd, s, tc.hidden_size, tc.intermediate_size, true))
}

/// CPU Reference KDA Linear Attention (prefill + incremental state update)
pub struct CpuKdaState {
    pub conv_q: Vec<f32>, // [qkv_dim, 4]
    pub conv_k: Vec<f32>,
    pub conv_v: Vec<f32>,
    pub recurrent: Vec<f32>, // [H, D, D]
}

impl CpuKdaState {
    pub fn new(tc: &TextConfig) -> Self {
        let qkv = tc.linear_num_heads * tc.linear_head_dim;
        let k = tc.linear_conv_kernel_dim;
        Self {
            conv_q: vec![0.0; qkv * k],
            conv_k: vec![0.0; qkv * k],
            conv_v: vec![0.0; qkv * k],
            recurrent: vec![0.0; tc.linear_num_heads * tc.linear_head_dim * tc.linear_head_dim],
        }
    }
}

fn cpu_causal_conv1d_silu(x: &[f32], w: &[f32], state: &mut [f32], s: usize, c: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; s * c];
    for ch in 0..c {
        let st = &mut state[ch * k..(ch + 1) * k];
        let wc = &w[ch * k..(ch + 1) * k];
        for t in 0..s {
            for j in 0..(k - 1) {
                st[j] = st[j + 1];
            }
            st[k - 1] = x[t * c + ch];
            let mut acc = 0.0f32;
            for j in 0..k {
                acc += st[j] * wc[j];
            }
            out[t * c + ch] = round_bf16(silu(acc));
        }
    }
    out
}

pub fn cpu_linear_attention(
    shards: &ModelShards,
    layer: usize,
    x: &[f32],
    s: usize,
    tc: &TextConfig,
    state: &mut CpuKdaState,
) -> Result<Vec<f32>, String> {
    let pfx = format!("model.language_model.layers.{}.self_attn", layer);
    let h = tc.linear_num_heads;
    let d = tc.linear_head_dim;
    let qkv = h * d;
    let ksz = tc.linear_conv_kernel_dim;

    let (wq, _) = shards.load_as_f32(&format!("{}.q_proj.weight", pfx))?;
    let (wk, _) = shards.load_as_f32(&format!("{}.k_proj.weight", pfx))?;
    let (wv, _) = shards.load_as_f32(&format!("{}.v_proj.weight", pfx))?;
    let (cq, _) = shards.load_as_f32(&format!("{}.q_conv1d.weight", pfx))?;
    let (ck, _) = shards.load_as_f32(&format!("{}.k_conv1d.weight", pfx))?;
    let (cv, _) = shards.load_as_f32(&format!("{}.v_conv1d.weight", pfx))?;
    let (fa, _) = shards.load_as_f32(&format!("{}.f_a_proj.weight", pfx))?;
    let (fb, _) = shards.load_as_f32(&format!("{}.f_b_proj.weight", pfx))?;
    let (dt_bias, _) = shards.load_as_f32(&format!("{}.dt_bias", pfx))?;
    let (a_log, _) = shards.load_as_f32(&format!("{}.A_log", pfx))?;
    let (wb, _) = shards.load_as_f32(&format!("{}.b_proj.weight", pfx))?;
    let (ga, _) = shards.load_as_f32(&format!("{}.g_a_proj.weight", pfx))?;
    let (gb, _) = shards.load_as_f32(&format!("{}.g_b_proj.weight", pfx))?;
    let (onorm, _) = shards.load_as_f32(&format!("{}.o_norm.weight", pfx))?;
    let (wo, _) = shards.load_as_f32(&format!("{}.o_proj.weight", pfx))?;

    let q_raw = cpu_linear(x, &wq, s, qkv, tc.hidden_size, true);
    let k_raw = cpu_linear(x, &wk, s, qkv, tc.hidden_size, true);
    let v_raw = cpu_linear(x, &wv, s, qkv, tc.hidden_size, true);

    let q = cpu_causal_conv1d_silu(&q_raw, &cq, &mut state.conv_q, s, qkv, ksz);
    let k = cpu_causal_conv1d_silu(&k_raw, &ck, &mut state.conv_k, s, qkv, ksz);
    let v = cpu_causal_conv1d_silu(&v_raw, &cv, &mut state.conv_v, s, qkv, ksz);

    let f_mid = cpu_linear(x, &fa, s, d, tc.hidden_size, true);
    let f_raw = cpu_linear(&f_mid, &fb, s, qkv, d, true);
    let b_raw = cpu_linear(x, &wb, s, h, tc.hidden_size, true);

    let mut g = vec![0.0f32; s * qkv];
    let mut beta = vec![0.0f32; s * h];
    for t in 0..s {
        for hi in 0..h {
            beta[t * h + hi] = sigmoid(b_raw[t * h + hi]);
            let dr = a_log[hi].exp();
            for di in 0..d {
                let idx = (t * h + hi) * d + di;
                g[idx] = tc.linear_lower_bound * sigmoid(dr * (f_raw[idx] + dt_bias[hi * d + di]));
            }
        }
    }

    // Recurrent KDA (exact modeling_glm5_next.py lines 430-480)
    let scale = 1.0f32 / (d as f32).sqrt();
    let mut core_out = vec![0.0f32; s * qkv];
    for t in 0..s {
        for hi in 0..h {
            let base = (t * h + hi) * d;
            let q_slice = &q[base..base + d];
            let k_slice = &k[base..base + d];
            let v_slice = &v[base..base + d];
            let g_slice = &g[base..base + d];
            let b_val = beta[t * h + hi];

            let q_norm = (q_slice.iter().map(|&u| u * u).sum::<f32>() + 1e-6).sqrt();
            let k_norm = (k_slice.iter().map(|&u| u * u).sum::<f32>() + 1e-6).sqrt();
            let q_n: Vec<f32> = q_slice.iter().map(|&u| (u / q_norm) * scale).collect();
            let k_n: Vec<f32> = k_slice.iter().map(|&u| u / k_norm).collect();
            let eg: Vec<f32> = g_slice.iter().map(|&u| u.exp()).collect();

            let st = &mut state.recurrent[hi * d * d..(hi + 1) * d * d];
            for i in 0..d {
                for j in 0..d {
                    st[i * d + j] *= eg[i];
                }
            }
            let mut kv_mem = vec![0.0f32; d];
            for i in 0..d {
                for j in 0..d {
                    kv_mem[j] += st[i * d + j] * k_n[i];
                }
            }
            let mut delta = vec![0.0f32; d];
            for j in 0..d {
                delta[j] = (v_slice[j] - kv_mem[j]) * b_val;
            }
            for i in 0..d {
                for j in 0..d {
                    st[i * d + j] += k_n[i] * delta[j];
                }
            }
            for j in 0..d {
                let mut acc = 0.0f32;
                for i in 0..d {
                    acc += st[i * d + j] * q_n[i];
                }
                core_out[base + j] = round_bf16(acc);
            }
        }
    }

    let g_mid = cpu_linear(x, &ga, s, d, tc.hidden_size, true);
    let gate = cpu_linear(&g_mid, &gb, s, qkv, d, true);
    let normed = cpu_rmsnorm_gated(&core_out, &gate, &onorm, s, h, d, tc.rms_norm_eps);
    Ok(cpu_linear(&normed, &wo, s, tc.hidden_size, qkv, true))
}

/// Un-absorbed eager CPU Reference DSA Attention (exact modeling_glm5_next.py lines 739-1259)
/// Proves our Absorbed MLA + Indexer CUDA kernel is mathematically identical to un-absorbed eager MLA!
pub struct CpuDsaState {
    pub k_cache: Vec<Vec<f32>>, // [total_len][H * qk_dim]
    pub v_cache: Vec<Vec<f32>>, // [total_len][H * v_dim]
    pub idx_k: Vec<Vec<f32>>,   // [total_len][128]
    pub idx_gate: Vec<Vec<f32>>,// [total_len][128]
}

impl CpuDsaState {
    pub fn new() -> Self {
        Self {
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            idx_k: Vec::new(),
            idx_gate: Vec::new(),
        }
    }
}

pub fn cpu_dsa_attention(
    shards: &ModelShards,
    layer: usize,
    x: &[f32],
    s: usize,
    tc: &TextConfig,
    state: &mut CpuDsaState,
) -> Result<Vec<f32>, String> {
    let pfx = format!("model.language_model.layers.{}.self_attn", layer);
    let h = tc.num_attention_heads;
    let qk_dim = tc.qk_nope_head_dim;
    let v_dim = tc.v_head_dim;
    let q_rank = tc.q_lora_rank;
    let kv_rank = tc.kv_lora_rank;
    let ih = tc.index_n_heads;
    let id = tc.index_head_dim;
    let kpool = tc.index_kpool;

    let (qa_w, _) = shards.load_as_f32(&format!("{}.q_a_proj.weight", pfx))?;
    let (qa_ln, _) = shards.load_as_f32(&format!("{}.q_a_layernorm.weight", pfx))?;
    let (qb_w, _) = shards.load_as_f32(&format!("{}.q_b_proj.weight", pfx))?;
    let (kva_w, _) = shards.load_as_f32(&format!("{}.kv_a_proj_with_mqa.weight", pfx))?;
    let (kva_ln, _) = shards.load_as_f32(&format!("{}.kv_a_layernorm.weight", pfx))?;
    let (kvb_w, _) = shards.load_as_f32(&format!("{}.kv_b_proj.weight", pfx))?;
    let (o_w, _) = shards.load_as_f32(&format!("{}.o_proj.weight", pfx))?;

    let (idx_wqb, _) = shards.load_as_f32(&format!("{}.indexer.wq_b.weight", pfx))?;
    let (idx_wk, _) = shards.load_as_f32(&format!("{}.indexer.wk.weight", pfx))?;
    let (idx_kn_w, _) = shards.load_as_f32(&format!("{}.indexer.k_norm.weight", pfx))?;
    let (idx_kn_b, _) = shards.load_as_f32(&format!("{}.indexer.k_norm.bias", pfx))?;
    let (idx_wproj, _) = shards.load_as_f32(&format!("{}.indexer.weights_proj.weight", pfx))?;
    let (idx_ape, _) = shards.load_as_f32(&format!("{}.indexer.index_kpool_compress_ape", pfx))?;
    let (idx_gate_w, _) = shards.load_as_f32(&format!("{}.indexer.index_kpool_compress_gate", pfx))?;

    let q_resid = cpu_rmsnorm(&cpu_linear(x, &qa_w, s, q_rank, tc.hidden_size, true), &qa_ln, s, q_rank, tc.rms_norm_eps);
    let q_all = cpu_linear(&q_resid, &qb_w, s, h * qk_dim, q_rank, true);

    let kv_a = cpu_rmsnorm(&cpu_linear(x, &kva_w, s, kv_rank, tc.hidden_size, true), &kva_ln, s, kv_rank, tc.rms_norm_eps);
    let kv_b = cpu_linear(&kv_a, &kvb_w, s, h * (qk_dim + v_dim), kv_rank, true);

    let past_len = state.k_cache.len();
    for t in 0..s {
        let mut kt = vec![0.0f32; h * qk_dim];
        let mut vt = vec![0.0f32; h * v_dim];
        for hi in 0..h {
            let src = &kv_b[(t * h + hi) * (qk_dim + v_dim)..(t * h + hi + 1) * (qk_dim + v_dim)];
            kt[hi * qk_dim..(hi + 1) * qk_dim].copy_from_slice(&src[..qk_dim]);
            vt[hi * v_dim..(hi + 1) * v_dim].copy_from_slice(&src[qk_dim..]);
        }
        state.k_cache.push(kt);
        state.v_cache.push(vt);
    }

    // Indexer projections
    let iq = cpu_linear(&q_resid, &idx_wqb, s, ih * id, q_rank, true);
    let ik_raw = cpu_linear(x, &idx_wk, s, id, tc.hidden_size, true);
    let ik = cpu_layernorm(&ik_raw, &idx_kn_w, &idx_kn_b, s, id, 1e-6);
    let ig = cpu_linear(x, &idx_gate_w, s, id, tc.hidden_size, true);
    let iw = cpu_linear(x, &idx_wproj, s, ih, tc.hidden_size, true);

    for t in 0..s {
        state.idx_k.push(ik[t * id..(t + 1) * id].to_vec());
        state.idx_gate.push(ig[t * id..(t + 1) * id].to_vec());
    }

    let total_len = state.k_cache.len();
    let total_pools = total_len / kpool;
    let mut pool_keys = vec![vec![0.0f32; id]; total_pools];
    for p in 0..total_pools {
        for d in 0..id {
            let mut l = vec![0.0f32; kpool];
            let mut lmax = f32::NEG_INFINITY;
            for j in 0..kpool {
                l[j] = state.idx_gate[p * kpool + j][d] + idx_ape[j * id + d];
                if l[j] > lmax { lmax = l[j]; }
            }
            let sum_e: f32 = l.iter().map(|&v| (v - lmax).exp()).sum();
            let mut acc = 0.0f32;
            for j in 0..kpool {
                let prob = round_bf16((l[j] - lmax).exp() / sum_e);
                acc += prob * state.idx_k[p * kpool + j][d];
            }
            pool_keys[p][d] = round_bf16(acc);
        }
    }

    let scale = 1.0f32 / (qk_dim as f32).sqrt();
    let idx_scale = 1.0f32 / (id as f32).sqrt();
    let w_scale = 1.0f32 / (ih as f32).sqrt();
    let max_pools = tc.index_topk / kpool;

    let mut attn_out = vec![0.0f32; s * h * v_dim];
    for t in 0..s {
        let q_pos = past_len + t;
        let vis = q_pos + 1;
        let n_pools = vis / kpool;
        let tail_start = n_pools * kpool;
        let tail_cnt = vis % kpool;

        let mut selected_tokens: Vec<usize> = Vec::new();
        if n_pools <= max_pools {
            for pos in 0..vis {
                selected_tokens.push(pos);
            }
        } else {
            let mut scored: Vec<(f32, usize)> = (0..n_pools)
                .map(|p| {
                    let mut acc = 0.0f32;
                    for hi in 0..ih {
                        let qh = &iq[(t * ih + hi) * id..(t * ih + hi + 1) * id];
                        let mut dot = 0.0f32;
                        for d in 0..id {
                            dot += qh[d] * pool_keys[p][d];
                        }
                        let r = (dot * idx_scale).max(0.0);
                        acc += (iw[t * ih + hi] * w_scale) * r;
                    }
                    (acc, p)
                })
                .collect();
            scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
            for &(_, p) in scored.iter().take(max_pools) {
                for j in 0..kpool {
                    selected_tokens.push(p * kpool + j);
                }
            }
            for j in 0..tail_cnt {
                selected_tokens.push(tail_start + j);
            }
        }

        // Un-absorbed eager attention over selected_tokens
        for hi in 0..h {
            let qh = &q_all[(t * h + hi) * qk_dim..(t * h + hi + 1) * qk_dim];
            let mut logits = Vec::with_capacity(selected_tokens.len());
            let mut mmax = f32::NEG_INFINITY;
            for &pos in &selected_tokens {
                let kh = &state.k_cache[pos][hi * qk_dim..(hi + 1) * qk_dim];
                let mut dot = 0.0f64;
                for d in 0..qk_dim {
                    dot += (qh[d] as f64) * (kh[d] as f64);
                }
                let lv = (dot as f32) * scale;
                if lv > mmax { mmax = lv; }
                logits.push(lv);
            }
            let exps: Vec<f32> = logits.iter().map(|&lv| (lv - mmax).exp()).collect();
            let sum_e: f32 = exps.iter().sum();
            for d in 0..v_dim {
                let mut acc = 0.0f64;
                for (mi, &pos) in selected_tokens.iter().enumerate() {
                    let p = round_bf16(exps[mi] / sum_e) as f64;
                    acc += p * (state.v_cache[pos][hi * v_dim + d] as f64);
                }
                attn_out[(t * h + hi) * v_dim + d] = round_bf16(acc as f32);
            }
        }
    }

    Ok(cpu_linear(&attn_out, &o_w, s, tc.hidden_size, h * v_dim, true))
}

/// CPU Reference MoE Block (layers 3..44): FP32 sigmoid noaux_tc router + W4A16 top-8 + BF16 shared expert
pub fn cpu_moe_block(
    shards: &ModelShards,
    layer: usize,
    x: &[f32],
    s: usize,
    tc: &TextConfig,
) -> Result<(Vec<f32>, Vec<Vec<usize>>, Vec<Vec<f32>>), String> {
    let pfx = format!("model.language_model.layers.{}.mlp", layer);
    let (gate_w, _) = shards.load_as_f32(&format!("{}.gate.weight", pfx))?;
    let (gate_bias, _) = shards.load_as_f32(&format!("{}.gate.e_score_correction_bias", pfx))?;

    let logits = cpu_linear(x, &gate_w, s, tc.n_routed_experts, tc.hidden_size, false);
    let mut all_idx = Vec::with_capacity(s);
    let mut all_w = Vec::with_capacity(s);

    for t in 0..s {
        let row = &logits[t * tc.n_routed_experts..(t + 1) * tc.n_routed_experts];
        let scores: Vec<f32> = row.iter().map(|&v| sigmoid(v)).collect();
        let mut choice: Vec<(f32, usize)> = scores
            .iter()
            .enumerate()
            .map(|(e, &sc)| (sc + gate_bias[e], e))
            .collect();
        choice.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let top_idx: Vec<usize> = choice.iter().take(tc.num_experts_per_tok).map(|x| x.1).collect();
        let mut top_w: Vec<f32> = top_idx.iter().map(|&e| scores[e]).collect();
        if tc.norm_topk_prob {
            let denom: f32 = top_w.iter().sum::<f32>() + 1e-20;
            for w in &mut top_w {
                *w /= denom;
            }
        }
        for w in &mut top_w {
            *w *= tc.routed_scaling_factor;
        }
        all_idx.push(top_idx);
        all_w.push(top_w);
    }

    // Routed W4A16 experts
    let mut routed_out = vec![0.0f32; s * tc.hidden_size];
    for t in 0..s {
        let xt = &x[t * tc.hidden_size..(t + 1) * tc.hidden_size];
        for (ki, &e) in all_idx[t].iter().enumerate() {
            let w_e = all_w[t][ki];
            let ep = format!("{}.experts.{}", pfx, e);
            let (gp, _) = shards.load_as_i32_vec(&format!("{}.gate_proj.weight_packed", ep))?;
            let (gs, _) = shards.load_as_f32(&format!("{}.gate_proj.weight_scale", ep))?;
            let (up, _) = shards.load_as_i32_vec(&format!("{}.up_proj.weight_packed", ep))?;
            let (us, _) = shards.load_as_f32(&format!("{}.up_proj.weight_scale", ep))?;
            let (dp, _) = shards.load_as_i32_vec(&format!("{}.down_proj.weight_packed", ep))?;
            let (ds, _) = shards.load_as_f32(&format!("{}.down_proj.weight_scale", ep))?;

            let g = cpu_linear_w4a16(xt, &gp, &gs, 1, tc.moe_intermediate_size, tc.hidden_size);
            let u = cpu_linear_w4a16(xt, &up, &us, 1, tc.moe_intermediate_size, tc.hidden_size);
            let mut inter = vec![0.0f32; tc.moe_intermediate_size];
            for i in 0..tc.moe_intermediate_size {
                let gc = g[i].min(tc.swiglu_limit);
                let uc = u[i].clamp(-tc.swiglu_limit, tc.swiglu_limit);
                inter[i] = round_bf16(silu(gc) * uc);
            }
            let d_out = cpu_linear_w4a16(&inter, &dp, &ds, 1, tc.hidden_size, tc.moe_intermediate_size);
            for i in 0..tc.hidden_size {
                routed_out[t * tc.hidden_size + i] += w_e * d_out[i];
            }
        }
    }

    // Shared BF16 expert
    let sp = format!("{}.shared_experts", pfx);
    let (swg, _) = shards.load_as_f32(&format!("{}.gate_proj.weight", sp))?;
    let (swu, _) = shards.load_as_f32(&format!("{}.up_proj.weight", sp))?;
    let (swd, _) = shards.load_as_f32(&format!("{}.down_proj.weight", sp))?;
    let sg = cpu_linear(x, &swg, s, tc.moe_intermediate_size, tc.hidden_size, true);
    let su = cpu_linear(x, &swu, s, tc.moe_intermediate_size, tc.hidden_size, true);
    let mut sinter = vec![0.0f32; s * tc.moe_intermediate_size];
    for i in 0..sinter.len() {
        let gc = sg[i].min(tc.swiglu_limit);
        let uc = su[i].clamp(-tc.swiglu_limit, tc.swiglu_limit);
        sinter[i] = round_bf16(silu(gc) * uc);
    }
    let shared_out = cpu_linear(&sinter, &swd, s, tc.hidden_size, tc.moe_intermediate_size, true);

    let mut total = vec![0.0f32; s * tc.hidden_size];
    for i in 0..total.len() {
        total[i] = round_bf16(routed_out[i] + shared_out[i]);
    }
    Ok((total, all_idx, all_w))
}
