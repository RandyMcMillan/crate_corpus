// Pure Rust GPT-2 Training & Inference Engine (Rust Playground Crate-Corpus Edition)
//
// IMPORTANT: Keep the Rust Playground "Mode" dropdown set to **Release**
// so matrix multiplications and SGD training finish in ~1-2 seconds.
//
// Revised edition (see gist comments/revision notes): real JSON safetensors header
// parsing, surrogate-pair-aware vocab parser, tied wte/lm_head training, flat KV
// cache, row-parallel lm-head matmul, and TrainConfig-exposed hyperparameters.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::{self, Cursor, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::thread;
use std::time::Instant;

// --- PRNG for Sampling & Weight Initialization ---
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0xdeadbeef } else { seed })
    }
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn next_signed_f32(&mut self, scale: f32) -> f32 {
        (self.next_f32() * 2.0 - 1.0) * scale
    }
}

// --- Flat Tensor & Multi-Threaded SIMD-Friendly Math ---
#[derive(Clone)]
struct Tensor {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl Tensor {
    fn zeros(rows: usize, cols: usize) -> Self {
        Self { rows, cols, data: vec![0.0; rows * cols] }
    }

    fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        assert_eq!(rows * cols, data.len());
        Self { rows, cols, data }
    }

    #[inline(always)]
    fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    #[inline(always)]
    fn row_mut(&mut self, r: usize) -> &mut [f32] {
        &mut self.data[r * self.cols..(r + 1) * self.cols]
    }
}

fn num_threads() -> usize {
    thread::available_parallelism().map(|n| n.get()).unwrap_or(2).min(4)
}

fn matmul_bias(a: &Tensor, b: &Tensor, bias: Option<&[f32]>) -> Tensor {
    assert_eq!(a.cols, b.rows);
    let (m, k, n) = (a.rows, a.cols, b.cols);
    let mut out = Tensor::zeros(m, n);
    let n_threads = num_threads();

    if m == 1 && n >= 64 && n_threads > 1 {
        let a_row = a.row(0);
        let out_row = out.row_mut(0);
        let chunk_size = n.div_ceil(n_threads);

        thread::scope(|s| {
            for (t_idx, out_chunk) in out_row.chunks_mut(chunk_size).enumerate() {
                let col_start = t_idx * chunk_size;
                let col_end = col_start + out_chunk.len();
                s.spawn(move || {
                    if let Some(b_vec) = bias {
                        out_chunk.copy_from_slice(&b_vec[col_start..col_end]);
                    }
                    for p in 0..k {
                        let a_ip = a_row[p];
                        let b_slice = &b.row(p)[col_start..col_end];
                        for j in 0..out_chunk.len() {
                            out_chunk[j] += a_ip * b_slice[j];
                        }
                    }
                });
            }
        });
    } else if m > 1 && n_threads > 1 {
        let rows_per_thread = m.div_ceil(n_threads);
        thread::scope(|s| {
            for (t_idx, out_rows) in out.data.chunks_mut(rows_per_thread * n).enumerate() {
                let r_start = t_idx * rows_per_thread;
                s.spawn(move || {
                    for (local_r, out_row) in out_rows.chunks_mut(n).enumerate() {
                        if let Some(b_vec) = bias {
                            out_row.copy_from_slice(b_vec);
                        }
                        let a_row = a.row(r_start + local_r);
                        for p in 0..k {
                            let a_ip = a_row[p];
                            let b_row = b.row(p);
                            for j in 0..n {
                                out_row[j] += a_ip * b_row[j];
                            }
                        }
                    }
                });
            }
        });
    } else {
        for i in 0..m {
            let out_row = out.row_mut(i);
            if let Some(b_vec) = bias {
                out_row.copy_from_slice(b_vec);
            }
            let a_row = a.row(i);
            for p in 0..k {
                let a_ip = a_row[p];
                let b_row = b.row(p);
                for j in 0..n {
                    out_row[j] += a_ip * b_row[j];
                }
            }
        }
    }
    out
}

fn matmul_t_bias(a: &Tensor, b_t: &Tensor, bias: &[f32]) -> Tensor {
    assert_eq!(a.cols, b_t.cols);
    let (m, k, n) = (a.rows, a.cols, b_t.rows);
    let mut out = Tensor::zeros(m, n);
    let n_threads = num_threads();

    if m > 1 && n_threads > 1 {
        // Parallelize across rows: one scope for the whole matmul, not one per row.
        let rows_per_thread = m.div_ceil(n_threads);
        thread::scope(|s| {
            for (t_idx, out_rows) in out.data.chunks_mut(rows_per_thread * n).enumerate() {
                let r_start = t_idx * rows_per_thread;
                s.spawn(move || {
                    for (local_r, out_row) in out_rows.chunks_mut(n).enumerate() {
                        let a_row = a.row(r_start + local_r);
                        for (col, val) in out_row.iter_mut().enumerate() {
                            let b_row = b_t.row(col);
                            let mut sum = bias[col];
                            for p in 0..k {
                                sum += a_row[p] * b_row[p];
                            }
                            *val = sum;
                        }
                    }
                });
            }
        });
    } else if m == 1 {
        let a_row = a.row(0);
        let out_row = out.row_mut(0);
        let chunk_size = n.div_ceil(n_threads.max(1));

        thread::scope(|s| {
            for (t_idx, out_chunk) in out_row.chunks_mut(chunk_size).enumerate() {
                let j_start = t_idx * chunk_size;
                s.spawn(move || {
                    for (local_j, val) in out_chunk.iter_mut().enumerate() {
                        let col = j_start + local_j;
                        let b_row = b_t.row(col);
                        let mut sum = bias[col];
                        for p in 0..k {
                            sum += a_row[p] * b_row[p];
                        }
                        *val = sum;
                    }
                });
            }
        });
    } else {
        // m > 1 with a single core: sequential over rows.
        for i in 0..m {
            let a_row = a.row(i);
            let out_row = out.row_mut(i);
            for (col, val) in out_row.iter_mut().enumerate() {
                let b_row = b_t.row(col);
                let mut sum = bias[col];
                for p in 0..k {
                    sum += a_row[p] * b_row[p];
                }
                *val = sum;
            }
        }
    }
    out
}

fn add_tensors(a: &Tensor, b: &Tensor) -> Tensor {
    let data = a.data.iter().zip(&b.data).map(|(x, y)| x + y).collect();
    Tensor { rows: a.rows, cols: a.cols, data }
}

fn layer_norm(x: &Tensor, gamma: &[f32], beta: &[f32]) -> Tensor {
    let mut out = Tensor::zeros(x.rows, x.cols);
    for r in 0..x.rows {
        let row = x.row(r);
        let mean = row.iter().sum::<f32>() / x.cols as f32;
        let var = row.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / x.cols as f32;
        let inv_std = 1.0 / (var + 1e-5).sqrt();
        let out_row = out.row_mut(r);
        for c in 0..x.cols {
            out_row[c] = gamma[c] * ((row[c] - mean) * inv_std) + beta[c];
        }
    }
    out
}

fn gelu_inplace(x: &mut Tensor) {
    let c0 = (2.0f32 / std::f32::consts::PI).sqrt();
    for v in &mut x.data {
        let val = *v;
        *v = 0.5 * val * (1.0 + (c0 * (val + 0.044715 * val * val * val)).tanh());
    }
}

fn softmax_inplace(logits: &mut [f32]) {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in logits.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in logits.iter_mut() {
        *v /= sum;
    }
}

fn sample_top_k_top_p(logits: &[f32], temp: f32, top_k: usize, top_p: f32, rng: &mut Rng) -> usize {
    if temp <= 0.0 {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
    }

    let mut indexed: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| (i, l / temp))
        .collect();

    indexed.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    if top_k > 0 && top_k < indexed.len() {
        indexed.truncate(top_k);
    }

    let max_logit = indexed[0].1;
    let mut sum = 0.0;
    for (_, val) in &mut indexed {
        *val = (*val - max_logit).exp();
        sum += *val;
    }
    for (_, val) in &mut indexed {
        *val /= sum;
    }

    if top_p > 0.0 && top_p < 1.0 {
        let mut cum_prob = 0.0;
        let mut cutoff = indexed.len();
        for (idx, &(_, p)) in indexed.iter().enumerate() {
            cum_prob += p;
            if cum_prob >= top_p {
                cutoff = idx + 1;
                break;
            }
        }
        indexed.truncate(cutoff);

        let new_sum: f32 = indexed.iter().map(|(_, p)| p).sum();
        for (_, p) in &mut indexed {
            *p /= new_sum;
        }
    }

    let r = rng.next_f32();
    let mut cdf = 0.0;
    for &(tok_id, p) in &indexed {
        cdf += p;
        if r <= cdf {
            return tok_id;
        }
    }
    // `indexed` is non-empty by construction (vocab is never zero); fail loudly if that ever changes.
    indexed.last().map(|&(id, _)| id).expect("sample_top_k_top_p: empty candidate list")
}

// --- Minimal JSON Parser (objects, arrays, strings with escapes & surrogate pairs, numbers) ---
enum Json {
    Obj(Vec<(String, Json)>),
    Arr(Vec<Json>),
    Str(String),
    Num(f64),
    Bool(bool),
    Null,
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self { bytes: s.as_bytes(), pos: 0 }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\n' | b'\r')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn expect_lit(&mut self, lit: &str) -> Option<()> {
        if self.bytes[self.pos..].starts_with(lit.as_bytes()) {
            self.pos += lit.len();
            Some(())
        } else {
            None
        }
    }

    fn parse_value(&mut self) -> Option<Json> {
        self.skip_ws();
        match self.peek()? {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => self.parse_string().map(Json::Str),
            b't' => {
                self.expect_lit("true")?;
                Some(Json::Bool(true))
            }
            b'f' => {
                self.expect_lit("false")?;
                Some(Json::Bool(false))
            }
            b'n' => {
                self.expect_lit("null")?;
                Some(Json::Null)
            }
            _ => self.parse_num(),
        }
    }

    fn parse_obj(&mut self) -> Option<Json> {
        self.pos += 1; // consume '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Some(Json::Obj(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return None;
            }
            self.pos += 1;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek()? {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    return Some(Json::Obj(entries));
                }
                _ => return None,
            }
        }
    }

    fn parse_arr(&mut self) -> Option<Json> {
        self.pos += 1; // consume '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Some(Json::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek()? {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    return Some(Json::Arr(items));
                }
                _ => return None,
            }
        }
    }

    fn parse_hex4(&mut self) -> Option<u32> {
        // self.pos is at 'u'; read the 4 hex digits after it
        let hex = std::str::from_utf8(self.bytes.get(self.pos + 1..self.pos + 5)?).ok()?;
        let v = u32::from_str_radix(hex, 16).ok()?;
        self.pos += 4;
        Some(v)
    }

    fn parse_string(&mut self) -> Option<String> {
        if self.peek() != Some(b'"') {
            return None;
        }
        self.pos += 1;
        let mut s = String::new();
        loop {
            match self.peek()? {
                b'"' => {
                    self.pos += 1;
                    return Some(s);
                }
                b'\\' => {
                    self.pos += 1;
                    match self.peek()? {
                        b'"' => s.push('"'),
                        b'\\' => s.push('\\'),
                        b'/' => s.push('/'),
                        b'n' => s.push('\n'),
                        b'r' => s.push('\r'),
                        b't' => s.push('\t'),
                        b'b' => s.push('\u{0008}'),
                        b'f' => s.push('\u{000C}'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..0xDC00).contains(&code) {
                                // High surrogate: must be followed by \uDC00..\uDFFF
                                if self.bytes.get(self.pos + 1) == Some(&b'\\')
                                    && self.bytes.get(self.pos + 2) == Some(&b'u')
                                {
                                    self.pos += 2;
                                    let lo = self.parse_hex4()?;
                                    if !(0xDC00..0xE000).contains(&lo) {
                                        return None;
                                    }
                                    let cp = 0x10000 + ((code - 0xD800) << 10) + (lo - 0xDC00);
                                    s.push(char::from_u32(cp)?);
                                } else {
                                    return None;
                                }
                            } else {
                                s.push(char::from_u32(code)?);
                            }
                        }
                        _ => return None,
                    }
                    self.pos += 1;
                }
                c if c < 0x80 => {
                    s.push(c as char);
                    self.pos += 1;
                }
                _ => {
                    // Multi-byte UTF-8 passthrough
                    let rest = std::str::from_utf8(&self.bytes[self.pos..]).ok()?;
                    let ch = rest.chars().next()?;
                    s.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
    }

    fn parse_num(&mut self) -> Option<Json> {
        let start = self.pos;
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')
        {
            self.pos += 1;
        }
        if start == self.pos {
            return None;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
        s.parse::<f64>().ok().map(Json::Num)
    }
}

fn json_num_usize(v: &Json) -> Option<usize> {
    match v {
        Json::Num(n) if *n >= 0.0 => Some(*n as usize),
        _ => None,
    }
}

fn parse_safetensors_header(header_str: &str) -> io::Result<HashMap<String, TensorMeta>> {
    let json = JsonParser::new(header_str)
        .parse_value()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "malformed safetensors header JSON"))?;
    let Json::Obj(entries) = json else {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "safetensors header is not a JSON object"));
    };

    let mut tensors = HashMap::new();
    for (name, val) in entries {
        if name == "__metadata__" {
            continue;
        }
        let Json::Obj(fields) = val else { continue };
        let mut shape = None;
        let mut offsets = None;
        for (fname, fval) in fields {
            match (fname.as_str(), fval) {
                ("shape", Json::Arr(items)) => {
                    shape = Some(items.iter().filter_map(json_num_usize).collect::<Vec<_>>());
                }
                ("data_offsets", Json::Arr(items)) => {
                    let nums: Vec<usize> = items.iter().filter_map(json_num_usize).collect();
                    if let [start, end] = nums.as_slice() {
                        offsets = Some((*start, *end));
                    }
                }
                _ => {}
            }
        }
        if let (Some(shape), Some(offsets)) = (shape, offsets) {
            tensors.insert(name, TensorMeta { shape, offsets });
        }
    }

    if tensors.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "no tensors found in safetensors header",
        ));
    }
    Ok(tensors)
}

// --- Safetensors Binary Loader ---
struct TensorMeta {
    shape: Vec<usize>,
    offsets: (usize, usize),
}

struct SafeTensors<R: Read + Seek> {
    data_start: u64,
    tensors: HashMap<String, TensorMeta>,
    reader: R,
}

impl<R: Read + Seek> SafeTensors<R> {
    fn from_reader(mut reader: R) -> io::Result<Self> {
        let mut len_buf = [0u8; 8];
        reader.read_exact(&mut len_buf)?;
        let header_len = u64::from_le_bytes(len_buf) as usize;

        let mut header_bytes = vec![0u8; header_len];
        reader.read_exact(&mut header_bytes)?;
        let header_str = String::from_utf8_lossy(&header_bytes);

        let tensors = parse_safetensors_header(&header_str)?;
        Ok(Self { data_start: 8 + header_len as u64, tensors, reader })
    }

    fn load_1d(&mut self, name: &str) -> io::Result<Vec<f32>> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("Missing tensor: {}", name)))?;
        let (start, end) = meta.offsets;
        self.reader.seek(SeekFrom::Start(self.data_start + start as u64))?;
        let mut buf = vec![0u8; end - start];
        self.reader.read_exact(&mut buf)?;
        Ok(buf
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    fn load_2d(&mut self, name: &str, rows: usize, cols: usize) -> io::Result<Tensor> {
        let data = self.load_1d(name)?;
        if data.len() != rows * cols {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Tensor {} has {} elements, expected {}x{}", name, data.len(), rows, cols),
            ));
        }
        Ok(Tensor::from_vec(rows, cols, data))
    }
}

// --- KV-Cache & GPT-2 Architecture ---
/// Flat row-major KV storage: one `dim`-wide row per cached position, no per-token allocs.
struct LayerCache {
    k: Vec<f32>,
    v: Vec<f32>,
    dim: usize,
}

impl LayerCache {
    fn new(dim: usize) -> Self {
        Self { k: Vec::new(), v: Vec::new(), dim }
    }

    fn len(&self) -> usize {
        if self.dim == 0 { 0 } else { self.k.len() / self.dim }
    }

    #[inline(always)]
    fn k_row(&self, i: usize) -> &[f32] {
        &self.k[i * self.dim..(i + 1) * self.dim]
    }

    #[inline(always)]
    fn v_row(&self, i: usize) -> &[f32] {
        &self.v[i * self.dim..(i + 1) * self.dim]
    }
}

struct KvCache {
    layers: Vec<LayerCache>,
}

impl KvCache {
    fn new(n_layers: usize, d_model: usize) -> Self {
        Self {
            layers: (0..n_layers).map(|_| LayerCache::new(d_model)).collect(),
        }
    }
    fn len(&self) -> usize {
        self.layers.first().map(|l| l.len()).unwrap_or(0)
    }
    fn clear(&mut self) {
        for layer in &mut self.layers {
            layer.k.clear();
            layer.v.clear();
        }
    }
}

struct CausalSelfAttention {
    n_heads: usize,
    w_q: Tensor,
    b_q: Vec<f32>,
    w_k: Tensor,
    b_k: Vec<f32>,
    w_v: Tensor,
    b_v: Vec<f32>,
    w_o: Tensor,
    b_o: Vec<f32>,
}

impl CausalSelfAttention {
    fn forward(&self, x: &Tensor, cache: &mut LayerCache) -> Tensor {
        let new_len = x.rows;
        let d_model = x.cols;
        let head_dim = d_model / self.n_heads;
        let past_len = cache.len();

        let q = matmul_bias(x, &self.w_q, Some(&self.b_q));
        let k_new = matmul_bias(x, &self.w_k, Some(&self.b_k));
        let v_new = matmul_bias(x, &self.w_v, Some(&self.b_v));

        for r in 0..new_len {
            cache.k.extend_from_slice(k_new.row(r));
            cache.v.extend_from_slice(v_new.row(r));
        }

        let mut concat_heads = Tensor::zeros(new_len, d_model);
        let scale = (head_dim as f32).sqrt();

        // Reused attention-scratch buffer (grown once, cleared per use) instead of
        // a fresh allocation for every (head, position) pair.
        let mut scores = Vec::new();

        for h in 0..self.n_heads {
            let start = h * head_dim;
            let end = start + head_dim;

            for i in 0..new_len {
                let abs_pos = past_len + i;
                let q_row = &q.row(i)[start..end];
                scores.clear();
                scores.resize(abs_pos + 1, 0.0);

                for j in 0..=abs_pos {
                    let k_row = &cache.k_row(j)[start..end];
                    let mut dot = 0.0;
                    for d in 0..head_dim {
                        dot += q_row[d] * k_row[d];
                    }
                    scores[j] = dot / scale;
                }

                softmax_inplace(&mut scores);

                let out_row = &mut concat_heads.row_mut(i)[start..end];
                for j in 0..=abs_pos {
                    let p = scores[j];
                    let v_row = &cache.v_row(j)[start..end];
                    for d in 0..head_dim {
                        out_row[d] += p * v_row[d];
                    }
                }
            }
        }

        matmul_bias(&concat_heads, &self.w_o, Some(&self.b_o))
    }
}

struct MLP {
    w1: Tensor,
    b1: Vec<f32>,
    w2: Tensor,
    b2: Vec<f32>,
}

impl MLP {
    fn forward(&self, x: &Tensor) -> Tensor {
        let mut h = matmul_bias(x, &self.w1, Some(&self.b1));
        gelu_inplace(&mut h);
        matmul_bias(&h, &self.w2, Some(&self.b2))
    }
}

struct TransformerBlock {
    ln1_g: Vec<f32>,
    ln1_b: Vec<f32>,
    attn: CausalSelfAttention,
    ln2_g: Vec<f32>,
    ln2_b: Vec<f32>,
    mlp: MLP,
}

impl TransformerBlock {
    fn forward(&self, x: &Tensor, cache: &mut LayerCache) -> Tensor {
        let h1 = self.attn.forward(&layer_norm(x, &self.ln1_g, &self.ln1_b), cache);
        let x = add_tensors(x, &h1);
        let h2 = self.mlp.forward(&layer_norm(&x, &self.ln2_g, &self.ln2_b));
        add_tensors(&x, &h2)
    }
}

struct GenStats {
    prompt_tokens: usize,
    prefill_ms: f64,
    generated_tokens: usize,
    decode_ms: f64,
}

/// Hyperparameters for `GPT2::train_on_tokens`.
struct TrainConfig {
    chunk_len: usize,
    max_chunks: usize,
    epochs: usize,
    lr: f32,
    lr_decay: f32,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self { chunk_len: 64, max_chunks: 16, epochs: 20, lr: 0.025, lr_decay: 0.7 }
    }
}

struct GPT2 {
    ctx_len: usize,
    d_model: usize,
    eos_id: usize,
    // Tied input/output embedding matrix: the LM head is `wte` itself (GPT-2 style),
    // so SGD on the output head also trains the input embeddings.
    wte: Tensor,
    lm_head_bias: Vec<f32>,
    wpe: Tensor,
    blocks: Vec<TransformerBlock>,
    ln_f_g: Vec<f32>,
    ln_f_b: Vec<f32>,
}

impl GPT2 {
    fn from_safetensors<R: Read + Seek>(reader: R, eos_id: usize) -> io::Result<Self> {
        let mut st = SafeTensors::from_reader(reader)?;

        let wte_shape = &st
            .tensors
            .get("wte.weight")
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Missing wte.weight in Safetensors"))?
            .shape;
        let wpe_shape = &st
            .tensors
            .get("wpe.weight")
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Missing wpe.weight in Safetensors"))?
            .shape;

        let (vocab_size, d_model) = (wte_shape[0], wte_shape[1]);
        let ctx_len = wpe_shape[0];

        let mut n_layers = 0;
        while st.tensors.contains_key(&format!("h.{}.ln_1.weight", n_layers)) {
            n_layers += 1;
        }

        let n_heads = if d_model >= 64 { d_model / 64 } else { 2 };

        println!(
            "Detected model config: layers={}, d_model={}, n_heads={}, ctx_len={}, vocab={}",
            n_layers, d_model, n_heads, ctx_len, vocab_size
        );

        let wte = st.load_2d("wte.weight", vocab_size, d_model)?;
        let wpe = st.load_2d("wpe.weight", ctx_len, d_model)?;
        let ln_f_g = st.load_1d("ln_f.weight")?;
        let ln_f_b = st.load_1d("ln_f.bias")?;

        let mut blocks = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let c_attn_w = st.load_2d(&format!("h.{}.attn.c_attn.weight", i), d_model, 3 * d_model)?;
            let c_attn_b = st.load_1d(&format!("h.{}.attn.c_attn.bias", i))?;

            let mut w_q = Tensor::zeros(d_model, d_model);
            let mut w_k = Tensor::zeros(d_model, d_model);
            let mut w_v = Tensor::zeros(d_model, d_model);
            for r in 0..d_model {
                let src = c_attn_w.row(r);
                w_q.row_mut(r).copy_from_slice(&src[0..d_model]);
                w_k.row_mut(r).copy_from_slice(&src[d_model..2 * d_model]);
                w_v.row_mut(r).copy_from_slice(&src[2 * d_model..3 * d_model]);
            }

            let attn = CausalSelfAttention {
                n_heads,
                w_q,
                b_q: c_attn_b[0..d_model].to_vec(),
                w_k,
                b_k: c_attn_b[d_model..2 * d_model].to_vec(),
                w_v,
                b_v: c_attn_b[2 * d_model..3 * d_model].to_vec(),
                w_o: st.load_2d(&format!("h.{}.attn.c_proj.weight", i), d_model, d_model)?,
                b_o: st.load_1d(&format!("h.{}.attn.c_proj.bias", i))?,
            };

            let mlp = MLP {
                w1: st.load_2d(&format!("h.{}.mlp.c_fc.weight", i), d_model, 4 * d_model)?,
                b1: st.load_1d(&format!("h.{}.mlp.c_fc.bias", i))?,
                w2: st.load_2d(&format!("h.{}.mlp.c_proj.weight", i), 4 * d_model, d_model)?,
                b2: st.load_1d(&format!("h.{}.mlp.c_proj.bias", i))?,
            };

            blocks.push(TransformerBlock {
                ln1_g: st.load_1d(&format!("h.{}.ln_1.weight", i))?,
                ln1_b: st.load_1d(&format!("h.{}.ln_1.bias", i))?,
                attn,
                ln2_g: st.load_1d(&format!("h.{}.ln_2.weight", i))?,
                ln2_b: st.load_1d(&format!("h.{}.ln_2.bias", i))?,
                mlp,
            });
        }

        Ok(Self {
            ctx_len,
            d_model,
            eos_id,
            lm_head_bias: vec![0.0; vocab_size],
            wte,
            wpe,
            blocks,
            ln_f_g,
            ln_f_b,
        })
    }

    fn hidden_states_cached(&self, idx: &[usize], cache: &mut KvCache) -> Tensor {
        let pos_offset = cache.len();
        let seq_len = idx.len();
        assert!(pos_offset + seq_len <= self.ctx_len, "Context length exceeded");

        let mut x = Tensor::zeros(seq_len, self.d_model);
        for (i, &tok) in idx.iter().enumerate() {
            let tok_emb = self.wte.row(tok);
            let pos_emb = self.wpe.row(pos_offset + i);
            let out_row = x.row_mut(i);
            for d in 0..self.d_model {
                out_row[d] = tok_emb[d] + pos_emb[d];
            }
        }

        for (i, block) in self.blocks.iter().enumerate() {
            x = block.forward(&x, &mut cache.layers[i]);
        }

        layer_norm(&x, &self.ln_f_g, &self.ln_f_b)
    }

    fn forward_cached(&self, idx: &[usize], cache: &mut KvCache) -> Tensor {
        let x = self.hidden_states_cached(idx, cache);
        let last_hidden = Tensor::from_vec(1, self.d_model, x.row(idx.len() - 1).to_vec());
        matmul_t_bias(&last_hidden, &self.wte, &self.lm_head_bias)
    }

    /// Trains the tied output projection (= `wte`) + bias across evenly spaced corpus chunks
    fn train_on_tokens(&mut self, tokens: &[usize], cfg: &TrainConfig) {
        let chunk_len = self.ctx_len.min(cfg.chunk_len);
        let total_chunks = (tokens.len() / chunk_len).max(1);
        let step_stride = (total_chunks / cfg.max_chunks).max(1);

        let chunks: Vec<&[usize]> = tokens
            .chunks(chunk_len)
            .step_by(step_stride)
            .filter(|c| c.len() >= 4)
            .take(cfg.max_chunks)
            .collect();

        if chunks.is_empty() {
            return;
        }

        let mut cache = KvCache::new(self.blocks.len(), self.d_model);
        let vocab_size = self.wte.rows;

        for epoch in 0..cfg.epochs {
            let mut total_loss = 0.0f32;
            let mut total_preds = 0usize;
            let cur_lr = cfg.lr * (1.0 - cfg.lr_decay * (epoch as f32 / cfg.epochs.max(1) as f32));

            for chunk in &chunks {
                cache.clear();
                let inputs = &chunk[..chunk.len() - 1];
                let targets = &chunk[1..];

                let hidden = self.hidden_states_cached(inputs, &mut cache);
                let logits = matmul_t_bias(&hidden, &self.wte, &self.lm_head_bias);

                for (t, &target_id) in targets.iter().enumerate() {
                    let mut probs = logits.row(t).to_vec();
                    softmax_inplace(&mut probs);

                    let p_target = probs[target_id].max(1e-9);
                    total_loss -= p_target.ln();
                    total_preds += 1;

                    let h_t = hidden.row(t);

                    for v in 0..vocab_size {
                        let grad = (if v == target_id {
                            probs[v] - 1.0
                        } else {
                            probs[v]
                        })
                        .clamp(-1.0, 1.0);

                        if grad.abs() > 1e-6 {
                            let step = cur_lr * grad;
                            self.lm_head_bias[v] -= step;
                            // `wte` is the tied LM head: this update trains the
                            // input embeddings at the same time.
                            let w_row = self.wte.row_mut(v);
                            for d in 0..self.d_model {
                                w_row[d] -= step * h_t[d];
                            }
                        }
                    }
                }
            }

            if epoch == 0 || (epoch + 1) % 5 == 0 || epoch + 1 == cfg.epochs {
                println!(
                    "  [Train Epoch {:>2}/{}] avg cross-entropy loss: {:.4}",
                    epoch + 1,
                    cfg.epochs,
                    total_loss / total_preds.max(1) as f32
                );
            }
        }
    }

    fn generate_with_cache<F>(
        &self,
        new_tokens: &[usize],
        cache: &mut KvCache,
        max_new: usize,
        temp: f32,
        top_k: usize,
        top_p: f32,
        rng: &mut Rng,
        mut on_tok: F,
    ) -> GenStats
    where
        F: FnMut(usize),
    {
        let t_prefill = Instant::now();
        let mut logits = self.forward_cached(new_tokens, cache);
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let t_decode = Instant::now();
        let mut generated_tokens = 0;

        for _ in 0..max_new {
            let next_tok = sample_top_k_top_p(logits.row(0), temp, top_k, top_p, rng);
            generated_tokens += 1;

            on_tok(next_tok);
            if next_tok == self.eos_id || cache.len() >= self.ctx_len {
                break;
            }

            logits = self.forward_cached(&[next_tok], cache);
        }
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;

        GenStats {
            prompt_tokens: new_tokens.len(),
            prefill_ms,
            generated_tokens,
            decode_ms,
        }
    }
}

// --- Pure Rust Byte-Level BPE Tokenizer ---
struct BpeTokenizer {
    encoder: HashMap<String, usize>,
    decoder: Vec<String>,
    bpe_ranks: HashMap<(String, String), usize>,
    byte_to_unicode: [char; 256],
    unicode_to_byte: HashMap<char, u8>,
}

impl BpeTokenizer {
    fn from_strings(vocab_str: &str, merges_str: &str) -> Self {
        let mut bs: Vec<u8> = (b'!'..=b'~').chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
        let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
        let mut n = 0u32;
        for b in 0..=255u8 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        let mut byte_to_unicode = ['\0'; 256];
        let mut unicode_to_byte = HashMap::new();
        for (&b, &c) in bs.iter().zip(cs.iter()) {
            let ch = char::from_u32(c).unwrap();
            byte_to_unicode[b as usize] = ch;
            unicode_to_byte.insert(ch, b);
        }

        let encoder = Self::parse_vocab_json(vocab_str);
        let mut decoder = vec![String::new(); encoder.len()];
        for (k, &v) in &encoder {
            decoder[v] = k.clone();
        }

        let mut bpe_ranks = HashMap::new();
        for (rank, line) in merges_str.lines().skip(1).enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                bpe_ranks.insert((a.to_string(), b.to_string()), rank);
            }
        }

        Self { encoder, decoder, bpe_ranks, byte_to_unicode, unicode_to_byte }
    }

    fn parse_vocab_json(s: &str) -> HashMap<String, usize> {
        let mut map = HashMap::new();
        let bytes = s.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'"' {
                i += 1;
                let mut key = String::new();
                while i < bytes.len() && bytes[i] != b'"' {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 1;
                        match bytes[i] {
                            b'"' => key.push('"'),
                            b'\\' => key.push('\\'),
                            b'n' => key.push('\n'),
                            b'r' => key.push('\r'),
                            b't' => key.push('\t'),
                            b'u' if i + 4 < bytes.len() => {
                                let hex = std::str::from_utf8(&bytes[i + 1..i + 5]).unwrap();
                                let mut advance = 4;
                                if let Ok(code) = u32::from_str_radix(hex, 16) {
                                    if (0xD800..0xDC00).contains(&code) {
                                        // High surrogate: pair with a following \uDC00..\uDFFF
                                        if bytes.get(i + 5) == Some(&b'\\')
                                            && bytes.get(i + 6) == Some(&b'u')
                                        {
                                            if let Some(lo_bytes) = bytes.get(i + 7..i + 11) {
                                                if let Ok(lo) = u32::from_str_radix(
                                                    std::str::from_utf8(lo_bytes).unwrap_or(""),
                                                    16,
                                                ) {
                                                    if (0xDC00..0xE000).contains(&lo) {
                                                        let cp = 0x10000
                                                            + ((code - 0xD800) << 10)
                                                            + (lo - 0xDC00);
                                                        if let Some(ch) = char::from_u32(cp) {
                                                            key.push(ch);
                                                        }
                                                        advance = 10;
                                                    }
                                                }
                                            }
                                        }
                                    } else if let Some(ch) = char::from_u32(code) {
                                        key.push(ch);
                                    }
                                }
                                i += advance;
                            }
                            other => key.push(other as char),
                        }
                    } else {
                        let ch_str = std::str::from_utf8(&bytes[i..]).unwrap();
                        let ch = ch_str.chars().next().unwrap();
                        key.push(ch);
                        i += ch.len_utf8() - 1;
                    }
                    i += 1;
                }
                i += 1;
                while i < bytes.len() && (bytes[i] == b':' || bytes[i] == b' ') {
                    i += 1;
                }
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if start < i {
                    let id: usize = std::str::from_utf8(&bytes[start..i]).unwrap().parse().unwrap();
                    map.insert(key, id);
                }
            }
            i += 1;
        }
        map
    }

    fn bpe(&self, token: &str) -> Vec<String> {
        let mut word: Vec<String> = token.chars().map(|c| c.to_string()).collect();
        if word.len() <= 1 {
            return word;
        }

        loop {
            let mut best_pair = None;
            let mut best_rank = usize::MAX;

            for i in 0..word.len() - 1 {
                let pair = (word[i].clone(), word[i + 1].clone());
                if let Some(&rank) = self.bpe_ranks.get(&pair) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = Some(pair);
                    }
                }
            }

            let Some((first, second)) = best_pair else { break };
            let mut new_word = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == first && word[i + 1] == second {
                    new_word.push(format!("{}{}", first, second));
                    i += 2;
                } else {
                    new_word.push(word[i].clone());
                    i += 1;
                }
            }
            word = new_word;
            if word.len() == 1 {
                break;
            }
        }
        word
    }

    fn encode(&self, text: &str) -> Vec<usize> {
        let mut chunks = Vec::new();
        let mut current = String::new();
        for ch in text.chars() {
            if ch == ' ' && !current.is_empty() {
                chunks.push(current);
                current = String::from(' ');
            } else if ch == '\n' {
                if !current.is_empty() {
                    chunks.push(current);
                    current = String::new();
                }
                chunks.push(String::from('\n'));
            } else {
                current.push(ch);
            }
        }
        if !current.is_empty() {
            chunks.push(current);
        }

        let mut ids = Vec::new();
        let mut skipped = 0usize;
        for chunk in chunks {
            let encoded_unicode: String = chunk
                .as_bytes()
                .iter()
                .map(|&b| self.byte_to_unicode[b as usize])
                .collect();
            for bpe_tok in self.bpe(&encoded_unicode) {
                if let Some(&id) = self.encoder.get(&bpe_tok) {
                    ids.push(id);
                } else {
                    // Vocab mismatch: surface it instead of silently dropping text.
                    skipped += 1;
                }
            }
        }
        if skipped > 0 {
            eprintln!("[tokenizer] skipped {} BPE piece(s) missing from vocab", skipped);
        }
        ids
    }

    fn decode(&self, ids: &[usize]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if id < self.decoder.len() {
                for ch in self.decoder[id].chars() {
                    if let Some(&b) = self.unicode_to_byte.get(&ch) {
                        bytes.push(b);
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

// ============================================================================
// Harvest Playground Pre-Compiled Crates, Cargo.lock & Registry Sources
// ============================================================================
fn harvest_playground_crates() -> (String, usize) {
    let mut corpus = String::new();
    let mut crate_names: Vec<String> = Vec::new();

    // 1. Scan `target/release/deps/` where Playground stores pre-compiled .rlib files
    if let Ok(exe_path) = env::current_exe() {
        if let Some(release_dir) = exe_path.parent() {
            for dir in [release_dir.join("deps"), release_dir.to_path_buf()] {
                if let Ok(entries) = fs::read_dir(dir) {
                    for entry in entries.flatten() {
                        let fname = entry.file_name().to_string_lossy().into_owned();
                        if fname.starts_with("lib")
                            && (fname.ends_with(".rlib") || fname.ends_with(".so"))
                        {
                            if let Some((crate_part, _)) = fname[3..].rsplit_once('-') {
                                if crate_part != "playground"
                                    && !crate_names.contains(&crate_part.to_string())
                                {
                                    crate_names.push(crate_part.to_string());
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Also parse `/playground/Cargo.lock` if present
    for lock_path in ["Cargo.lock", "/playground/Cargo.lock"] {
        if let Ok(lock_str) = fs::read_to_string(lock_path) {
            for line in lock_str.lines() {
                if let Some(rest) = line.strip_prefix("name = \"") {
                    if let Some(name) = rest.strip_suffix('"') {
                        let norm = name.replace('-', "_");
                        if norm != "playground" && !crate_names.contains(&norm) {
                            crate_names.push(norm);
                        }
                    }
                }
            }
        }
    }

    crate_names.sort();

    for name in &crate_names {
        corpus.push_str(&format!(
            "use {name}::*;\nextern crate {name};\npub fn init_{name}() -> &'static str {{ \"{name}\" }}\n",
            name = name
        ));
    }

    // 3. Check if Cargo registry unpacked source files exist under CARGO_HOME
    let cargo_home = env::var("CARGO_HOME").unwrap_or_else(|_| "/root/.cargo".to_string());
    let registry_src = Path::new(&cargo_home).join("registry").join("src");
    if let Ok(registries) = fs::read_dir(&registry_src) {
        for reg in registries.flatten() {
            if let Ok(crates) = fs::read_dir(reg.path()) {
                for krate in crates.flatten().take(10) {
                    let lib_rs = krate.path().join("src").join("lib.rs");
                    if let Ok(src) = fs::read_to_string(&lib_rs) {
                        let snippet: String = src.chars().take(1200).collect();
                        corpus.push_str(&snippet);
                        corpus.push('\n');
                    }
                }
            }
        }
    }

    // 4. Include our own `main.rs` source code so rich Rust syntax is always included
    let self_src = include_str!("main.rs");
    let self_excerpt: String = self_src.chars().take(3000).collect();
    corpus.push_str(&self_excerpt);

    (corpus, crate_names.len())
}

// --- Build Model & BPE Tokenizer Dynamically from Harvested Corpus ---
fn build_model_from_corpus(corpus: &str) -> (Vec<u8>, String, String, usize) {
    let mut bs: Vec<u8> = (b'!'..=b'~').chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2u = ['\0'; 256];
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        b2u[b as usize] = char::from_u32(c).unwrap();
    }

    let mut vocab_entries = Vec::new();
    for id in 0..256usize {
        let ch = b2u[id];
        let escaped = match ch {
            '"' => "\\\"".to_string(),
            '\\' => "\\\\".to_string(),
            _ => ch.to_string(),
        };
        vocab_entries.push(format!("\"{}\":{}", escaped, id));
    }

    let mut words: Vec<Vec<String>> = corpus
        .split_inclusive(|c: char| c == ' ' || c == '\n')
        .map(|chunk| {
            chunk
                .as_bytes()
                .iter()
                .map(|&b| b2u[b as usize].to_string())
                .collect()
        })
        .collect();

    let mut merges_str = String::from("#version: 0.2\n");
    let mut next_id = 256usize;

    for _ in 0..128 {
        let mut pair_counts: HashMap<(String, String), usize> = HashMap::new();
        for w in &words {
            for i in 0..w.len().saturating_sub(1) {
                *pair_counts.entry((w[i].clone(), w[i + 1].clone())).or_insert(0) += 1;
            }
        }
        let Some(((a, b), count)) = pair_counts.into_iter().max_by_key(|&(_, c)| c) else {
            break;
        };
        if count < 2 {
            break;
        }

        let merged = format!("{}{}", a, b);
        let esc_a = a.replace('\\', "\\\\").replace('"', "\\\"");
        let esc_b = b.replace('\\', "\\\\").replace('"', "\\\"");
        let esc_m = merged.replace('\\', "\\\\").replace('"', "\\\"");

        merges_str.push_str(&format!("{} {}\n", esc_a, esc_b));
        vocab_entries.push(format!("\"{}\":{}", esc_m, next_id));
        next_id += 1;

        for w in &mut words {
            let mut i = 0;
            let mut new_w = Vec::with_capacity(w.len());
            while i < w.len() {
                if i + 1 < w.len() && w[i] == a && w[i + 1] == b {
                    new_w.push(merged.clone());
                    i += 2;
                } else {
                    new_w.push(w[i].clone());
                    i += 1;
                }
            }
            *w = new_w;
        }
    }

    let eos_id = next_id;
    vocab_entries.push(format!("\"<|endoftext|>\":{}", eos_id));
    let vocab_size = eos_id + 1;
    let vocab_json = format!("{{{}}}", vocab_entries.join(","));

    let n_layers = 2;
    let d_model = 64;
    let ctx_len = 128;
    let mut rng = Rng::new(42);

    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut add_tensor = |name: String, shape: Vec<usize>, data: Vec<f32>| {
        tensors.push((name, shape, data));
    };

    let rand_vec = |rng: &mut Rng, len: usize, scale: f32| -> Vec<f32> {
        (0..len).map(|_| rng.next_signed_f32(scale)).collect()
    };

    add_tensor("wte.weight".into(), vec![vocab_size, d_model], rand_vec(&mut rng, vocab_size * d_model, 0.15));
    add_tensor("wpe.weight".into(), vec![ctx_len, d_model], rand_vec(&mut rng, ctx_len * d_model, 0.05));
    add_tensor("ln_f.weight".into(), vec![d_model], vec![1.0; d_model]);
    add_tensor("ln_f.bias".into(), vec![d_model], vec![0.0; d_model]);

    for i in 0..n_layers {
        add_tensor(format!("h.{}.ln_1.weight", i), vec![d_model], vec![1.0; d_model]);
        add_tensor(format!("h.{}.ln_1.bias", i), vec![d_model], vec![0.0; d_model]);
        add_tensor(
            format!("h.{}.attn.c_attn.weight", i),
            vec![d_model, 3 * d_model],
            rand_vec(&mut rng, d_model * 3 * d_model, 0.08),
        );
        add_tensor(format!("h.{}.attn.c_attn.bias", i), vec![3 * d_model], vec![0.0; 3 * d_model]);
        add_tensor(
            format!("h.{}.attn.c_proj.weight", i),
            vec![d_model, d_model],
            rand_vec(&mut rng, d_model * d_model, 0.08),
        );
        add_tensor(format!("h.{}.attn.c_proj.bias", i), vec![d_model], vec![0.0; d_model]);

        add_tensor(format!("h.{}.ln_2.weight", i), vec![d_model], vec![1.0; d_model]);
        add_tensor(format!("h.{}.ln_2.bias", i), vec![d_model], vec![0.0; d_model]);
        add_tensor(
            format!("h.{}.mlp.c_fc.weight", i),
            vec![d_model, 4 * d_model],
            rand_vec(&mut rng, d_model * 4 * d_model, 0.08),
        );
        add_tensor(format!("h.{}.mlp.c_fc.bias", i), vec![4 * d_model], vec![0.0; 4 * d_model]);
        add_tensor(
            format!("h.{}.mlp.c_proj.weight", i),
            vec![4 * d_model, d_model],
            rand_vec(&mut rng, 4 * d_model * d_model, 0.08),
        );
        add_tensor(format!("h.{}.mlp.c_proj.bias", i), vec![d_model], vec![0.0; d_model]);
    }

    let mut header_entries = Vec::new();
    let mut raw_bytes = Vec::new();
    for (name, shape, data) in &tensors {
        let start = raw_bytes.len();
        for &val in data {
            raw_bytes.extend_from_slice(&val.to_le_bytes());
        }
        let end = raw_bytes.len();
        let shape_str = shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
        header_entries.push(format!(
            "\"{}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            name, shape_str, start, end
        ));
    }
    let header_json = format!("{{{}}}", header_entries.join(","));
    let header_bytes = header_json.as_bytes();

    let mut safetensors_buf = Vec::with_capacity(8 + header_bytes.len() + raw_bytes.len());
    safetensors_buf.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    safetensors_buf.extend_from_slice(header_bytes);
    safetensors_buf.extend_from_slice(&raw_bytes);

    (safetensors_buf, vocab_json, merges_str, eos_id)
}

fn print_stats(stats: &GenStats, total_ctx_used: usize, max_ctx: usize) {
    let prefill_tps = if stats.prefill_ms > 0.0 {
        (stats.prompt_tokens as f64) / (stats.prefill_ms / 1000.0)
    } else {
        0.0
    };
    let decode_tps = if stats.decode_ms > 0.0 {
        (stats.generated_tokens as f64) / (stats.decode_ms / 1000.0)
    } else {
        0.0
    };
    eprintln!(
        "\n[Prefill: {} tok in {:.1}ms ({:.1} tok/s) | Decode: {} tok in {:.1}ms ({:.1} tok/s) | KV-Cache: {}/{}]",
        stats.prompt_tokens,
        stats.prefill_ms,
        prefill_tps,
        stats.generated_tokens,
        stats.decode_ms,
        decode_tps,
        total_ctx_used,
        max_ctx
    );
}

// ============================================================================
// Playground Entrypoint: Harvests Crates -> Trains GPT-2 -> Generates Code
// ============================================================================
fn main() -> io::Result<()> {
    let t_start = Instant::now();
    let (corpus, num_crates) = harvest_playground_crates();
    println!(
        "Harvested {} pre-compiled Playground crates ({} bytes training corpus).",
        num_crates,
        corpus.len()
    );

    let (safetensors_bytes, vocab_json, merges_str, eos_id) = build_model_from_corpus(&corpus);
    let tokenizer = BpeTokenizer::from_strings(&vocab_json, &merges_str);
    let mut model = GPT2::from_safetensors(Cursor::new(safetensors_bytes), eos_id)?;

    let train_tokens = tokenizer.encode(&corpus);
    println!(
        "Tokenized training corpus into {} BPE tokens. Training output head...",
        train_tokens.len()
    );

    model.train_on_tokens(&train_tokens, &TrainConfig::default());
    println!("Training complete in {:.2}s.", t_start.elapsed().as_secs_f64());

    let prompt = "use";
    let prompt_ids = tokenizer.encode(prompt);

    let mut rng = Rng::new(1337);
    let mut cache = KvCache::new(model.blocks.len(), model.d_model);

    print!("\nGenerated completion:\n{}", prompt);
    io::stdout().flush()?;

    let stats = model.generate_with_cache(
        &prompt_ids,
        &mut cache,
        64,   // max_tokens
        0.4,  // temperature
        8,    // top_k
        0.9,  // top_p
        &mut rng,
        |tok_id| {
            print!("{}", tokenizer.decode(&[tok_id]));
            let _ = io::stdout().flush();
        },
    );
    println!();
    print_stats(&stats, cache.len(), model.ctx_len);

    Ok(())
}

// ============================================================================
// LOCAL_CLI_AND_DOWNLOADER (Commented out for Rust Playground)
// Uncomment this block and rename `local_main` -> `main` for local execution.
// ============================================================================
/*
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::process::Command;

fn ensure_gpt2_files(model_name: &str) -> io::Result<(String, String, String)> {
    let repo = match model_name {
        "gpt2" | "small" => "openai-community/gpt2",
        "gpt2-medium" | "medium" => "openai-community/gpt2-medium",
        "gpt2-large" | "large" => "openai-community/gpt2-large",
        "gpt2-xl" | "xl" => "openai-community/gpt2-xl",
        other => other,
    };

    let safe_prefix = repo.replace('/', "_");
    let weights_path = format!("{}_model.safetensors", safe_prefix);
    let vocab_path = format!("{}_vocab.json", safe_prefix);
    let merges_path = format!("{}_merges.txt", safe_prefix);

    let downloads = [
        ("model.safetensors", &weights_path),
        ("vocab.json", &vocab_path),
        ("merges.txt", &merges_path),
    ];

    for (remote_file, local_path) in downloads {
        if repo == "openai-community/gpt2" && Path::new(remote_file).exists() {
            continue;
        }
        if !Path::new(local_path).exists() {
            let url = format!("https://huggingface.co/{}/resolve/main/{}", repo, remote_file);
            println!("Downloading {} -> {}...", url, local_path);
            let status = Command::new("curl")
                .args(["-L", "--progress-bar", &url, "-o", local_path])
                .status()?;
            if !status.success() {
                return Err(io::Error::new(
                    io::ErrorKind::Other,
                    format!("Failed to download {}", url),
                ));
            }
        }
    }

    if repo == "openai-community/gpt2"
        && Path::new("model.safetensors").exists()
        && Path::new("vocab.json").exists()
        && Path::new("merges.txt").exists()
    {
        Ok((
            "model.safetensors".to_string(),
            "vocab.json".to_string(),
            "merges.txt".to_string(),
        ))
    } else {
        Ok((weights_path, vocab_path, merges_path))
    }
}

struct CliArgs {
    model: String,
    prompt: String,
    max_tokens: usize,
    temp: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    repl: bool,
}

impl CliArgs {
    fn parse() -> Self {
        let mut args = Self {
            model: "gpt2".to_string(),
            prompt: "In a shocking finding, scientists discovered a herd of unicorns living in a remote, previously unexplored valley".to_string(),
            max_tokens: 80,
            temp: 0.8,
            top_k: 40,
            top_p: 0.9,
            seed: 1337,
            repl: false,
        };

        let argv: Vec<String> = env::args().collect();
        let mut i = 1;
        while i < argv.len() {
            match argv[i].as_str() {
                "--model" | "-m" if i + 1 < argv.len() => {
                    args.model = argv[i + 1].clone();
                    i += 1;
                }
                "--prompt" | "-p" if i + 1 < argv.len() => {
                    args.prompt = argv[i + 1].clone();
                    i += 1;
                }
                "--max-tokens" | "-n" if i + 1 < argv.len() => {
                    args.max_tokens = argv[i + 1].parse().expect("Invalid --max-tokens");
                    i += 1;
                }
                "--temp" | "-t" if i + 1 < argv.len() => {
                    args.temp = argv[i + 1].parse().expect("Invalid --temp");
                    i += 1;
                }
                "--top-k" | "-k" if i + 1 < argv.len() => {
                    args.top_k = argv[i + 1].parse().expect("Invalid --top-k");
                    i += 1;
                }
                "--top-p" if i + 1 < argv.len() => {
                    args.top_p = argv[i + 1].parse().expect("Invalid --top-p");
                    i += 1;
                }
                "--seed" | "-s" if i + 1 < argv.len() => {
                    args.seed = argv[i + 1].parse().expect("Invalid --seed");
                    i += 1;
                }
                "--repl" | "-i" => {
                    args.repl = true;
                }
                "--help" | "-h" => {
                    println!(
                        "Usage: gpt2 [OPTIONS]\n\
                         \n\
                         Options:\n\
                         \t-m, --model <NAME>       gpt2, gpt2-medium, gpt2-large, gpt2-xl (default: gpt2)\n\
                         \t-p, --prompt <TEXT>      Input prompt for single-shot mode\n\
                         \t-n, --max-tokens <INT>   Tokens to generate per turn (default: 80)\n\
                         \t-t, --temp <FLOAT>       Sampling temperature, 0 for greedy (default: 0.8)\n\
                         \t-k, --top-k <INT>        Top-k filtering, 0 to disable (default: 40)\n\
                         \t    --top-p <FLOAT>      Top-p nucleus filtering (default: 0.9)\n\
                         \t-s, --seed <INT>         PRNG seed (default: 1337)\n\
                         \t-i, --repl               Interactive REPL mode keeping KV-cache across turns"
                    );
                    std::process::exit(0);
                }
                other => {
                    eprintln!("Unknown argument: {} (use --help for usage)", other);
                    std::process::exit(1);
                }
            }
            i += 1;
        }
        args
    }
}

fn local_main() -> io::Result<()> {
    let args = CliArgs::parse();
    let (weights_path, vocab_path, merges_path) = ensure_gpt2_files(&args.model)?;

    let t_load = Instant::now();
    println!("Loading {} (threads: {})...", args.model, num_threads());

    let vocab_str = fs::read_to_string(&vocab_path)?;
    let merges_str = fs::read_to_string(&merges_path)?;
    let tokenizer = BpeTokenizer::from_strings(&vocab_str, &merges_str);

    let file = BufReader::new(File::open(&weights_path)?);
    let model = GPT2::from_safetensors(file, 50256)?;
    println!("Loaded in {:.2}s.", t_load.elapsed().as_secs_f64());

    let mut rng = Rng::new(args.seed);
    let mut cache = KvCache::new(model.blocks.len(), model.d_model);

    if args.repl {
        println!("\nEntering interactive REPL mode (KV-cache persists across turns).");
        println!("Commands: /reset (clear KV-cache), /quit (exit)\n");

        let stdin = io::stdin();
        loop {
            print!("> ");
            io::stdout().flush()?;

            let mut line = String::new();
            if stdin.lock().read_line(&mut line)? == 0 {
                break;
            }
            let input = line.trim_end_matches(&['\r', '\n'][..]);
            if input.is_empty() {
                continue;
            }
            if input == "/quit" || input == "/exit" {
                break;
            }
            if input == "/reset" {
                cache.clear();
                println!("[KV-Cache cleared]");
                continue;
            }

            let formatted_input = if cache.len() > 0 {
                format!("\n{}", input)
            } else {
                input.to_string()
            };

            let prompt_ids = tokenizer.encode(&formatted_input);
            if cache.len() + prompt_ids.len() >= model.ctx_len {
                println!(
                    "[Context window full ({} tokens). Automatically resetting KV-cache.]",
                    model.ctx_len
                );
                cache.clear();
            }

            let stats = model.generate_with_cache(
                &prompt_ids,
                &mut cache,
                args.max_tokens,
                args.temp,
                args.top_k,
                args.top_p,
                &mut rng,
                |tok_id| {
                    print!("{}", tokenizer.decode(&[tok_id]));
                    let _ = io::stdout().flush();
                },
            );
            println!();
            print_stats(&stats, cache.len(), model.ctx_len);
        }
    } else {
        let prompt_ids = tokenizer.encode(&args.prompt);
        print!("\n{}", args.prompt);
        io::stdout().flush()?;

        let stats = model.generate_with_cache(
            &prompt_ids,
            &mut cache,
            args.max_tokens,
            args.temp,
            args.top_k,
            args.top_p,
            &mut rng,
            |tok_id| {
                print!("{}", tokenizer.decode(&[tok_id]));
                let _ = io::stdout().flush();
            },
        );
        println!();
        print_stats(&stats, cache.len(), model.ctx_len);
    }

    Ok(())
}
*/