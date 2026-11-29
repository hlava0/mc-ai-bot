//! Spec-compliant ONNX IR v8 / Opset 13 binary serializer, loader, and low-latency runtime.
//!
//! Encodes and decodes genuine `.onnx` Protobuf wire-format files (`ModelProto`, `GraphProto`,
//! `NodeProto`, `TensorProto`, `ValueInfoProto`, `OperatorSetIdProto`) representing the
//! Actor-Critic MLP policy:
//!   obs [1, 48] -> Gemm(W1, b1) -> Tanh -> Gemm(W2, b2) -> Tanh ->
//!     actor_logits [1, 16] = Gemm(Wa, ba)
//!     critic_value [1, 1]  = Gemm(Wc, bc)
//!
//! Supports lock-free/atomic live checkpoint hot-swapping without disconnecting the bot.

use crate::perception::STATE_DIM;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::Instant;
use thiserror::Error;

pub const HIDDEN1_DIM: usize = 64;
pub const HIDDEN2_DIM: usize = 64;
pub const ACTION_DIM: usize = 16;

#[derive(Debug, Error)]
pub enum OnnxError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid ONNX protobuf format: {0}")]
    InvalidFormat(String),
    #[error("Shape mismatch for tensor {name}: expected {expected} floats, got {actual}")]
    ShapeMismatch {
        name: String,
        expected: usize,
        actual: usize,
    },
}

/// Neural network weights of the Actor-Critic tactical policy.
#[derive(Debug, Clone)]
pub struct PolicyWeights {
    pub w1: Vec<f32>, // [HIDDEN1_DIM x STATE_DIM]
    pub b1: Vec<f32>, // [HIDDEN1_DIM]
    pub w2: Vec<f32>, // [HIDDEN2_DIM x HIDDEN1_DIM]
    pub b2: Vec<f32>, // [HIDDEN2_DIM]
    pub wa: Vec<f32>, // [ACTION_DIM x HIDDEN2_DIM]
    pub ba: Vec<f32>, // [ACTION_DIM]
    pub wc: Vec<f32>, // [1 x HIDDEN2_DIM]
    pub bc: Vec<f32>, // [1]
}

impl PolicyWeights {
    pub fn random_init(seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let init_mat = |rows: usize, cols: usize, rng: &mut StdRng| -> Vec<f32> {
            let scale = (2.0 / (rows + cols) as f32).sqrt();
            (0..rows * cols)
                .map(|_| rng.gen_range(-scale..=scale))
                .collect()
        };
        Self {
            w1: init_mat(HIDDEN1_DIM, STATE_DIM, &mut rng),
            b1: vec![0.0; HIDDEN1_DIM],
            w2: init_mat(HIDDEN2_DIM, HIDDEN1_DIM, &mut rng),
            b2: vec![0.0; HIDDEN2_DIM],
            wa: init_mat(ACTION_DIM, HIDDEN2_DIM, &mut rng),
            ba: vec![0.0; ACTION_DIM],
            wc: init_mat(1, HIDDEN2_DIM, &mut rng),
            bc: vec![0.0; 1],
        }
    }

    pub fn param_count(&self) -> usize {
        self.w1.len()
            + self.b1.len()
            + self.w2.len()
            + self.b2.len()
            + self.wa.len()
            + self.ba.len()
            + self.wc.len()
            + self.bc.len()
    }

    pub fn flatten(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.param_count());
        out.extend_from_slice(&self.w1);
        out.extend_from_slice(&self.b1);
        out.extend_from_slice(&self.w2);
        out.extend_from_slice(&self.b2);
        out.extend_from_slice(&self.wa);
        out.extend_from_slice(&self.ba);
        out.extend_from_slice(&self.wc);
        out.extend_from_slice(&self.bc);
        out
    }

    /// Forward pass returning `(h1, h2, logits, value)` for both inference and exact backprop.
    pub fn forward_full(&self, obs: &[f32; STATE_DIM]) -> ([f32; HIDDEN1_DIM], [f32; HIDDEN2_DIM], [f32; ACTION_DIM], f32) {
        let mut h1 = [0.0f32; HIDDEN1_DIM];
        for i in 0..HIDDEN1_DIM {
            let mut sum = self.b1[i];
            let row = i * STATE_DIM;
            for j in 0..STATE_DIM {
                sum += self.w1[row + j] * obs[j];
            }
            h1[i] = sum.tanh();
        }

        let mut h2 = [0.0f32; HIDDEN2_DIM];
        for i in 0..HIDDEN2_DIM {
            let mut sum = self.b2[i];
            let row = i * HIDDEN1_DIM;
            for j in 0..HIDDEN1_DIM {
                sum += self.w2[row + j] * h1[j];
            }
            h2[i] = sum.tanh();
        }

        let mut logits = [0.0f32; ACTION_DIM];
        for i in 0..ACTION_DIM {
            let mut sum = self.ba[i];
            let row = i * HIDDEN2_DIM;
            for j in 0..HIDDEN2_DIM {
                sum += self.wa[row + j] * h2[j];
            }
            logits[i] = sum;
        }

        let mut value = self.bc[0];
        for j in 0..HIDDEN2_DIM {
            value += self.wc[j] * h2[j];
        }

        (h1, h2, logits, value)
    }

    pub fn forward(&self, obs: &[f32; STATE_DIM]) -> ([f32; ACTION_DIM], f32) {
        let (_, _, logits, value) = self.forward_full(obs);
        (logits, value)
    }
}

pub fn softmax(logits: &[f32; ACTION_DIM]) -> [f32; ACTION_DIM] {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs = [0.0f32; ACTION_DIM];
    let mut sum = 0.0f32;
    for i in 0..ACTION_DIM {
        let e = (logits[i] - max_v).exp();
        probs[i] = e;
        sum += e;
    }
    let inv = 1.0 / sum.max(1e-12);
    for p in &mut probs {
        *p *= inv;
    }
    probs
}

/// Loaded `.onnx` runtime policy artifact.
#[derive(Debug, Clone)]
pub struct OnnxPolicyModel {
    pub version: String,
    pub path: PathBuf,
    pub sha256: String,
    pub file_size_bytes: u64,
    pub weights: PolicyWeights,
}

impl OnnxPolicyModel {
    pub fn infer(&self, obs: &[f32; STATE_DIM]) -> ([f32; ACTION_DIM], f32) {
        self.weights.forward(obs)
    }

    /// Exports `weights` as a genuine ONNX IR v8 / Opset 13 binary protobuf `.onnx` file atomically.
    pub fn save_onnx(
        version: impl Into<String>,
        path: impl AsRef<Path>,
        weights: &PolicyWeights,
    ) -> Result<Self, OnnxError> {
        let version = version.into();
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let bytes = encode_onnx_model_proto(&version, weights);
        let tmp_path = path.with_extension("onnx.tmp");
        fs::write(&tmp_path, &bytes)?;
        fs::rename(&tmp_path, &path)?;

        let mut hasher = Sha256::new();
        hasher.update(&bytes);
        let sha256 = format!("{:x}", hasher.finalize());

        Ok(Self {
            version,
            path,
            sha256,
            file_size_bytes: bytes.len() as u64,
            weights: weights.clone(),
        })
    }

    /// Loads and validates a binary `.onnx` protobuf file from disk.
    pub fn load_onnx(version: impl Into<String>, path: impl AsRef<Path>) -> Result<Self, OnnxError> {
        let version = version.into();
        let path = path.as_ref().to_path_buf();
        let bytes = fs::read(&path)?;
        let weights = decode_onnx_model_proto(&bytes)?;
        let mut hasher = Sha256::new();
        hasher.update(&bytes);
        let sha256 = format!("{:x}", hasher.finalize());

        Ok(Self {
            version,
            path,
            sha256,
            file_size_bytes: bytes.len() as u64,
            weights,
        })
    }
}

/// Thread-safe handle allowing 50 Hz tactical inference while background RL trainer hot-swaps `.onnx` models.
#[derive(Clone)]
pub struct LivePolicyHandle {
    inner: Arc<RwLock<Arc<OnnxPolicyModel>>>,
}

impl LivePolicyHandle {
    pub fn new(initial: OnnxPolicyModel) -> Self {
        Self {
            inner: Arc::new(RwLock::new(Arc::new(initial))),
        }
    }

    pub fn current(&self) -> Arc<OnnxPolicyModel> {
        self.inner.read().expect("policy lock poisoned").clone()
    }

    /// Atomically swaps in a newly loaded `.onnx` policy and returns `(prev_version, new_version, latency_us)`.
    pub fn hot_swap(&self, new_model: OnnxPolicyModel) -> (String, String, u64) {
        let t0 = Instant::now();
        let new_version = new_model.version.clone();
        let mut guard = self.inner.write().expect("policy lock poisoned");
        let prev_version = guard.version.clone();
        *guard = Arc::new(new_model);
        let elapsed_us = t0.elapsed().as_micros() as u64;
        (prev_version, new_version, elapsed_us)
    }
}

// ============================================================================
// Standard ONNX Protobuf Wire Encoder / Decoder (IR v8, Opset 13)
// Reference: https://github.com/onnx/onnx/blob/main/onnx/onnx.proto3
// ============================================================================

fn write_varint(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
            buf.push(b);
        } else {
            buf.push(b);
            break;
        }
    }
}

fn write_tag(buf: &mut Vec<u8>, field: u32, wire_type: u8) {
    write_varint(buf, ((field as u64) << 3) | (wire_type as u64));
}

fn write_varint_field(buf: &mut Vec<u8>, field: u32, val: u64) {
    write_tag(buf, field, 0);
    write_varint(buf, val);
}

fn write_bytes_field(buf: &mut Vec<u8>, field: u32, bytes: &[u8]) {
    write_tag(buf, field, 2);
    write_varint(buf, bytes.len() as u64);
    buf.extend_from_slice(bytes);
}

fn write_string_field(buf: &mut Vec<u8>, field: u32, s: &str) {
    write_bytes_field(buf, field, s.as_bytes());
}

fn encode_tensor_proto(name: &str, dims: &[i64], data: &[f32]) -> Vec<u8> {
    let mut b = Vec::new();
    // field 1: dims (packed int64)
    let mut dims_buf = Vec::new();
    for &d in dims {
        write_varint(&mut dims_buf, d as u64);
    }
    write_bytes_field(&mut b, 1, &dims_buf);
    // field 2: data_type = 1 (FLOAT)
    write_varint_field(&mut b, 2, 1);
    // field 8: name
    write_string_field(&mut b, 8, name);
    // field 9: raw_data (little-endian IEEE-754 float32 bytes)
    let mut raw = Vec::with_capacity(data.len() * 4);
    for &f in data {
        raw.extend_from_slice(&f.to_le_bytes());
    }
    write_bytes_field(&mut b, 9, &raw);
    b
}

fn encode_attr_int(name: &str, val: i64) -> Vec<u8> {
    let mut b = Vec::new();
    write_string_field(&mut b, 1, name);
    write_varint_field(&mut b, 3, val as u64); // i
    write_varint_field(&mut b, 20, 2); // AttributeType.INT = 2
    b
}

fn encode_node_proto(op_type: &str, name: &str, inputs: &[&str], outputs: &[&str], trans_b: bool) -> Vec<u8> {
    let mut b = Vec::new();
    for inp in inputs {
        write_string_field(&mut b, 1, inp);
    }
    for out in outputs {
        write_string_field(&mut b, 2, out);
    }
    write_string_field(&mut b, 3, name);
    write_string_field(&mut b, 4, op_type);
    if trans_b {
        let attr = encode_attr_int("transB", 1);
        write_bytes_field(&mut b, 5, &attr);
    }
    b
}

fn encode_value_info(name: &str, dims: &[i64]) -> Vec<u8> {
    // TensorShapeProto
    let mut shape = Vec::new();
    for &d in dims {
        let mut dim = Vec::new();
        write_varint_field(&mut dim, 1, d as u64); // dim_value
        write_bytes_field(&mut shape, 1, &dim);
    }
    // TypeProto.Tensor
    let mut tensor_type = Vec::new();
    write_varint_field(&mut tensor_type, 1, 1); // elem_type = FLOAT
    write_bytes_field(&mut tensor_type, 2, &shape);
    // TypeProto
    let mut type_proto = Vec::new();
    write_bytes_field(&mut type_proto, 1, &tensor_type);
    // ValueInfoProto
    let mut vi = Vec::new();
    write_string_field(&mut vi, 1, name);
    write_bytes_field(&mut vi, 2, &type_proto);
    vi
}

pub fn encode_onnx_model_proto(version: &str, w: &PolicyWeights) -> Vec<u8> {
    let mut graph = Vec::new();
    // Graph nodes (field 1)
    let nodes = [
        encode_node_proto("Gemm", "fc1", &["obs", "w1", "b1"], &["z1"], true),
        encode_node_proto("Tanh", "act1", &["z1"], &["h1"], false),
        encode_node_proto("Gemm", "fc2", &["h1", "w2", "b2"], &["z2"], true),
        encode_node_proto("Tanh", "act2", &["z2"], &["h2"], false),
        encode_node_proto("Gemm", "actor_head", &["h2", "wa", "ba"], &["action_logits"], true),
        encode_node_proto("Gemm", "critic_head", &["h2", "wc", "bc"], &["state_value"], true),
    ];
    for n in &nodes {
        write_bytes_field(&mut graph, 1, n);
    }
    // Graph name (field 2)
    write_string_field(&mut graph, 2, &format!("mc_bot_actor_critic_{version}"));

    // Initializers (field 5)
    let tensors = [
        encode_tensor_proto("w1", &[HIDDEN1_DIM as i64, STATE_DIM as i64], &w.w1),
        encode_tensor_proto("b1", &[HIDDEN1_DIM as i64], &w.b1),
        encode_tensor_proto("w2", &[HIDDEN2_DIM as i64, HIDDEN1_DIM as i64], &w.w2),
        encode_tensor_proto("b2", &[HIDDEN2_DIM as i64], &w.b2),
        encode_tensor_proto("wa", &[ACTION_DIM as i64, HIDDEN2_DIM as i64], &w.wa),
        encode_tensor_proto("ba", &[ACTION_DIM as i64], &w.ba),
        encode_tensor_proto("wc", &[1, HIDDEN2_DIM as i64], &w.wc),
        encode_tensor_proto("bc", &[1], &w.bc),
    ];
    for t in &tensors {
        write_bytes_field(&mut graph, 5, t);
    }

    // Inputs (field 11) & Outputs (field 12)
    write_bytes_field(&mut graph, 11, &encode_value_info("obs", &[1, STATE_DIM as i64]));
    write_bytes_field(&mut graph, 12, &encode_value_info("action_logits", &[1, ACTION_DIM as i64]));
    write_bytes_field(&mut graph, 12, &encode_value_info("state_value", &[1, 1]));

    // OperatorSetIdProto (opset 13)
    let mut opset = Vec::new();
    write_string_field(&mut opset, 1, ""); // default ai.onnx domain
    write_varint_field(&mut opset, 2, 13);

    // ModelProto
    let mut model = Vec::new();
    write_varint_field(&mut model, 1, 8); // ir_version = 8
    write_string_field(&mut model, 2, "mc-bot-engine");
    write_string_field(&mut model, 3, version);
    write_string_field(&mut model, 4, "ai.mcbot.pvp");
    write_varint_field(&mut model, 5, 1); // model_version
    write_bytes_field(&mut model, 7, &graph);
    write_bytes_field(&mut model, 8, &opset);
    model
}

fn read_varint(data: &[u8], pos: &mut usize) -> Result<u64, OnnxError> {
    let mut result = 0u64;
    let mut shift = 0u32;
    while *pos < data.len() {
        let b = data[*pos];
        *pos += 1;
        result |= ((b & 0x7f) as u64) << shift;
        if (b & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
        if shift >= 64 {
            return Err(OnnxError::InvalidFormat("varint overflow".into()));
        }
    }
    Err(OnnxError::InvalidFormat("unexpected EOF in varint".into()))
}

fn read_length_delimited<'a>(data: &'a [u8], pos: &mut usize) -> Result<&'a [u8], OnnxError> {
    let len = read_varint(data, pos)? as usize;
    if *pos + len > data.len() {
        return Err(OnnxError::InvalidFormat("length-delimited field exceeds buffer".into()));
    }
    let slice = &data[*pos..*pos + len];
    *pos += len;
    Ok(slice)
}

fn skip_field(data: &[u8], pos: &mut usize, wire_type: u8) -> Result<(), OnnxError> {
    match wire_type {
        0 => {
            read_varint(data, pos)?;
        }
        1 => {
            *pos += 8;
        }
        2 => {
            read_length_delimited(data, pos)?;
        }
        5 => {
            *pos += 4;
        }
        _ => return Err(OnnxError::InvalidFormat(format!("unsupported wire type {wire_type}"))),
    }
    if *pos > data.len() {
        return Err(OnnxError::InvalidFormat("skip exceeded buffer".into()));
    }
    Ok(())
}

fn decode_tensor_proto(data: &[u8]) -> Result<(String, Vec<f32>), OnnxError> {
    let mut pos = 0;
    let mut name = String::new();
    let mut floats = Vec::new();
    while pos < data.len() {
        let tag = read_varint(data, &mut pos)?;
        let field = (tag >> 3) as u32;
        let wire_type = (tag & 0x7) as u8;
        match (field, wire_type) {
            (8, 2) => {
                let s = read_length_delimited(data, &mut pos)?;
                name = String::from_utf8_lossy(s).into_owned();
            }
            (9, 2) => {
                let raw = read_length_delimited(data, &mut pos)?;
                if raw.len() % 4 != 0 {
                    return Err(OnnxError::InvalidFormat("raw_data length not multiple of 4".into()));
                }
                floats = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
            }
            (4, 2) => {
                // packed float_data fallback
                let raw = read_length_delimited(data, &mut pos)?;
                floats = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
            }
            _ => skip_field(data, &mut pos, wire_type)?,
        }
    }
    Ok((name, floats))
}

pub fn decode_onnx_model_proto(data: &[u8]) -> Result<PolicyWeights, OnnxError> {
    let mut pos = 0;
    let mut ir_version = 0u64;
    let mut graph_bytes: Option<&[u8]> = None;

    while pos < data.len() {
        let tag = read_varint(data, &mut pos)?;
        let field = (tag >> 3) as u32;
        let wire_type = (tag & 0x7) as u8;
        match (field, wire_type) {
            (1, 0) => ir_version = read_varint(data, &mut pos)?,
            (7, 2) => graph_bytes = Some(read_length_delimited(data, &mut pos)?),
            _ => skip_field(data, &mut pos, wire_type)?,
        }
    }

    if ir_version == 0 {
        return Err(OnnxError::InvalidFormat("missing ONNX ir_version".into()));
    }
    let g = graph_bytes.ok_or_else(|| OnnxError::InvalidFormat("missing GraphProto".into()))?;

    let mut gpos = 0;
    let mut map = std::collections::HashMap::<String, Vec<f32>>::new();
    while gpos < g.len() {
        let tag = read_varint(g, &mut gpos)?;
        let field = (tag >> 3) as u32;
        let wire_type = (tag & 0x7) as u8;
        if field == 5 && wire_type == 2 {
            let tbytes = read_length_delimited(g, &mut gpos)?;
            let (name, vals) = decode_tensor_proto(tbytes)?;
            map.insert(name, vals);
        } else {
            skip_field(g, &mut gpos, wire_type)?;
        }
    }

    let take = |map: &mut std::collections::HashMap<String, Vec<f32>>, name: &str, expected: usize| -> Result<Vec<f32>, OnnxError> {
        let v = map
            .remove(name)
            .ok_or_else(|| OnnxError::InvalidFormat(format!("missing initializer tensor '{name}'")))?;
        if v.len() != expected {
            return Err(OnnxError::ShapeMismatch {
                name: name.into(),
                expected,
                actual: v.len(),
            });
        }
        Ok(v)
    };

    Ok(PolicyWeights {
        w1: take(&mut map, "w1", HIDDEN1_DIM * STATE_DIM)?,
        b1: take(&mut map, "b1", HIDDEN1_DIM)?,
        w2: take(&mut map, "w2", HIDDEN2_DIM * HIDDEN1_DIM)?,
        b2: take(&mut map, "b2", HIDDEN2_DIM)?,
        wa: take(&mut map, "wa", ACTION_DIM * HIDDEN2_DIM)?,
        ba: take(&mut map, "ba", ACTION_DIM)?,
        wc: take(&mut map, "wc", HIDDEN2_DIM)?,
        bc: take(&mut map, "bc", 1)?,
    })
}
