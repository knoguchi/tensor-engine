use std::{
    collections::HashMap,
    io::{self, ErrorKind, Read},
};

pub(crate) struct Weight {
    pub name: String,
    pub position: usize,
    pub shape: Vec<usize>,
}

pub(crate) struct Model {
    parameters: HashMap<String, f64>,
    pub weights: Vec<Weight>,
    pub data: Vec<f32>,
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, message.into())
}

impl Model {
    pub fn parse(metadata: &str) -> io::Result<(Self, usize)> {
        let mut parameters = HashMap::new();
        let mut weights = Vec::new();
        let mut count = 0usize;
        for line in metadata.lines() {
            let words: Vec<_> = line.split_whitespace().collect();
            match words.as_slice() {
                ["parameter", name, raw] => {
                    let value = raw.parse::<f64>().map_err(|_| invalid(line))?;
                    if !value.is_finite() || parameters.insert(name.to_string(), value).is_some() {
                        return Err(invalid(line));
                    }
                }
                ["tensor", name, position, dims @ ..] if !dims.is_empty() => {
                    let position = position.parse::<usize>().map_err(|_| invalid(line))?;
                    let shape = dims
                        .iter()
                        .map(|d| d.parse::<usize>().map_err(|_| invalid(line)))
                        .collect::<io::Result<Vec<_>>>()?;
                    if position != count || shape.contains(&0) {
                        return Err(invalid(line));
                    }
                    let len = shape
                        .iter()
                        .copied()
                        .try_fold(1usize, usize::checked_mul)
                        .ok_or_else(|| invalid(line))?;
                    count = count.checked_add(len).ok_or_else(|| invalid(line))?;
                    weights.push(Weight {
                        name: name.to_string(),
                        position,
                        shape,
                    });
                }
                _ => return Err(invalid(line)),
            }
        }
        let model = Self {
            parameters,
            weights,
            data: Vec::new(),
        };
        model.validate()?;
        Ok((model, count))
    }

    pub fn read(metadata: &str, mut reader: impl Read) -> io::Result<Self> {
        let (mut model, count) = Self::parse(metadata)?;
        // Read both files and pipes in bounded chunks, without keeping a second
        // copy of the whole model while converting from little-endian floats.
        let mut buf = [0u8; 65536];
        while model.data.len() < count {
            let n = (count - model.data.len()).min(buf.len() / 4);
            let part = &mut buf[..4 * n];
            reader.read_exact(part)?;
            model.data.extend(
                part.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&x| f32::from_le_bytes(x)),
            );
        }
        Ok(model)
    }

    fn validate(&self) -> io::Result<()> {
        for name in ["layers", "embedding", "heads", "kv_heads", "experts_used"] {
            let value = self.parameters.get(name).copied().unwrap_or_default();
            if value < 1.0 || value.fract() != 0.0 || value > u32::MAX as f64 {
                return Err(invalid(format!("invalid or missing {name}")));
            }
        }
        for name in [
            "rope_base",
            "rms_epsilon",
            "attention_scale",
            "embedding_scale",
            "residual_scale",
        ] {
            if !self.parameters.contains_key(name) {
                return Err(invalid(format!("missing {name}")));
            }
        }
        let heads = self.size("heads");
        if !self.size("embedding").is_multiple_of(2 * heads)
            || !heads.is_multiple_of(self.size("kv_heads"))
            || self.parameter("rope_base") <= 0.0
        {
            return Err(invalid("invalid attention parameters"));
        }
        let shapes: HashMap<_, _> = self
            .weights
            .iter()
            .map(|w| (w.name.as_str(), w.shape.as_slice()))
            .collect();
        if shapes.len() != self.weights.len() || shapes.contains_key("output.weight") {
            return Err(invalid("expected unique weights and tied embeddings"));
        }
        let embedding = self.size("embedding");
        let kv = embedding / heads * self.size("kv_heads");
        let check = |name: &str, shape: &[usize]| {
            if shapes.get(name).copied() != Some(shape) {
                return Err(invalid(format!("expected {name} with shape {shape:?}")));
            }
            Ok(())
        };
        if !matches!(shapes.get("token_embd.weight").copied(), Some([e, _]) if *e == embedding) {
            return Err(invalid("invalid token embeddings"));
        }
        check("output_norm.weight", &[embedding])?;
        for i in 0..self.size("layers") {
            let name = |kind: &str| format!("blk.{i}.{kind}.weight");
            for kind in ["attn_norm", "ffn_norm"] {
                check(&name(kind), &[embedding])?;
            }
            for kind in ["attn_q", "attn_output"] {
                check(&name(kind), &[embedding, embedding])?;
            }
            for kind in ["attn_k", "attn_v"] {
                check(&name(kind), &[embedding, kv])?;
            }
            let Some(&[experts, _, hidden]) = shapes.get(name("ffn_gate_exps").as_str()).copied()
            else {
                return Err(invalid(name("ffn_gate_exps")));
            };
            if self.size("experts_used") > experts {
                return Err(invalid("too few experts"));
            }
            check(&name("ffn_gate_inp"), &[embedding, experts])?;
            for kind in ["ffn_gate_exps", "ffn_up_exps"] {
                check(&name(kind), &[experts, embedding, hidden])?;
            }
            check(&name("ffn_down_exps"), &[experts, hidden, embedding])?;
        }
        Ok(())
    }

    /// Prefer dense weights, then admit complete gate/up/down groups in
    /// layer order. The runtime still accounts for scratch on every call.
    pub fn host_experts(&self, budget: usize) -> Vec<usize> {
        let slots: HashMap<_, _> = self
            .weights
            .iter()
            .enumerate()
            .map(|(i, w)| (w.name.as_str(), i))
            .collect();
        let bytes = |i: usize| self.weights[i].shape.iter().product::<usize>() * size_of::<f32>();
        let mut remaining = budget;
        for (i, w) in self.weights.iter().enumerate() {
            if w.shape.len() != 3 {
                remaining = remaining.saturating_sub(bytes(i));
            }
        }
        let mut host = Vec::new();
        for layer in 0..self.size("layers") {
            let group = ["gate", "up", "down"]
                .map(|kind| slots[format!("blk.{layer}.ffn_{kind}_exps.weight").as_str()]);
            let size = group.into_iter().map(bytes).sum::<usize>();
            if size <= remaining {
                remaining -= size;
            } else {
                host.extend(group);
            }
        }
        host
    }

    pub fn parameter(&self, name: &str) -> f64 {
        self.parameters[name]
    }

    pub fn size(&self, name: &str) -> usize {
        self.parameter(name) as usize
    }
}
