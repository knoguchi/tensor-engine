//! Load a calibration for the selected CUDA and host pair.
use std::collections::BTreeSet;
use std::sync::Arc;
use tensor_engine_core::{ErrorCode, TensorError};
use tensor_engine_runtime::{CostModel, Operation};

pub(super) fn load() -> Result<Option<Arc<CostModel>>, TensorError> {
    let Some(path) = std::env::var_os("TE_C_ABI_COSTS") else {
        return Ok(None);
    };
    let text = std::fs::read_to_string(&path).map_err(|e| {
        TensorError::new(
            ErrorCode::InvalidBuffer,
            format!("read CUDA cost table: {e}"),
        )
    })?;
    Ok(Some(Arc::new(parse(&text)?)))
}

fn parse(text: &str) -> Result<CostModel, TensorError> {
    let mut model = CostModel::default();
    let mut operations = BTreeSet::new();
    let mut transfers = BTreeSet::new();
    for (index, line) in text.lines().enumerate() {
        let fields: Vec<_> = line
            .split('#')
            .next()
            .unwrap_or_default()
            .split_whitespace()
            .collect();
        let invalid = || {
            TensorError::new(
                ErrorCode::InvalidBuffer,
                format!(
                    "invalid or duplicate CUDA cost record on line {}",
                    index + 1
                ),
            )
        };
        let dimension = |s: &str| {
            s.parse::<usize>()
                .ok()
                .filter(|n| *n > 0)
                .ok_or_else(invalid)
        };
        let duration = |s: &str| s.parse::<u64>().ok().filter(|n| *n > 0).ok_or_else(invalid);
        match fields.as_slice() {
            [] => continue,
            [kind @ ("upload" | "download"), size, time] => {
                let size = dimension(size)?;
                let time = duration(time)?;
                if !transfers.insert((*kind, size)) {
                    return Err(invalid());
                }
                if *kind == "upload" {
                    model.upload(size, time);
                } else {
                    model.download(size, time);
                }
            }
            ["op", kind, rows, k, n, cpu, gpu] => {
                let kind = match *kind {
                    "add" => Operation::Add,
                    "mul" => Operation::Mul,
                    "exp" => Operation::Exp,
                    "sum" => Operation::Sum,
                    "softmax" => Operation::Softmax,
                    "matmul" => Operation::MatMul,
                    _ => return Err(invalid()),
                };
                let shape = (dimension(rows)?, dimension(k)?, dimension(n)?);
                if !operations.insert((kind, shape)) {
                    return Err(invalid());
                }
                model.operation(kind, shape, duration(cpu)?, duration(gpu)?);
            }
            _ => return Err(invalid()),
        }
    }
    if operations.is_empty()
        || !["upload", "download"]
            .into_iter()
            .all(|kind| transfers.iter().any(|(direction, _)| *direction == kind))
    {
        return Err(TensorError::new(
            ErrorCode::InvalidBuffer,
            "CUDA cost table requires operations and both transfer directions",
        ));
    }
    Ok(model)
}

#[cfg(test)]
mod tests {
    #[test]
    fn rejects_missing_and_duplicate_costs() {
        let complete = "op matmul 1 512 512 1000 2000\nupload 2048 3000\ndownload 2048 4000\n";
        assert!(super::parse(complete).is_ok());
        assert!(super::parse("upload 2048 1000").is_err());
        assert!(super::parse(&format!("{complete}upload 2048 5")).is_err());
        assert!(super::parse(&complete.replace("2048 3000", "2048 0")).is_err());
    }
}
