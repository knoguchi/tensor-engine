//! Load a calibration for the selected CUDA and host pair.
use std::collections::BTreeSet;
use std::sync::Arc;
use tensor_engine_core::{ErrorCode, TensorError};
use tensor_engine_runtime::{CostModel, ExecutionPolicy, Operation, Partition, PolicySample};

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
        let record = line.split('#').next().unwrap_or_default().trim();
        let (fields, signature) = record
            .split_once('|')
            .map_or((record, None), |(left, right)| (left, Some(right.trim())));
        let fields: Vec<_> = fields.split_whitespace().collect();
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
            [] if signature.is_none() => continue,
            [
                "plan",
                rows,
                budget,
                resident,
                policy,
                warm,
                p95,
                setup,
                peak,
            ] => {
                let key = signature.filter(|s| !s.is_empty()).ok_or_else(invalid)?;
                if !resident.bytes().all(|b| matches!(b, b'0' | b'1')) {
                    return Err(invalid());
                }
                let policy = parse_policy(policy).ok_or_else(invalid)?;
                let warm_ns = duration(warm)?;
                let p95_ns = duration(p95)?;
                if p95_ns < warm_ns {
                    return Err(invalid());
                }
                model.strategy_sample(
                    key.into(),
                    dimension(rows)?,
                    dimension(budget)?,
                    resident.to_string(),
                    PolicySample {
                        policy,
                        warm_ns,
                        p95_ns,
                        setup_ns: setup.parse().map_err(|_| invalid())?,
                        peak_bytes: peak.parse().map_err(|_| invalid())?,
                    },
                );
            }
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

pub(crate) fn parse_policy(text: &str) -> Option<ExecutionPolicy> {
    let fields: Vec<_> = text.split(',').collect();
    let [part, fusion, replay] = fields.as_slice() else {
        return None;
    };
    Some(ExecutionPolicy {
        partition: match *part {
            "whole" => Partition::Whole,
            "tile" => Partition::Tiles,
            "stream" => Partition::Stream,
            _ => return None,
        },
        fusion: match *fusion {
            "fused" => true,
            "separate" => false,
            _ => return None,
        },
        replay: match *replay {
            "replay" => true,
            "direct" => false,
            _ => return None,
        },
    })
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

    #[test]
    fn parses_strategy_records_alongside_operation_costs() {
        use tensor_engine_runtime::Partition;
        let ops = "op matmul 1 512 512 1000 2000\nupload 2048 3000\ndownload 2048 4000\n";
        let baseline = "plan 16 4096 01 whole,fused,direct 100 150 0 0 | graph descriptor\n";
        let panel = "plan 16 4096 01 stream,fused,direct 80 90 25 4096 | graph descriptor\n";
        let model = super::parse(&format!("{ops}{baseline}{panel}")).unwrap();
        let policy = model.execution_policy("graph descriptor", 16, 4096, "01", 2);
        assert_eq!(policy.unwrap().partition, Partition::Stream);
        assert!(super::parse(&format!("{ops}{}", panel.replace(" 01 ", " 0x "))).is_err());
    }
}
