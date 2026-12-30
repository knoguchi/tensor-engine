use tensor_engine_runtime::{CostModel, MatmulSharing, Operation};
pub fn read(text: &str, probe: Option<usize>) -> CostModel {
    let mut model = CostModel::default();
    for line in text.lines() {
        let fields = line.split_whitespace().collect::<Vec<_>>();
        let number = |i: usize| fields[i].parse::<usize>().unwrap();
        match fields[0] {
            "matmul" => model.operation(
                Operation::MatMul,
                (number(1), number(2), number(3)),
                number(4) as u64,
                number(5) as u64,
            ),
            "start" => model.matmul_worker_start(number(1) as u64),
            "pack" => model.matmul_packing((number(1), number(2)), number(3) as u64),
            "mix" | "fair" => {
                let mut jobs = Vec::new();
                for i in [2, 7] {
                    jobs.extend(std::iter::repeat_n(
                        (
                            (
                                (number(i), number(i + 1), number(i + 2)),
                                number(i + 3),
                                true,
                            ),
                            number(i + 4),
                        ),
                        number(1) / 2,
                    ));
                }
                let times = fields[12..]
                    .iter()
                    .map(|v| v.parse().unwrap())
                    .collect::<Vec<u64>>();
                if fields[0] == "fair" {
                    let (batch, calls) = times.split_at(3);
                    assert_eq!(calls.len(), 27 * jobs.len());
                    let sessions = calls.chunks(27).collect::<Vec<_>>();
                    model.matmul_fair_trials(&jobs, batch, &sessions);
                } else {
                    model.matmul_mixed_trials(&jobs, &times);
                }
            }
            "load" => model.matmul_contention_trials(
                (number(1), number(2), number(3)),
                number(4),
                true,
                number(5),
                number(6),
                &fields[7..]
                    .chunks(2)
                    .map(|v| (v[0].parse().unwrap(), v[1].parse().unwrap()))
                    .collect::<Vec<_>>(),
            ),
            "joined" => model.matmul_sharing_trials(
                (number(1), number(2), number(3)),
                number(4),
                true,
                number(5),
                &fields[6..]
                    .iter()
                    .map(|v| v.parse().unwrap())
                    .collect::<Vec<_>>(),
            ),
            "worker" if probe.is_none_or(|r| r == number(1)) => {
                model.matmul_worker((number(1), number(2), number(3)), number(4) as u64)
            }
            "share" => model.matmul_sharing(
                (number(1), number(2), number(3)),
                number(4),
                true,
                MatmulSharing {
                    cpu_ns: number(5) as u64,
                    device_ns: number(6) as u64,
                    worker_ns: number(7) as u64,
                },
            ),
            "upload" => model.upload(number(1), number(2) as u64),
            "download" => model.download(number(1), number(2) as u64),
            _ => (),
        }
    }
    model
}
