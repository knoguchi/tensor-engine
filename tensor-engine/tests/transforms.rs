#[path = "common/transforms.rs"]
mod transforms;

#[test]
fn cpu_row_partitions() {
    for case in transforms::cases() {
        let expected = case.reference();
        let packed = tensor_engine_runtime::PackedInputs::new(&case.graph);
        for tile in [1, 2, 4] {
            case.compare(&format!("cpu tile={tile}"), &expected, &case.cpu(tile));
            if !case.weights.is_empty() {
                let actual = case.run(tile, |g, x, y| {
                    tensor_engine_runtime::execute_packed(g, x, &[], y, None, &packed).unwrap();
                });
                case.compare(&format!("cpu-packed tile={tile}"), &expected, &actual);
            }
        }
    }
}
