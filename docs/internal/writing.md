# Writing documentation

Edit the Markdown files in the repository. The handbook uses the same
crate examples and reference guides as the source packages.

## Choose a location

- Use a crate README for a short introduction and a working example.
- Put contracts, shape rules and failure behavior in the crate's `docs/`
  directory. Keep each rule in one place and link to it.
- Put cross-crate tutorials in `docs/` and measurements with their benchmark.
  Include the command, hardware and workload for each result.

Write in English. Use sentence case for headings, address the reader
directly and show the expected result. Mark API names with backticks.
Link to repository files with relative paths.
Keep roadmaps, tuning history and contributor instructions under
`docs/internal/`. Keep raw measurements and reproduction notes under
`benchmarks/`. Neither directory may be published or linked from the book.
For comparable workloads show only the latest result with its hardware,
inputs and measurement scope. Add each user-facing chapter to
[the table of contents](../SUMMARY.md).

## Preview the handbook

Install Python 3.9 or later and mdBook 0.5.4. From the workspace root run

```bash
cargo install mdbook --version 0.5.4 --locked
python3 docs/test_build.py
python3 docs/build.py
python3 -m http.server 8000 --directory target/handbook
```

Open [the local preview](http://localhost:8000/). Rebuild after editing.
The build checks the contents list and local links. When changing examples,
run `cargo test --workspace --locked` and
`CC=clang CXX=clang++ bash tensor-engine/tests/c/run.sh` with Clang and
the address and undefined behavior sanitizers installed.
GitHub Actions publishes the handbook from `develop`.
