//! Diagnostic snapshots for the fixed #149 schedule. Eager ordered batches only.
use super::*;
use std::{cell::Cell, ops::Range, path::PathBuf};

pub(super) struct Trace {
    root: PathBuf,
    job: Cell<usize>,
    pub(super) output: Option<PathBuf>,
    pub(super) replace: Option<(Range<usize>, Range<usize>)>,
}

impl Trace {
    pub(super) fn new(
        root: PathBuf,
        output: Option<PathBuf>,
        replace: Option<(Range<usize>, Range<usize>)>,
    ) -> Self {
        Self {
            root,
            output,
            job: Cell::new(0),
            replace,
        }
    }
    pub(super) fn last(&self) -> usize {
        self.job.get() - 1
    }
    pub(super) fn next(&self) -> usize {
        let n = self.job.get();
        self.job.set(n + 1);
        n
    }
    pub(super) fn save(
        &self,
        stream: &Arc<CudaStream>,
        job: usize,
        name: &str,
        data: &CudaSlice<f32>,
        n: usize,
    ) -> Result<(), DriverError> {
        let values = stream.clone_dtoh(&data.slice(..n))?;
        stream.synchronize()?;
        let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(
            self.output.as_ref().unwrap().join(format!("{job}.{name}")),
            bytes,
        )
        .expect("write trace");
        Ok(())
    }
    // Replay the recorded remote Down vectors for a prefix of the jobs.
    // Check route and packed input identity before substituting anything.
    pub(super) fn verify(
        &self,
        stream: &Arc<CudaStream>,
        job: usize,
        ids: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        rows: u32,
    ) -> Result<(), DriverError> {
        let read = |name: &str| {
            std::fs::read(self.root.join(format!("{job}.{name}"))).expect("read trace")
        };
        let keys = read("ids");
        let input = read("ffn");
        assert_eq!(input.len(), rows as usize * 1152);
        assert_eq!(keys.len(), rows as usize * 8 * 4);
        for (buf, bytes) in [(ids, &keys), (x, &input)] {
            let data = stream.clone_dtoh(&buf.slice(..bytes.len() / 4))?;
            stream.synchronize()?;
            assert!(
                data.iter()
                    .flat_map(|x| x.to_le_bytes())
                    .eq(bytes.iter().copied()),
                "input mismatch at job {job}"
            );
        }
        Ok(())
    }
    pub(super) fn inject(
        &self,
        stream: &Arc<CudaStream>,
        job: usize,
        down: &mut CudaSlice<f32>,
    ) -> Result<(), DriverError> {
        let read = |name: &str| {
            std::fs::read(self.root.join(format!("{job}.{name}"))).expect("read trace")
        };
        let keys = read("ids");
        let output = read("down");
        let mut local = stream.clone_dtoh(&down.slice(..output.len() / 4))?;
        stream.synchronize()?;
        let width = 1024;
        assert_eq!(output.len(), keys.len() * width);
        let range = &self.replace.as_ref().unwrap().1;
        for (i, v) in local
            .iter_mut()
            .enumerate()
            .take(range.end)
            .skip(range.start)
        {
            let key = keys.as_chunks::<4>().0[i / width];
            if u32::from_le_bytes(key) >= 16 {
                *v = f32::from_le_bytes(output.as_chunks::<4>().0[i]);
            }
        }
        stream.memcpy_htod(&local, down)?;
        stream.synchronize()
    }
}
