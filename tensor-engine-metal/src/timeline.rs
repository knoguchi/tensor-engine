//! Optional host-time trace. Metal reports GPU start/end in seconds since
//! boot. CLOCK_UPTIME_RAW is the corresponding mach_absolute_time clock.
use std::cell::RefCell;
use std::io::Write;
use std::sync::OnceLock;

unsafe extern "C" {
    fn clock_gettime_nsec_np(clock: u32) -> u64;
}

fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("TE_METAL_TIMELINE").is_some())
}

fn now() -> u64 {
    // SAFETY: Darwin CLOCK_UPTIME_RAW takes no pointer arguments.
    unsafe { clock_gettime_nsec_np(8) }
}

thread_local! {
    static EVENTS: RefCell<Vec<(&'static str,u64,u64,usize)>> = const {RefCell::new(Vec::new())};
}

pub fn start() -> Option<u64> {
    enabled().then(now)
}

pub fn copied(start: Option<u64>, kind: &'static str, bytes: usize) {
    if let Some(a) = start {
        let b = now();
        EVENTS.with_borrow_mut(|v| v.push((kind, a, b, bytes)));
    }
}

pub fn gpu(command: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLCommandBuffer>) {
    use objc2_metal::MTLCommandBuffer;
    if enabled() {
        let a = (command.GPUStartTime() * 1e9) as u64;
        let b = (command.GPUEndTime() * 1e9) as u64;
        EVENTS.with_borrow_mut(|v| v.push(("gpu", a, b, 0)));
    }
}

/// Drain this thread's trace outside the measured interval.
pub fn flush_timeline() {
    if enabled() {
        let mut out = std::io::BufWriter::new(std::io::stderr().lock());
        EVENTS.with_borrow_mut(|v| {
            for (k, a, b, n) in v.drain(..) {
                let _ = writeln!(out, "interval,{k},{a},{b},{n}");
            }
        });
    }
}
