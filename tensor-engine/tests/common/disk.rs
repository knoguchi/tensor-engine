//! OS counters include unrelated I/O by the same process. Run the hardware
//! test alone, and measure only the weight-read phase after device setup.
use std::{fs::File, os::fd::AsRawFd};

/// Drop this file's clean pages and disable read-ahead on its descriptor.
/// Sync writes first. Both requests are hints to the filesystem.
#[cfg(target_os = "linux")]
pub fn prepare(file: &File) {
    const POSIX_FADV_DONTNEED: i32 = 4;
    const POSIX_FADV_RANDOM: i32 = 1;
    unsafe extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    for advice in [POSIX_FADV_DONTNEED, POSIX_FADV_RANDOM] {
        // SAFETY: the borrowed file is open. The zero length means through EOF.
        let code = unsafe { posix_fadvise(file.as_raw_fd(), 0, 0, advice) };
        if code != 0 {
            panic!(
                "posix_fadvise({advice}) failed: {}",
                std::io::Error::from_raw_os_error(code)
            );
        }
    }
}

#[cfg(target_os = "linux")]
pub fn read_bytes() -> u64 {
    let io =
        std::fs::read_to_string("/proc/self/io").expect("cannot read Linux process I/O counters");
    io.lines()
        .find_map(|line| line.strip_prefix("read_bytes:"))
        .expect("missing read_bytes in /proc/self/io")
        .trim()
        .parse()
        .expect("invalid read_bytes in /proc/self/io")
}

/// Disable caching and read-ahead for this descriptor. Apply before the
/// initial writes too, since existing cached pages can still serve reads.
#[cfg(target_os = "macos")]
pub fn prepare(file: &File) {
    const F_RDAHEAD: i32 = 45;
    const F_NOCACHE: i32 = 48;
    unsafe extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }
    for (cmd, value) in [(F_NOCACHE, 1i32), (F_RDAHEAD, 0)] {
        // SAFETY: the file is open and both commands take an integer argument.
        if unsafe { fcntl(file.as_raw_fd(), cmd, value) } == -1 {
            panic!("fcntl({cmd}) failed: {}", std::io::Error::last_os_error());
        }
    }
}

#[cfg(target_os = "macos")]
pub fn read_bytes() -> u64 {
    const RUSAGE_INFO_V2: i32 = 2;
    // Darwin sys/resource.h: ten counters through ri_proc_exit_abstime,
    // followed by six child counters and two disk I/O counters.
    #[repr(C)]
    #[derive(Default)]
    struct Usage {
        uuid: [u8; 16],
        process: [u64; 10],
        children: [u64; 6],
        disk_bytes_read: u64,
        disk_bytes_written: u64,
    }
    unsafe extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut *mut std::ffi::c_void) -> i32;
    }
    let mut usage = Usage::default();
    // SAFETY: libproc.h types the output as rusage_info_t *, but the caller
    // supplies the address of the matching rusage_info_v2 structure itself.
    let rc = unsafe {
        proc_pid_rusage(
            std::process::id() as i32,
            RUSAGE_INFO_V2,
            (&raw mut usage).cast(),
        )
    };
    if rc != 0 {
        panic!(
            "proc_pid_rusage failed: {}",
            std::io::Error::last_os_error()
        );
    }
    usage.disk_bytes_read
}
