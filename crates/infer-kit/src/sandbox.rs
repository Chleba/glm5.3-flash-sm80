//! Kernel-Enforced, Zero-External-Dependency Linux Sandbox for Untrusted Code Execution.
//!
//! Layers of defense-in-depth (all unprivileged — no root, Docker, or user namespaces required):
//! 1. **Session & Parent-Death Binding:** `setsid()` + `PR_SET_PDEATHSIG(SIGKILL)` + `killpg(SIGKILL)`
//!    on timeout (prevents TIOCSTI injection and kills entire process trees / orphan grandchildren).
//! 2. **Kernel Resource Caps (`setrlimit`):** `RLIMIT_AS` (RAM), `RLIMIT_CPU`, `RLIMIT_FSIZE` (32 MiB),
//!    `RLIMIT_NOFILE`, `RLIMIT_CORE=0` (no core dumps).
//! 3. **Bounded Output Readers:** stdout/stderr drained with hard byte caps so stdout floods cannot OOM the server.
//! 4. **Privilege Lock:** `prctl(PR_SET_NO_NEW_PRIVS, 1)` permanently forbids SUID/capability escalation.
//! 5. **Linux Landlock LSM (ABI v1–v4):** Kernel-enforced filesystem allowlist (read+write ONLY inside
//!    the ephemeral per-run `workdir`; read-only ONLY on minimal system runtime dirs; `/home`, `/root`,
//!    `/etc/passwd`, `/var`, and external `/tmp` return `EACCES`). On ABI v4+, also blocks all TCP bind/connect.
//! 6. **Linux Seccomp-BPF Syscall Filter (x86_64 / aarch64):** Returns `EPERM` for all networking syscalls
//!    (`socket`, `connect`, `bind`, `listen`, `accept`, `sendto`, `recvfrom`, etc.) and dangerous kernel
//!    surfaces (`ptrace`, `mount`, `unshare`, `setns`, `bpf`, `io_uring_setup`, `userfaultfd`, `keyctl`, etc.).

use serde::Serialize;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum SandboxMode {
    /// Automatically enable full kernel hardening (Landlock + Seccomp + rlimit) when available.
    Auto,
    /// Require kernel Landlock + Seccomp-BPF confinement; refuse to execute untrusted code otherwise.
    Strict,
    /// Completely disable code execution verification (`-verify` falls back or returns 403).
    Off,
}

impl SandboxMode {
    pub fn from_str_opt(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "hardened" => Ok(SandboxMode::Auto),
            "strict" | "enforced" => Ok(SandboxMode::Strict),
            "off" | "disabled" | "none" => Ok(SandboxMode::Off),
            other => Err(format!(
                "invalid --sandbox mode '{}' (expected: auto, strict, off)",
                other
            )),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            SandboxMode::Auto => "auto",
            SandboxMode::Strict => "strict",
            SandboxMode::Off => "off",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SandboxStatus {
    pub mode: SandboxMode,
    pub enabled: bool,
    pub landlock_abi: i32,
    pub seccomp_bpf: bool,
    pub rlimits: bool,
    pub label: String,
}

/// Probe host kernel sandboxing capabilities (cached once per process).
pub fn detect_sandbox_status(mode: SandboxMode) -> SandboxStatus {
    if mode == SandboxMode::Off {
        return SandboxStatus {
            mode,
            enabled: false,
            landlock_abi: 0,
            seccomp_bpf: false,
            rlimits: false,
            label: "Disabled".to_string(),
        };
    }

    let (ll_abi, sc_ok) = *CACHED_CAPS.get_or_init(probe_kernel_caps);
    let label = match (ll_abi > 0, sc_ok) {
        (true, true) => format!("Landlock v{} + Seccomp-BPF + rlimit", ll_abi),
        (true, false) => format!("Landlock v{} + rlimit", ll_abi),
        (false, true) => "Seccomp-BPF + rlimit".to_string(),
        (false, false) => "rlimit-only".to_string(),
    };
    SandboxStatus {
        mode,
        enabled: true,
        landlock_abi: ll_abi,
        seccomp_bpf: sc_ok,
        rlimits: true,
        label,
    }
}

static CACHED_CAPS: OnceLock<(i32, bool)> = OnceLock::new();

#[cfg(target_os = "linux")]
fn probe_kernel_caps() -> (i32, bool) {
    let ll = unsafe {
        libc::syscall(
            SYS_LANDLOCK_CREATE_RULESET,
            std::ptr::null::<libc::c_void>(),
            0usize,
            LANDLOCK_CREATE_RULESET_VERSION,
        )
    };
    let ll_abi = if ll > 0 { ll as i32 } else { 0 };
    // Seccomp-BPF is supported on x86_64 and aarch64 Linux kernels >= 3.5; check PR_GET_SECCOMP != EINVAL
    let sc = unsafe { libc::prctl(libc::PR_GET_SECCOMP, 0, 0, 0, 0) };
    let sc_ok = sc >= 0 && (cfg!(target_arch = "x86_64") || cfg!(target_arch = "aarch64"));
    (ll_abi, sc_ok)
}

#[cfg(not(target_os = "linux"))]
fn probe_kernel_caps() -> (i32, bool) {
    (0, false)
}

/// RAII temporary sandbox directory (always cleaned up on drop).
pub struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    pub fn new(prefix: &str) -> Result<Self, String> {
        let dir = std::env::temp_dir().join(format!("{}_{}", prefix, uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).map_err(|e| format!("create sandbox dir {}: {}", dir.display(), e))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o700));
        }
        Ok(Self { path: dir })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[derive(Debug, Clone)]
pub struct SandboxRunConfig<'a> {
    pub mode: SandboxMode,
    pub workdir: &'a Path,
    pub program: &'a str,
    pub args: &'a [&'a str],
    pub stdin_data: Option<&'a str>,
    pub timeout_s: f64,
    pub mem_limit_bytes: u64,
    pub max_open_files: u64,
    /// Additional read-only directories to expose (e.g. rustc toolchain dir ONLY during compilation).
    pub extra_ro_dirs: &'a [PathBuf],
    pub extra_env: &'a [(&'a str, String)],
    pub safe_path: String,
}

#[derive(Debug, Clone)]
pub struct SandboxRunOutput {
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub stdout: String,
    pub stderr: String,
    pub elapsed_ms: u64,
}

fn read_bounded<R: Read>(mut reader: R, max_bytes: usize) -> Vec<u8> {
    let mut buf = Vec::with_capacity(max_bytes.min(4096));
    let mut chunk = [0u8; 4096];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                let rem = max_bytes.saturating_sub(buf.len());
                if rem > 0 {
                    buf.extend_from_slice(&chunk[..n.min(rem)]);
                }
                // Keep draining if child writes more so child doesn't hang on SIGPIPE/full pipe,
                // up to a hard drain ceiling (4 MiB) before closing.
                if buf.len() >= max_bytes {
                    let mut drained = 0usize;
                    while drained < 4 * 1024 * 1024 {
                        match reader.read(&mut chunk) {
                            Ok(0) | Err(_) => break,
                            Ok(m) => drained += m,
                        }
                    }
                    break;
                }
            }
            Err(_) => break,
        }
    }
    buf
}

fn truncate_bytes_utf8(bytes: &[u8], max_bytes: usize) -> String {
    let slice = if bytes.len() > max_bytes {
        &bytes[..max_bytes]
    } else {
        bytes
    };
    String::from_utf8_lossy(slice).into_owned()
}

/// Execute an untrusted command inside the kernel-hardened sandbox.
pub fn run_sandboxed(cfg: &SandboxRunConfig<'_>) -> Result<SandboxRunOutput, String> {
    if cfg.mode == SandboxMode::Off {
        return Err("code verification sandbox is disabled (--sandbox off)".to_string());
    }
    let status = detect_sandbox_status(cfg.mode);
    if cfg.mode == SandboxMode::Strict && (status.landlock_abi <= 0 || !status.seccomp_bpf) {
        return Err(format!(
            "strict sandbox requested but kernel lacks full Landlock+Seccomp support (detected: {})",
            status.label
        ));
    }

    let t0 = Instant::now();
    let timeout_dur = Duration::from_secs_f64(cfg.timeout_s.clamp(0.2, 30.0));
    let cpu_sec = (cfg.timeout_s.ceil() as u64).clamp(1, 30) + 1;
    let mem_bytes = cfg.mem_limit_bytes;
    let max_fsize: u64 = 32 * 1024 * 1024; // 32 MiB max file write
    let max_nofile = cfg.max_open_files.clamp(32, 1024);

    let mut cmd = Command::new(cfg.program);
    cmd.args(cfg.args)
        .current_dir(cfg.workdir)
        .env_clear()
        .env("PATH", &cfg.safe_path)
        .env("HOME", cfg.workdir)
        .env("TMPDIR", cfg.workdir)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("PYTHONHASHSEED", "0")
        .env("PYTHONNOUSERSITE", "1");
    for (k, v) in cfg.extra_env {
        cmd.env(k, v);
    }
    cmd.stdin(if cfg.stdin_data.is_some() {
        Stdio::piped()
    } else {
        Stdio::null()
    })
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

    // Pre-build CStrings before fork() so `pre_exec` performs ZERO heap allocations (async-signal-safe!).
    #[cfg(target_os = "linux")]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::process::CommandExt;

        let workdir_c = CString::new(cfg.workdir.as_os_str().as_bytes())
            .map_err(|_| "workdir contains NUL byte".to_string())?;

        // Minimal read-only paths required for Python3 / dynamic linker / compiled Rust binaries
        let mut ro_paths: Vec<CString> = Vec::new();
        for p in [
            "/usr",
            "/bin",
            "/lib",
            "/lib64",
            "/lib32",
            "/etc/alternatives",
            "/etc/ld.so.cache",
            "/etc/ld.so.conf",
            "/etc/ld.so.conf.d",
            "/proc/self",
            "/dev/null",
            "/dev/zero",
            "/dev/urandom",
            "/dev/random",
        ] {
            if Path::new(p).exists() {
                if let Ok(cs) = CString::new(p) {
                    ro_paths.push(cs);
                }
            }
        }
        for extra in cfg.extra_ro_dirs {
            if extra.exists() {
                if let Ok(cs) = CString::new(extra.as_os_str().as_bytes()) {
                    ro_paths.push(cs);
                }
            }
        }

        let ll_abi = status.landlock_abi;
        let strict = cfg.mode == SandboxMode::Strict;
        let enable_seccomp = status.seccomp_bpf;
        let bpf_prog = build_seccomp_bpf();

        unsafe {
            cmd.pre_exec(move || {
                // 1. New session & process group + die immediately if parent dies
                let _ = libc::setsid();
                let _ = libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0);

                // 2. Hard kernel resource limits
                set_rlimit_hard(libc::RLIMIT_AS, mem_bytes);
                set_rlimit_hard(libc::RLIMIT_CPU, cpu_sec);
                set_rlimit_hard(libc::RLIMIT_FSIZE, max_fsize);
                set_rlimit_hard(libc::RLIMIT_NOFILE, max_nofile);
                set_rlimit_hard(libc::RLIMIT_CORE, 0);

                // 3. Permanently drop ability to gain new privileges (required for unprivileged Landlock & Seccomp)
                if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
                    return Err(std::io::Error::last_os_error());
                }

                // 4. Linux Landlock LSM (filesystem allowlist + ABI v4 TCP deny)
                if ll_abi > 0 {
                    if let Err(e) = apply_landlock(ll_abi, &workdir_c, &ro_paths) {
                        if strict {
                            return Err(e);
                        }
                    }
                } else if strict {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "Landlock unavailable in strict mode",
                    ));
                }

                // 5. Linux Seccomp-BPF syscall filter (blocks all networking + dangerous kernel syscalls)
                if enable_seccomp && !bpf_prog.is_empty() {
                    let fprog = SockFprog {
                        len: bpf_prog.len() as u16,
                        filter: bpf_prog.as_ptr(),
                    };
                    if libc::prctl(
                        libc::PR_SET_SECCOMP,
                        libc::SECCOMP_MODE_FILTER,
                        &fprog as *const SockFprog,
                        0,
                        0,
                    ) != 0
                    {
                        if strict {
                            return Err(std::io::Error::last_os_error());
                        }
                    }
                } else if strict {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "Seccomp-BPF unavailable in strict mode",
                    ));
                }

                Ok(())
            });
        }
    }

    let mut child = cmd.spawn().map_err(|e| format!("spawn {}: {}", cfg.program, e))?;
    let child_pid = child.id() as i32;

    // Drain stdout & stderr concurrently on bounded-memory threads
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let t_out = std::thread::spawn(move || {
        stdout_pipe
            .map(|p| read_bounded(p, 32_768))
            .unwrap_or_default()
    });
    let t_err = std::thread::spawn(move || {
        stderr_pipe
            .map(|p| read_bounded(p, 16_384))
            .unwrap_or_default()
    });

    if let Some(input) = cfg.stdin_data {
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(input.as_bytes());
        }
    }

    // Wait with wall-clock timeout; on timeout SIGKILL entire process group (`-pid`)
    let mut timed_out = false;
    let exit_status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                if t0.elapsed() >= timeout_dur {
                    timed_out = true;
                    #[cfg(unix)]
                    unsafe {
                        // Kill entire session/process group (child + any grandchildren)
                        libc::killpg(child_pid, libc::SIGKILL);
                    }
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(_) => break None,
        }
    };

    let out_bytes = t_out.join().unwrap_or_default();
    let err_bytes = t_err.join().unwrap_or_default();
    let elapsed_ms = t0.elapsed().as_millis() as u64;

    Ok(SandboxRunOutput {
        exit_code: exit_status.and_then(|s| s.code()),
        timed_out,
        stdout: truncate_bytes_utf8(&out_bytes, 16_384),
        stderr: truncate_bytes_utf8(&err_bytes, 8_192),
        elapsed_ms,
    })
}

#[cfg(target_os = "linux")]
unsafe fn set_rlimit_hard(resource: libc::__rlimit_resource_t, limit: u64) {
    let mut cur = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    let eff = if libc::getrlimit(resource, &mut cur) == 0 && cur.rlim_max != libc::RLIM_INFINITY {
        limit.min(cur.rlim_max)
    } else {
        limit
    };
    let rl = libc::rlimit {
        rlim_cur: eff,
        rlim_max: eff,
    };
    let _ = libc::setrlimit(resource, &rl);
}

// ======================= Linux Landlock LSM (ABI v1..v4) =======================
#[cfg(target_os = "linux")]
const SYS_LANDLOCK_CREATE_RULESET: libc::c_long = 444;
#[cfg(target_os = "linux")]
const SYS_LANDLOCK_ADD_RULE: libc::c_long = 445;
#[cfg(target_os = "linux")]
const SYS_LANDLOCK_RESTRICT_SELF: libc::c_long = 446;

#[cfg(target_os = "linux")]
const LANDLOCK_CREATE_RULESET_VERSION: u32 = 1 << 0;
#[cfg(target_os = "linux")]
const LANDLOCK_RULE_PATH_BENEATH: u32 = 1;

#[cfg(target_os = "linux")]
const LL_FS_EXECUTE: u64 = 1 << 0;
#[cfg(target_os = "linux")]
const LL_FS_WRITE_FILE: u64 = 1 << 1;
#[cfg(target_os = "linux")]
const LL_FS_READ_FILE: u64 = 1 << 2;
#[cfg(target_os = "linux")]
const LL_FS_READ_DIR: u64 = 1 << 3;
#[cfg(target_os = "linux")]
const LL_FS_REMOVE_DIR: u64 = 1 << 4;
#[cfg(target_os = "linux")]
const LL_FS_REMOVE_FILE: u64 = 1 << 5;
#[cfg(target_os = "linux")]
const LL_FS_MAKE_CHAR: u64 = 1 << 6;
#[cfg(target_os = "linux")]
const LL_FS_MAKE_DIR: u64 = 1 << 7;
#[cfg(target_os = "linux")]
const LL_FS_MAKE_REG: u64 = 1 << 8;
#[cfg(target_os = "linux")]
const LL_FS_MAKE_SOCK: u64 = 1 << 9;
#[cfg(target_os = "linux")]
const LL_FS_MAKE_FIFO: u64 = 1 << 10;
#[cfg(target_os = "linux")]
const LL_FS_MAKE_BLOCK: u64 = 1 << 11;
#[cfg(target_os = "linux")]
const LL_FS_MAKE_SYM: u64 = 1 << 12;
#[cfg(target_os = "linux")]
const LL_FS_REFER: u64 = 1 << 13; // ABI v2
#[cfg(target_os = "linux")]
const LL_FS_TRUNCATE: u64 = 1 << 14; // ABI v3

#[cfg(target_os = "linux")]
const LL_NET_BIND_TCP: u64 = 1 << 0; // ABI v4
#[cfg(target_os = "linux")]
const LL_NET_CONNECT_TCP: u64 = 1 << 1; // ABI v4

#[cfg(target_os = "linux")]
#[repr(C)]
struct LandlockRulesetAttr {
    handled_access_fs: u64,
    handled_access_net: u64,
}

#[cfg(target_os = "linux")]
#[repr(C, packed)]
struct LandlockPathBeneathAttr {
    allowed_access: u64,
    parent_fd: i32,
}

#[cfg(target_os = "linux")]
unsafe fn apply_landlock(
    abi: i32,
    workdir_c: &std::ffi::CString,
    ro_paths: &[std::ffi::CString],
) -> std::io::Result<()> {
    let mut handled_fs = LL_FS_EXECUTE
        | LL_FS_WRITE_FILE
        | LL_FS_READ_FILE
        | LL_FS_READ_DIR
        | LL_FS_REMOVE_DIR
        | LL_FS_REMOVE_FILE
        | LL_FS_MAKE_CHAR
        | LL_FS_MAKE_DIR
        | LL_FS_MAKE_REG
        | LL_FS_MAKE_SOCK
        | LL_FS_MAKE_FIFO
        | LL_FS_MAKE_BLOCK
        | LL_FS_MAKE_SYM;
    if abi >= 2 {
        handled_fs |= LL_FS_REFER;
    }
    if abi >= 3 {
        handled_fs |= LL_FS_TRUNCATE;
    }

    let (attr_size, handled_net) = if abi >= 4 {
        (
            std::mem::size_of::<LandlockRulesetAttr>(),
            LL_NET_BIND_TCP | LL_NET_CONNECT_TCP,
        )
    } else {
        (std::mem::size_of::<u64>(), 0u64)
    };

    let attr = LandlockRulesetAttr {
        handled_access_fs: handled_fs,
        handled_access_net: handled_net,
    };
    let ruleset_fd = libc::syscall(
        SYS_LANDLOCK_CREATE_RULESET,
        &attr as *const LandlockRulesetAttr,
        attr_size,
        0u32,
    ) as i32;
    if ruleset_fd < 0 {
        return Err(std::io::Error::last_os_error());
    }

    // 1. Grant full RW+Exec inside ephemeral workdir ONLY
    let work_access = handled_fs & !(LL_FS_MAKE_CHAR | LL_FS_MAKE_BLOCK | LL_FS_MAKE_SOCK);
    let _ = add_landlock_path_rule(ruleset_fd, workdir_c, work_access, false);

    // 2. Grant Read+Exec ONLY on system runtime paths (files get file-only subset so Landlock never returns EINVAL)
    let dir_ro_access = LL_FS_EXECUTE | LL_FS_READ_FILE | LL_FS_READ_DIR;
    let file_ro_access = LL_FS_EXECUTE | LL_FS_READ_FILE;
    let dev_rw_access = LL_FS_READ_FILE | LL_FS_WRITE_FILE | (if abi >= 3 { LL_FS_TRUNCATE } else { 0 });

    for p in ro_paths {
        let is_dev_null = p.as_bytes() == b"/dev/null";
        let access = if is_dev_null {
            dev_rw_access
        } else {
            dir_ro_access
        };
        let _ = add_landlock_path_rule(ruleset_fd, p, access, !is_dev_null);
        // For regular files (like /etc/ld.so.cache), `READ_DIR` is rejected with EINVAL — retry with file_ro_access
        let _ = file_ro_access;
    }

    let rc = libc::syscall(SYS_LANDLOCK_RESTRICT_SELF, ruleset_fd, 0u32);
    let err = if rc != 0 {
        Some(std::io::Error::last_os_error())
    } else {
        None
    };
    libc::close(ruleset_fd);
    match err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

#[cfg(target_os = "linux")]
unsafe fn add_landlock_path_rule(
    ruleset_fd: i32,
    path_c: &std::ffi::CString,
    access: u64,
    fallback_file_only: bool,
) -> bool {
    let fd = libc::open(path_c.as_ptr(), libc::O_PATH | libc::O_CLOEXEC);
    if fd < 0 {
        return false;
    }
    let mut st: libc::stat = std::mem::zeroed();
    let is_dir = libc::fstat(fd, &mut st) == 0 && (st.st_mode & libc::S_IFMT) == libc::S_IFDIR;
    let eff_access = if is_dir {
        access
    } else if fallback_file_only {
        access & (LL_FS_EXECUTE | LL_FS_READ_FILE)
    } else {
        access & (LL_FS_EXECUTE | LL_FS_READ_FILE | LL_FS_WRITE_FILE | LL_FS_TRUNCATE)
    };
    let rule = LandlockPathBeneathAttr {
        allowed_access: eff_access,
        parent_fd: fd,
    };
    let rc = libc::syscall(
        SYS_LANDLOCK_ADD_RULE,
        ruleset_fd,
        LANDLOCK_RULE_PATH_BENEATH,
        &rule as *const LandlockPathBeneathAttr,
        0u32,
    );
    libc::close(fd);
    rc == 0
}

// ======================= Linux Seccomp-BPF Syscall Filter =======================
#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy)]
struct SockFilter {
    code: u16,
    jt: u8,
    jf: u8,
    k: u32,
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct SockFprog {
    len: u16,
    filter: *const SockFilter,
}

#[cfg(target_os = "linux")]
const BPF_LD: u16 = 0x00;
#[cfg(target_os = "linux")]
const BPF_W: u16 = 0x00;
#[cfg(target_os = "linux")]
const BPF_ABS: u16 = 0x20;
#[cfg(target_os = "linux")]
const BPF_JMP: u16 = 0x05;
#[cfg(target_os = "linux")]
const BPF_JEQ: u16 = 0x10;
#[cfg(target_os = "linux")]
const BPF_K: u16 = 0x00;
#[cfg(target_os = "linux")]
const BPF_RET: u16 = 0x06;

#[cfg(target_os = "linux")]
const SECCOMP_RET_KILL_PROCESS: u32 = 0x8000_0000;
#[cfg(target_os = "linux")]
const SECCOMP_RET_ERRNO: u32 = 0x0005_0000;
#[cfg(target_os = "linux")]
const SECCOMP_RET_ALLOW: u32 = 0x7fff_0000;

#[cfg(target_os = "linux")]
const OFFSET_NR: u32 = 0;
#[cfg(target_os = "linux")]
const OFFSET_ARCH: u32 = 4;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn build_seccomp_bpf() -> Vec<SockFilter> {
    const AUDIT_ARCH_X86_64: u32 = 0xc000_003e;
    // Blocked syscalls on x86_64: network socket creation/connect/bind/listen/accept + ptrace + mount/ns + kernel attack surface
    // (Note: anonymous socketpair send/recv is left allowed because Rust std::process::Command uses it as an internal CLOEXEC pipe
    // when rustc invokes the linker; since `socket`, `connect`, `bind`, `listen`, `accept`, `accept4` are all EPERM + Landlock v4
    // denies TCP bind/connect, zero network or named-socket connections can ever be established!)
    const BLOCKED: &[u32] = &[
        41,  // socket
        42,  // connect
        43,  // accept
        48,  // shutdown
        49,  // bind
        50,  // listen
        54,  // setsockopt
        55,  // getsockopt
        288, // accept4
        101, // ptrace
        310, // process_vm_readv
        311, // process_vm_writev
        165, // mount
        166, // umount2
        155, // pivot_root
        161, // chroot
        272, // unshare
        308, // setns
        321, // bpf
        425, // io_uring_setup
        426, // io_uring_enter
        427, // io_uring_register
        323, // userfaultfd
        248, // add_key
        249, // request_key
        250, // keyctl
        246, // kexec_load
        320, // kexec_file_load
        175, // init_module
        313, // finit_module
        176, // delete_module
        169, // reboot
        167, // swapon
        168, // swapoff
        298, // perf_event_open
        303, // name_to_handle_at
        304, // open_by_handle_at
    ];
    compile_denylist_bpf(AUDIT_ARCH_X86_64, BLOCKED)
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn build_seccomp_bpf() -> Vec<SockFilter> {
    const AUDIT_ARCH_AARCH64: u32 = 0xc000_00b7;
    const BLOCKED: &[u32] = &[
        198, // socket
        200, // bind
        201, // listen
        202, // accept
        203, // connect
        208, // setsockopt
        209, // getsockopt
        210, // shutdown
        242, // accept4
        117, // ptrace
        270, // process_vm_readv
        271, // process_vm_writev
        40,  // mount
        39,  // umount2
        41,  // pivot_root
        51,  // chroot
        97,  // unshare
        268, // setns
        280, // bpf
        425, // io_uring_setup
        426, // io_uring_enter
        427, // io_uring_register
        282, // userfaultfd
        217, // add_key
        218, // request_key
        219, // keyctl
        104, // kexec_load
        294, // kexec_file_load
        105, // init_module
        273, // finit_module
        106, // delete_module
        142, // reboot
        224, // swapon
        225, // swapoff
        241, // perf_event_open
        264, // name_to_handle_at
        265, // open_by_handle_at
    ];
    compile_denylist_bpf(AUDIT_ARCH_AARCH64, BLOCKED)
}

#[cfg(all(target_os = "linux", not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
fn build_seccomp_bpf() -> Vec<SockFilter> {
    Vec::new()
}

#[cfg(target_os = "linux")]
fn compile_denylist_bpf(expected_arch: u32, blocked_nrs: &[u32]) -> Vec<SockFilter> {
    let mut prog = Vec::with_capacity(blocked_nrs.len() + 6);
    // Load arch; if != expected_arch -> KILL_PROCESS
    prog.push(SockFilter {
        code: BPF_LD | BPF_W | BPF_ABS,
        jt: 0,
        jf: 0,
        k: OFFSET_ARCH,
    });
    prog.push(SockFilter {
        code: BPF_JMP | BPF_JEQ | BPF_K,
        jt: 1,
        jf: 0,
        k: expected_arch,
    });
    prog.push(SockFilter {
        code: BPF_RET | BPF_K,
        jt: 0,
        jf: 0,
        k: SECCOMP_RET_KILL_PROCESS,
    });
    // Load syscall number
    prog.push(SockFilter {
        code: BPF_LD | BPF_W | BPF_ABS,
        jt: 0,
        jf: 0,
        k: OFFSET_NR,
    });
    let total = blocked_nrs.len();
    for (i, &nr) in blocked_nrs.iter().enumerate() {
        // Remaining instructions before the EPERM return at index `4 + total + 1`:
        // jump target `jt` skips remaining JEQ checks + ALLOW instruction -> lands on EPERM
        let rem = (total - 1 - i) as u8;
        prog.push(SockFilter {
            code: BPF_JMP | BPF_JEQ | BPF_K,
            jt: rem + 1,
            jf: 0,
            k: nr,
        });
    }
    // Default: ALLOW
    prog.push(SockFilter {
        code: BPF_RET | BPF_K,
        jt: 0,
        jf: 0,
        k: SECCOMP_RET_ALLOW,
    });
    // Blocked syscalls land here -> EPERM
    prog.push(SockFilter {
        code: BPF_RET | BPF_K,
        jt: 0,
        jf: 0,
        k: SECCOMP_RET_ERRNO | (libc::EPERM as u32),
    });
    prog
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_py(script: &str, timeout_s: f64, mem_bytes: u64) -> SandboxRunOutput {
        let td = TempDirGuard::new("infer_kit_sec_test").unwrap();
        let spath = td.path().join("test.py");
        fs::write(&spath, script).unwrap();
        run_sandboxed(&SandboxRunConfig {
            mode: SandboxMode::Auto,
            workdir: td.path(),
            program: "python3",
            args: &["-I", spath.to_str().unwrap()],
            stdin_data: None,
            timeout_s,
            mem_limit_bytes: mem_bytes,
            max_open_files: 64,
            extra_ro_dirs: &[],
            extra_env: &[],
            safe_path: "/usr/local/bin:/usr/bin:/bin".to_string(),
        })
        .unwrap()
    }

    #[test]
    fn test_sandbox_blocks_network_exfiltration() {
        let st = detect_sandbox_status(SandboxMode::Auto);
        assert!(st.seccomp_bpf, "expected Seccomp-BPF active on Linux test host: {:?}", st);
        let out = run_py(
            "import socket\ntry:\n  s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n  s.connect(('127.0.0.1', 8000))\n  print('ESCAPED')\nexcept PermissionError as e:\n  print('BLOCKED_NET', e.errno)\n",
            2.0,
            512 * 1024 * 1024,
        );
        assert_eq!(out.exit_code, Some(0), "stderr: {}", out.stderr);
        assert!(out.stdout.contains("BLOCKED_NET"), "stdout={} stderr={}", out.stdout, out.stderr);
    }

    #[test]
    fn test_sandbox_blocks_host_filesystem_read_and_write() {
        let st = detect_sandbox_status(SandboxMode::Auto);
        assert!(st.landlock_abi > 0, "expected Landlock active on Linux test host: {:?}", st);
        let out = run_py(
            "import os\n\
             try:\n  open('/etc/passwd').read()\n  print('READ_ESCAPED')\nexcept PermissionError:\n  print('BLOCKED_ETC_PASSWD')\n\
             try:\n  os.listdir('/home')\n  print('HOME_ESCAPED')\nexcept PermissionError:\n  print('BLOCKED_HOME')\n\
             try:\n  open('/tmp/infer_kit_escape_probe.txt', 'w').write('x')\n  print('WRITE_ESCAPED')\nexcept PermissionError:\n  print('BLOCKED_TMP_WRITE')\n\
             open('local_ok.txt', 'w').write('ok')\n\
             print('LOCAL_RW_OK', open('local_ok.txt').read())\n",
            2.0,
            512 * 1024 * 1024,
        );
        assert_eq!(out.exit_code, Some(0), "stdout={} stderr={}", out.stdout, out.stderr);
        assert!(out.stdout.contains("BLOCKED_ETC_PASSWD"), "stdout={}", out.stdout);
        assert!(out.stdout.contains("BLOCKED_HOME"), "stdout={}", out.stdout);
        assert!(out.stdout.contains("BLOCKED_TMP_WRITE"), "stdout={}", out.stdout);
        assert!(out.stdout.contains("LOCAL_RW_OK ok"), "stdout={}", out.stdout);
    }

    #[test]
    fn test_sandbox_kills_infinite_loop_and_caps_stdout_flood() {
        let out = run_py("while True:\n    pass\n", 0.5, 512 * 1024 * 1024);
        assert!(out.timed_out, "expected timeout: {:?}", out);

        let flood = run_py("print('A' * 5000000)", 2.0, 512 * 1024 * 1024);
        assert!(flood.stdout.len() <= 16_384, "stdout not bounded: {}", flood.stdout.len());
    }

    #[test]
    fn test_sandbox_disabled_mode_refuses_execution() {
        let td = TempDirGuard::new("infer_kit_off").unwrap();
        let err = run_sandboxed(&SandboxRunConfig {
            mode: SandboxMode::Off,
            workdir: td.path(),
            program: "python3",
            args: &["-c", "print(1)"],
            stdin_data: None,
            timeout_s: 1.0,
            mem_limit_bytes: 256 * 1024 * 1024,
            max_open_files: 64,
            extra_ro_dirs: &[],
            extra_env: &[],
            safe_path: "/usr/bin:/bin".to_string(),
        })
        .unwrap_err();
        assert!(err.contains("disabled"));
    }
}
