use std::path::PathBuf;
use std::process::Command;

fn detect_cuda_home() -> Option<PathBuf> {
    for var in ["CUDA_HOME", "CUDA_PATH"] {
        if let Ok(val) = std::env::var(var) {
            let p = PathBuf::from(&val);
            if p.join("bin/nvcc").is_file() {
                return Some(p);
            }
        }
    }
    if let Ok(out) = Command::new("which").arg("nvcc").output() {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if let Ok(canon) = std::fs::canonicalize(&s) {
                if let Some(root) = canon.parent().and_then(|p| p.parent()) {
                    return Some(root.to_path_buf());
                }
            }
        }
    }
    let default_link = PathBuf::from("/usr/local/cuda");
    if default_link.join("bin/nvcc").is_file() {
        return Some(default_link);
    }
    if let Ok(entries) = std::fs::read_dir("/usr/local") {
        let mut candidates: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| n.starts_with("cuda-"))
                    .unwrap_or(false)
                    && p.join("bin/nvcc").is_file()
            })
            .collect();
        candidates.sort();
        if let Some(last) = candidates.pop() {
            return Some(last);
        }
    }
    None
}

fn main() {
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    if let Some(cuda_home) = detect_cuda_home() {
        for rel in ["lib64", "targets/x86_64-linux/lib"] {
            let p = cuda_home.join(rel);
            if p.is_dir() {
                println!("cargo:rustc-link-arg=-Wl,-rpath,{}", p.display());
            }
        }
    }
    // Always add standard /usr/local/cuda/lib64 fallback rpath so binary runs without LD_LIBRARY_PATH
    println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/local/cuda/lib64");
}
