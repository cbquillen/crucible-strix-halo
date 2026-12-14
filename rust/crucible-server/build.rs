//! Builds the C side of the image decoders (src/vision/pil/shim.c) and links the image codec libraries:
//! libjpeg-turbo, zlib, and libwebp (with libwebpdemux).
//!
//! When `CRUCIBLE_STATIC_CODECS=1` is set (used for the M3c glibc-baseline portable release build), links the
//! static `.a` archives so the shipped `crucible` binary has zero distro-specific SONAME dependencies (such as
//! `libjpeg.so.8` vs `libjpeg.so.62`).
use std::path::{Path, PathBuf};

/// The llama.cpp Web UI that `serve --llama-ui` serves from the binary: the files of `webui/dist` (written by
/// `make webui`, tools/build_webui.sh), or of CRUCIBLE_WEBUI_DIR, as `$OUT_DIR/webui.rs`. Without a build the table is
/// empty and the server answers the API only (or serves `--llama-ui-static DIR`). `webui/` itself is in git (its
/// README), so the change check below always names a directory that exists: Cargo reruns a script on every build for a
/// path that does not.
fn embed_webui() {
    println!("cargo:rerun-if-env-changed=CRUCIBLE_WEBUI_DIR");
    println!("cargo:rerun-if-changed=webui");
    let root = match std::env::var("CRUCIBLE_WEBUI_DIR").ok().filter(|d| !d.is_empty()) {
        Some(dir) => {
            println!("cargo:rerun-if-changed={dir}");
            PathBuf::from(dir)
        }
        None => Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("webui/dist"),
    };
    let mut files = vec![];
    if root.join("index.html").is_file() {
        collect(&root, &root, &mut files);
    }
    files.sort();
    let mut out = String::from("pub static FILES: &[(&str, &[u8])] = &[\n");
    for (name, path) in &files {
        out.push_str(&format!("    ({name:?}, include_bytes!({:?})),\n", path.display().to_string()));
    }
    out.push_str("];\n");
    let target = Path::new(&std::env::var("OUT_DIR").unwrap()).join("webui.rs");
    std::fs::write(target, out).expect("write webui.rs");
}

/// The files under dir as (path relative to root with "/" separators, absolute path). Dot files are left out: the
/// server never names one.
fn collect(root: &Path, dir: &Path, files: &mut Vec<(String, PathBuf)>) {
    let mut entries: Vec<_> = std::fs::read_dir(dir).expect("read the web UI build").flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            collect(root, &path, files);
        } else if path.is_file() {
            let relative = path.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/");
            files.push((relative, std::fs::canonicalize(&path).unwrap()));
        }
    }
}

fn main() {
    embed_webui();
    println!("cargo:rerun-if-changed=src/vision/pil/shim.c");
    println!("cargo:rerun-if-env-changed=CRUCIBLE_STATIC_CODECS");
    println!("cargo:rerun-if-env-changed=CRUCIBLE_STATIC_CODECS_DIR");
    cc::Build::new().file("src/vision/pil/shim.c").warnings(true).extra_warnings(true).compile("crucible_pil_shim");
    if std::env::var("CRUCIBLE_STATIC_CODECS").as_deref() == Ok("1") {
        let custom_dir = std::env::var("CRUCIBLE_STATIC_CODECS_DIR").ok().filter(|d| !d.is_empty());
        let has_sharpyuv = if let Some(dir) = custom_dir {
            println!("cargo:rustc-link-search=native={dir}");
            Path::new(&dir).join("libsharpyuv.a").is_file()
        } else {
            let sys_dirs = ["/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib"];
            for dir in sys_dirs {
                if Path::new(dir).is_dir() {
                    println!("cargo:rustc-link-search=native={dir}");
                }
            }
            sys_dirs.iter().any(|dir| Path::new(dir).join("libsharpyuv.a").is_file())
        };
        for library in ["jpeg", "z", "webpdemux", "webp"] {
            println!("cargo:rustc-link-lib=static={library}");
        }
        if has_sharpyuv {
            println!("cargo:rustc-link-lib=static=sharpyuv");
        }
    } else {
        for library in ["jpeg", "z", "webpdemux", "webp"] {
            println!("cargo:rustc-link-lib=dylib={library}");
        }
    }
}
