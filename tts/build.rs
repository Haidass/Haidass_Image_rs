use std::{env, path::Path, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos")
        || env::var_os("CARGO_FEATURE_ONNX_STATIC").is_none()
    {
        return;
    }
    println!("cargo:rerun-if-env-changed=DEVELOPER_DIR");

    // The prebuilt ORT archive uses Clang's macOS availability checks.
    // rustc passes -nodefaultlibs, so link Clang's builtins explicitly.
    let output = Command::new("xcrun")
        .args(["--sdk", "macosx", "clang", "--print-libgcc-file-name"])
        .output()
        .expect("locate Apple Clang with xcrun");
    assert!(output.status.success(), "could not locate Apple Clang's runtime archive");
    let output = String::from_utf8(output.stdout).expect("UTF-8 Apple Clang runtime path");
    let archive = Path::new(output.trim());
    assert!(archive.is_file(), "Apple Clang runtime archive not found: {}", archive.display());
    println!("cargo:rustc-link-search=native={}", archive.parent().unwrap().display());
    println!("cargo:rustc-link-lib=static=clang_rt.osx");
}
