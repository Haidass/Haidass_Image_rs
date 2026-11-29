use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rustc-check-cfg=cfg(haidass_coreml)");
    println!("cargo:rerun-if-changed=src/dit/coreml_bridge.m");
    if env::var_os("CARGO_FEATURE_COREML").is_none()
        || !env::var("TARGET").is_ok_and(|target| target == "aarch64-apple-darwin")
    {
        return;
    }

    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo output directory"));
    let object = out.join("coreml_bridge.o");
    let archive = out.join("libhaidass_coreml.a");
    run(Command::new("xcrun")
        .args([
            "--sdk",
            "macosx",
            "clang",
            "-arch",
            "arm64",
            "-mmacosx-version-min=11.0",
            "-O3",
            "-fobjc-arc",
            "-c",
            "src/dit/coreml_bridge.m",
            "-o",
        ])
        .arg(&object));
    run(Command::new("xcrun")
        .args(["--sdk", "macosx", "libtool", "-static", "-o"])
        .arg(&archive)
        .arg(&object));
    println!("cargo:rustc-cfg=haidass_coreml");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=haidass_coreml");
    println!("cargo:rustc-link-lib=framework=CoreML");
    println!("cargo:rustc-link-lib=framework=Foundation");
}

fn run(command: &mut Command) {
    let status = command.status().expect("run the macOS development tools");
    assert!(status.success(), "{command:?} failed with {status}");
}
