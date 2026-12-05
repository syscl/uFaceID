fn main() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let prefer_dynamic = std::env::var("ORT_PREFER_DYNAMIC_LINK")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    if target_os == "macos" && (target_arch == "x86_64" || prefer_dynamic) {
        println!("cargo:rerun-if-env-changed=ORT_LIB_PATH");
        println!("cargo:rerun-if-env-changed=ORT_LIB_LOCATION");
        println!("cargo:rerun-if-env-changed=ORT_PREFER_DYNAMIC_LINK");

        // Ensure `cargo test -p ufaceid-ml` resolves `@rpath/libonnxruntime.*.dylib` cleanly.
        println!("cargo:rustc-link-arg-tests=-Wl,-rpath,@executable_path");
        println!("cargo:rustc-link-arg-tests=-Wl,-rpath,@executable_path/..");
        println!("cargo:rustc-link-arg-tests=-Wl,-rpath,/usr/local/libexec/ufaceid");
        if let Ok(lib_dir) = std::env::var("ORT_LIB_PATH").or_else(|_| std::env::var("ORT_LIB_LOCATION")) {
            if !lib_dir.is_empty() {
                println!("cargo:rustc-link-arg-tests=-Wl,-rpath,{lib_dir}");
            }
        }
    }
}
