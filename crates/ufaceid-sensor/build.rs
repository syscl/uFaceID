fn main() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let prefer_dynamic = std::env::var("ORT_PREFER_DYNAMIC_LINK")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    if target_os == "macos" {
        let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        let info_plist = std::path::Path::new(&manifest_dir).join("Info.plist");

        println!("cargo:rerun-if-changed=src/macos_sandbox.mm");
        println!("cargo:rerun-if-changed=Info.plist");
        println!("cargo:rerun-if-env-changed=ORT_PREFER_DYNAMIC_LINK");

        cc::Build::new()
            .cpp(true)
            .file("src/macos_sandbox.mm")
            .flag("-ObjC++")
            .flag("-fobjc-arc")
            .flag("-std=c++17")
            .compile("ufaceid_sensor_sandbox");

        println!(
            "cargo:rustc-link-arg-bin=ufaceid-sensor=-Wl,-sectcreate,__TEXT,__info_plist,{}",
            info_plist.display()
        );

        if target_arch == "x86_64" || prefer_dynamic {
            // Pin root-owned `/usr/local/libexec/ufaceid` FIRST so installed binaries always
            // load the verified libonnxruntime dylib before `@executable_path`.
            println!("cargo:rustc-link-arg-bin=ufaceid-sensor=-Wl,-rpath,/usr/local/libexec/ufaceid");
            println!("cargo:rustc-link-arg-bin=ufaceid-sensor=-Wl,-rpath,@executable_path");
            println!("cargo:rustc-link-arg-tests=-Wl,-rpath,/usr/local/libexec/ufaceid");
            println!("cargo:rustc-link-arg-tests=-Wl,-rpath,@executable_path");
        }
    }
}
