fn main() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let prefer_dynamic = std::env::var("ORT_PREFER_DYNAMIC_LINK")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    if target_os == "macos" {
        println!("cargo:rerun-if-changed=src/macos_od.mm");
        println!("cargo:rerun-if-env-changed=ORT_PREFER_DYNAMIC_LINK");
        cc::Build::new()
            .cpp(true)
            .file("src/macos_od.mm")
            .flag("-ObjC++")
            .flag("-fobjc-arc")
            .flag("-std=c++17")
            .compile("ufaceid_macos_od");

        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=OpenDirectory");

        if target_arch == "x86_64" || prefer_dynamic {
            // Pin root-owned `/usr/local/libexec/ufaceid` FIRST (on Intel Macs with Homebrew,
            // `/usr/local/bin` can be user-writable, so `@executable_path` must come second).
            for bin in ["ufaceid", "ufaceidd"] {
                println!("cargo:rustc-link-arg-bin={bin}=-Wl,-rpath,/usr/local/libexec/ufaceid");
                println!("cargo:rustc-link-arg-bin={bin}=-Wl,-rpath,@executable_path");
            }
            println!("cargo:rustc-link-arg-tests=-Wl,-rpath,/usr/local/libexec/ufaceid");
            println!("cargo:rustc-link-arg-tests=-Wl,-rpath,@executable_path");
            println!("cargo:rustc-link-arg-tests=-Wl,-rpath,@executable_path/..");
        }
    }
}
