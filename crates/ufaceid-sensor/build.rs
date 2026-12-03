fn main() {
    #[cfg(target_os = "macos")]
    {
        let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        let info_plist = std::path::Path::new(&manifest_dir).join("Info.plist");

        println!("cargo:rerun-if-changed=src/macos_sandbox.mm");
        println!("cargo:rerun-if-changed=Info.plist");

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
    }
}
