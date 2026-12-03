fn main() {
    #[cfg(target_os = "macos")]
    {
        println!("cargo:rerun-if-changed=src/macos_avf.mm");
        cc::Build::new()
            .cpp(true)
            .file("src/macos_avf.mm")
            .flag("-ObjC++")
            .flag("-fobjc-arc")
            .flag("-std=c++17")
            .compile("ufaceid_macos_avf");

        for fw in [
            "AVFoundation",
            "CoreMedia",
            "CoreVideo",
            "CoreMediaIO",
            "Foundation",
        ] {
            println!("cargo:rustc-link-lib=framework={fw}");
        }
    }
}
