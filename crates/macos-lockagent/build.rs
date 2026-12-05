fn main() {
    #[cfg(target_os = "macos")]
    {
        let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        let info_plist = std::path::Path::new(&manifest_dir).join("Info.plist");

        println!("cargo:rerun-if-changed=src/macos_bridge.mm");
        println!("cargo:rerun-if-changed=Info.plist");

        cc::Build::new()
            .cpp(true)
            .file("src/macos_bridge.mm")
            .flag("-ObjC++")
            .flag("-fobjc-arc")
            .flag("-std=c++17")
            .compile("ufaceid_macos_lockagent");

        // Embed Info.plist directly into the standalone Mach-O binary (`__TEXT,__info_plist`)
        // so macOS Camera/Accessibility TCC work without any `.app` bundle wrapper.
        println!(
            "cargo:rustc-link-arg-bin=ufaceid-lockagent=-Wl,-sectcreate,__TEXT,__info_plist,{}",
            info_plist.display()
        );

        for fw in [
            "ApplicationServices",
            "Carbon",
            "Cocoa",
            "CoreFoundation",
            "CoreGraphics",
            "Foundation",
            "IOKit",
            "QuartzCore",
            "Security",
        ] {
            println!("cargo:rustc-link-lib=framework={fw}");
        }
    }
}
