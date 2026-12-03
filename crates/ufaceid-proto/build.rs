fn main() {
    #[cfg(target_os = "macos")]
    {
        println!("cargo:rerun-if-changed=src/macos_peer.mm");
        cc::Build::new()
            .cpp(true)
            .file("src/macos_peer.mm")
            .flag("-ObjC++")
            .flag("-fobjc-arc")
            .flag("-std=c++17")
            .compile("ufaceid_proto_macos_peer");

        for fw in ["CoreFoundation", "Foundation", "Security"] {
            println!("cargo:rustc-link-lib=framework={fw}");
        }
        println!("cargo:rustc-link-lib=bsm");
    }
}
