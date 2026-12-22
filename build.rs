fn main() {
    println!("cargo:rerun-if-changed=native");
    if std::env::var("TARGET").as_deref() == Ok("aarch64-apple-darwin") {
        cc::Build::new()
            .cpp(true)
            .std("c++17")
            .files(["native/metal.mm", "native/decoder.mm"])
            .flag("-fobjc-arc")
            .compile("text2midi_metal");
        for framework in ["Metal", "MetalPerformanceShaders", "Foundation"] {
            println!("cargo:rustc-link-lib=framework={framework}");
        }
    }
}
