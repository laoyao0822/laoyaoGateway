fn main() -> Result<(), Box<dyn std::error::Error>> {
    let protos = [
        "../../proto/request_service.proto",
        "../../proto/peer_sync.proto",
    ];
    for p in &protos {
        println!("cargo:rerun-if-changed={p}");
    }
    tonic_build::configure()
        .build_server(true)
        .build_client(true)
        .compile_protos(&protos, &["../../proto"])?;
    Ok(())
}
