fn main() {
    // v0.17.0-android.1: daftarkan show_sodium_ui sebagai command
    // aplikasi, supaya tauri-build men-generate permission
    // `allow-show-sodium-ui` yang dipakai capability mobile-remote
    // (tombol kembali ke UI di halaman layanan, Android).
    tauri_build::try_build(tauri_build::Attributes::new().app_manifest(
        tauri_build::AppManifest::new().commands(&["show_sodium_ui"]),
    ))
}
