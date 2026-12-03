fn main() {
    // v0.17.0-android.1: daftarkan show_sodium_ui sebagai command
    // aplikasi, supaya tauri-build men-generate permission
    // `allow-show-sodium-ui` yang dipakai capability mobile-remote
    // (tombol kembali ke UI di halaman layanan, Android).
    // v0.17.0-android.2: report_unread juga (bridge script di
    // halaman layanan melaporkan unread count dari sana). Perintah
    // bridge lain (unread_list, set_foreground, set_service_name,
    // notif_permission_state, request_notif_permission) hanya
    // dipanggil dari UI sendiri, jadi tidak butuh izin remote.
    // try_build mengembalikan Result (main mengembalikan ()),
    // jadi expect di sini — sama seperti build() bawaan.
    tauri_build::try_build(tauri_build::Attributes::new().app_manifest(
        tauri_build::AppManifest::new().commands(&["show_sodium_ui", "report_unread"]),
    ))
    .expect("tauri-build gagal");
}
