use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tauri::{AppHandle, Emitter, Manager, State};

use crate::AppState;

const MAX_HISTORY: usize = 100;
const MAX_ITERATIONS: usize = 10;

const MAX_MEMORIES: usize = 200;
const MAX_MEMORY_TEXT: usize = 200;
const MAX_RECALL: usize = 5;
const MAX_CSV_ROWS: usize = 50;
const MAX_CSV_BYTES: u64 = 2 * 1024 * 1024;
const MAX_CELL_CHARS: usize = 100;
const MAX_TABLE_CHARS: usize = 12_000;

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct TokenUsage {
    pub prompt: u64,
    pub completion: u64,
    pub total: u64,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct AgentMessage {
    pub id: String,
    pub role: String,   // "user" | "agent" | "system"
    pub text: String,
    pub time: u64,
    pub source: String, // "panel" | "telegram" | "system"
    #[serde(default)]
    pub tokens: Option<TokenUsage>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct AgentServiceInfo {
    pub id: String,
    pub name: String,
    pub url: String,
    pub allowed: bool,
}

pub struct AgentTask {
    pub text: String,
    pub source: String,
}

pub struct PendingConfirm {
    pub id: String,
    pub tx: mpsc::Sender<bool>,
}

#[derive(Default)]
pub struct AgentState {
    pub enabled: bool,
    pub tg_token: Option<String>,
    pub tg_chat_id: Option<i64>,
    pub api_base: Option<String>,
    pub api_key: Option<String>,
    pub model: Option<String>,
    pub poll_enabled: bool,
    pub services: Vec<AgentServiceInfo>,
    pub history: Vec<AgentMessage>,
    pub running: bool,
    pub workers_started: bool,
    pub tx_task: Option<mpsc::Sender<AgentTask>>,
    pub abort_flag: Arc<AtomicBool>,
    pub msg_seq: u64,
    pub eval_seq: u64,
    pub confirm_seq: u64,
    pub pending_evals: HashMap<String, (String, mpsc::Sender<Result<String, String>>)>,
    pub pending_confirm: Option<PendingConfirm>,
    pub last_order_snapshot: HashMap<String, HashSet<String>>,
    pub last_poll_status: Option<String>,
    pub history_loaded: bool,
    pub secrets_loaded: bool,
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct AgentSecrets {
    #[serde(default)]
    pub tg_token: String,
    #[serde(default)]
    pub api_key: String,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct AgentMemory {
    pub id: String,
    pub text: String,
    pub tags: Vec<String>,
    pub importance: u8,
    pub created: u64,
    pub updated: u64,
    pub used: u64,
}

fn load_secrets_from_store(app: &AppHandle) -> AgentSecrets {
    let cfg = crate::read_config_value(app);
    let Some(b64) = cfg.get("sodium.agentSecrets").and_then(|v| v.as_str()) else {
        return AgentSecrets::default();
    };
    let Some(blob) = crate::b64_decode(b64) else {
        return AgentSecrets::default();
    };
    let Ok(plain) = crate::dpapi_unprotect(&blob, None) else {
        return AgentSecrets::default();
    };
    serde_json::from_slice(&plain).unwrap_or_default()
}

fn save_secrets_to_store(app: &AppHandle, secrets: &AgentSecrets) -> Result<(), String> {
    let mut cfg = crate::read_config_value(app);
    if !cfg.is_object() {
        cfg = serde_json::json!({});
    }
    let obj = cfg.as_object_mut().expect("config object");
    if secrets.tg_token.is_empty() && secrets.api_key.is_empty() {
        obj.remove("sodium.agentSecrets");
    } else {
        let json = serde_json::to_vec(secrets).map_err(|e| e.to_string())?;
        let blob = crate::dpapi_protect(&json, None)?;
        obj.insert(
            "sodium.agentSecrets".to_string(),
            serde_json::Value::String(crate::b64_encode(&blob)),
        );
    }
    crate::write_config_value(app, &cfg)
}

fn ensure_secrets_loaded(app: &AppHandle) {
    let state = app.state::<AppState>();
    let already = state.agent.lock().unwrap().secrets_loaded;
    if already {
        return;
    }
    let sec = load_secrets_from_store(app);
    let mut ag = state.agent.lock().unwrap();
    if !ag.secrets_loaded {
        ag.secrets_loaded = true;
        if ag.tg_token.is_none() && !sec.tg_token.is_empty() {
            ag.tg_token = Some(sec.tg_token);
        }
        if ag.api_key.is_none() && !sec.api_key.is_empty() {
            ag.api_key = Some(sec.api_key);
        }
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn history_file_path(app: &AppHandle) -> Option<std::path::PathBuf> {
    app.path()
        .app_data_dir()
        .ok()
        .map(|d| d.join("agent_history.json"))
}

fn ensure_history_loaded(app: &AppHandle) {
    let state = app.state::<AppState>();
    let already = state.agent.lock().unwrap().history_loaded;
    if already {
        return;
    }
    let loaded: Vec<AgentMessage> = history_file_path(app)
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    let mut ag = state.agent.lock().unwrap();
    if !ag.history_loaded {
        ag.history_loaded = true;
        if ag.history.is_empty() && !loaded.is_empty() {
            ag.history = loaded;
        }
    }
}

fn save_history_to_disk(app: &AppHandle, history: &[AgentMessage]) {
    let Some(path) = history_file_path(app) else {
        return;
    };
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string(history) {
        let tmp = path.with_extension("json.tmp");
        if std::fs::write(&tmp, json).is_ok() {
            let _ = std::fs::rename(&tmp, &path);
        }
    }
}

// ============================================================================
// Memori agent semantik (SQLite + embeddings lokal)
// ----------------------------------------------------------------------------
// Penyimpanan: SQLite `agent_memory.sqlite` di folder data aplikasi — BUKAN
// di CFG_KEYS, supaya tidak ikut ter-ekspor bersama konfigurasi.
// - Tabel `memories`: teks, tags (JSON), importance, created/updated/used,
//   dan vektor embedding 384-dim sebagai BLOB (NULL kalau belum di-embed).
// - Tabel FTS5 `memories_fts` (sinkron via trigger) untuk pencarian kata
//   kunci; kalau build SQLite ini tidak mengaktifkan FTS5, recall jatuh
//   kembali ke pencocokan substring (lihat `recall_memories`).
// - Migrasi: kalau `agent_memory.json` lama masih ada dan tabel masih
//   kosong, isinya diimpor sekali lalu file JSON diganti nama menjadi
//   `agent_memory.json.migrated`. File JSON tidak lagi ditulis.
// ----------------------------------------------------------------------------
// Embedding: fastembed (ONNX Runtime) + all-MiniLM-L6-v2 quantized
// (`EmbeddingModel::AllMiniLML6V2Q`, ~23 MB, 384-dim). Model diunduh
// sekali dari Hugging Face saat pertama dipakai ke folder data aplikasi
// (`agent_embeddings/`, via `with_cache_dir`), lalu dipakai dari cache
// (tidak pernah diunduh ulang). Integritas file model diperiksa dengan
// SHA-256 (lihat `verify_embedding_cache`): hash dicatat di sidecar
// `.sha256` saat unduhan pertama berhasil (integritas unduhan itu
// sendiri sudah diverifikasi fastembed/hf-hub); kalau hash berubah di
// kemudian hari, file dihapus dan diunduh ulang saat init berikutnya.
// - Model bisa diganti: ubah `embed_model()` (mis. ke
//   `EmbeddingModel::MultilingualE5Small`, intfloat/multilingual-e5-small,
//   ~113 MB quantized, 384-dim, lebih baik untuk teks Indonesia) —
//   PERHATIAN: vektor tersimpan itu spesifik-model; ganti model berarti
//   kolom `embedding` harus dihitung ulang (baris lama di-backfill
//   otomatis, tapi skor lama dan baru tidak sebanding selama transisi).
// - Kalau model tidak bisa dimuat (mis. offline saat pertama jalan),
//   memori tetap bekerja: recall hanya memakai FTS5 dan embedding diisi
//   belakangan (backfill) begitu model tersedia.
// ============================================================================

/// Model embedding default. Ganti satu fungsi ini untuk ganti model
/// (lihat catatan di atas; MultilingualE5Small juga 384-dim).
fn embed_model() -> fastembed::EmbeddingModel {
    fastembed::EmbeddingModel::AllMiniLML6V2Q
}

/// Dimensi vektor model di atas.
const EMBED_DIM: usize = 384;
/// Ambang cosine similarity minimum supaya memori lolos hanya dari
/// kemiripan makna (tanpa cocok kata kunci).
const MIN_COSINE: f32 = 0.35;
/// Bobot skor gabungan (FTS5 + vektor) saat recall.
const W_FTS: f32 = 0.5;
const W_VEC: f32 = 0.5;
/// Bonus importance (1..=3) pada skor gabungan.
const W_IMPORTANCE: f32 = 0.05;
/// Berapa memori tanpa embedding yang di-backfill per panggilan recall.
const BACKFILL_BATCH: usize = 20;

/// Embedder dipakai ulang selama proses berjalan (sekali init, lalu cache).
static EMBEDDER: OnceLock<Mutex<Option<Arc<Mutex<fastembed::TextEmbedding>>>>> =
    OnceLock::new();

fn memory_db_path(app: &AppHandle) -> Option<std::path::PathBuf> {
    app.path()
        .app_data_dir()
        .ok()
        .map(|d| d.join("agent_memory.sqlite"))
}

fn embedding_cache_dir(app: &AppHandle) -> Option<std::path::PathBuf> {
    app.path()
        .app_data_dir()
        .ok()
        .map(|d| d.join("agent_embeddings"))
}

fn memory_file_path(app: &AppHandle) -> Option<std::path::PathBuf> {
    app.path()
        .app_data_dir()
        .ok()
        .map(|d| d.join("agent_memory.json"))
}

struct MemoryDb {
    conn: rusqlite::Connection,
    fts_ok: bool,
}

fn open_memory_db(app: &AppHandle) -> Result<MemoryDb, String> {
    let Some(path) = memory_db_path(app) else {
        return Err("Folder data aplikasi tidak tersedia.".to_string());
    };
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let conn = rusqlite::Connection::open(&path).map_err(|e| e.to_string())?;
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS memories (
            id TEXT PRIMARY KEY,
            text TEXT NOT NULL,
            tags TEXT NOT NULL,
            importance INTEGER NOT NULL DEFAULT 2,
            created INTEGER NOT NULL,
            updated INTEGER NOT NULL,
            used INTEGER NOT NULL DEFAULT 0,
            embedding BLOB
        );",
    )
    .map_err(|e| e.to_string())?;
    // FTS5: kalau build SQLite ini tidak mengaktifkannya, lanjut tanpa FTS
    // (recall memakai fallback substring).
    let fts_ok = conn
        .execute_batch(
            "CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(text, tags, content='memories', content_rowid='rowid');
             CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
               INSERT INTO memories_fts(rowid, text, tags) VALUES (new.rowid, new.text, new.tags);
             END;
             CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
               INSERT INTO memories_fts(memories_fts, rowid, text, tags) VALUES ('delete', old.rowid, old.text, old.tags);
             END;
             CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
               INSERT INTO memories_fts(memories_fts, rowid, text, tags) VALUES ('delete', old.rowid, old.text, old.tags);
               INSERT INTO memories_fts(rowid, text, tags) VALUES (new.rowid, new.text, new.tags);
             END;",
        )
        .is_ok();
    let mut db = MemoryDb { conn, fts_ok };
    migrate_json_memories(app, &mut db);
    Ok(db)
}

/// Impor sekali `agent_memory.json` lama ke SQLite (kalau tabel masih
/// kosong), lalu ganti nama file JSON supaya tidak diimpor dua kali.
fn migrate_json_memories(app: &AppHandle, db: &mut MemoryDb) {
    let count: i64 = db
        .conn
        .query_row("SELECT COUNT(*) FROM memories", [], |r| r.get(0))
        .unwrap_or(0);
    if count > 0 {
        return;
    }
    let Some(path) = memory_file_path(app) else {
        return;
    };
    let Ok(text) = std::fs::read_to_string(&path) else {
        return;
    };
    let Ok(rows) = serde_json::from_str::<Vec<AgentMemory>>(&text) else {
        return;
    };
    if rows.is_empty() {
        return;
    }
    for m in &rows {
        let tags = serde_json::to_string(&m.tags).unwrap_or_else(|_| "[]".to_string());
        let _ = db.conn.execute(
            "INSERT OR IGNORE INTO memories (id, text, tags, importance, created, updated, used, embedding) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, NULL)",
            rusqlite::params![m.id, m.text, tags, m.importance, m.created, m.updated, m.used],
        );
    }
    let _ = std::fs::rename(&path, path.with_extension("json.migrated"));
}

/// Muat semua memori beserta vektornya (maks 200 baris, murah).
fn db_all_memories(db: &MemoryDb) -> Vec<(i64, AgentMemory, Option<Vec<f32>>)> {
    let mut stmt = match db.conn.prepare(
        "SELECT rowid, id, text, tags, importance, created, updated, used, embedding FROM memories",
    ) {
        Ok(s) => s,
        Err(_) => return Vec::new(),
    };
    let rows = match stmt.query_map([], |r| {
        let tags_json: String = r.get(3)?;
        let tags: Vec<String> = serde_json::from_str(&tags_json).unwrap_or_default();
        let emb: Option<Vec<u8>> = r.get(8)?;
        Ok((
            r.get::<_, i64>(0)?,
            AgentMemory {
                id: r.get(1)?,
                text: r.get(2)?,
                tags,
                importance: r.get(4)?,
                created: r.get(5)?,
                updated: r.get(6)?,
                used: r.get(7)?,
            },
            emb.and_then(|b| blob_to_vec(&b)),
        ))
    }) {
        Ok(rows) => rows,
        Err(_) => return Vec::new(),
    };
    rows.flatten().collect()
}

/// Tolak penyimpanan secret ke memori. Token/API key tetap hanya
/// boleh hidup terenkripsi DPAPI (lihat AgentSecrets).
fn looks_like_secret(text: &str) -> bool {
    let low = text.to_lowercase();
    [
        "api_key", "apikey", "api-key", "api key", "token", "secret", "password", "passwd",
        "sk-", "bearer", "tg_token", "private key",
    ]
    .iter()
    .any(|k| low.contains(k))
}

fn memory_words(s: &str) -> Vec<String> {
    s.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.chars().count() >= 3)
        .map(|w| w.to_string())
        .collect()
}

/// Cari file model ONNX terkuantisasi di bawah cache dir (layout hf-hub).
fn find_model_onnx(dir: &std::path::Path) -> Option<std::path::PathBuf> {
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else {
            continue;
        };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p
                .file_name()
                .map(|n| n == "model_quantized.onnx")
                .unwrap_or(false)
            {
                return Some(p);
            }
        }
    }
    None
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

fn sha256_hex(path: &std::path::Path) -> Option<String> {
    use sha2::Digest;
    let mut f = std::fs::File::open(path).ok()?;
    let mut h = sha2::Sha256::new();
    let mut buf = [0u8; 8192];
    loop {
        use std::io::Read;
        let n = f.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Some(hex_encode(&h.finalize()))
}

/// Periksa integritas file model yang sudah terunduh.
/// - Tidak ada file model -> Ok (fastembed akan mengunduh).
/// - Ada file + sidecar cocok -> Ok.
/// - Ada file tanpa sidecar -> tulis sidecar (pin hash unduhan pertama;
///   integritas unduhan itu sendiri sudah diverifikasi fastembed/hf-hub).
/// - Ada file + sidecar tidak cocok -> hapus file (diunduh ulang saat init).
fn verify_embedding_cache(dir: &std::path::Path) -> Result<(), String> {
    let Some(model) = find_model_onnx(dir) else {
        return Ok(());
    };
    let sidecar = dir.join("model_quantized.onnx.sha256");
    let Some(hash) = sha256_hex(&model) else {
        return Ok(());
    };
    match std::fs::read_to_string(&sidecar) {
        Ok(pinned) if pinned.trim() == hash => Ok(()),
        Ok(_) => {
            let _ = std::fs::remove_file(&model);
            Ok(())
        }
        Err(_) => {
            let _ = std::fs::write(&sidecar, &hash);
            Ok(())
        }
    }
}

/// Muat embedder (diunduh sekali dari Hugging Face saat pertama dipakai,
/// lalu dari cache). Mengembalikan None kalau model tidak bisa dimuat
/// (mis. offline) — pemanggil harus lanjut tanpa vektor, bukan gagal.
fn get_embedder(
    app: &AppHandle,
) -> Option<Arc<Mutex<fastembed::TextEmbedding>>> {
    let cell = EMBEDDER.get_or_init(|| Mutex::new(None));
    let mut slot = match cell.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    if let Some(m) = slot.as_ref() {
        return Some(m.clone());
    }
    let dir = embedding_cache_dir(app)?;
    let _ = std::fs::create_dir_all(&dir);
    let _ = verify_embedding_cache(&dir);
    let model = fastembed::TextEmbedding::try_new(
        fastembed::InitOptions::new(embed_model())
            .with_cache_dir(dir.clone())
            .with_show_download_progress(true),
    )
    .ok()?;
    // Catat hash model yang baru terunduh (atau yang sudah ada).
    let _ = verify_embedding_cache(&dir);
    let arc = Arc::new(Mutex::new(model));
    *slot = Some(arc.clone());
    Some(arc)
}

fn vec_to_blob(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for f in v {
        out.extend_from_slice(&f.to_le_bytes());
    }
    out
}

fn blob_to_vec(b: &[u8]) -> Option<Vec<f32>> {
    if b.len() != EMBED_DIM * 4 || b.len() % 4 != 0 {
        return None;
    }
    Some(
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let (mut dot, mut na, mut nb) = (0f32, 0f32, 0f32);
    for i in 0..a.len() {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    let denom = (na * nb).sqrt();
    if denom == 0.0 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

/// Embed beberapa teks sebagai `passage:` (dokumen). None kalau gagal.
fn embed_texts(
    model: &Mutex<fastembed::TextEmbedding>,
    texts: &[String],
) -> Option<Vec<Vec<f32>>> {
    let docs: Vec<String> = texts.iter().map(|t| format!("passage: {t}")).collect();
    let guard = model.lock().ok()?;
    guard.embed(docs, None).ok()
}

/// Embed satu query sebagai `query:`. None kalau gagal.
fn embed_query(model: &Mutex<fastembed::TextEmbedding>, query: &str) -> Option<Vec<f32>> {
    let guard = model.lock().ok()?;
    guard
        .embed(vec![format!("query: {query}")], None)
        .ok()
        .and_then(|v| v.into_iter().next())
}

/// Isi embedding untuk memori yang masih NULL (maks 20 per panggilan).
fn backfill_embeddings(db: &MemoryDb, model: &Mutex<fastembed::TextEmbedding>) {
    let mut stmt = match db.conn.prepare(
        "SELECT id, text FROM memories WHERE embedding IS NULL LIMIT ?1",
    ) {
        Ok(s) => s,
        Err(_) => return,
    };
    let rows: Vec<(String, String)> = match stmt.query_map(
        rusqlite::params![BACKFILL_BATCH as i64],
        |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
    ) {
        Ok(rows) => rows.flatten().collect(),
        Err(_) => return,
    };
    if rows.is_empty() {
        return;
    }
    let texts: Vec<String> = rows.iter().map(|(_, t)| t.clone()).collect();
    let Some(vecs) = embed_texts(model, &texts) else {
        return;
    };
    for ((id, _), v) in rows.iter().zip(vecs.iter()) {
        let _ = db.conn.execute(
            "UPDATE memories SET embedding = ?1 WHERE id = ?2",
            rusqlite::params![vec_to_blob(v), id],
        );
    }
}

/// Rowid memori yang cocok FTS5 (kata kunci). Set kosong kalau FTS
/// tidak tersedia atau tidak ada kata kunci.
fn fts_match_rowids(db: &MemoryDb, query: &str) -> HashSet<i64> {
    if !db.fts_ok {
        return HashSet::new();
    }
    let words = memory_words(query);
    if words.is_empty() {
        return HashSet::new();
    }
    // MATCH 'w1 OR w2' — tiap kata dikutip supaya karakter khusus aman.
    let match_q: String = words
        .iter()
        .map(|w| format!("\"{}\"", w.replace('"', "\"\"")))
        .collect::<Vec<_>>()
        .join(" OR ");
    let mut stmt = match db
        .conn
        .prepare("SELECT rowid FROM memories_fts WHERE memories_fts MATCH ?1")
    {
        Ok(s) => s,
        Err(_) => return HashSet::new(),
    };
    let rows = match stmt.query_map(rusqlite::params![match_q], |r| r.get::<_, i64>(0)) {
        Ok(rows) => rows,
        Err(_) => return HashSet::new(),
    };
    rows.flatten().collect()
}

/// Cari memori yang relevan dengan query secara hybrid: FTS5 (kata kunci)
/// + cosine similarity vektor embedding (makna). Mengembalikan maks
/// `limit` memori; tiap yang terambil dihitung pemakaiannya (`used`)
/// supaya yang sering dipakai lebih awet.
fn recall_memories(app: &AppHandle, query: &str, limit: usize) -> Vec<AgentMemory> {
    let Ok(db) = open_memory_db(app) else {
        return Vec::new();
    };
    let qwords = memory_words(query);
    if qwords.is_empty() {
        return Vec::new();
    }
    // Backfill embedding dulu supaya skor vektor memakai data terbaru.
    let embedder = get_embedder(app);
    if let Some(model) = &embedder {
        backfill_embeddings(&db, model);
    }
    let all = db_all_memories(&db);
    if all.is_empty() {
        return Vec::new();
    }
    let qvec: Option<Vec<f32>> = embedder
        .as_ref()
        .and_then(|m| embed_query(m, query));
    let fts_hits = fts_match_rowids(&db, query);
    let mut scored: Vec<(f32, AgentMemory)> = Vec::new();
    for (rowid, m, emb) in &all {
        let fts_hit = if db.fts_ok {
            fts_hits.contains(rowid)
        } else {
            // Fallback tanpa FTS5: cocok substring seperti implementasi lama.
            let text_l = m.text.to_lowercase();
            let tags_l: Vec<String> = m.tags.iter().map(|t| t.to_lowercase()).collect();
            qwords.iter().any(|w| {
                text_l.contains(w.as_str())
                    || tags_l.iter().any(|t| t.contains(w.as_str()))
            })
        };
        let vec_score = match (&qvec, emb) {
            (Some(q), Some(e)) => cosine(q, e).clamp(0.0, 1.0),
            _ => 0.0,
        };
        if !fts_hit && vec_score < MIN_COSINE {
            continue;
        }
        let score = W_FTS * if fts_hit { 1.0 } else { 0.0 }
            + W_VEC * vec_score
            + W_IMPORTANCE * m.importance as f32;
        scored.push((score, m.clone()));
    }
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(b.1.updated.cmp(&a.1.updated))
    });
    let top: Vec<AgentMemory> = scored.into_iter().take(limit).map(|(_, m)| m).collect();
    if !top.is_empty() {
        for m in &top {
            let _ = db.conn.execute(
                "UPDATE memories SET used = used + 1 WHERE id = ?1",
                rusqlite::params![m.id],
            );
        }
    }
    top
}

/// Blok fakta pendek (maks 5) untuk disuntikkan ke konteks tugas.
/// Mengembalikan string kosong kalau tidak ada yang cocok.
fn memory_context_block(app: &AppHandle, query: &str) -> String {
    let found = recall_memories(app, query, MAX_RECALL);
    if found.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    for m in found {
        out.push_str(&format!("- {}\n", m.text));
    }
    out
}

fn skills_dir(app: &AppHandle) -> Option<std::path::PathBuf> {
    let dir = app.path().app_data_dir().ok()?.join("agent_skills");
    let _ = std::fs::create_dir_all(&dir);
    Some(dir)
}

fn valid_skill_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 80
        && !name.contains("..")
        && !name.contains('/')
        && !name.contains('\\')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_' | ' '))
}

fn list_skill_names(app: &AppHandle) -> Vec<String> {
    let Some(dir) = skills_dir(app) else {
        return Vec::new();
    };
    let mut names = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for e in entries.flatten() {
            if e.path().is_file() {
                if let Some(n) = e.file_name().to_str() {
                    names.push(n.to_string());
                }
            }
        }
    }
    names.sort();
    names
}

fn next_msg(
    state: &mut AgentState,
    role: &str,
    text: String,
    source: &str,
    tokens: Option<TokenUsage>,
) -> AgentMessage {
    state.msg_seq += 1;
    let msg = AgentMessage {
        id: format!("ag-{}-{}", now_ms(), state.msg_seq),
        role: role.to_string(),
        text,
        time: now_ms(),
        source: source.to_string(),
        tokens,
    };
    state.history.push(msg.clone());
    if state.history.len() > MAX_HISTORY {
        let excess = state.history.len() - MAX_HISTORY;
        state.history.drain(0..excess);
    }
    msg
}

fn emit_status(app: &AppHandle, status: &str, detail: &str) {
    #[derive(Clone, Serialize)]
    struct StatusPayload<'a> {
        status: &'a str,
        detail: &'a str,
    }
    let _ = app.emit_to(
        crate::UI_LABEL,
        "agent-status",
        StatusPayload { status, detail },
    );
}

// ============================================================================
// Native Windows WinHTTP client (zero extra crate downloads)
// ============================================================================

struct ParsedUrl {
    https: bool,
    host: String,
    port: u16,
    path_and_query: String,
}

fn parse_http_url(url: &str) -> Result<ParsedUrl, String> {
    let (https, rest) = if let Some(r) = url.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = url.strip_prefix("http://") {
        (false, r)
    } else {
        return Err("URL harus diawali http:// atau https://".to_string());
    };
    let (authority, path_and_query) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    if authority.is_empty() {
        return Err("Host URL kosong".to_string());
    }
    let (host, port) = if let Some((h, p)) = authority.rsplit_once(':') {
        let port = p
            .parse::<u16>()
            .map_err(|_| "Port URL tidak valid".to_string())?;
        (h.to_string(), port)
    } else {
        (authority.to_string(), if https { 443 } else { 80 })
    };
    Ok(ParsedUrl {
        https,
        host,
        port,
        path_and_query: path_and_query.to_string(),
    })
}

fn url_host(url: &str) -> Option<String> {
    parse_http_url(url)
        .ok()
        .map(|p| p.host.trim_start_matches("www.").to_lowercase())
}

/// Exact-or-dot domain match: `web.whatsapp.com` matches
/// `whatsapp.com`, but `evilwhatsapp.com` does not. A bare
/// `ends_with` suffix check would let look-alike hosts through.
fn host_matches_domain(host: &str, domain: &str) -> bool {
    !host.is_empty()
        && !domain.is_empty()
        && (host == domain
            || host
                .strip_suffix(domain)
                .map(|prefix| prefix.ends_with('.'))
                .unwrap_or(false))
}

#[cfg(windows)]
pub fn http_request(
    method: &str,
    url: &str,
    headers: &[(&str, &str)],
    body: Option<&[u8]>,
    timeout_ms: i32,
) -> Result<(u16, Vec<u8>), String> {
    use windows::core::PCWSTR;
    use windows::Win32::Networking::WinHttp::{
        WinHttpCloseHandle, WinHttpConnect, WinHttpOpen, WinHttpOpenRequest,
        WinHttpQueryDataAvailable, WinHttpQueryHeaders, WinHttpReadData, WinHttpReceiveResponse,
        WinHttpSendRequest, WinHttpSetTimeouts, WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
        WINHTTP_FLAG_SECURE, WINHTTP_OPEN_REQUEST_FLAGS, WINHTTP_QUERY_FLAG_NUMBER,
        WINHTTP_QUERY_STATUS_CODE,
    };

    struct HandleGuard(*mut core::ffi::c_void);
    impl Drop for HandleGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let _ = WinHttpCloseHandle(self.0);
                }
            }
        }
    }

    let parsed = parse_http_url(url)?;
    let to_wide = |s: &str| -> Vec<u16> { s.encode_utf16().chain(Some(0)).collect() };

    let agent_w = to_wide("Sodium-Agent/1.0");
    let host_w = to_wide(&parsed.host);
    let method_w = to_wide(method);
    let path_w = to_wide(&parsed.path_and_query);

    unsafe {
        let session = WinHttpOpen(
            PCWSTR(agent_w.as_ptr()),
            WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
            PCWSTR::null(),
            PCWSTR::null(),
            0,
        );
        if session.is_null() {
            return Err("WinHttpOpen gagal".to_string());
        }
        let _session_g = HandleGuard(session);

        let _ = WinHttpSetTimeouts(session, timeout_ms, timeout_ms, timeout_ms, timeout_ms);

        let conn = WinHttpConnect(session, PCWSTR(host_w.as_ptr()), parsed.port, 0);
        if conn.is_null() {
            return Err("WinHttpConnect gagal".to_string());
        }
        let _conn_g = HandleGuard(conn);

        let flags = if parsed.https {
            WINHTTP_FLAG_SECURE
        } else {
            WINHTTP_OPEN_REQUEST_FLAGS(0)
        };
        let req = WinHttpOpenRequest(
            conn,
            PCWSTR(method_w.as_ptr()),
            PCWSTR(path_w.as_ptr()),
            PCWSTR::null(),
            PCWSTR::null(),
            std::ptr::null(),
            flags,
        );
        if req.is_null() {
            return Err("WinHttpOpenRequest gagal".to_string());
        }
        let _req_g = HandleGuard(req);

        let header_str: String = headers
            .iter()
            .map(|(k, v)| format!("{k}: {v}\r\n"))
            .collect();
        let header_w = to_wide(&header_str);
        let header_slice = if headers.is_empty() {
            None
        } else {
            Some(&header_w[..header_w.len() - 1])
        };

        let body_ptr = body.map(|b| b.as_ptr() as *const core::ffi::c_void);
        let body_len = body.map(|b| b.len() as u32).unwrap_or(0);

        WinHttpSendRequest(req, header_slice, body_ptr, body_len, body_len, 0)
            .map_err(|e| format!("Koneksi gagal: {e}"))?;

        WinHttpReceiveResponse(req, std::ptr::null_mut())
            .map_err(|e| format!("Tidak ada respons: {e}"))?;

        let mut status: u32 = 0;
        let mut status_len = std::mem::size_of::<u32>() as u32;
        WinHttpQueryHeaders(
            req,
            WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
            PCWSTR::null(),
            Some(&mut status as *mut u32 as *mut core::ffi::c_void),
            &mut status_len,
            std::ptr::null_mut(),
        )
        .map_err(|e| format!("Gagal membaca status HTTP: {e}"))?;

        let mut out = Vec::new();
        loop {
            let mut avail: u32 = 0;
            WinHttpQueryDataAvailable(req, &mut avail)
                .map_err(|e| format!("Gagal cek data HTTP: {e}"))?;
            if avail == 0 {
                break;
            }
            let mut buf = vec![0u8; avail as usize];
            let mut read: u32 = 0;
            WinHttpReadData(
                req,
                buf.as_mut_ptr() as *mut core::ffi::c_void,
                avail,
                &mut read,
            )
            .map_err(|e| format!("Gagal membaca body HTTP: {e}"))?;
            if read == 0 {
                break;
            }
            out.extend_from_slice(&buf[..read as usize]);
            if out.len() > 8 * 1024 * 1024 {
                return Err("Respons HTTP terlalu besar".to_string());
            }
        }

        Ok((status as u16, out))
    }
}

#[cfg(not(windows))]
pub fn http_request(
    _method: &str,
    _url: &str,
    _headers: &[(&str, &str)],
    _body: Option<&[u8]>,
    _timeout_ms: i32,
) -> Result<(u16, Vec<u8>), String> {
    Err("WinHTTP hanya tersedia di Windows".to_string())
}

fn http_get_json_with_headers(
    url: &str,
    headers: &[(&str, &str)],
    timeout_ms: i32,
) -> Result<serde_json::Value, String> {
    let mut all_headers = vec![
        ("Accept", "application/json"),
        ("Accept-Encoding", "identity"),
    ];
    all_headers.extend_from_slice(headers);
    let (status, bytes) = http_request("GET", url, &all_headers, None, timeout_ms)?;
    let val: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| {
        let preview: String = String::from_utf8_lossy(&bytes).chars().take(160).collect();
        format!("JSON tidak valid ({status}): {e} | isi: {preview}")
    })?;
    if status >= 400 {
        let desc = val
            .get("error")
            .and_then(|e| e.get("message"))
            .and_then(|v| v.as_str())
            .or_else(|| val.get("description").and_then(|v| v.as_str()))
            .unwrap_or("HTTP error");
        return Err(format!("HTTP {status}: {desc}"));
    }
    Ok(val)
}

fn http_get_json(url: &str, timeout_ms: i32) -> Result<serde_json::Value, String> {
    http_get_json_with_headers(url, &[], timeout_ms)
}

fn http_post_json(
    url: &str,
    headers: &[(&str, &str)],
    payload: &serde_json::Value,
    timeout_ms: i32,
) -> Result<serde_json::Value, String> {
    let body = serde_json::to_vec(payload).map_err(|e| e.to_string())?;
    let mut all_headers = vec![
        ("Content-Type", "application/json"),
        ("Accept", "application/json"),
        ("Accept-Encoding", "identity"),
    ];
    all_headers.extend_from_slice(headers);
    let (status, bytes) = http_request("POST", url, &all_headers, Some(&body), timeout_ms)?;
    let val: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| {
        let preview: String = String::from_utf8_lossy(&bytes).chars().take(160).collect();
        format!("JSON tidak valid ({status}): {e} | isi: {preview}")
    })?;
    if status >= 400 {
        let desc = val
            .get("error")
            .and_then(|e| e.get("message"))
            .and_then(|v| v.as_str())
            .or_else(|| val.get("description").and_then(|v| v.as_str()))
            .unwrap_or("HTTP error");
        return Err(format!("HTTP {status}: {desc}"));
    }
    Ok(val)
}

// ============================================================================
// Telegram Bot API helpers
// ============================================================================

fn tg_get_me(token: &str) -> Result<String, String> {
    let url = format!("https://api.telegram.org/bot{token}/getMe");
    let val = http_get_json(&url, 15_000)?;
    if !val.get("ok").and_then(|v| v.as_bool()).unwrap_or(false) {
        return Err("Token bot Telegram ditolak".to_string());
    }
    let username = val
        .get("result")
        .and_then(|r| r.get("username"))
        .and_then(|u| u.as_str())
        .unwrap_or("bot");
    Ok(format!("@{username}"))
}

pub fn tg_send_message(token: &str, chat_id: i64, text: &str) -> Result<(), String> {
    let url = format!("https://api.telegram.org/bot{token}/sendMessage");
    // Telegram batas 4096 karakter per pesan
    let chunk: String = text.chars().take(4000).collect();
    let payload = serde_json::json!({
        "chat_id": chat_id,
        "text": chunk,
    });
    let val = http_post_json(&url, &[], &payload, 15_000)?;
    if !val.get("ok").and_then(|v| v.as_bool()).unwrap_or(false) {
        return Err("Gagal mengirim pesan Telegram".to_string());
    }
    Ok(())
}

pub fn tg_send_multipart(
    token: &str,
    endpoint: &str, // "sendDocument" | "sendPhoto"
    field_name: &str, // "document" | "photo"
    chat_id: i64,
    filename: &str,
    bytes: &[u8],
    caption: Option<&str>,
) -> Result<(), String> {
    let boundary = "----SodiumAgentBoundary987654321";
    let mut body = Vec::with_capacity(bytes.len() + 512);
    let push_str = |b: &mut Vec<u8>, s: &str| b.extend_from_slice(s.as_bytes());

    push_str(&mut body, &format!("--{boundary}\r\n"));
    push_str(
        &mut body,
        "Content-Disposition: form-data; name=\"chat_id\"\r\n\r\n",
    );
    push_str(&mut body, &format!("{chat_id}\r\n"));

    if let Some(cap) = caption {
        if !cap.trim().is_empty() {
            let short_cap: String = cap.chars().take(900).collect();
            push_str(&mut body, &format!("--{boundary}\r\n"));
            push_str(
                &mut body,
                "Content-Disposition: form-data; name=\"caption\"\r\n\r\n",
            );
            push_str(&mut body, &format!("{short_cap}\r\n"));
        }
    }

    push_str(&mut body, &format!("--{boundary}\r\n"));
    push_str(
        &mut body,
        &format!(
            "Content-Disposition: form-data; name=\"{field_name}\"; filename=\"{filename}\"\r\n\
             Content-Type: application/octet-stream\r\n\r\n"
        ),
    );
    body.extend_from_slice(bytes);
    push_str(&mut body, &format!("\r\n--{boundary}--\r\n"));

    let url = format!("https://api.telegram.org/bot{token}/{endpoint}");
    let ct = format!("multipart/form-data; boundary={boundary}");
    let headers = [("Content-Type", ct.as_str())];
    let (status, resp) = http_request("POST", &url, &headers, Some(&body), 30_000)?;
    if status >= 400 {
        let preview: String = String::from_utf8_lossy(&resp).chars().take(160).collect();
        return Err(format!("Telegram {endpoint} gagal ({status}): {preview}"));
    }
    Ok(())
}

/// Ensure the service's webview exists and return it, creating it
/// through `create_service_webview` when missing.
///
/// Agent tools can run on any thread, so creation goes through
/// `run_on_main_thread`. The body mirrors the discipline of
/// `start_service_hidden` / `split_set_companion`: the
/// `lifecycle` lock, valid id/url, evict down to the live limit
/// when the service is not pinned, zoom + park + bridge attach,
/// and MRU newest-first (`retain` + `insert(0)`). This replaces
/// the old feature branch's `ensure_service_webview` helper.
fn ensure_agent_webview(
    app: &AppHandle,
    id: &str,
    url: &str,
) -> Result<tauri::Webview, String> {
    let label = crate::label_for(id);
    if let Some(wv) = app.get_webview(&label) {
        return Ok(wv);
    }
    if !crate::valid_id(id) || !crate::valid_url(url) {
        return Err("Layanan tidak valid".to_string());
    }
    let app_clone = app.clone();
    let id_s = id.to_string();
    let url_s = url.to_string();
    let (tx, rx) = std::sync::mpsc::channel::<Result<(), String>>();
    app.run_on_main_thread(move || {
        let res = (|| {
            let state = app_clone.state::<AppState>();
            let _lifecycle = state.lifecycle.lock().unwrap();
            let lbl = crate::label_for(&id_s);
            if app_clone.get_webview(&lbl).is_some() {
                return Ok(());
            }
            let window = state
                .main_window
                .lock()
                .unwrap()
                .clone()
                .ok_or_else(|| "main window missing".to_string())?;
            if !state.pinned.lock().unwrap().contains(&id_s) {
                let max = *state.max_alive.lock().unwrap();
                if max > 0 {
                    crate::evict_down_to(&app_clone, &state, max - 1);
                }
            }
            crate::create_service_webview(&app_clone, &state, &window, &id_s, &url_s)?;
            if let Some(wv) = app_clone.get_webview(&lbl) {
                let z = state.zoom.lock().unwrap().get(&id_s).copied().unwrap_or(1.0);
                let _ = wv.set_zoom(z);
                crate::park_webview(&wv);
            }
            crate::ensure_bridge_attached(&app_clone, &state, &id_s);
            {
                let mut mru = state.alive_mru.lock().unwrap();
                mru.retain(|l| l != &lbl);
                mru.insert(0, lbl);
            }
            crate::layout_services(&app_clone, &state, &window);
            crate::evict_over_limit(&app_clone, &state);
            Ok(())
        })();
        let _ = tx.send(res);
    })
    .map_err(|e| e.to_string())?;
    rx.recv_timeout(std::time::Duration::from_secs(10))
        .map_err(|_| "Timeout membuat webview layanan".to_string())??;
    // Beri jeda singkat agar halaman awal mulai termuat
    std::thread::sleep(std::time::Duration::from_millis(2500));
    app.get_webview(&label)
        .ok_or_else(|| "Webview layanan gagal dibuka".to_string())
}

#[cfg(windows)]
fn capture_webview_png(app: &AppHandle, service_id: &str) -> Result<Vec<u8>, String> {
    use webview2_com::Microsoft::Web::WebView2::Win32::COREWEBVIEW2_CAPTURE_PREVIEW_IMAGE_FORMAT_PNG;
    use webview2_com::CapturePreviewCompletedHandler;
    use windows::Win32::Foundation::HGLOBAL;
    use windows::Win32::System::Com::StructuredStorage::CreateStreamOnHGlobal;
    use windows::Win32::System::Com::{STATFLAG_NONAME, STATSTG, STREAM_SEEK_SET};

    let svc = find_allowed_service(app, service_id)?;
    let wv = ensure_agent_webview(app, &svc.id, &svc.url)?;

    let (tx, rx) = mpsc::channel::<Result<Vec<u8>, String>>();
    wv.with_webview(move |platform_wv| {
        let res = (|| unsafe {
            let core = platform_wv
                .controller()
                .CoreWebView2()
                .map_err(|e| format!("CoreWebView2 gagal: {e}"))?;
            let stream = CreateStreamOnHGlobal(HGLOBAL::default(), true)
                .map_err(|e| format!("CreateStreamOnHGlobal gagal: {e}"))?;
            let stream_clone = stream.clone();
            let tx_cb = tx.clone();
            let handler = CapturePreviewCompletedHandler::create(Box::new(move |hr| {
                let r = (|| {
                    hr.map_err(|e| format!("CapturePreview gagal: {e}"))?;
                    let mut stat = STATSTG::default();
                    stream_clone
                        .Stat(&mut stat, STATFLAG_NONAME)
                        .map_err(|e| format!("IStream Stat gagal: {e}"))?;
                    let size = stat.cbSize as usize;
                    stream_clone
                        .Seek(0, STREAM_SEEK_SET, None)
                        .map_err(|e| format!("IStream Seek gagal: {e}"))?;
                    let mut buf = vec![0u8; size];
                    let mut read: u32 = 0;
                    let _ = stream_clone.Read(
                        buf.as_mut_ptr() as *mut core::ffi::c_void,
                        size as u32,
                        Some(&mut read),
                    );
                    buf.truncate(read as usize);
                    Ok(buf)
                })();
                let _ = tx_cb.send(r);
                Ok(())
            }));
            core.CapturePreview(
                COREWEBVIEW2_CAPTURE_PREVIEW_IMAGE_FORMAT_PNG,
                &stream,
                &handler,
            )
            .map_err(|e| format!("CapturePreview call gagal: {e}"))?;
            Ok::<(), String>(())
        })();
        if let Err(e) = res {
            let _ = tx.send(Err(e));
        }
    })
    .map_err(|e| format!("with_webview gagal: {e}"))?;

    rx.recv_timeout(Duration::from_secs(15))
        .map_err(|_| "Timeout mengambil screenshot".to_string())?
}

#[cfg(not(windows))]
fn capture_webview_png(_app: &AppHandle, _service_id: &str) -> Result<Vec<u8>, String> {
    Err("Screenshot hanya tersedia di Windows".to_string())
}

// ============================================================================
// Browser Controller (eval JS + WebMessage result bridge)
// ============================================================================

const MAX_EVAL_RESULT_BYTES: usize = 64 * 1024;

pub fn handle_eval_result(state: &AppState, sender_service_id: &str, v: &serde_json::Value) {
    let Some(req_id) = v.get("reqId").and_then(|x| x.as_str()) else {
        return;
    };
    let tx = {
        let mut ag = state.agent.lock().unwrap();
        let matches_sender = ag
            .pending_evals
            .get(req_id)
            .is_some_and(|(expected_id, _)| expected_id == sender_service_id);
        if !matches_sender {
            return;
        }
        ag.pending_evals.remove(req_id).map(|(_, sender)| sender)
    };
    let Some(sender) = tx else {
        return;
    };
    let ok = v.get("ok").and_then(|x| x.as_bool()).unwrap_or(false);
    if ok {
        let data = match v.get("data") {
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(other) => other.to_string(),
            None => String::new(),
        };
        if data.len() > MAX_EVAL_RESULT_BYTES {
            let _ = sender.send(Err("Hasil eval melebihi batas 64 KB dan ditolak.".to_string()));
        } else {
            let _ = sender.send(Ok(data));
        }
    } else {
        let err = v
            .get("err")
            .and_then(|x| x.as_str())
            .unwrap_or("JS eval gagal")
            .to_string();
        let _ = sender.send(Err(err));
    }
}

fn find_allowed_service(app: &AppHandle, service_id: &str) -> Result<AgentServiceInfo, String> {
    let state = app.state::<AppState>();
    let ag = state.agent.lock().unwrap();
    let svc = ag
        .services
        .iter()
        .find(|s| s.id == service_id)
        .cloned()
        .ok_or_else(|| format!("Layanan '{service_id}' tidak ditemukan"))?;
    if !svc.allowed {
        return Err(format!(
            "Akses agent untuk layanan '{}' belum diizinkan di Pengaturan → Agent",
            svc.name
        ));
    }
    Ok(svc)
}

fn eval_service_js(
    app: &AppHandle,
    service_id: &str,
    js_body: &str,
    timeout_ms: u64,
) -> Result<String, String> {
    let svc = find_allowed_service(app, service_id)?;
    let wv = ensure_agent_webview(app, &svc.id, &svc.url)?;

    let (req_id, rx) = {
        let state = app.state::<AppState>();
        let mut ag = state.agent.lock().unwrap();
        ag.eval_seq += 1;
        let nonce = crate::random_token()
            .map(|b| crate::b64_encode(&b))
            .unwrap_or_else(|_| format!("{}-{}", now_ms(), ag.eval_seq));
        let id = format!("ag-eval-{nonce}");
        let (tx, rx) = mpsc::channel();
        ag.pending_evals.insert(id.clone(), (svc.id.clone(), tx));
        (id, rx)
    };

    let req_json = serde_json::to_string(&req_id).unwrap();
    let wrapped = format!(
        "(async function(){{try{{const __res=await (async function(){{{js_body}}})();window.chrome.webview.postMessage(JSON.stringify({{v:1,t:'agent_res',reqId:{req_json},ok:true,data:typeof __res==='string'?__res:JSON.stringify(__res??'')}}));}}catch(__e){{window.chrome.webview.postMessage(JSON.stringify({{v:1,t:'agent_res',reqId:{req_json},ok:false,err:String(__e&&__e.message||__e)}}));}}}})();"
    );

    if let Err(e) = wv.eval(&wrapped) {
        let state = app.state::<AppState>();
        state.agent.lock().unwrap().pending_evals.remove(&req_id);
        return Err(format!("Gagal menjalankan skrip di webview: {e}"));
    }

    match rx.recv_timeout(Duration::from_millis(timeout_ms)) {
        Ok(res) => res,
        Err(_) => {
            let state = app.state::<AppState>();
            state.agent.lock().unwrap().pending_evals.remove(&req_id);
            Err("Timeout menunggu respons halaman".to_string())
        }
    }
}

// ============================================================================
// Two-Path Confirmation (Panel Agent + Telegram)
// ============================================================================

fn ask_confirmation(app: &AppHandle, description: &str, details: &str) -> bool {
    let (confirm_id, rx, tg_token, tg_chat_id) = {
        let state = app.state::<AppState>();
        let mut ag = state.agent.lock().unwrap();
        ag.confirm_seq += 1;
        let id = format!("ag-cfm-{}", ag.confirm_seq);
        let (tx, rx) = mpsc::channel();
        ag.pending_confirm = Some(PendingConfirm { id: id.clone(), tx });
        (id, rx, ag.tg_token.clone(), ag.tg_chat_id)
    };

    #[derive(Clone, Serialize)]
    struct ConfirmPayload<'a> {
        id: &'a str,
        description: &'a str,
        details: &'a str,
    }
    let _ = app.emit_to(
        crate::UI_LABEL,
        "agent-confirm",
        ConfirmPayload {
            id: &confirm_id,
            description,
            details,
        },
    );

    if let (Some(tok), Some(cid)) = (tg_token, tg_chat_id) {
        let tg_msg = if details.is_empty() {
            format!(
                "⚠️ Konfirmasi diperlukan:\n{}\n\nBalas YA untuk lanjut atau TIDAK untuk batal (60 detik).",
                description
            )
        } else {
            format!(
                "⚠️ Konfirmasi diperlukan:\n{}\n{}\n\nBalas YA untuk lanjut atau TIDAK untuk batal (60 detik).",
                description, details
            )
        };
        let _ = tg_send_message(&tok, cid, &tg_msg);
    }

    let approved = rx
        .recv_timeout(Duration::from_secs(60))
        .unwrap_or(false);

    let state = app.state::<AppState>();
    let mut ag = state.agent.lock().unwrap();
    if ag
        .pending_confirm
        .as_ref()
        .is_some_and(|p| p.id == confirm_id)
    {
        ag.pending_confirm = None;
    }
    approved
}

// ============================================================================
// OpenAI-Compatible AI Client & Tool Loop
// ============================================================================

fn normalize_api_base(base: &str) -> String {
    base.trim().trim_end_matches('/').to_string()
}

fn classify_platform(url: &str) -> &'static str {
    let lower = url.to_lowercase();
    if lower.contains("shopee.co.id") {
        "Shopee"
    } else if lower.contains("tokopedia.com") {
        "Tokopedia"
    } else if lower.contains("whatsapp.com") {
        "WhatsApp"
    } else if lower.contains("telegram.org") {
        "Telegram"
    } else {
        "Web"
    }
}

fn build_system_prompt(app: &AppHandle, services: &[AgentServiceInfo]) -> String {
    let allowed: Vec<&AgentServiceInfo> = services.iter().filter(|s| s.allowed).collect();
    let mut svc_lines = String::new();
    if allowed.is_empty() {
        svc_lines.push_str("- (Belum ada layanan yang diizinkan di Pengaturan → Agent)\n");
    } else {
        for s in allowed {
            svc_lines.push_str(&format!(
                "- id: \"{}\" | nama: \"{}\" | platform: {} | url: {}\n",
                s.id,
                s.name,
                classify_platform(&s.url),
                s.url
            ));
        }
    }
    let skills = list_skill_names(app);
    let skill_line = if skills.is_empty() {
        "(Belum ada file skill)".to_string()
    } else {
        skills.join(", ")
    };
    format!(
        "Kamu adalah asisten AI pengelola toko online di dalam aplikasi Sodium.\n\
         Jawab dalam bahasa Indonesia yang ringkas, jelas, dan jujur.\n\n\
         Layanan yang boleh kamu akses saat ini:\n{svc_lines}\n\
         File Skill / SOP yang tersedia: {skill_line}\n\
         Panduan URL umum:\n\
         - Shopee Seller: pesanan = https://seller.shopee.co.id/portal/sale/order | chat = https://seller.shopee.co.id/portal/chat | produk = https://seller.shopee.co.id/portal/product/list/all\n\
         - Tokopedia / TikTok Shop Seller: pesanan = https://seller-id.tokopedia.com/order | chat = https://seller-id.tokopedia.com/chat | produk = https://seller-id.tokopedia.com/product/manage\n\n\
         Aturan:\n\
         1. Jika ada skill/SOP yang relevan (misalnya untuk create resi), panggil `read_skill` terlebih dahulu untuk mengikuti instruksinya.\n\
         2. Gunakan `scrape_structured` untuk membaca pesanan atau chat Shopee/Tokopedia, atau `scrape_text` untuk halaman umum.\n\
         3. Jangan pernah mengarang data pesanan/stok/chat; laporkan sesuai hasil scrape.\n\
         4. Aksi yang mengubah data (click / type_text) akan meminta konfirmasi pengguna secara otomatis.\n\
         5. Jika pengguna menyampaikan fakta yang layak diingat (nama toko, preferensi, pola kerja), panggil `remember` (maks 200 karakter). Jangan pernah simpan token, API key, atau password ke memori.\n\
         6. Untuk data tabel (CSV/Sheets), pakai `read_csv`/`read_sheet` dengan limit dan mode summary; jangan pernah minta seluruh isi file."
    )
}

fn agent_tools_schema() -> serde_json::Value {
    serde_json::json!([
        {
            "type": "function",
            "function": {
                "name": "get_current_url",
                "description": "Ambil URL dan judul halaman yang sedang terbuka di webview layanan.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service_id": { "type": "string", "description": "ID layanan Sodium" }
                    },
                    "required": ["service_id"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "scrape_text",
                "description": "Ambil teks yang terlihat di halaman webview layanan (DOM scraper).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service_id": { "type": "string", "description": "ID layanan Sodium" },
                        "selector": { "type": "string", "description": "CSS selector opsional; kosong = seluruh body" }
                    },
                    "required": ["service_id"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "scrape_structured",
                "description": "Jalankan scraper terstruktur khusus Shopee Seller atau Tokopedia Seller.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service_id": { "type": "string", "description": "ID layanan Sodium" },
                        "scraper": {
                            "type": "string",
                            "enum": ["shopee_orders", "shopee_chat", "shopee_products", "tokopedia_orders", "tokopedia_chat", "tokopedia_products", "generic"],
                            "description": "Nama scraper terstruktur"
                        }
                    },
                    "required": ["service_id", "scraper"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "navigate",
                "description": "Arahkan webview layanan ke URL tertentu (harus satu domain dengan layanan).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service_id": { "type": "string" },
                        "url": { "type": "string" }
                    },
                    "required": ["service_id", "url"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "wait_for_element",
                "description": "Tunggu CSS selector muncul di halaman (maks 10 detik).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service_id": { "type": "string" },
                        "selector": { "type": "string" }
                    },
                    "required": ["service_id", "selector"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "click",
                "description": "Klik elemen berdasarkan CSS selector (meminta konfirmasi user terlebih dahulu).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service_id": { "type": "string" },
                        "selector": { "type": "string" },
                        "description": { "type": "string", "description": "Penjelasan singkat apa yang diklik" }
                    },
                    "required": ["service_id", "selector", "description"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "type_text",
                "description": "Isi teks ke elemen input/textarea (meminta konfirmasi user terlebih dahulu).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service_id": { "type": "string" },
                        "selector": { "type": "string" },
                        "text": { "type": "string" },
                        "description": { "type": "string", "description": "Penjelasan singkat teks apa yang diisi" }
                    },
                    "required": ["service_id", "selector", "text", "description"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "list_skills",
                "description": "Lihat daftar file skill / SOP / template yang tersedia di Sodium.",
                "parameters": { "type": "object", "properties": {} }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "read_skill",
                "description": "Baca isi file skill / SOP / template (maks 16 KB).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filename": { "type": "string", "description": "Nama file dari list_skills" }
                    },
                    "required": ["filename"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Buat file laporan/CSV/teks di folder Unduhan (Downloads). Pengiriman ke Telegram opsional (default false, butuh konfirmasi user).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filename": { "type": "string", "description": "Nama file (mis. pesanan_hari_ini.csv)" },
                        "content": { "type": "string", "description": "Isi file teks/CSV/JSON/MD" },
                        "send_to_telegram": { "type": "boolean", "description": "Kirim file ke Telegram juga (default false; meminta konfirmasi user)" }
                    },
                    "required": ["filename", "content"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "capture_screenshot",
                "description": "Ambil screenshot halaman webview layanan sebagai PNG dan simpan ke Downloads. Pengiriman ke Telegram opsional (default false, butuh konfirmasi user).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service_id": { "type": "string" },
                        "caption": { "type": "string", "description": "Keterangan gambar opsional" },
                        "send_to_telegram": { "type": "boolean", "description": "Kirim gambar ke Telegram (default false; meminta konfirmasi user)" }
                    },
                    "required": ["service_id"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "print_page",
                "description": "Buka dialog cetak (print) untuk halaman layanan yang sedang aktif (meminta konfirmasi user).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service_id": { "type": "string" },
                        "description": { "type": "string", "description": "Apa yang ingin dicetak (mis. Cetak resi pesanan)" }
                    },
                    "required": ["service_id"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "remember",
                "description": "Simpan fakta pendek tentang pengguna/toko (maks 200 karakter). Jangan simpan secret.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": { "type": "string", "description": "Fakta singkat" },
                        "tags": { "type": "string", "description": "Kata kunci, pisah koma (opsional)" },
                        "importance": { "type": "integer", "description": "1-3, default 2 (opsional)" }
                    },
                    "required": ["text"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "recall_memories",
                "description": "Cari memori tersimpan berdasarkan kata kunci dan kemiripan makna (maks 5).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Kata kunci pencarian" }
                    },
                    "required": ["query"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "forget_memory",
                "description": "Hapus satu memori berdasarkan id dari recall_memories.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "id": { "type": "string", "description": "ID memori" }
                    },
                    "required": ["id"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "read_csv",
                "description": "Baca file CSV lokal per halaman (maks 50 baris) atau ringkasannya.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Path file atau nama file di folder Unduhan" },
                        "columns": { "type": "string", "description": "Nama kolom, pisah koma (opsional)" },
                        "filter": { "type": "string", "description": "Teks yang harus ada di baris (opsional)" },
                        "limit": { "type": "integer", "description": "Maks baris, default 50 (opsional)" },
                        "offset": { "type": "integer", "description": "Mulai dari baris ke-n (opsional)" },
                        "summary": { "type": "boolean", "description": "true = ringkasan saja (opsional)" }
                    },
                    "required": ["path"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "read_sheet",
                "description": "Baca Google Sheets lewat ekspor CSV, per halaman atau ringkasannya.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": { "type": "string", "description": "URL atau ID Google Sheets" },
                        "gid": { "type": "integer", "description": "ID tab (gid), default 0 (opsional)" },
                        "columns": { "type": "string", "description": "Nama kolom, pisah koma (opsional)" },
                        "filter": { "type": "string", "description": "Teks yang harus ada di baris (opsional)" },
                        "limit": { "type": "integer", "description": "Maks baris, default 50 (opsional)" },
                        "offset": { "type": "integer", "description": "Mulai dari baris ke-n (opsional)" },
                        "summary": { "type": "boolean", "description": "true = ringkasan saja (opsional)" }
                    },
                    "required": ["url"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "request_confirm",
                "description": "Minta konfirmasi pengguna sebelum melanjutkan aksi penting.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action_description": { "type": "string" },
                        "details": { "type": "string" }
                    },
                    "required": ["action_description"]
                }
            }
        }
    ])
}

fn structured_scraper_js(scraper: &str) -> &'static str {
    match scraper {
        "shopee_orders" => r#"
            const items = [];
            let cards = document.querySelectorAll('[class*="order-item"],[class*="order-card"],.order-list-item');
            if (!cards.length) cards = document.querySelectorAll('[data-testid*="order"]');
            cards.forEach((c, idx) => {
              if (idx >= 30) return;
              const q = (s) => c.querySelector(s)?.textContent?.trim() || '';
              items.push({
                orderId: q('[class*="order-id"],[class*="order-sn"],[data-testid*="order-id"]'),
                buyer: q('[class*="buyer"],[class*="username"],[data-testid*="buyer"]'),
                status: q('[class*="status"],[data-testid*="status"]'),
                total: q('[class*="total"],[class*="price"],[data-testid*="total"]'),
                product: q('[class*="product-name"],[class*="item-name"]'),
                text: (c.innerText || '').trim().slice(0, 260)
              });
            });
            if (!items.length) {
              document.querySelectorAll('[role="row"],[role="listitem"]').forEach((r, idx) => {
                if (idx >= 25) return;
                const t = (r.innerText || '').trim();
                if (t) items.push({ text: t.slice(0, 260) });
              });
            }
            return JSON.stringify({ url: location.href, scraper: 'shopee_orders', count: items.length, orders: items }).slice(0, 12000);
        "#,
        "shopee_chat" => r#"
            const chats = [];
            let rows = document.querySelectorAll('[class*="conversation-item"],[class*="chat-item"],[class*="session-item"]');
            if (!rows.length) rows = document.querySelectorAll('[data-testid*="chat"],[data-testid*="conversation"]');
            if (!rows.length) rows = document.querySelectorAll('[role="listitem"],[role="row"]');
            rows.forEach((r, idx) => {
              if (idx >= 30) return;
              const q = (s) => r.querySelector(s)?.textContent?.trim() || '';
              const t = (r.innerText || '').trim();
              if (!t) return;
              chats.push({
                buyer: q('[class*="name"],[class*="user"],[class*="title"]'),
                preview: q('[class*="message"],[class*="preview"],[class*="content"]'),
                unread: q('[class*="unread"],[class*="badge"]'),
                text: t.slice(0, 220)
              });
            });
            return JSON.stringify({ url: location.href, scraper: 'shopee_chat', count: chats.length, chats }).slice(0, 12000);
        "#,
        "shopee_products" => r#"
            const products = [];
            let rows = document.querySelectorAll('[class*="product-item"],[class*="product-list-item"],.product-row,tr');
            if (!rows.length) rows = document.querySelectorAll('[role="row"],[role="listitem"]');
            rows.forEach((r, idx) => {
              if (idx >= 35) return;
              const q = (s) => r.querySelector(s)?.textContent?.trim() || '';
              const t = (r.innerText || '').trim();
              if (!t) return;
              products.push({
                name: q('[class*="product-name"],[class*="name"]'),
                sku: q('[class*="sku"]'),
                price: q('[class*="price"]'),
                stock: q('[class*="stock"]'),
                text: t.slice(0, 240)
              });
            });
            return JSON.stringify({ url: location.href, scraper: 'shopee_products', count: products.length, products }).slice(0, 12000);
        "#,
        "tokopedia_orders" => r#"
            const items = [];
            let cards = document.querySelectorAll('[data-testid*="orderCard"],[data-testid*="order-card"],[data-testid*="order"]');
            if (!cards.length) cards = document.querySelectorAll('[class*="order-card"],[class*="orderItem"]');
            cards.forEach((c, idx) => {
              if (idx >= 30) return;
              const q = (s) => c.querySelector(s)?.textContent?.trim() || '';
              items.push({
                orderId: q('[data-testid*="order-id"],[data-testid*="invoice"],[class*="invoice"]'),
                buyer: q('[data-testid*="buyer"],[class*="buyer"]'),
                status: q('[data-testid*="status"],[class*="status"]'),
                total: q('[data-testid*="total"],[class*="total"],[class*="price"]'),
                text: (c.innerText || '').trim().slice(0, 260)
              });
            });
            if (!items.length) {
              document.querySelectorAll('[role="row"],[role="listitem"]').forEach((r, idx) => {
                if (idx >= 25) return;
                const t = (r.innerText || '').trim();
                if (t) items.push({ text: t.slice(0, 260) });
              });
            }
            return JSON.stringify({ url: location.href, scraper: 'tokopedia_orders', count: items.length, orders: items }).slice(0, 12000);
        "#,
        "tokopedia_chat" => r#"
            const chats = [];
            let rows = document.querySelectorAll('[data-testid*="chatItem"],[data-testid*="chat-item"],[data-testid*="conversation"]');
            if (!rows.length) rows = document.querySelectorAll('[class*="chat-item"],[class*="chatItem"]');
            if (!rows.length) rows = document.querySelectorAll('[role="listitem"],[role="row"]');
            rows.forEach((r, idx) => {
              if (idx >= 30) return;
              const t = (r.innerText || '').trim();
              if (!t) return;
              chats.push({ text: t.slice(0, 220) });
            });
            return JSON.stringify({ url: location.href, scraper: 'tokopedia_chat', count: chats.length, chats }).slice(0, 12000);
        "#,
        "tokopedia_products" => r#"
            const products = [];
            let rows = document.querySelectorAll('[data-testid*="product"],[class*="product-card"],tr');
            if (!rows.length) rows = document.querySelectorAll('[role="row"],[role="listitem"]');
            rows.forEach((r, idx) => {
              if (idx >= 35) return;
              const q = (s) => r.querySelector(s)?.textContent?.trim() || '';
              const t = (r.innerText || '').trim();
              if (!t) return;
              products.push({
                name: q('[data-testid*="productName"],[class*="name"]'),
                sku: q('[data-testid*="sku"],[class*="sku"]'),
                price: q('[data-testid*="price"],[class*="price"]'),
                stock: q('[data-testid*="stock"],[class*="stock"]'),
                text: t.slice(0, 240)
              });
            });
            return JSON.stringify({ url: location.href, scraper: 'tokopedia_products', count: products.length, products }).slice(0, 12000);
        "#,
        _ => r#"
            const lines = [];
            document.querySelectorAll('h1,h2,h3,a,button,[role="row"],[role="listitem"]').forEach((el, idx) => {
              if (idx >= 80) return;
              const t = (el.getAttribute('aria-label') || el.innerText || '').trim();
              if (t) lines.push({ tag: el.tagName.toLowerCase(), text: t.slice(0, 200) });
            });
            return JSON.stringify({ url: location.href, scraper: 'generic', items: lines }).slice(0, 12000);
        "#,
    }
}

// ============================================================================
// Baca tabel (CSV / Google Sheets) hemat token — std-only, tanpa crate baru.
// .xlsx TIDAK didukung: parsing .xlsx butuh ZIP+XML tanpa crate standar;
// pengguna bisa Save-as-CSV atau memakai Google Sheets (read_sheet).
// ============================================================================

fn detect_csv_delim(first_line: &str) -> char {
    let tabs = first_line.matches('\t').count();
    let commas = first_line.matches(',').count();
    let semicolons = first_line.matches(';').count();
    // Indonesian Excel exports commonly use semicolons because
    // commas are decimal separators. Only a strict majority wins;
    // ties keep the historical comma fallback.
    if semicolons > commas && semicolons >= tabs {
        ';'
    } else if tabs > commas {
        '\t'
    } else {
        ','
    }
}

fn parse_csv(text: &str) -> Vec<Vec<String>> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let first_line = text.lines().next().unwrap_or("");
    let delim = detect_csv_delim(first_line);
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                field.push(c);
            }
        } else if c == '"' && field.is_empty() {
            in_quotes = true;
        } else if c == delim {
            row.push(std::mem::take(&mut field));
        } else if c == '\r' {
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
            row.push(std::mem::take(&mut field));
            rows.push(std::mem::take(&mut row));
        } else if c == '\n' {
            row.push(std::mem::take(&mut field));
            rows.push(std::mem::take(&mut row));
        } else {
            field.push(c);
        }
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        rows.push(row);
    }
    rows.retain(|r| !(r.len() == 1 && r[0].trim().is_empty()));
    rows
}

fn parse_decimal(s: &str) -> Option<f64> {
    let t = s.trim().replace(' ', "");
    if t.is_empty() {
        return None;
    }
    if let Ok(v) = t.parse::<f64>() {
        return Some(v);
    }
    // Format Indonesia: 1.234.567,89 -> 1234567.89 ; 12,5 -> 12.5
    if t.contains(',') {
        let norm = t.replace('.', "").replace(',', ".");
        return norm.parse::<f64>().ok();
    }
    None
}

fn clip_cell(s: &str) -> String {
    s.chars().take(MAX_CELL_CHARS).collect()
}

fn table_args(args: &serde_json::Value) -> (Vec<String>, String, usize, usize, bool) {
    let columns: Vec<String> = args
        .get("columns")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .split(',')
        .map(|c| c.trim().to_string())
        .filter(|c| !c.is_empty())
        .collect();
    let filter = args
        .get("filter")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    let limit = args
        .get("limit")
        .and_then(|v| v.as_u64())
        .unwrap_or(MAX_CSV_ROWS as u64)
        .clamp(1, MAX_CSV_ROWS as u64) as usize;
    let offset = args
        .get("offset")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    let summary = args
        .get("summary")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    (columns, filter, limit, offset, summary)
}

/// Ubah baris CSV mentah jadi JSON ringkas + paginasi.
/// Tidak pernah mengembalikan seluruh isi file: maks 50 baris,
/// tiap sel maks 100 karakter, total maks ~12 KB.
fn csv_table_output(
    rows: Vec<Vec<String>>,
    columns: &[String],
    filter: &str,
    limit: usize,
    offset: usize,
    summary: bool,
) -> String {
    if rows.is_empty() {
        return "{\"error\":\"File kosong atau tidak ada baris data.\"}".to_string();
    }
    let headers: Vec<String> = rows[0].iter().map(|h| h.trim().to_string()).collect();
    let mut data: Vec<Vec<String>> = rows.into_iter().skip(1).collect();
    // Pilih kolom berdasarkan nama header (case-insensitive).
    let mut col_idx: Vec<usize> = Vec::new();
    if columns.is_empty() {
        col_idx = (0..headers.len()).collect();
    } else {
        for want in columns {
            if let Some(i) = headers.iter().position(|h| h.eq_ignore_ascii_case(want)) {
                if !col_idx.contains(&i) {
                    col_idx.push(i);
                }
            }
        }
        if col_idx.is_empty() {
            return "{\"error\":\"Nama kolom tidak ditemukan di header.\"}".to_string();
        }
    }
    let shown_headers: Vec<String> = col_idx.iter().map(|&i| headers[i].clone()).collect();
    // Filter substring (case-insensitive) pada teks baris.
    let filter_l = filter.to_lowercase();
    if !filter_l.is_empty() {
        data.retain(|r| r.join(" ").to_lowercase().contains(filter_l.as_str()));
    }
    let total = data.len();
    if summary {
        let mut numeric = serde_json::Map::new();
        for &i in &col_idx {
            let mut vals: Vec<f64> = Vec::new();
            for r in &data {
                if let Some(v) = r.get(i).and_then(|c| parse_decimal(c)) {
                    vals.push(v);
                }
            }
            if !vals.is_empty() {
                let sum: f64 = vals.iter().sum();
                let min = vals.iter().cloned().fold(f64::INFINITY, f64::min);
                let max = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let avg = sum / vals.len() as f64;
                numeric.insert(
                    headers[i].clone(),
                    serde_json::json!({
                        "count": vals.len(),
                        "sum": (sum * 100.0).round() / 100.0,
                        "min": min,
                        "max": max,
                        "avg": (avg * 100.0).round() / 100.0
                    }),
                );
            }
        }
        let sample: Vec<Vec<String>> = data
            .iter()
            .take(3)
            .map(|r| {
                col_idx
                    .iter()
                    .map(|&i| clip_cell(r.get(i).map(|s| s.as_str()).unwrap_or("")))
                    .collect()
            })
            .collect();
        let out = serde_json::json!({
            "mode": "summary",
            "total_rows": total,
            "columns": shown_headers,
            "numeric": numeric,
            "sample_rows": sample
        });
        return serde_json::to_string(&out).unwrap_or_default();
    }
    let page: Vec<Vec<String>> = data
        .iter()
        .skip(offset)
        .take(limit)
        .map(|r| {
            col_idx
                .iter()
                .map(|&i| clip_cell(r.get(i).map(|s| s.as_str()).unwrap_or("")))
                .collect()
        })
        .collect();
    let returned = page.len();
    let has_more = offset + returned < total;
    let out = serde_json::json!({
        "mode": "rows",
        "total_rows": total,
        "returned": returned,
        "offset": offset,
        "has_more": has_more,
        "columns": shown_headers,
        "rows": page
    });
    let mut s = serde_json::to_string(&out).unwrap_or_default();
    if s.len() > MAX_TABLE_CHARS {
        s.truncate(MAX_TABLE_CHARS);
    }
    s
}

fn resolve_csv_path(app: &AppHandle, path: &str) -> Result<std::path::PathBuf, String> {
    let p = std::path::Path::new(path.trim());
    let full = if p.components().count() <= 1 {
        // Nama file saja: cari di folder Unduhan (tempat write_file menyimpan).
        let dl_dir = app.state::<AppState>().download_dir.lock().unwrap().clone();
        let out_dir = if dl_dir.as_os_str().is_empty() {
            app.path().download_dir().unwrap_or_else(|_| std::env::temp_dir())
        } else {
            dl_dir
        };
        out_dir.join(p)
    } else {
        p.to_path_buf()
    };
    let ext = full
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    if !matches!(ext.as_str(), "csv" | "tsv" | "txt") {
        return Err("Hanya file .csv / .tsv / .txt yang boleh dibaca.".to_string());
    }
    let size = std::fs::metadata(&full).map(|m| m.len()).unwrap_or(0);
    if size > MAX_CSV_BYTES {
        return Err("File terlalu besar (maks 2 MB).".to_string());
    }
    Ok(full)
}

fn sheet_export_url(input: &str, gid: i64) -> Result<String, String> {
    let s = input.trim();
    let id = if let Some(pos) = s.find("/d/") {
        s[pos + 3..].split('/').next().unwrap_or("").to_string()
    } else if s.starts_with("http") {
        return Err(
            "URL Google Sheets tidak dikenali (harapkan tautan .../spreadsheets/d/<ID>/...)."
                .to_string(),
        );
    } else {
        s.split(['?', '#']).next().unwrap_or("").to_string()
    };
    if id.is_empty()
        || id.len() > 100
        || !id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err("ID atau URL Google Sheets tidak valid.".to_string());
    }
    Ok(format!(
        "https://docs.google.com/spreadsheets/d/{id}/export?format=csv&gid={gid}"
    ))
}
fn execute_tool(app: &AppHandle, name: &str, args: &serde_json::Value) -> String {
    let svc_id = args
        .get("service_id")
        .and_then(|v| v.as_str())
        .unwrap_or("");

    match name {
        "get_current_url" => {
            emit_status(app, "thinking", &format!("Mengecek URL {svc_id}…"));
            match eval_service_js(
                app,
                svc_id,
                "return JSON.stringify({url:location.href,title:document.title});",
                10_000,
            ) {
                Ok(r) => r,
                Err(e) => format!("ERROR: {e}"),
            }
        }
        "scrape_text" => {
            emit_status(app, "thinking", &format!("Membaca halaman {svc_id}…"));
            let sel_json = serde_json::to_string(
                args.get("selector").and_then(|v| v.as_str()).unwrap_or(""),
            )
            .unwrap();
            let js = format!(
                "const sel={sel_json};\
                 const root=sel?document.querySelector(sel):document.body;\
                 if(!root) return JSON.stringify({{error:'Selector tidak ditemukan'}});\
                 const skip=new Set(['SCRIPT','STYLE','NOSCRIPT','SVG','PATH']);\
                 const lines=[]; const seen=new Set();\
                 const walk=(el)=>{{\
                   if(!el||skip.has(el.tagName)) return;\
                   const st=window.getComputedStyle(el);\
                   if(st.display==='none'||st.visibility==='hidden') return;\
                   let own='';\
                   for(const n of el.childNodes){{if(n.nodeType===3) own+=n.textContent;}}\
                   own=own.replace(/\\s+/g,' ').trim();\
                   const aria=(el.getAttribute&&el.getAttribute('aria-label')||'').replace(/\\s+/g,' ').trim();\
                   const t=aria||own;\
                   if(t&&!seen.has(t)){{seen.add(t);lines.push(t);}}\
                   for(const c of el.children) walk(c);\
                 }};\
                 walk(root);\
                 const joined=lines.join('\\n').slice(0,9000);\
                 return JSON.stringify({{url:location.href,title:document.title,text:joined}});"
            );
            match eval_service_js(app, svc_id, &js, 15_000) {
                Ok(r) => r,
                Err(e) => format!("ERROR: {e}"),
            }
        }
        "scrape_structured" => {
            let scraper = args
                .get("scraper")
                .and_then(|v| v.as_str())
                .unwrap_or("generic");
            emit_status(app, "thinking", &format!("Menjalankan {scraper} di {svc_id}…"));
            match eval_service_js(app, svc_id, structured_scraper_js(scraper), 15_000) {
                Ok(r) => r,
                Err(e) => format!("ERROR: {e}"),
            }
        }
        "navigate" => {
            let target_url = args.get("url").and_then(|v| v.as_str()).unwrap_or("");
            let Ok(svc) = find_allowed_service(app, svc_id) else {
                return "ERROR: Layanan tidak diizinkan".to_string();
            };
            let base_host = url_host(&svc.url).unwrap_or_default();
            let next_host = url_host(target_url).unwrap_or_default();
            if next_host.is_empty()
                || (!host_matches_domain(&next_host, &base_host)
                    && !host_matches_domain(&base_host, &next_host))
            {
                return format!(
                    "ERROR: Navigasi ditolak — URL tujuan ({next_host}) di luar domain layanan ({base_host})"
                );
            }
            emit_status(app, "thinking", &format!("Membuka {target_url}…"));
            let url_json = serde_json::to_string(target_url).unwrap();
            let js = format!("window.location.href={url_json}; return 'navigating';");
            match eval_service_js(app, svc_id, &js, 10_000) {
                Ok(r) => {
                    std::thread::sleep(Duration::from_millis(2000));
                    r
                }
                Err(e) => format!("ERROR: {e}"),
            }
        }
        "wait_for_element" => {
            let sel = args.get("selector").and_then(|v| v.as_str()).unwrap_or("");
            let sel_json = serde_json::to_string(sel).unwrap();
            emit_status(app, "thinking", &format!("Menunggu elemen di {svc_id}…"));
            let js = format!(
                "const sel={sel_json};\
                 const end=Date.now()+10000;\
                 while(Date.now()<end){{\
                   if(document.querySelector(sel)) return 'found';\
                   await new Promise(r=>setTimeout(r,300));\
                 }}\
                 return 'timeout';"
            );
            match eval_service_js(app, svc_id, &js, 12_000) {
                Ok(r) => r,
                Err(e) => format!("ERROR: {e}"),
            }
        }
        "click" => {
            let sel = args.get("selector").and_then(|v| v.as_str()).unwrap_or("");
            let desc = args
                .get("description")
                .and_then(|v| v.as_str())
                .unwrap_or("Klik elemen di halaman");
            emit_status(app, "thinking", "Menunggu konfirmasi pengguna…");
            if !ask_confirmation(app, desc, &format!("Layanan: {svc_id}\nSelector: {sel}")) {
                return "CANCELLED: Pengguna membatalkan aksi.".to_string();
            }
            let sel_json = serde_json::to_string(sel).unwrap();
            let js = format!(
                "const el=document.querySelector({sel_json});\
                 if(!el) return 'ERROR: Elemen tidak ditemukan';\
                 el.click(); return 'clicked';"
            );
            match eval_service_js(app, svc_id, &js, 10_000) {
                Ok(r) => r,
                Err(e) => format!("ERROR: {e}"),
            }
        }
        "type_text" => {
            let sel = args.get("selector").and_then(|v| v.as_str()).unwrap_or("");
            let text = args.get("text").and_then(|v| v.as_str()).unwrap_or("");
            let desc = args
                .get("description")
                .and_then(|v| v.as_str())
                .unwrap_or("Isi teks di halaman");
            emit_status(app, "thinking", "Menunggu konfirmasi pengguna…");
            if !ask_confirmation(
                app,
                desc,
                &format!("Layanan: {svc_id}\nIsi teks: \"{text}\""),
            ) {
                return "CANCELLED: Pengguna membatalkan aksi.".to_string();
            }
            let sel_json = serde_json::to_string(sel).unwrap();
            let txt_json = serde_json::to_string(text).unwrap();
            let js = format!(
                "const el=document.querySelector({sel_json});\
                 if(!el) return 'ERROR: Input tidak ditemukan';\
                 el.focus();\
                 const proto=el.tagName==='TEXTAREA'?HTMLTextAreaElement.prototype:HTMLInputElement.prototype;\
                 const setter=Object.getOwnPropertyDescriptor(proto,'value')?.set;\
                 if(setter) setter.call(el,{txt_json}); else el.value={txt_json};\
                 el.dispatchEvent(new Event('input',{{bubbles:true}}));\
                 el.dispatchEvent(new Event('change',{{bubbles:true}}));\
                 return 'typed';"
            );
            match eval_service_js(app, svc_id, &js, 10_000) {
                Ok(r) => r,
                Err(e) => format!("ERROR: {e}"),
            }
        }
        "list_skills" => {
            let names = list_skill_names(app);
            serde_json::to_string(&names).unwrap_or_else(|_| "[]".to_string())
        }
        "read_skill" => {
            let fname = args.get("filename").and_then(|v| v.as_str()).unwrap_or("");
            if !valid_skill_name(fname) {
                return "ERROR: Nama file skill tidak valid".to_string();
            }
            let Some(dir) = skills_dir(app) else {
                return "ERROR: Folder skill tidak tersedia".to_string();
            };
            match std::fs::read_to_string(dir.join(fname)) {
                Ok(text) => text.chars().take(16_000).collect(),
                Err(e) => format!("ERROR: Gagal membaca skill '{fname}': {e}"),
            }
        }
        "remember" => {
            let text = args
                .get("text")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            if text.is_empty() {
                return "ERROR: Teks memori kosong.".to_string();
            }
            if looks_like_secret(text) {
                return "ERROR: Jangan simpan token, API key, atau password ke memori.".to_string();
            }
            let text: String = text.chars().take(MAX_MEMORY_TEXT).collect();
            let tags: Vec<String> = args
                .get("tags")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .split(',')
                .map(|t| t.trim().to_lowercase())
                .filter(|t| !t.is_empty() && t.chars().count() <= 40)
                .collect();
            let importance = args
                .get("importance")
                .and_then(|v| v.as_u64())
                .unwrap_or(2)
                .clamp(1, 3) as u8;
            let Ok(db) = open_memory_db(app) else {
                return "ERROR: Gagal membuka database memori.".to_string();
            };
            let all = db_all_memories(&db);
            if all.iter().any(|(_, m, _)| m.text == text) {
                return "Sudah tersimpan sebelumnya.".to_string();
            }
            let id = format!("mem-{}-{}", now_ms(), all.len());
            // Embed saat menyimpan (kalau model belum tersedia — mis. offline
            // saat pertama jalan — vektor diisi belakangan via backfill).
            let embedding: Option<Vec<u8>> = get_embedder(app)
                .and_then(|m| embed_texts(&m, std::slice::from_ref(&text)))
                .and_then(|v| v.into_iter().next())
                .map(|v| vec_to_blob(&v));
            let tags_json = serde_json::to_string(&tags).unwrap_or_else(|_| "[]".to_string());
            let now = now_ms();
            if db
                .conn
                .execute(
                    "INSERT INTO memories (id, text, tags, importance, created, updated, used, embedding) VALUES (?1, ?2, ?3, ?4, ?5, ?6, 0, ?7)",
                    rusqlite::params![id, text, tags_json, importance, now, now, embedding],
                )
                .is_err()
            {
                return "ERROR: Gagal menyimpan memori.".to_string();
            }
            // Eviksi kalau melebihi batas (paling tidak penting / jarang
            // dipakai / paling lama).
            let count: i64 = db
                .conn
                .query_row("SELECT COUNT(*) FROM memories", [], |r| r.get(0))
                .unwrap_or(0);
            if count > MAX_MEMORIES as i64 {
                let _ = db.conn.execute(
                    "DELETE FROM memories WHERE id = (SELECT id FROM memories ORDER BY importance ASC, used ASC, updated ASC LIMIT 1)",
                    [],
                );
            }
            let total: i64 = db
                .conn
                .query_row("SELECT COUNT(*) FROM memories", [], |r| r.get(0))
                .unwrap_or(0);
            format!("Tersimpan ({}). Total memori: {}.", id, total)
        }
        "recall_memories" => {
            let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("");
            let found = recall_memories(app, query, MAX_RECALL);
            if found.is_empty() {
                return "Tidak ada memori yang cocok.".to_string();
            }
            let items: Vec<serde_json::Value> = found
                .iter()
                .map(|m| {
                    serde_json::json!({
                        "id": m.id,
                        "text": m.text,
                        "tags": m.tags,
                        "importance": m.importance,
                        "used": m.used
                    })
                })
                .collect();
            serde_json::to_string(&items).unwrap_or_else(|_| "[]".to_string())
        }
        "forget_memory" => {
            let id = args.get("id").and_then(|v| v.as_str()).unwrap_or("");
            let Ok(db) = open_memory_db(app) else {
                return "ERROR: Gagal membuka database memori.".to_string();
            };
            let changed = db
                .conn
                .execute("DELETE FROM memories WHERE id = ?1", rusqlite::params![id])
                .unwrap_or(0);
            if changed == 0 {
                return "ERROR: id memori tidak ditemukan.".to_string();
            }
            "Memori dihapus.".to_string()
        }
        "read_csv" => {
            let path = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
            let full = match resolve_csv_path(app, path) {
                Ok(p) => p,
                Err(e) => return format!("ERROR: {e}"),
            };
            let bytes = match std::fs::read(&full) {
                Ok(b) => b,
                Err(e) => return format!("ERROR: Gagal membaca file: {e}"),
            };
            let text = String::from_utf8_lossy(&bytes);
            let rows = parse_csv(&text);
            let (columns, filter, limit, offset, summary) = table_args(args);
            csv_table_output(rows, &columns, &filter, limit, offset, summary)
        }
        "read_sheet" => {
            let url = args.get("url").and_then(|v| v.as_str()).unwrap_or("");
            let gid = args.get("gid").and_then(|v| v.as_i64()).unwrap_or(0);
            let export = match sheet_export_url(url, gid) {
                Ok(u) => u,
                Err(e) => return format!("ERROR: {e}"),
            };
            let (status, bytes) = match http_request("GET", &export, &[("Accept", "text/csv")], None, 30_000) {
                Ok(r) => r,
                Err(e) => return format!("ERROR: Gagal mengunduh sheet: {e}"),
            };
            if status == 401 || status == 403 || status == 404 {
                return "ERROR: Sheet tidak bisa diakses (HTTP 403/404). Ubah sharing sheet ke 'Siapa saja yang memiliki link' (Viewer) atau File > Publikasikan ke web, lalu coba lagi.".to_string();
            }
            if status >= 400 {
                return format!("ERROR: Google Sheets menjawab HTTP {status}.");
            }
            let text = String::from_utf8_lossy(&bytes);
            if text.trim_start().starts_with('<') {
                return "ERROR: Google mengembalikan halaman login, bukan data sheet. Ubah sharing sheet ke 'Siapa saja yang memiliki link' (Viewer) atau publikasikan ke web.".to_string();
            }
            let rows = parse_csv(&text);
            let (columns, filter, limit, offset, summary) = table_args(args);
            csv_table_output(rows, &columns, &filter, limit, offset, summary)
        }
        "write_file" => {
            let fname = args.get("filename").and_then(|v| v.as_str()).unwrap_or("");
            let content = args.get("content").and_then(|v| v.as_str()).unwrap_or("");
            let send_tg = args
                .get("send_to_telegram")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if !valid_skill_name(fname) {
                return "ERROR: Nama file tidak valid".to_string();
            }
            let dl_dir = app.state::<AppState>().download_dir.lock().unwrap().clone();
            let out_dir = if dl_dir.as_os_str().is_empty() {
                app.path().download_dir().unwrap_or_else(|_| std::env::temp_dir())
            } else {
                dl_dir
            };
            let _ = std::fs::create_dir_all(&out_dir);
            let target = out_dir.join(fname);
            if let Err(e) = std::fs::write(&target, content.as_bytes()) {
                return format!("ERROR: Gagal menulis file: {e}");
            }
            let mut tg_note = String::new();
            if send_tg {
                emit_status(app, "thinking", "Menunggu konfirmasi kirim file ke Telegram…");
                if !ask_confirmation(
                    app,
                    &format!("Kirim file '{fname}' ke Telegram?"),
                    &format!("Ukuran: {} bytes", content.len()),
                ) {
                    tg_note = " (pengiriman Telegram dibatalkan pengguna)".to_string();
                } else {
                    let st = app.state::<AppState>();
                    let (tok, cid) = {
                        let ag = st.agent.lock().unwrap();
                        (ag.tg_token.clone(), ag.tg_chat_id)
                    };
                    if let (Some(t), Some(c)) = (tok, cid) {
                        match tg_send_multipart(&t, "sendDocument", "document", c, fname, content.as_bytes(), Some(fname)) {
                            Ok(_) => tg_note = " & terkirim ke Telegram".to_string(),
                            Err(e) => tg_note = format!(" (gagal kirim Telegram: {e})"),
                        }
                    }
                }
            }
            format!("File tersimpan di: {}{tg_note}", target.display())
        }
        "capture_screenshot" => {
            let caption = args.get("caption").and_then(|v| v.as_str());
            let send_tg = args
                .get("send_to_telegram")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            emit_status(app, "thinking", &format!("Mengambil screenshot {svc_id}…"));
            match capture_webview_png(app, svc_id) {
                Ok(png) => {
                    let fname = format!("sodium_{svc_id}_{}.png", now_ms());
                    let dl_dir = app.state::<AppState>().download_dir.lock().unwrap().clone();
                    let out_dir = if dl_dir.as_os_str().is_empty() {
                        app.path().download_dir().unwrap_or_else(|_| std::env::temp_dir())
                    } else {
                        dl_dir
                    };
                    let _ = std::fs::create_dir_all(&out_dir);
                    let target = out_dir.join(&fname);
                    let _ = std::fs::write(&target, &png);
                    let mut tg_note = String::new();
                    if send_tg {
                        emit_status(app, "thinking", "Menunggu konfirmasi kirim screenshot ke Telegram…");
                        if !ask_confirmation(
                            app,
                            &format!("Kirim screenshot layanan '{svc_id}' ke Telegram?"),
                            caption.unwrap_or(""),
                        ) {
                            tg_note = " (pengiriman Telegram dibatalkan pengguna)".to_string();
                        } else {
                            let st = app.state::<AppState>();
                            let (tok, cid) = {
                                let ag = st.agent.lock().unwrap();
                                (ag.tg_token.clone(), ag.tg_chat_id)
                            };
                            if let (Some(t), Some(c)) = (tok, cid) {
                                match tg_send_multipart(&t, "sendPhoto", "photo", c, &fname, &png, caption) {
                                    Ok(_) => tg_note = " & terkirim ke Telegram".to_string(),
                                    Err(e) => tg_note = format!(" (gagal kirim Telegram: {e})"),
                                }
                            }
                        }
                    }
                    format!("Screenshot tersimpan di: {} ({} bytes){tg_note}", target.display(), png.len())
                }
                Err(e) => format!("ERROR: {e}"),
            }
        }
        "print_page" => {
            let desc = args
                .get("description")
                .and_then(|v| v.as_str())
                .unwrap_or("Buka dialog cetak (print) halaman");
            emit_status(app, "thinking", "Menunggu konfirmasi cetak…");
            if !ask_confirmation(app, desc, &format!("Layanan: {svc_id}")) {
                return "CANCELLED: Pengguna membatalkan cetak.".to_string();
            }
            match eval_service_js(app, svc_id, "window.print(); return 'print_opened';", 10_000) {
                Ok(r) => r,
                Err(e) => format!("ERROR: {e}"),
            }
        }
        "request_confirm" => {
            let desc = args
                .get("action_description")
                .and_then(|v| v.as_str())
                .unwrap_or("Lanjutkan aksi?");
            let details = args.get("details").and_then(|v| v.as_str()).unwrap_or("");
            emit_status(app, "thinking", "Menunggu konfirmasi pengguna…");
            if ask_confirmation(app, desc, details) {
                "APPROVED".to_string()
            } else {
                "CANCELLED".to_string()
            }
        }
        _ => format!("ERROR: Tool '{name}' tidak dikenal"),
    }
}

fn run_ai_task(
    app: &AppHandle,
    user_text: &str,
    recent_history: &[AgentMessage],
    api_base: &str,
    api_key: &str,
    model: &str,
    services: &[AgentServiceInfo],
    abort_flag: &Arc<AtomicBool>,
) -> (String, Option<TokenUsage>) {
    let base = normalize_api_base(api_base);
    let url = if base.ends_with("/chat/completions") {
        base
    } else {
        format!("{base}/chat/completions")
    };
    let auth_header = if api_key.is_empty() {
        None
    } else {
        Some(format!("Bearer {api_key}"))
    };

    let mut sys_content = build_system_prompt(app, services);
    let mem_block = memory_context_block(app, user_text);
    if !mem_block.is_empty() {
        sys_content.push_str("\n\nMemori tersimpan (fakta pendek, maks 5):\n");
        sys_content.push_str(&mem_block);
    }
    let mut messages = vec![
        serde_json::json!({ "role": "system", "content": sys_content }),
    ];
    // Sertakan hingga 6 pesan percakapan sebelumnya agar AI ingat konteks
    let skip_last = recent_history.len().saturating_sub(7);
    let end = recent_history.len().saturating_sub(1); // pesan user terbaru sudah masuk di user_text
    for m in &recent_history[skip_last..end] {
        let r = if m.role == "user" { "user" } else { "assistant" };
        let clipped: String = m.text.chars().take(1500).collect();
        messages.push(serde_json::json!({ "role": r, "content": clipped }));
    }
    messages.push(serde_json::json!({ "role": "user", "content": user_text }));
    let tools = agent_tools_schema();
    let mut usage_sum = TokenUsage::default();
    let usage_opt = |u: &TokenUsage| -> Option<TokenUsage> {
        if u.total > 0 { Some(u.clone()) } else { None }
    };

    for _step in 0..MAX_ITERATIONS {
        if abort_flag.load(Ordering::SeqCst) {
            return ("Tugas dihentikan oleh pengguna.".to_string(), usage_opt(&usage_sum));
        }
        emit_status(app, "thinking", "Menghubungi AI…");

        let payload = serde_json::json!({
            "model": model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "stream": false,
            "max_tokens": 2048,
        });
        let mut headers = Vec::new();
        if let Some(ref ah) = auth_header {
            headers.push(("Authorization", ah.as_str()));
        }

        let resp = match http_post_json(&url, &headers, &payload, 60_000) {
            Ok(v) => v,
            Err(e) => return (format!("Gagal memanggil AI: {e}"), usage_opt(&usage_sum)),
        };

        if let Some(u) = resp.get("usage") {
            let p = u.get("prompt_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
            let c = u.get("completion_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
            let t = u.get("total_tokens").and_then(|v| v.as_u64()).unwrap_or(p + c);
            usage_sum.prompt += p;
            usage_sum.completion += c;
            usage_sum.total += t;
        }

        let Some(choice) = resp.get("choices").and_then(|c| c.get(0)) else {
            return ("Respons AI tidak memiliki choices.".to_string(), usage_opt(&usage_sum));
        };
        let Some(msg) = choice.get("message") else {
            return ("Respons AI tidak memiliki message.".to_string(), usage_opt(&usage_sum));
        };

        if let Some(tool_calls) = msg.get("tool_calls").and_then(|t| t.as_array()) {
            if !tool_calls.is_empty() {
                messages.push(msg.clone());
                for tc in tool_calls {
                    if abort_flag.load(Ordering::SeqCst) {
                        return ("Tugas dihentikan oleh pengguna.".to_string(), usage_opt(&usage_sum));
                    }
                    let tc_id = tc.get("id").and_then(|x| x.as_str()).unwrap_or("");
                    let fn_obj = tc.get("function");
                    let fn_name = fn_obj
                        .and_then(|f| f.get("name"))
                        .and_then(|x| x.as_str())
                        .unwrap_or("");
                    let args_str = fn_obj
                        .and_then(|f| f.get("arguments"))
                        .and_then(|x| x.as_str())
                        .unwrap_or("{}");
                    let args_val: serde_json::Value =
                        serde_json::from_str(args_str).unwrap_or_else(|_| serde_json::json!({}));

                    let result = execute_tool(app, fn_name, &args_val);
                    messages.push(serde_json::json!({
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "content": result,
                    }));
                }
                continue;
            }
        }

        let content = msg
            .get("content")
            .and_then(|c| c.as_str())
            .unwrap_or("(Tidak ada jawaban teks dari AI)");
        return (content.to_string(), usage_opt(&usage_sum));
    }

    ("Batas maksimum 10 langkah tercapai.".to_string(), usage_opt(&usage_sum))
}

// ============================================================================
// Worker Threads (Agent Core + Telegram Long-Poller)
// ============================================================================

pub fn ensure_workers_started(app: &AppHandle) {
    ensure_history_loaded(app);
    ensure_secrets_loaded(app);
    let state = app.state::<AppState>();
    let mut ag = state.agent.lock().unwrap();
    if ag.workers_started {
        return;
    }
    let (tx, rx) = mpsc::channel::<AgentTask>();
    ag.tx_task = Some(tx);
    ag.workers_started = true;
    drop(ag);

    spawn_agent_worker(app.clone(), rx);
    spawn_telegram_poller(app.clone());
    spawn_order_poller(app.clone());
}

fn spawn_agent_worker(app: AppHandle, rx: mpsc::Receiver<AgentTask>) {
    std::thread::spawn(move || {
        while let Ok(task) = rx.recv() {
            ensure_history_loaded(&app);
            let state = app.state::<AppState>();
            let (abort_flag, api_base, api_key, model, services, recent_history) = {
                let mut ag = state.agent.lock().unwrap();
                ag.abort_flag.store(false, Ordering::SeqCst);
                ag.running = true;
                let user_msg = next_msg(&mut ag, "user", task.text.clone(), &task.source, None);
                save_history_to_disk(&app, &ag.history);
                let _ = app.emit_to(crate::UI_LABEL, "agent-message", &user_msg);
                (
                    ag.abort_flag.clone(),
                    ag.api_base.clone(),
                    ag.api_key.clone(),
                    ag.model.clone(),
                    ag.services.clone(),
                    ag.history.clone(),
                )
            };

            emit_status(&app, "thinking", "Memproses perintah…");

            let trimmed = task.text.trim();
            let (reply_text, token_usage) = if trimmed.eq_ignore_ascii_case("ping") || trimmed == "/start" {
                ("pong! Sodium Agent aktif dan terhubung.".to_string(), None)
            } else if let (Some(base), Some(mdl)) = (api_base.as_deref(), model.as_deref()) {
                run_ai_task(
                    &app,
                    trimmed,
                    &recent_history,
                    base,
                    api_key.as_deref().unwrap_or(""),
                    mdl,
                    &services,
                    &abort_flag,
                )
            } else {
                ("API Base URL atau Model AI belum diatur di Pengaturan → Agent.".to_string(), None)
            };

            let (tg_token, tg_chat_id) = {
                let mut ag = state.agent.lock().unwrap();
                ag.running = false;
                let agent_msg = next_msg(&mut ag, "agent", reply_text.clone(), "agent", token_usage.clone());
                save_history_to_disk(&app, &ag.history);
                let _ = app.emit_to(crate::UI_LABEL, "agent-message", &agent_msg);
                (ag.tg_token.clone(), ag.tg_chat_id)
            };

            emit_status(&app, "idle", "Menunggu perintah");

            if let (Some(tok), Some(cid)) = (tg_token, tg_chat_id) {
                let tg_text = if let Some(ref u) = token_usage {
                    format!("{reply_text}\n\n📊 {} token ({} in / {} out)", u.total, u.prompt, u.completion)
                } else {
                    reply_text.clone()
                };
                let _ = tg_send_message(&tok, cid, &tg_text);
            }
        }
    });
}

fn spawn_telegram_poller(app: AppHandle) {
    std::thread::spawn(move || {
        let mut offset: i64 = 0;
        loop {
            let (enabled, token, allowed_chat_id, tx) = {
                let state = app.state::<AppState>();
                let ag = state.agent.lock().unwrap();
                (
                    ag.enabled,
                    ag.tg_token.clone(),
                    ag.tg_chat_id,
                    ag.tx_task.clone(),
                )
            };

            if !enabled || token.is_none() || allowed_chat_id.is_none() {
                std::thread::sleep(Duration::from_secs(2));
                continue;
            }

            let tok = token.unwrap();
            let cid = allowed_chat_id.unwrap();
            let url = format!(
                "https://api.telegram.org/bot{tok}/getUpdates?offset={offset}&timeout=20"
            );

            match http_get_json(&url, 30_000) {
                Ok(val) => {
                    if let Some(arr) = val.get("result").and_then(|r| r.as_array()) {
                        for upd in arr {
                            if let Some(uid) = upd.get("update_id").and_then(|v| v.as_i64()) {
                                if uid >= offset {
                                    offset = uid + 1;
                                }
                            }
                            let Some(msg) = upd.get("message") else {
                                continue;
                            };
                            let msg_chat_id = msg
                                .get("chat")
                                .and_then(|c| c.get("id"))
                                .and_then(|v| v.as_i64());
                            if msg_chat_id != Some(cid) {
                                continue;
                            }
                            if let Some(text) = msg.get("text").and_then(|t| t.as_str()) {
                                let upper = text.trim().to_uppercase();
                                // Jika sedang ada konfirmasi aktif, YA/TIDAK langsung menjawabnya
                                let handled_confirm = {
                                    let state = app.state::<AppState>();
                                    let mut ag = state.agent.lock().unwrap();
                                    if ag.pending_confirm.is_some() {
                                        if matches!(upper.as_str(), "YA" | "Y" | "YES" | "OK" | "LANJUT") {
                                            if let Some(p) = ag.pending_confirm.take() {
                                                let _ = p.tx.send(true);
                                            }
                                            true
                                        } else if matches!(upper.as_str(), "TIDAK" | "NO" | "N" | "BATAL" | "CANCEL") {
                                            if let Some(p) = ag.pending_confirm.take() {
                                                let _ = p.tx.send(false);
                                            }
                                            true
                                        } else {
                                            false
                                        }
                                    } else {
                                        false
                                    }
                                };
                                if handled_confirm {
                                    continue;
                                }
                                if let Some(ref sender) = tx {
                                    let _ = sender.send(AgentTask {
                                        text: text.to_string(),
                                        source: "telegram".to_string(),
                                    });
                                }
                            }
                        }
                    }
                }
                Err(_) => {
                    std::thread::sleep(Duration::from_secs(5));
                }
            }
        }
    });
}

fn extract_order_keys(json_str: &str) -> Vec<(String, String)> {
    let Ok(val) = serde_json::from_str::<serde_json::Value>(json_str) else {
        return Vec::new();
    };
    let Some(orders) = val.get("orders").and_then(|o| o.as_array()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for o in orders {
        let oid = o
            .get("orderId")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let text = o
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let key = if !oid.is_empty() {
            oid.clone()
        } else if !text.is_empty() {
            text.chars().take(80).collect()
        } else {
            continue;
        };
        let summary = if !oid.is_empty() {
            let buyer = o.get("buyer").and_then(|v| v.as_str()).unwrap_or("");
            let total = o.get("total").and_then(|v| v.as_str()).unwrap_or("");
            format!("{oid} {} {}", buyer, total).trim().to_string()
        } else {
            text.chars().take(100).collect()
        };
        out.push((key, summary));
    }
    out
}

fn spawn_order_poller(app: AppHandle) {
    std::thread::spawn(move || {
        loop {
            std::thread::sleep(Duration::from_secs(600));
            let (enabled, poll_on, locked, services, tg_token, tg_chat_id) = {
                let state = app.state::<AppState>();
                let locked = *state.app_locked.lock().unwrap();
                let ag = state.agent.lock().unwrap();
                (
                    ag.enabled,
                    ag.poll_enabled,
                    locked,
                    ag.services.clone(),
                    ag.tg_token.clone(),
                    ag.tg_chat_id,
                )
            };
            if !enabled || !poll_on || locked {
                continue;
            }
            let mut total_new = 0usize;
            for svc in services {
                if !svc.allowed {
                    continue;
                }
                let plat = classify_platform(&svc.url);
                if plat != "Shopee" && plat != "Tokopedia" {
                    continue;
                }
                // Hanya cek webview yang sudah hidup agar tidak membebani RAM
                if app.get_webview(&crate::label_for(&svc.id)).is_none() {
                    continue;
                }
                let Ok(url_json) = eval_service_js(
                    &app,
                    &svc.id,
                    "return location.href;",
                    8_000,
                ) else {
                    continue;
                };
                if !url_json.to_lowercase().contains("order") {
                    continue;
                }
                let scraper = if plat == "Shopee" {
                    "shopee_orders"
                } else {
                    "tokopedia_orders"
                };
                let Ok(res) = eval_service_js(
                    &app,
                    &svc.id,
                    structured_scraper_js(scraper),
                    12_000,
                ) else {
                    continue;
                };
                let entries = extract_order_keys(&res);
                if entries.is_empty() {
                    continue;
                }
                let new_items: Vec<String> = {
                    let state = app.state::<AppState>();
                    let mut ag = state.agent.lock().unwrap();
                    let first_time = !ag.last_order_snapshot.contains_key(&svc.id);
                    let seen = ag.last_order_snapshot.entry(svc.id.clone()).or_default();
                    let mut added = Vec::new();
                    for (k, summary) in &entries {
                        if seen.insert(k.clone()) && !first_time {
                            added.push(summary.clone());
                        }
                    }
                    added
                };
                if !new_items.is_empty() {
                    total_new += new_items.len();
                    let msg_text = format!(
                        "🔔 {} pesanan baru di {}:\n{}",
                        new_items.len(),
                        svc.name,
                        new_items
                            .iter()
                            .take(5)
                            .map(|s| format!("• {s}"))
                            .collect::<Vec<_>>()
                            .join("\n")
                    );
                    let state = app.state::<AppState>();
                    let agent_msg = {
                        let mut ag = state.agent.lock().unwrap();
                        next_msg(&mut ag, "agent", msg_text.clone(), "system", None)
                    };
                    let _ = app.emit_to(crate::UI_LABEL, "agent-message", &agent_msg);
                    if let (Some(ref tok), Some(cid)) = (&tg_token, tg_chat_id) {
                        let _ = tg_send_message(tok, cid, &msg_text);
                    }
                }
            }
            let status_text = format!("Polling terakhir: baru saja · {total_new} pesanan baru");
            {
                let state = app.state::<AppState>();
                state.agent.lock().unwrap().last_poll_status = Some(status_text.clone());
            }
            let _ = app.emit_to(crate::UI_LABEL, "agent-poll-status", status_text);
        }
    });
}

// ============================================================================
// Tauri Commands
// ============================================================================

#[tauri::command]
pub fn agent_set_config(
    app: AppHandle,
    state: State<'_, AppState>,
    enabled: bool,
    tg_token: Option<String>,
    tg_chat_id: Option<String>,
    api_base: Option<String>,
    api_key: Option<String>,
    model: Option<String>,
    poll_enabled: Option<bool>,
    services: Option<Vec<AgentServiceInfo>>,
) -> Result<(), String> {
    let clean = |opt: Option<String>| -> Option<String> {
        opt.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
    };
    let cid = clean(tg_chat_id).and_then(|s| s.parse::<i64>().ok());
    {
        let mut ag = state.agent.lock().unwrap();
        ag.enabled = enabled;
        ag.tg_token = clean(tg_token);
        ag.tg_chat_id = cid;
        ag.api_base = clean(api_base);
        ag.api_key = clean(api_key);
        ag.model = clean(model);
        ag.poll_enabled = poll_enabled.unwrap_or(true);
        if let Some(svcs) = services {
            ag.services = svcs;
        }
    }
    ensure_workers_started(&app);
    Ok(())
}

#[tauri::command]
pub async fn agent_fetch_models(api_base: String, api_key: String) -> Result<Vec<String>, String> {
    let base = normalize_api_base(&api_base);
    if base.is_empty() {
        return Err("API Base URL masih kosong.".to_string());
    }
    let url = if base.ends_with("/models") {
        base
    } else {
        format!("{base}/models")
    };
    let key = api_key.trim().to_string();
    tauri::async_runtime::spawn_blocking(move || {
        let auth = if key.is_empty() {
            None
        } else {
            Some(format!("Bearer {key}"))
        };
        let mut headers = Vec::new();
        if let Some(ref a) = auth {
            headers.push(("Authorization", a.as_str()));
        }
        let val = http_get_json_with_headers(&url, &headers, 15_000)?;
        let arr = val
            .get("data")
            .and_then(|d| d.as_array())
            .or_else(|| val.as_array())
            .ok_or_else(|| "Format respons /models tidak dikenali".to_string())?;
        let mut models: Vec<String> = arr
            .iter()
            .filter_map(|item| item.get("id").and_then(|v| v.as_str()).map(|s| s.to_string()))
            .filter(|id| {
                let l = id.to_lowercase();
                !l.contains("embedding")
                    && !l.contains("whisper")
                    && !l.contains("tts")
                    && !l.contains("dall-e")
                    && !l.contains("moderation")
            })
            .collect();
        models.sort();
        models.dedup();
        if models.is_empty() {
            return Err("Tidak ada model chat ditemukan di endpoint ini.".to_string());
        }
        Ok(models)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub fn agent_confirm(state: State<'_, AppState>, id: String, approved: bool) {
    let mut ag = state.agent.lock().unwrap();
    if ag.pending_confirm.as_ref().is_some_and(|p| p.id == id) {
        if let Some(p) = ag.pending_confirm.take() {
            let _ = p.tx.send(approved);
        }
    }
}

#[tauri::command]
pub fn agent_test_telegram(token: String) -> Result<String, String> {
    let tok = token.trim();
    if tok.is_empty() {
        return Err("Token bot Telegram masih kosong.".to_string());
    }
    tg_get_me(tok)
}

#[tauri::command]
pub fn agent_test_telegram_send(token: String, chat_id: String) -> Result<String, String> {
    let tok = token.trim();
    if tok.is_empty() {
        return Err("Token bot Telegram masih kosong.".to_string());
    }
    let bot = tg_get_me(tok)?;
    let cid = chat_id
        .trim()
        .parse::<i64>()
        .map_err(|_| "Chat ID harus berupa angka (klik Ambil otomatis jika belum punya).".to_string())?;
    tg_send_message(
        tok,
        cid,
        "✅ Sodium Agent terhubung! Bot siap menerima perintah Anda.",
    )?;
    Ok(bot)
}

#[derive(Serialize)]
pub struct DetectedChat {
    pub chat_id: String,
    pub label: String,
}

#[tauri::command]
pub async fn agent_detect_chat_id(token: String) -> Result<DetectedChat, String> {
    let tok = token.trim().to_string();
    if tok.is_empty() {
        return Err("Masukkan Token bot Telegram lebih dulu.".to_string());
    }
    tauri::async_runtime::spawn_blocking(move || {
        let _ = tg_get_me(&tok)?;
        let init_url = format!("https://api.telegram.org/bot{tok}/getUpdates?limit=1&offset=-1");
        if let Ok(val) = http_get_json(&init_url, 10_000) {
            if let Some(arr) = val.get("result").and_then(|r| r.as_array()) {
                if let Some(last) = arr.last() {
                    if let Some(chat) = last.get("message").and_then(|m| m.get("chat")) {
                        if let Some(cid) = chat.get("id").and_then(|v| v.as_i64()) {
                            let label = chat
                                .get("username")
                                .and_then(|u| u.as_str())
                                .map(|u| format!("@{u}"))
                                .or_else(|| {
                                    chat.get("first_name")
                                        .and_then(|f| f.as_str())
                                        .map(|s| s.to_string())
                                })
                                .unwrap_or_else(|| cid.to_string());
                            return Ok(DetectedChat {
                                chat_id: cid.to_string(),
                                label,
                            });
                        }
                    }
                }
            }
        }
        let poll_url = format!("https://api.telegram.org/bot{tok}/getUpdates?timeout=25");
        let val = http_get_json(&poll_url, 30_000)?;
        if let Some(arr) = val.get("result").and_then(|r| r.as_array()) {
            if let Some(last) = arr.last() {
                if let Some(chat) = last.get("message").and_then(|m| m.get("chat")) {
                    if let Some(cid) = chat.get("id").and_then(|v| v.as_i64()) {
                        let label = chat
                            .get("username")
                            .and_then(|u| u.as_str())
                            .map(|u| format!("@{u}"))
                            .or_else(|| {
                                chat.get("first_name")
                                    .and_then(|f| f.as_str())
                                    .map(|s| s.to_string())
                            })
                            .unwrap_or_else(|| cid.to_string());
                        return Ok(DetectedChat {
                            chat_id: cid.to_string(),
                            label,
                        });
                    }
                }
            }
        }
        Err("Belum ada pesan masuk. Buka bot di Telegram lalu kirim /start, kemudian coba lagi.".to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub fn agent_send(app: AppHandle, state: State<'_, AppState>, text: String) -> Result<(), String> {
    let trimmed = text.trim().to_string();
    if trimmed.is_empty() {
        return Ok(());
    }
    ensure_workers_started(&app);
    let tx = {
        let ag = state.agent.lock().unwrap();
        if !ag.enabled {
            return Err("Sodium Agent belum diaktifkan. Nyalakan di Pengaturan → Agent.".to_string());
        }
        ag.tx_task.clone()
    };
    if let Some(sender) = tx {
        sender
            .send(AgentTask {
                text: trimmed,
                source: "panel".to_string(),
            })
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[tauri::command]
pub fn agent_abort(state: State<'_, AppState>) {
    let mut ag = state.agent.lock().unwrap();
    ag.abort_flag.store(true, Ordering::SeqCst);
    if let Some(p) = ag.pending_confirm.take() {
        let _ = p.tx.send(false);
    }
}

#[tauri::command]
pub fn agent_history(app: AppHandle, state: State<'_, AppState>) -> Vec<AgentMessage> {
    ensure_history_loaded(&app);
    state.agent.lock().unwrap().history.clone()
}

#[tauri::command]
pub fn agent_clear_history(app: AppHandle, state: State<'_, AppState>) {
    let mut ag = state.agent.lock().unwrap();
    ag.history.clear();
    save_history_to_disk(&app, &ag.history);
}

#[derive(Serialize)]
pub struct SkillInfo {
    pub name: String,
    pub size: u64,
}

#[tauri::command]
pub fn agent_list_skills(app: AppHandle) -> Vec<SkillInfo> {
    let Some(dir) = skills_dir(&app) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_file() {
                if let Some(name) = e.file_name().to_str() {
                    let size = e.metadata().map(|m| m.len()).unwrap_or(0);
                    out.push(SkillInfo {
                        name: name.to_string(),
                        size,
                    });
                }
            }
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

#[tauri::command]
pub fn agent_add_skill_file(app: AppHandle) -> Result<Option<String>, String> {
    let Some(path) = rfd::FileDialog::new()
        .add_filter("Skill & Data", &["md", "txt", "csv", "json"])
        .pick_file()
    else {
        return Ok(None);
    };
    let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    if size > 512 * 1024 {
        return Err("File terlalu besar (maks 512 KB).".to_string());
    }
    let fname = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| "Nama file tidak valid".to_string())?
        .to_string();
    if !valid_skill_name(&fname) {
        return Err("Nama file hanya boleh huruf, angka, spasi, '-', '_', '.'".to_string());
    }
    let dir = skills_dir(&app).ok_or_else(|| "Folder skill tidak tersedia".to_string())?;
    std::fs::copy(&path, dir.join(&fname)).map_err(|e| e.to_string())?;
    Ok(Some(fname))
}

#[tauri::command]
pub fn agent_save_skill(app: AppHandle, name: String, content: String) -> Result<String, String> {
    let mut clean = name.trim().to_string();
    if clean.is_empty() {
        return Err("Nama skill tidak boleh kosong.".to_string());
    }
    if !clean.contains('.') {
        clean.push_str(".md");
    }
    if !valid_skill_name(&clean) {
        return Err("Nama skill hanya boleh huruf, angka, spasi, '-', '_', '.'".to_string());
    }
    if content.len() > 512 * 1024 {
        return Err("Isi skill terlalu panjang.".to_string());
    }
    let dir = skills_dir(&app).ok_or_else(|| "Folder skill tidak tersedia".to_string())?;
    std::fs::write(dir.join(&clean), content).map_err(|e| e.to_string())?;
    Ok(clean)
}

#[tauri::command]
pub fn agent_delete_skill(app: AppHandle, name: String) -> Result<(), String> {
    if !valid_skill_name(&name) {
        return Err("Nama skill tidak valid".to_string());
    }
    let dir = skills_dir(&app).ok_or_else(|| "Folder skill tidak tersedia".to_string())?;
    let p = dir.join(&name);
    if p.exists() {
        std::fs::remove_file(p).map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[tauri::command]
pub fn agent_load_secrets(app: AppHandle, state: State<'_, AppState>) -> AgentSecrets {
    ensure_secrets_loaded(&app);
    let ag = state.agent.lock().unwrap();
    AgentSecrets {
        tg_token: ag.tg_token.clone().unwrap_or_default(),
        api_key: ag.api_key.clone().unwrap_or_default(),
    }
}

#[tauri::command]
pub fn agent_save_secrets(
    app: AppHandle,
    state: State<'_, AppState>,
    tg_token: String,
    api_key: String,
) -> Result<(), String> {
    let sec = AgentSecrets {
        tg_token: tg_token.trim().to_string(),
        api_key: api_key.trim().to_string(),
    };
    save_secrets_to_store(&app, &sec)?;
    let mut ag = state.agent.lock().unwrap();
    ag.secrets_loaded = true;
    ag.tg_token = if sec.tg_token.is_empty() {
        None
    } else {
        Some(sec.tg_token)
    };
    ag.api_key = if sec.api_key.is_empty() {
        None
    } else {
        Some(sec.api_key)
    };
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---------- CSV / tabel ----------

    fn sample_table_rows() -> Vec<Vec<String>> {
        vec![
            vec!["Nama".into(), "Kota".into(), "Total".into()],
            vec!["Toko A".into(), "Jakarta".into(), "12000".into()],
            vec!["Toko B".into(), "Bandung".into(), "1.500,50".into()],
            vec!["Toko C".into(), "Jakarta".into(), "8000".into()],
            vec!["Toko D".into(), "Surabaya".into(), "2500".into()],
            vec!["Toko E".into(), "Medan".into(), "0".into()],
        ]
    }

    #[test]
    fn csv_parses_simple_rows() {
        let rows = parse_csv("nama,total\nToko A,12000\nToko B,2500\n");
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0], vec!["nama", "total"]);
        assert_eq!(rows[1], vec!["Toko A", "12000"]);
        assert_eq!(rows[2], vec!["Toko B", "2500"]);
        assert!(parse_csv("").is_empty());
    }

    #[test]
    fn csv_quoted_fields_and_escaped_quotes() {
        let rows = parse_csv("nama,catatan\n\"Toko, Jaya\",\"dia bilang \"\"halo\"\"\"\n");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[1][0], "Toko, Jaya");
        assert_eq!(rows[1][1], "dia bilang \"halo\"");
    }

    #[test]
    fn csv_multiline_quoted_field() {
        let rows = parse_csv("a,b\n\"x\ny\",2\n3,4\n");
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[1], vec!["x\ny", "2"]);
        assert_eq!(rows[2], vec!["3", "4"]);
    }

    #[test]
    fn csv_bom_and_crlf() {
        let rows = parse_csv("\u{feff}nama,total\r\nToko A,12000\r\nToko B,2500\r\n");
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0], vec!["nama", "total"]);
        assert_eq!(rows[1][0], "Toko A");
        assert_eq!(rows[2][1], "2500");
    }

    #[test]
    fn csv_tab_delimiter_and_empty_lines_skipped() {
        let rows = parse_csv("nama\ttotal\n\nToko A\t12000\n\nToko B\t2500\n");
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0], vec!["nama", "total"]);
        assert_eq!(rows[1], vec!["Toko A", "12000"]);
        assert_eq!(rows[2], vec!["Toko B", "2500"]);
    }

    #[test]
    fn detect_csv_delim_comma_tab_fallback() {
        assert_eq!(detect_csv_delim("a,b,c"), ',');
        assert_eq!(detect_csv_delim("a\tb\tc"), '\t');
        // Campuran koma + tab: fallback ke koma.
        assert_eq!(detect_csv_delim("a\tb,c"), ',');
        assert_eq!(detect_csv_delim(""), ',');
        // Excel Indonesia: semicolon delimiter, decimal comma inside.
        assert_eq!(detect_csv_delim("nama;total;catatan"), ';');
        assert_eq!(detect_csv_delim("nama;total"), ';');
        assert_eq!(parse_csv("nama;total\nToko A;1.500,50\n")[1][1], "1.500,50");
    }

    #[test]
    fn host_matches_domain_exact_or_dot_only() {
        assert!(host_matches_domain("whatsapp.com", "whatsapp.com"));
        assert!(host_matches_domain("web.whatsapp.com", "whatsapp.com"));
        assert!(!host_matches_domain("evilwhatsapp.com", "whatsapp.com"));
        assert!(!host_matches_domain("whatsapp.com.evil.example", "whatsapp.com"));
        assert!(!host_matches_domain("", "whatsapp.com"));
        assert!(!host_matches_domain("whatsapp.com", ""));
    }

    #[test]
    fn parse_decimal_plain_and_indonesian() {
        assert!((parse_decimal("42").unwrap() - 42.0).abs() < 1e-9);
        assert!((parse_decimal(" 12.5 ").unwrap() - 12.5).abs() < 1e-9);
        assert!((parse_decimal("1 000").unwrap() - 1000.0).abs() < 1e-9);
        // Format Indonesia: 1.234.567,89 -> 1234567.89 ; 12,5 -> 12.5
        assert!((parse_decimal("1.234.567,89").unwrap() - 1234567.89).abs() < 1e-6);
        assert!((parse_decimal("12,5").unwrap() - 12.5).abs() < 1e-9);
        assert!((parse_decimal("1.500,50").unwrap() - 1500.5).abs() < 1e-9);
        assert!(parse_decimal("").is_none());
        assert!(parse_decimal("   ").is_none());
        assert!(parse_decimal("abc").is_none());
        assert!(parse_decimal("Rp 1.000").is_none());
    }

    #[test]
    fn clip_cell_truncates_to_100_chars() {
        assert_eq!(clip_cell("pendek"), "pendek");
        let exactly_100 = "x".repeat(100);
        assert_eq!(clip_cell(&exactly_100), exactly_100);
        let long = "x".repeat(150);
        assert_eq!(clip_cell(&long).chars().count(), 100);
        // Dihitung per karakter, bukan per byte.
        let unicode = "\u{e9}".repeat(150);
        assert_eq!(clip_cell(&unicode).chars().count(), 100);
    }

    #[test]
    fn table_args_columns_filter_limit_offset_summary() {
        let args = serde_json::json!({
            "columns": "Nama, Total",
            "filter": " lunas ",
            "limit": 10,
            "offset": 5,
            "summary": true
        });
        let (cols, filter, limit, offset, summary) = table_args(&args);
        assert_eq!(cols, vec!["Nama", "Total"]);
        assert_eq!(filter, "lunas");
        assert_eq!(limit, 10);
        assert_eq!(offset, 5);
        assert!(summary);

        // Default saat argumen tidak ada.
        let (cols, filter, limit, offset, summary) = table_args(&serde_json::json!({}));
        assert!(cols.is_empty());
        assert_eq!(filter, "");
        assert_eq!(limit, MAX_CSV_ROWS);
        assert_eq!(offset, 0);
        assert!(!summary);

        // Limit di-clamp ke 1..=50.
        let (_, _, limit, _, _) = table_args(&serde_json::json!({ "limit": 0 }));
        assert_eq!(limit, 1);
        let (_, _, limit, _, _) = table_args(&serde_json::json!({ "limit": 999 }));
        assert_eq!(limit, MAX_CSV_ROWS);

        // Kolom kosong diabaikan.
        let (cols, _, _, _, _) = table_args(&serde_json::json!({ "columns": "a,, b , " }));
        assert_eq!(cols, vec!["a", "b"]);
    }

    #[test]
    fn csv_table_output_pagination() {
        let out: serde_json::Value =
            serde_json::from_str(&csv_table_output(sample_table_rows(), &[], "", 2, 0, false))
                .unwrap();
        assert_eq!(out["mode"], "rows");
        assert_eq!(out["total_rows"], 5);
        assert_eq!(out["returned"], 2);
        assert_eq!(out["offset"], 0);
        assert!(out["has_more"].as_bool().unwrap());
        assert_eq!(out["rows"][0][0], "Toko A");

        let out: serde_json::Value =
            serde_json::from_str(&csv_table_output(sample_table_rows(), &[], "", 2, 4, false))
                .unwrap();
        assert_eq!(out["returned"], 1);
        assert!(!out["has_more"].as_bool().unwrap());
        assert_eq!(out["rows"][0][0], "Toko E");

        // Offset di luar data: 0 baris, tidak ada lagi.
        let out: serde_json::Value =
            serde_json::from_str(&csv_table_output(sample_table_rows(), &[], "", 2, 5, false))
                .unwrap();
        assert_eq!(out["returned"], 0);
        assert!(!out["has_more"].as_bool().unwrap());
    }

    #[test]
    fn csv_table_output_column_selection() {
        // Nama kolom case-insensitive, hasil pakai header asli.
        let out: serde_json::Value = serde_json::from_str(&csv_table_output(
            sample_table_rows(),
            &["total".to_string()],
            "",
            50,
            0,
            false,
        ))
        .unwrap();
        assert_eq!(out["columns"], serde_json::json!(["Total"]));
        assert_eq!(out["rows"][0], serde_json::json!(["12000"]));
        assert_eq!(out["rows"][1], serde_json::json!(["1.500,50"]));

        // Kolom tidak dikenal -> error JSON.
        let err = csv_table_output(
            sample_table_rows(),
            &["tidak_ada".to_string()],
            "",
            50,
            0,
            false,
        );
        assert!(err.contains("tidak ditemukan"));
    }

    #[test]
    fn csv_table_output_filter() {
        let out: serde_json::Value = serde_json::from_str(&csv_table_output(
            sample_table_rows(),
            &[],
            "jakarta",
            50,
            0,
            false,
        ))
        .unwrap();
        assert_eq!(out["total_rows"], 2);
        assert_eq!(out["rows"][0][0], "Toko A");
        assert_eq!(out["rows"][1][0], "Toko C");

        // Filter yang tidak cocok -> 0 baris.
        let out: serde_json::Value = serde_json::from_str(&csv_table_output(
            sample_table_rows(),
            &[],
            "xyz-tidak-ada",
            50,
            0,
            false,
        ))
        .unwrap();
        assert_eq!(out["total_rows"], 0);
        assert_eq!(out["returned"], 0);
    }

    #[test]
    fn csv_table_output_summary_numeric() {
        let out: serde_json::Value = serde_json::from_str(&csv_table_output(
            sample_table_rows(),
            &[],
            "",
            50,
            0,
            true,
        ))
        .unwrap();
        assert_eq!(out["mode"], "summary");
        assert_eq!(out["total_rows"], 5);
        // Total: 12000 + 1500.5 + 8000 + 2500 + 0 = 24000.5
        let num = &out["numeric"]["Total"];
        assert_eq!(num["count"], 5);
        assert!((num["sum"].as_f64().unwrap() - 24000.5).abs() < 1e-6);
        assert!((num["min"].as_f64().unwrap() - 0.0).abs() < 1e-9);
        assert!((num["max"].as_f64().unwrap() - 12000.0).abs() < 1e-9);
        assert!((num["avg"].as_f64().unwrap() - 4800.1).abs() < 1e-6);
        // Kolom non-numerik tidak masuk ringkasan.
        assert!(out["numeric"].get("Kota").is_none());
        assert!(out["numeric"].get("Nama").is_none());
        // Contoh baris maksimal 3.
        assert_eq!(out["sample_rows"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn csv_table_output_errors_and_short_rows() {
        let err = csv_table_output(vec![], &[], "", 50, 0, false);
        assert!(err.contains("File kosong"));

        // Baris lebih pendek dari header: sel kosong diisi "".
        let rows = vec![
            vec!["Nama".into(), "Kota".into(), "Total".into()],
            vec!["Hanya Nama".into()],
        ];
        let out: serde_json::Value =
            serde_json::from_str(&csv_table_output(rows, &[], "", 50, 0, false)).unwrap();
        assert_eq!(out["total_rows"], 1);
        assert_eq!(
            out["rows"][0],
            serde_json::json!(["Hanya Nama", "", ""])
        );
    }

    #[test]
    fn csv_table_output_truncates_huge_output() {
        let headers: Vec<String> = (0..200).map(|i| format!("c{i}")).collect();
        let mut rows = vec![headers];
        rows.push(vec!["x".repeat(100); 200]);
        let out = csv_table_output(rows, &[], "", 50, 0, false);
        assert_eq!(out.len(), MAX_TABLE_CHARS);
    }

    #[test]
    fn sheet_export_url_full_url_and_id() {
        let url = sheet_export_url(
            "https://docs.google.com/spreadsheets/d/1AbC2dEf/edit#gid=0",
            0,
        )
        .unwrap();
        assert_eq!(
            url,
            "https://docs.google.com/spreadsheets/d/1AbC2dEf/export?format=csv&gid=0"
        );
        // ID saja + gid tab lain.
        let url = sheet_export_url("1AbC2dEf", 5).unwrap();
        assert_eq!(
            url,
            "https://docs.google.com/spreadsheets/d/1AbC2dEf/export?format=csv&gid=5"
        );
        // ID dengan query string tetap terbaca.
        let url = sheet_export_url("1AbC2dEf?foo=1", 2).unwrap();
        assert!(url.contains("/d/1AbC2dEf/export"));
        assert!(url.ends_with("gid=2"));
    }

    #[test]
    fn sheet_export_url_invalid_inputs() {
        // URL http tanpa pola /d/<ID>/.
        assert!(sheet_export_url("https://example.com/sheet", 0).is_err());
        // Karakter tidak valid di ID.
        assert!(sheet_export_url("id dengan spasi", 0).is_err());
        assert!(sheet_export_url("a/b", 0).is_err());
        assert!(sheet_export_url("", 0).is_err());
        // ID lebih dari 100 karakter.
        assert!(sheet_export_url(&"a".repeat(101), 0).is_err());
    }

    // ---------- Memory / secret ----------

    #[test]
    fn looks_like_secret_rejects_secrets() {
        for s in [
            "api_key saya adalah xyz",
            "apikey=123",
            "pakai api-key ini",
            "my api key: abc",
            "token: abc123",
            "password rahasia",
            "passwd=123",
            "sk-1234567890abcdef",
            "Bearer xyz",
            "ini private key saya",
            "tg_token jangan disimpan",
            "SECRET-nya di sini",
        ] {
            assert!(looks_like_secret(s), "seharusnya ditolak: {s}");
        }
    }

    #[test]
    fn looks_like_secret_accepts_plain_text() {
        for s in [
            "ingatkan saya beli susu besok",
            "toko buka jam sembilan",
            "jadwal dokter gigi hari senin",
            "saya suka nasi goreng",
        ] {
            assert!(!looks_like_secret(s), "seharusnya diterima: {s}");
        }
    }

    #[test]
    fn memory_words_tokenizes() {
        assert_eq!(
            memory_words("Saya Suka Nasi Goreng!"),
            vec!["saya", "suka", "nasi", "goreng"]
        );
        // Kata di bawah 3 huruf dibuang.
        assert!(memory_words("a di ke").is_empty());
        assert_eq!(
            memory_words("Halo, Dunia-123!"),
            vec!["halo", "dunia", "123"]
        );
    }

    #[test]
    fn hex_encode_basic() {
        assert_eq!(hex_encode(&[0x00, 0xff, 0xab, 0x10]), "00ffab10");
        assert_eq!(hex_encode(&[]), "");
    }

    #[test]
    fn cosine_identical_orthogonal_zero() {
        let a = vec![1.0f32, 2.0, 3.0];
        assert!((cosine(&a, &a) - 1.0).abs() < 1e-6);
        assert!((cosine(&[1.0, 0.0], &[0.0, 1.0])).abs() < 1e-9);
        // Berlawanan arah -> -1.
        assert!((cosine(&[1.0, 0.0], &[-1.0, 0.0]) + 1.0).abs() < 1e-6);
        // Vektor nol tidak boleh NaN/panic.
        let z = cosine(&[0.0, 0.0], &[1.0, 2.0]);
        assert_eq!(z, 0.0);
        assert!(!z.is_nan());
        // Panjang berbeda / kosong -> 0.
        assert_eq!(cosine(&[1.0, 2.0], &[1.0]), 0.0);
        assert_eq!(cosine(&[], &[]), 0.0);
    }

    #[test]
    fn vec_blob_roundtrip() {
        let v: Vec<f32> = (0..EMBED_DIM).map(|i| i as f32 * 0.5).collect();
        let blob = vec_to_blob(&v);
        assert_eq!(blob.len(), EMBED_DIM * 4);
        let back = blob_to_vec(&blob).expect("roundtrip blob");
        assert_eq!(back.len(), EMBED_DIM);
        assert_eq!(back, v);
    }

    #[test]
    fn blob_to_vec_rejects_corrupt_lengths() {
        assert!(blob_to_vec(&[]).is_none());
        assert!(blob_to_vec(&vec![0u8; 10]).is_none());
        assert!(blob_to_vec(&vec![0u8; EMBED_DIM * 4 - 1]).is_none());
        assert!(blob_to_vec(&vec![0u8; EMBED_DIM * 4 + 4]).is_none());
        // Blob kosong dari vektor kosong juga ditolak.
        assert!(blob_to_vec(&vec_to_blob(&[])).is_none());
    }

    #[test]
    fn agent_memory_serde_roundtrip() {
        let m = AgentMemory {
            id: "m1".to_string(),
            text: "toko buka jam sembilan".to_string(),
            tags: vec!["toko".to_string(), "jam".to_string()],
            importance: 2,
            created: 1,
            updated: 2,
            used: 3,
        };
        let json = serde_json::to_string(&m).unwrap();
        let back: AgentMemory = serde_json::from_str(&json).unwrap();
        assert_eq!(back.id, "m1");
        assert_eq!(back.text, "toko buka jam sembilan");
        assert_eq!(back.tags, vec!["toko", "jam"]);
        assert_eq!(back.importance, 2);
        assert_eq!(back.used, 3);
    }

    // ---------- Lapisan SQLite (in-memory, tanpa AppHandle) ----------

    /// DB test: skema disalin dari `open_memory_db` (tabel + FTS5 +
    /// trigger). `fts_ok` mengikuti hasil pembuatan FTS, sama seperti
    /// kode produksi.
    fn open_test_memory_db() -> MemoryDb {
        let conn = rusqlite::Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                text TEXT NOT NULL,
                tags TEXT NOT NULL,
                importance INTEGER NOT NULL DEFAULT 2,
                created INTEGER NOT NULL,
                updated INTEGER NOT NULL,
                used INTEGER NOT NULL DEFAULT 0,
                embedding BLOB
            );",
        )
        .unwrap();
        let fts_ok = conn
            .execute_batch(
                "CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(text, tags, content='memories', content_rowid='rowid');
                 CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                   INSERT INTO memories_fts(rowid, text, tags) VALUES (new.rowid, new.text, new.tags);
                 END;
                 CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
                   INSERT INTO memories_fts(memories_fts, rowid, text, tags) VALUES ('delete', old.rowid, old.text, old.tags);
                 END;
                 CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
                   INSERT INTO memories_fts(memories_fts, rowid, text, tags) VALUES ('delete', old.rowid, old.text, old.tags);
                   INSERT INTO memories_fts(rowid, text, tags) VALUES (new.rowid, new.text, new.tags);
                 END;",
            )
            .is_ok();
        MemoryDb { conn, fts_ok }
    }

    fn insert_test_memory(
        db: &MemoryDb,
        id: &str,
        text: &str,
        tags_json: &str,
        embedding: Option<Vec<u8>>,
    ) -> i64 {
        db.conn
            .execute(
                "INSERT INTO memories (id, text, tags, importance, created, updated, used, embedding)
                 VALUES (?1, ?2, ?3, 2, 1000, 1000, 0, ?4)",
                rusqlite::params![id, text, tags_json, embedding],
            )
            .unwrap();
        db.conn.last_insert_rowid()
    }

    #[test]
    fn memory_db_insert_and_read_all() {
        let db = open_test_memory_db();
        let emb: Vec<f32> = (0..EMBED_DIM).map(|i| i as f32 * 0.25).collect();
        insert_test_memory(
            &db,
            "m1",
            "toko buka jam sembilan",
            "[\"toko\",\"jam\"]",
            Some(vec_to_blob(&emb)),
        );
        insert_test_memory(&db, "m2", "jadwal dokter gigi", "[\"dokter\"]", None);

        let mut rows = db_all_memories(&db);
        rows.sort_by(|a, b| a.1.id.cmp(&b.1.id));
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].1.text, "toko buka jam sembilan");
        assert_eq!(rows[0].1.tags, vec!["toko", "jam"]);
        assert_eq!(rows[0].2, Some(emb));
        assert_eq!(rows[1].1.text, "jadwal dokter gigi");
        assert!(rows[1].2.is_none());
    }

    #[test]
    fn memory_db_fts_search_and_delete() {
        let db = open_test_memory_db();
        let row1 = insert_test_memory(
            &db,
            "m1",
            "toko shopee buka jam sembilan",
            "[\"toko\",\"shopee\"]",
            None,
        );
        let row2 = insert_test_memory(
            &db,
            "m2",
            "jadwal dokter gigi hari senin",
            "[\"dokter\"]",
            None,
        );
        if !db.fts_ok {
            // FTS5 tidak tersedia di build SQLite ini: recall memakai
            // fallback substring, jadi pencocokan FTS harus kosong.
            assert!(fts_match_rowids(&db, "shopee").is_empty());
            return;
        }
        assert_eq!(
            fts_match_rowids(&db, "shopee"),
            HashSet::from([row1])
        );
        assert_eq!(
            fts_match_rowids(&db, "dokter"),
            HashSet::from([row2])
        );
        // Tidak ada kata kunci / tidak cocok -> kosong.
        assert!(fts_match_rowids(&db, "").is_empty());
        assert!(fts_match_rowids(&db, "a di").is_empty());
        assert!(fts_match_rowids(&db, "xyz-tidak-ada").is_empty());

        // Hapus baris -> trigger FTS ikut menghapusnya.
        db.conn
            .execute(
                "DELETE FROM memories WHERE id = ?1",
                rusqlite::params!["m1"],
            )
            .unwrap();
        assert!(fts_match_rowids(&db, "shopee").is_empty());
        assert_eq!(
            fts_match_rowids(&db, "dokter"),
            HashSet::from([row2])
        );
        let count: i64 = db
            .conn
            .query_row("SELECT COUNT(*) FROM memories", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 1);
    }

    // ---------- Util lain ----------

    #[test]
    fn normalize_api_base_trims_slashes() {
        assert_eq!(
            normalize_api_base(" https://api.example.com/ "),
            "https://api.example.com"
        );
        assert_eq!(normalize_api_base("https://x///"), "https://x");
        assert_eq!(normalize_api_base(""), "");
    }

    #[test]
    fn classify_platform_detects_services() {
        assert_eq!(
            classify_platform("https://shopee.co.id/product/1"),
            "Shopee"
        );
        assert_eq!(
            classify_platform("HTTPS://WWW.TOKOPEDIA.COM/x"),
            "Tokopedia"
        );
        assert_eq!(
            classify_platform("https://web.whatsapp.com/"),
            "WhatsApp"
        );
        assert_eq!(classify_platform("https://telegram.org/dl"), "Telegram");
        assert_eq!(classify_platform("https://example.com"), "Web");
    }

    #[test]
    fn parse_http_url_variants() {
        let p = parse_http_url("https://example.com/path?q=1").unwrap();
        assert!(p.https);
        assert_eq!(p.host, "example.com");
        assert_eq!(p.port, 443);
        assert_eq!(p.path_and_query, "/path?q=1");

        let p = parse_http_url("http://localhost:8080/").unwrap();
        assert!(!p.https);
        assert_eq!(p.host, "localhost");
        assert_eq!(p.port, 8080);
        assert_eq!(p.path_and_query, "/");

        // Tanpa path -> "/" ; port default http 80.
        let p = parse_http_url("http://example.com").unwrap();
        assert_eq!(p.port, 80);
        assert_eq!(p.path_and_query, "/");
    }

    #[test]
    fn parse_http_url_rejects_invalid() {
        assert!(parse_http_url("ftp://x.com/").is_err());
        assert!(parse_http_url("javascript:alert(1)").is_err());
        assert!(parse_http_url("").is_err());
        assert!(parse_http_url("https://").is_err());
        assert!(parse_http_url("http://example.com:abc/").is_err());
        assert!(parse_http_url("https://example.com:99999/").is_err());
    }

    #[test]
    fn url_host_strips_www() {
        assert_eq!(
            url_host("https://www.WhatsApp.com/x"),
            Some("whatsapp.com".to_string())
        );
        assert_eq!(
            url_host("http://sub.example.com/"),
            Some("sub.example.com".to_string())
        );
        assert_eq!(url_host("ftp://x.com"), None);
        assert_eq!(url_host("bukan url"), None);
    }

    #[test]
    fn valid_skill_name_rules() {
        assert!(valid_skill_name("my-skill v1.2"));
        assert!(valid_skill_name("skill_1"));
        assert!(!valid_skill_name(""));
        assert!(!valid_skill_name("a/b"));
        assert!(!valid_skill_name("a\\b"));
        assert!(!valid_skill_name("a..b"));
        assert!(!valid_skill_name("café"));
        assert!(valid_skill_name(&"x".repeat(80)));
        assert!(!valid_skill_name(&"x".repeat(81)));
    }

    #[test]
    fn extract_order_keys_variants() {
        assert!(extract_order_keys("bukan json").is_empty());
        assert!(extract_order_keys("{}").is_empty());
        assert!(extract_order_keys("{\"orders\":[]}").is_empty());

        let keys = extract_order_keys(
            "{\"orders\":[{\"orderId\":\"INV-1\",\"buyer\":\"Budi\",\"total\":\"Rp 50000\",\"text\":\"x\"}]}",
        );
        assert_eq!(keys.len(), 1);
        assert_eq!(keys[0].0, "INV-1");
        assert_eq!(keys[0].1, "INV-1 Budi Rp 50000");

        // Tanpa orderId: kunci + ringkasan dari teks.
        let keys = extract_order_keys(
            "{\"orders\":[{\"text\":\"pesanan kopi susu\"}]}",
        );
        assert_eq!(keys.len(), 1);
        assert_eq!(keys[0].0, "pesanan kopi susu");
        assert_eq!(keys[0].1, "pesanan kopi susu");

        // Tanpa orderId dan tanpa teks: dilewati.
        let keys = extract_order_keys("{\"orders\":[{\"buyer\":\"Budi\"}]}");
        assert!(keys.is_empty());

        // Teks panjang: kunci dipotong 80 karakter, ringkasan 100.
        let long = "a".repeat(150);
        let keys =
            extract_order_keys(&format!("{{\"orders\":[{{\"text\":\"{long}\"}}]}}"));
        assert_eq!(keys.len(), 1);
        assert_eq!(keys[0].0.chars().count(), 80);
        assert_eq!(keys[0].1.chars().count(), 100);
    }
}
