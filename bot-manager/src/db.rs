//! SQLite persistence layer via `sqlx::SqlitePool`.
//!
//! Automatically creates all required tables on startup without requiring an external
//! migration CLI.

use crate::knowledge::{build_knowledge_injection, make_preview};
use mc_bot_protocol::{
    now_ms, BotMind, BotProfile, CheckpointInfo, KnowledgeChunkPayload, KnowledgeInjection,
    LlmModelConfig, RlAlgorithm, TacticalRuleSet, TelemetryFrame,
};
use serde::{Deserialize, Serialize};
use sqlx::sqlite::{SqliteConnectOptions, SqliteJournalMode, SqlitePoolOptions};
use sqlx::{Row, SqlitePool};
use std::path::Path;
use std::str::FromStr;
use thiserror::Error;

pub const MAX_TELEMETRY_PER_BOT: i64 = 200;

#[derive(Debug, Error)]
pub enum DbError {
    #[error("SQLx error: {0}")]
    Sqlx(#[from] sqlx::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Filesystem error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnowledgeDocSummary {
    pub doc_id: String,
    pub title: String,
    pub chunk_count: usize,
    pub created_at_ms: u64,
    pub tags: Vec<String>,
    pub preview: String,
}

#[derive(Debug, Clone)]
pub struct Database {
    pool: SqlitePool,
}

impl Database {
    /// Connects to a SQLite database at `path` (or `:memory:` when `path` is `:memory:`),
    /// creating parent directories and the database file if missing, and initializes schema.
    pub async fn connect(path: &Path) -> Result<Self, DbError> {
        let is_memory = path.as_os_str() == ":memory:";
        let opts = if is_memory {
            SqliteConnectOptions::from_str("sqlite::memory:")?.foreign_keys(true)
        } else {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            SqliteConnectOptions::new()
                .filename(path)
                .create_if_missing(true)
                .foreign_keys(true)
                .journal_mode(SqliteJournalMode::Wal)
        };

        let max_conns = if is_memory { 1 } else { 8 };
        let pool = SqlitePoolOptions::new()
            .max_connections(max_conns)
            .connect_with(opts)
            .await?;

        let db = Self { pool };
        db.init_schema().await?;
        Ok(db)
    }

    pub fn pool(&self) -> &SqlitePool {
        &self.pool
    }

    async fn init_schema(&self) -> Result<(), DbError> {
        sqlx::query("PRAGMA foreign_keys = ON;")
            .execute(&self.pool)
            .await?;

        sqlx::query(
            r#"
            CREATE TABLE IF NOT EXISTS bot_profiles (
                bot_id TEXT PRIMARY KEY,
                profile_json TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL
            );
            "#,
        )
        .execute(&self.pool)
        .await?;

        sqlx::query(
            r#"
            CREATE TABLE IF NOT EXISTS tactical_rules (
                bot_id TEXT PRIMARY KEY,
                rules_json TEXT NOT NULL,
                updated_at_ms INTEGER NOT NULL
            );
            "#,
        )
        .execute(&self.pool)
        .await?;

        sqlx::query(
            r#"
            CREATE TABLE IF NOT EXISTS knowledge_docs (
                doc_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                tags_json TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL
            );
            "#,
        )
        .execute(&self.pool)
        .await?;

        sqlx::query(
            r#"
            CREATE TABLE IF NOT EXISTS knowledge_chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                heading TEXT NOT NULL,
                text TEXT NOT NULL,
                embedding_json TEXT NOT NULL,
                tags_json TEXT NOT NULL,
                FOREIGN KEY(doc_id) REFERENCES knowledge_docs(doc_id) ON DELETE CASCADE
            );
            "#,
        )
        .execute(&self.pool)
        .await?;

        sqlx::query(
            r#"
            CREATE TABLE IF NOT EXISTS checkpoints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                bot_id TEXT NOT NULL,
                version TEXT NOT NULL,
                onnx_path TEXT NOT NULL,
                info_json TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 0,
                created_at_ms INTEGER NOT NULL
            );
            "#,
        )
        .execute(&self.pool)
        .await?;

        sqlx::query(
            r#"
            CREATE TABLE IF NOT EXISTS telemetry_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                bot_id TEXT NOT NULL,
                tick INTEGER NOT NULL,
                frame_json TEXT NOT NULL,
                timestamp_ms INTEGER NOT NULL
            );
            "#,
        )
        .execute(&self.pool)
        .await?;

        sqlx::query(
            r#"
            CREATE TABLE IF NOT EXISTS bot_minds (
                bot_id TEXT PRIMARY KEY,
                mind_json TEXT NOT NULL,
                updated_at_ms INTEGER NOT NULL
            );
            "#,
        )
        .execute(&self.pool)
        .await?;

        sqlx::query(
            r#"
            CREATE TABLE IF NOT EXISTS bot_llm_configs (
                bot_id TEXT PRIMARY KEY,
                config_json TEXT NOT NULL,
                updated_at_ms INTEGER NOT NULL
            );
            "#,
        )
        .execute(&self.pool)
        .await?;

        sqlx::query(
            "CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_doc_id ON knowledge_chunks(doc_id);",
        )
        .execute(&self.pool)
        .await?;

        sqlx::query(
            "CREATE INDEX IF NOT EXISTS idx_checkpoints_bot_id ON checkpoints(bot_id, id DESC);",
        )
        .execute(&self.pool)
        .await?;

        sqlx::query(
            "CREATE INDEX IF NOT EXISTS idx_telemetry_bot_id ON telemetry_history(bot_id, id DESC);",
        )
        .execute(&self.pool)
        .await?;

        Ok(())
    }

    // ---------- Bot Profiles ----------

    pub async fn upsert_bot_profile(&self, profile: &BotProfile) -> Result<(), DbError> {
        let json = serde_json::to_string(profile)?;
        let ts = now_ms() as i64;
        sqlx::query(
            r#"
            INSERT INTO bot_profiles (bot_id, profile_json, created_at_ms)
            VALUES (?1, ?2, ?3)
            ON CONFLICT(bot_id) DO UPDATE SET profile_json = excluded.profile_json
            "#,
        )
        .bind(&profile.bot_id)
        .bind(json)
        .bind(ts)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    pub async fn get_bot_profile(&self, bot_id: &str) -> Result<Option<BotProfile>, DbError> {
        let row = sqlx::query("SELECT profile_json FROM bot_profiles WHERE bot_id = ?1")
            .bind(bot_id)
            .fetch_optional(&self.pool)
            .await?;
        match row {
            Some(r) => {
                let json: String = r.try_get("profile_json")?;
                Ok(Some(serde_json::from_str(&json)?))
            }
            None => Ok(None),
        }
    }

    pub async fn list_bot_profiles(&self) -> Result<Vec<BotProfile>, DbError> {
        let rows = sqlx::query(
            "SELECT profile_json FROM bot_profiles ORDER BY created_at_ms ASC, bot_id ASC",
        )
        .fetch_all(&self.pool)
        .await?;

        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            let json: String = row.try_get("profile_json")?;
            out.push(serde_json::from_str(&json)?);
        }
        Ok(out)
    }

    pub async fn delete_bot_profile(&self, bot_id: &str) -> Result<bool, DbError> {
        let mut tx = self.pool.begin().await?;
        sqlx::query("DELETE FROM tactical_rules WHERE bot_id = ?1")
            .bind(bot_id)
            .execute(&mut *tx)
            .await?;
        sqlx::query("DELETE FROM bot_minds WHERE bot_id = ?1")
            .bind(bot_id)
            .execute(&mut *tx)
            .await?;
        sqlx::query("DELETE FROM bot_llm_configs WHERE bot_id = ?1")
            .bind(bot_id)
            .execute(&mut *tx)
            .await?;
        sqlx::query("DELETE FROM checkpoints WHERE bot_id = ?1")
            .bind(bot_id)
            .execute(&mut *tx)
            .await?;
        sqlx::query("DELETE FROM telemetry_history WHERE bot_id = ?1")
            .bind(bot_id)
            .execute(&mut *tx)
            .await?;
        let res = sqlx::query("DELETE FROM bot_profiles WHERE bot_id = ?1")
            .bind(bot_id)
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        Ok(res.rows_affected() > 0)
    }

    // ---------- Tactical Rules ----------

    pub async fn upsert_tactical_rules(
        &self,
        bot_id: &str,
        rules: &TacticalRuleSet,
    ) -> Result<(), DbError> {
        let json = serde_json::to_string(rules)?;
        let ts = now_ms() as i64;
        sqlx::query(
            r#"
            INSERT INTO tactical_rules (bot_id, rules_json, updated_at_ms)
            VALUES (?1, ?2, ?3)
            ON CONFLICT(bot_id) DO UPDATE SET
                rules_json = excluded.rules_json,
                updated_at_ms = excluded.updated_at_ms
            "#,
        )
        .bind(bot_id)
        .bind(json)
        .bind(ts)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    pub async fn get_tactical_rules(&self, bot_id: &str) -> Result<Option<TacticalRuleSet>, DbError> {
        let row = sqlx::query("SELECT rules_json FROM tactical_rules WHERE bot_id = ?1")
            .bind(bot_id)
            .fetch_optional(&self.pool)
            .await?;
        match row {
            Some(r) => {
                let json: String = r.try_get("rules_json")?;
                Ok(Some(serde_json::from_str(&json)?))
            }
            None => Ok(None),
        }
    }

    // ---------- Bot Minds ----------

    pub async fn get_bot_mind(&self, bot_id: &str) -> Result<Option<BotMind>, DbError> {
        let row = sqlx::query("SELECT mind_json FROM bot_minds WHERE bot_id = ?1")
            .bind(bot_id)
            .fetch_optional(&self.pool)
            .await?;
        match row {
            Some(r) => {
                let json: String = r.try_get("mind_json")?;
                Ok(Some(serde_json::from_str(&json)?))
            }
            None => Ok(None),
        }
    }

    pub async fn upsert_bot_mind(&self, mind: &BotMind) -> Result<(), DbError> {
        let json = serde_json::to_string(mind)?;
        let ts = if mind.updated_at_ms > 0 {
            mind.updated_at_ms as i64
        } else {
            now_ms() as i64
        };
        sqlx::query(
            r#"
            INSERT INTO bot_minds (bot_id, mind_json, updated_at_ms)
            VALUES (?1, ?2, ?3)
            ON CONFLICT(bot_id) DO UPDATE SET
                mind_json = excluded.mind_json,
                updated_at_ms = excluded.updated_at_ms
            "#,
        )
        .bind(&mind.bot_id)
        .bind(json)
        .bind(ts)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    // ---------- Knowledge Docs & Chunks ----------

    pub async fn insert_knowledge_doc(
        &self,
        doc_id: &str,
        title: &str,
        content: &str,
        tags: &[String],
        chunks: &[KnowledgeChunkPayload],
        created_at_ms: u64,
    ) -> Result<KnowledgeDocSummary, DbError> {
        let tags_json = serde_json::to_string(tags)?;
        let mut tx = self.pool.begin().await?;

        sqlx::query(
            r#"
            INSERT INTO knowledge_docs (doc_id, title, content, tags_json, created_at_ms)
            VALUES (?1, ?2, ?3, ?4, ?5)
            ON CONFLICT(doc_id) DO UPDATE SET
                title = excluded.title,
                content = excluded.content,
                tags_json = excluded.tags_json,
                created_at_ms = excluded.created_at_ms
            "#,
        )
        .bind(doc_id)
        .bind(title)
        .bind(content)
        .bind(&tags_json)
        .bind(created_at_ms as i64)
        .execute(&mut *tx)
        .await?;

        sqlx::query("DELETE FROM knowledge_chunks WHERE doc_id = ?1")
            .bind(doc_id)
            .execute(&mut *tx)
            .await?;

        for chunk in chunks {
            let emb_json = serde_json::to_string(&chunk.embedding)?;
            let chunk_tags_json = serde_json::to_string(&chunk.tags)?;
            sqlx::query(
                r#"
                INSERT INTO knowledge_chunks (chunk_id, doc_id, heading, text, embedding_json, tags_json)
                VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                "#,
            )
            .bind(&chunk.chunk_id)
            .bind(doc_id)
            .bind(&chunk.heading)
            .bind(&chunk.text)
            .bind(emb_json)
            .bind(chunk_tags_json)
            .execute(&mut *tx)
            .await?;
        }

        tx.commit().await?;

        Ok(KnowledgeDocSummary {
            doc_id: doc_id.to_string(),
            title: title.to_string(),
            chunk_count: chunks.len(),
            created_at_ms,
            tags: tags.to_vec(),
            preview: make_preview(content, 160),
        })
    }

    pub async fn list_knowledge_docs(&self) -> Result<Vec<KnowledgeDocSummary>, DbError> {
        let rows = sqlx::query(
            r#"
            SELECT
                d.doc_id,
                d.title,
                d.content,
                d.tags_json,
                d.created_at_ms,
                COUNT(c.chunk_id) AS chunk_count
            FROM knowledge_docs d
            LEFT JOIN knowledge_chunks c ON c.doc_id = d.doc_id
            GROUP BY d.doc_id
            ORDER BY d.created_at_ms DESC, d.doc_id ASC
            "#,
        )
        .fetch_all(&self.pool)
        .await?;

        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            let doc_id: String = row.try_get("doc_id")?;
            let title: String = row.try_get("title")?;
            let content: String = row.try_get("content")?;
            let tags_json: String = row.try_get("tags_json")?;
            let created_at_ms: i64 = row.try_get("created_at_ms")?;
            let chunk_count: i64 = row.try_get("chunk_count")?;
            let tags: Vec<String> = serde_json::from_str(&tags_json).unwrap_or_default();

            out.push(KnowledgeDocSummary {
                doc_id,
                title,
                chunk_count: chunk_count.max(0) as usize,
                created_at_ms: created_at_ms.max(0) as u64,
                tags,
                preview: make_preview(&content, 160),
            });
        }
        Ok(out)
    }

    pub async fn get_knowledge_injection(
        &self,
        doc_id: &str,
    ) -> Result<Option<KnowledgeInjection>, DbError> {
        let doc_row = sqlx::query("SELECT title FROM knowledge_docs WHERE doc_id = ?1")
            .bind(doc_id)
            .fetch_optional(&self.pool)
            .await?;

        let Some(doc_row) = doc_row else {
            return Ok(None);
        };
        let title: String = doc_row.try_get("title")?;

        let chunk_rows = sqlx::query(
            r#"
            SELECT chunk_id, heading, text, embedding_json, tags_json
            FROM knowledge_chunks
            WHERE doc_id = ?1
            ORDER BY chunk_id ASC
            "#,
        )
        .bind(doc_id)
        .fetch_all(&self.pool)
        .await?;

        let mut chunks = Vec::with_capacity(chunk_rows.len());
        for row in chunk_rows {
            let chunk_id: String = row.try_get("chunk_id")?;
            let heading: String = row.try_get("heading")?;
            let text: String = row.try_get("text")?;
            let embedding_json: String = row.try_get("embedding_json")?;
            let tags_json: String = row.try_get("tags_json")?;
            let embedding: Vec<f32> = serde_json::from_str(&embedding_json)?;
            let tags: Vec<String> = serde_json::from_str(&tags_json).unwrap_or_default();

            chunks.push(KnowledgeChunkPayload {
                chunk_id,
                heading,
                text,
                embedding,
                tags,
                relevance_score: 1.0,
            });
        }

        Ok(Some(build_knowledge_injection(doc_id, title, chunks, true)))
    }

    pub async fn list_all_knowledge_injections(&self) -> Result<Vec<KnowledgeInjection>, DbError> {
        let doc_rows =
            sqlx::query("SELECT doc_id FROM knowledge_docs ORDER BY created_at_ms ASC")
                .fetch_all(&self.pool)
                .await?;

        let mut injections = Vec::with_capacity(doc_rows.len());
        for row in doc_rows {
            let doc_id: String = row.try_get("doc_id")?;
            if let Some(inj) = self.get_knowledge_injection(&doc_id).await? {
                injections.push(inj);
            }
        }
        Ok(injections)
    }

    pub async fn delete_knowledge_doc(&self, doc_id: &str) -> Result<bool, DbError> {
        let mut tx = self.pool.begin().await?;
        sqlx::query("DELETE FROM knowledge_chunks WHERE doc_id = ?1")
            .bind(doc_id)
            .execute(&mut *tx)
            .await?;
        let res = sqlx::query("DELETE FROM knowledge_docs WHERE doc_id = ?1")
            .bind(doc_id)
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        Ok(res.rows_affected() > 0)
    }

    // ---------- Checkpoints ----------

    pub async fn upsert_checkpoint(
        &self,
        bot_id: &str,
        info: &CheckpointInfo,
        is_active: bool,
    ) -> Result<(), DbError> {
        let info_json = serde_json::to_string(info)?;
        let mut tx = self.pool.begin().await?;

        if is_active {
            sqlx::query("UPDATE checkpoints SET is_active = 0 WHERE bot_id = ?1")
                .bind(bot_id)
                .execute(&mut *tx)
                .await?;
        }

        let existing =
            sqlx::query("SELECT id FROM checkpoints WHERE bot_id = ?1 AND version = ?2 LIMIT 1")
                .bind(bot_id)
                .bind(&info.version)
                .fetch_optional(&mut *tx)
                .await?;

        if let Some(row) = existing {
            let id: i64 = row.try_get("id")?;
            sqlx::query(
                r#"
                UPDATE checkpoints
                SET onnx_path = ?1, info_json = ?2, is_active = CASE WHEN ?3 = 1 THEN 1 ELSE is_active END
                WHERE id = ?4
                "#,
            )
            .bind(&info.onnx_path)
            .bind(&info_json)
            .bind(if is_active { 1i64 } else { 0i64 })
            .bind(id)
            .execute(&mut *tx)
            .await?;
        } else {
            sqlx::query(
                r#"
                INSERT INTO checkpoints (bot_id, version, onnx_path, info_json, is_active, created_at_ms)
                VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                "#,
            )
            .bind(bot_id)
            .bind(&info.version)
            .bind(&info.onnx_path)
            .bind(&info_json)
            .bind(if is_active { 1i64 } else { 0i64 })
            .bind(info.created_at_ms as i64)
            .execute(&mut *tx)
            .await?;
        }

        tx.commit().await?;
        Ok(())
    }

    /// Ensures a checkpoint version (such as the engine's initial `v0-init`) is tracked in SQLite.
    pub async fn ensure_checkpoint_recorded(
        &self,
        bot_id: &str,
        version: &str,
        onnx_path: &str,
        mark_active_if_none: bool,
    ) -> Result<(), DbError> {
        if version.trim().is_empty() {
            return Ok(());
        }

        let existing = sqlx::query(
            "SELECT id, onnx_path FROM checkpoints WHERE bot_id = ?1 AND version = ?2 LIMIT 1",
        )
        .bind(bot_id)
        .bind(version)
        .fetch_optional(&self.pool)
        .await?;

        if let Some(row) = existing {
            let existing_path: String = row.try_get("onnx_path")?;
            if existing_path.is_empty() && !onnx_path.is_empty() {
                let id: i64 = row.try_get("id")?;
                let file_size = std::fs::metadata(onnx_path).map(|m| m.len()).unwrap_or(0);
                let info = CheckpointInfo {
                    version: version.to_string(),
                    onnx_path: onnx_path.to_string(),
                    created_at_ms: now_ms(),
                    algorithm: RlAlgorithm::Ppo,
                    mean_reward: 0.0,
                    kl_divergence: 0.0,
                    ewc_penalty: 0.0,
                    file_size_bytes: file_size,
                    sha256: String::new(),
                };
                let info_json = serde_json::to_string(&info)?;
                sqlx::query("UPDATE checkpoints SET onnx_path = ?1, info_json = ?2 WHERE id = ?3")
                    .bind(onnx_path)
                    .bind(info_json)
                    .bind(id)
                    .execute(&self.pool)
                    .await?;
            }
            return Ok(());
        }

        let has_active: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM checkpoints WHERE bot_id = ?1 AND is_active = 1",
        )
        .bind(bot_id)
        .fetch_one(&self.pool)
        .await?;

        let file_size = if !onnx_path.is_empty() {
            std::fs::metadata(onnx_path).map(|m| m.len()).unwrap_or(0)
        } else {
            0
        };

        let info = CheckpointInfo {
            version: version.to_string(),
            onnx_path: onnx_path.to_string(),
            created_at_ms: now_ms(),
            algorithm: RlAlgorithm::Ppo,
            mean_reward: 0.0,
            kl_divergence: 0.0,
            ewc_penalty: 0.0,
            file_size_bytes: file_size,
            sha256: String::new(),
        };

        self.upsert_checkpoint(bot_id, &info, mark_active_if_none && has_active == 0)
            .await
    }

    pub async fn set_active_checkpoint(
        &self,
        bot_id: &str,
        version: &str,
        onnx_path: &str,
    ) -> Result<(), DbError> {
        let mut tx = self.pool.begin().await?;
        sqlx::query("UPDATE checkpoints SET is_active = 0 WHERE bot_id = ?1")
            .bind(bot_id)
            .execute(&mut *tx)
            .await?;

        let existing =
            sqlx::query("SELECT id FROM checkpoints WHERE bot_id = ?1 AND version = ?2 LIMIT 1")
                .bind(bot_id)
                .bind(version)
                .fetch_optional(&mut *tx)
                .await?;

        if let Some(row) = existing {
            let id: i64 = row.try_get("id")?;
            if !onnx_path.is_empty() {
                sqlx::query("UPDATE checkpoints SET is_active = 1, onnx_path = ?1 WHERE id = ?2")
                    .bind(onnx_path)
                    .bind(id)
                    .execute(&mut *tx)
                    .await?;
            } else {
                sqlx::query("UPDATE checkpoints SET is_active = 1 WHERE id = ?1")
                    .bind(id)
                    .execute(&mut *tx)
                    .await?;
            }
        } else {
            let file_size = if !onnx_path.is_empty() {
                std::fs::metadata(onnx_path).map(|m| m.len()).unwrap_or(0)
            } else {
                0
            };
            let info = CheckpointInfo {
                version: version.to_string(),
                onnx_path: onnx_path.to_string(),
                created_at_ms: now_ms(),
                algorithm: RlAlgorithm::Ppo,
                mean_reward: 0.0,
                kl_divergence: 0.0,
                ewc_penalty: 0.0,
                file_size_bytes: file_size,
                sha256: String::new(),
            };
            let info_json = serde_json::to_string(&info)?;
            sqlx::query(
                r#"
                INSERT INTO checkpoints (bot_id, version, onnx_path, info_json, is_active, created_at_ms)
                VALUES (?1, ?2, ?3, ?4, 1, ?5)
                "#,
            )
            .bind(bot_id)
            .bind(version)
            .bind(onnx_path)
            .bind(info_json)
            .bind(info.created_at_ms as i64)
            .execute(&mut *tx)
            .await?;
        }

        tx.commit().await?;
        Ok(())
    }

    pub async fn list_checkpoints(
        &self,
        bot_id: &str,
    ) -> Result<(Option<String>, Vec<CheckpointInfo>), DbError> {
        let rows = sqlx::query(
            r#"
            SELECT version, onnx_path, info_json, is_active
            FROM checkpoints
            WHERE bot_id = ?1
            ORDER BY id DESC
            "#,
        )
        .bind(bot_id)
        .fetch_all(&self.pool)
        .await?;

        let mut active = None;
        let mut items = Vec::with_capacity(rows.len());
        for row in rows {
            let version: String = row.try_get("version")?;
            let onnx_path: String = row.try_get("onnx_path")?;
            let info_json: String = row.try_get("info_json")?;
            let is_active: i64 = row.try_get("is_active")?;
            if is_active == 1 {
                active = Some(version.clone());
            }
            let mut info: CheckpointInfo = serde_json::from_str(&info_json)?;
            if info.onnx_path.is_empty() && !onnx_path.is_empty() {
                info.onnx_path = onnx_path;
            }
            items.push(info);
        }

        Ok((active, items))
    }

    pub async fn find_checkpoint_path(
        &self,
        bot_id: &str,
        version: &str,
    ) -> Result<Option<String>, DbError> {
        let row = sqlx::query(
            "SELECT onnx_path FROM checkpoints WHERE bot_id = ?1 AND version = ?2 ORDER BY id DESC LIMIT 1",
        )
        .bind(bot_id)
        .bind(version)
        .fetch_optional(&self.pool)
        .await?;

        match row {
            Some(r) => {
                let p: String = r.try_get("onnx_path")?;
                if p.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(p))
                }
            }
            None => Ok(None),
        }
    }

    // ---------- Telemetry History ----------

    pub async fn insert_telemetry(
        &self,
        bot_id: &str,
        frame: &TelemetryFrame,
        timestamp_ms: u64,
    ) -> Result<(), DbError> {
        let frame_json = serde_json::to_string(frame)?;
        sqlx::query(
            r#"
            INSERT INTO telemetry_history (bot_id, tick, frame_json, timestamp_ms)
            VALUES (?1, ?2, ?3, ?4)
            "#,
        )
        .bind(bot_id)
        .bind(frame.tick as i64)
        .bind(frame_json)
        .bind(timestamp_ms as i64)
        .execute(&self.pool)
        .await?;

        // Periodically prune history to keep at most 200 recent frames per bot.
        if frame.tick % 20 == 0 {
            sqlx::query(
                r#"
                DELETE FROM telemetry_history
                WHERE bot_id = ?1
                  AND id NOT IN (
                      SELECT id FROM telemetry_history
                      WHERE bot_id = ?1
                      ORDER BY id DESC
                      LIMIT ?2
                  )
                "#,
            )
            .bind(bot_id)
            .bind(MAX_TELEMETRY_PER_BOT)
            .execute(&self.pool)
            .await?;
        }

        Ok(())
    }

    pub async fn get_recent_telemetry(
        &self,
        bot_id: &str,
        limit: i64,
    ) -> Result<Vec<TelemetryFrame>, DbError> {
        let cap = limit.clamp(1, MAX_TELEMETRY_PER_BOT);
        let rows = sqlx::query(
            r#"
            SELECT frame_json FROM (
                SELECT id, frame_json
                FROM telemetry_history
                WHERE bot_id = ?1
                ORDER BY id DESC
                LIMIT ?2
            )
            ORDER BY id ASC
            "#,
        )
        .bind(bot_id)
        .bind(cap)
        .fetch_all(&self.pool)
        .await?;

        let mut frames = Vec::with_capacity(rows.len());
        for row in rows {
            let json: String = row.try_get("frame_json")?;
            frames.push(serde_json::from_str(&json)?);
        }
        Ok(frames)
    }

    // ---------- Per-Bot LLM Config ----------

    pub async fn upsert_bot_llm_config(
        &self,
        bot_id: &str,
        cfg: &LlmModelConfig,
    ) -> Result<(), DbError> {
        let json = serde_json::to_string(cfg)?;
        let ts = now_ms() as i64;
        sqlx::query(
            r#"
            INSERT INTO bot_llm_configs (bot_id, config_json, updated_at_ms)
            VALUES (?1, ?2, ?3)
            ON CONFLICT(bot_id) DO UPDATE SET
                config_json = excluded.config_json,
                updated_at_ms = excluded.updated_at_ms
            "#,
        )
        .bind(bot_id)
        .bind(json)
        .bind(ts)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    pub async fn get_bot_llm_config(&self, bot_id: &str) -> Result<Option<LlmModelConfig>, DbError> {
        let row = sqlx::query("SELECT config_json FROM bot_llm_configs WHERE bot_id = ?1")
            .bind(bot_id)
            .fetch_optional(&self.pool)
            .await?;
        match row {
            Some(r) => {
                let json: String = r.try_get("config_json")?;
                Ok(Some(serde_json::from_str(&json)?))
            }
            None => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::knowledge::chunk_and_embed_document;
    use mc_bot_protocol::{BotLifecycleState, CombatRuleset, LegitimacyReport};

    fn sample_profile(id: &str) -> BotProfile {
        BotProfile {
            bot_id: id.into(),
            name: "Alpha Duelist".into(),
            auth_username: "AlphaBot".into(),
            server_host: "127.0.0.1".into(),
            server_port: 25565,
            mc_version: "1.21.4".into(),
            combat_ruleset: CombatRuleset::Era1_9Plus,
            lobby_macros: vec!["/play duels_classic".into()],
            pinned_checkpoint: None,
            simulation_mode: true,
            auto_reconnect: true,
        }
    }

    fn sample_telemetry(tick: u64) -> TelemetryFrame {
        TelemetryFrame {
            tick,
            state: BotLifecycleState::Playing,
            hp: 19.5,
            absorption: 2.0,
            hunger: 20,
            cps: 8.5,
            mean_angular_velocity_deg_s: 140.0,
            reaction_latency_ms: 175.0,
            hit_accuracy_pct: 68.0,
            kills: 1,
            deaths: 0,
            kd_ratio: 1.0,
            wins: 1,
            losses: 0,
            win_rate_pct: 100.0,
            active_onnx_version: "v0-init".into(),
            active_onnx_path: "/tmp/v0-init.onnx".into(),
            combat_ruleset: CombatRuleset::Era1_9Plus,
            active_tactic: "sprint_crit".into(),
            decision_rationale: "Full charge sprint crit".into(),
            episode_reward: 1.5,
            cumulative_reward: 12.0,
            replay_buffer_size: 64,
            position: [0.0, 64.0, 0.0],
            yaw_deg: 45.0,
            pitch_deg: -5.0,
            target_distance: Some(2.7),
            active_rule_ids: vec!["default-pvp".into()],
            active_knowledge_doc_ids: vec![],
            legitimacy: LegitimacyReport::default(),
        }
    }

    #[tokio::test]
    async fn full_crud_roundtrip_all_tables() {
        let db = Database::connect(Path::new(":memory:")).await.unwrap();

        // 1. Bot profile CRUD
        let profile = sample_profile("bot-test-1");
        db.upsert_bot_profile(&profile).await.unwrap();
        let fetched = db.get_bot_profile("bot-test-1").await.unwrap().unwrap();
        assert_eq!(fetched, profile);
        assert_eq!(db.list_bot_profiles().await.unwrap().len(), 1);

        // 2. Tactical rules CRUD
        let mut rules = TacticalRuleSet::default();
        rules.ruleset_id = "custom-shield".into();
        rules.healing.gapple_hp_threshold = 14.5;
        db.upsert_tactical_rules("bot-test-1", &rules).await.unwrap();
        let fetched_rules = db.get_tactical_rules("bot-test-1").await.unwrap().unwrap();
        assert_eq!(fetched_rules.ruleset_id, "custom-shield");
        assert!((fetched_rules.healing.gapple_hp_threshold - 14.5).abs() < 1e-4);

        // 2b. Bot mind CRUD
        let mut mind = BotMind::default();
        mind.bot_id = "bot-test-1".into();
        mind.bot_name = "Alpha Duelist".into();
        mind.persona.codename = "Sentinel".into();
        mind.memory.remembered_facts.push("Commander is LeapSec".into());
        db.upsert_bot_mind(&mind).await.unwrap();
        let fetched_mind = db.get_bot_mind("bot-test-1").await.unwrap().unwrap();
        assert_eq!(fetched_mind, mind);

        // 3. Knowledge docs & chunks CRUD
        let chunks = chunk_and_embed_document(
            "doc-1",
            "Shield Counter",
            "## Axe Swap\nBreak shields with an axe hit then follow up with sword crits.",
            &["1.9+".into(), "shield".into()],
        );
        let summary = db
            .insert_knowledge_doc(
                "doc-1",
                "Shield Counter",
                "## Axe Swap\nBreak shields with an axe hit then follow up with sword crits.",
                &["1.9+".into(), "shield".into()],
                &chunks,
                now_ms(),
            )
            .await
            .unwrap();
        assert_eq!(summary.chunk_count, chunks.len());
        assert_eq!(db.list_knowledge_docs().await.unwrap().len(), 1);
        let inj = db.get_knowledge_injection("doc-1").await.unwrap().unwrap();
        assert_eq!(inj.chunks.len(), chunks.len());
        assert!(db.delete_knowledge_doc("doc-1").await.unwrap());
        assert!(db.get_knowledge_injection("doc-1").await.unwrap().is_none());

        // 4. Checkpoints CRUD
        let ckpt0 = CheckpointInfo {
            version: "v0-init".into(),
            onnx_path: "/tmp/v0-init.onnx".into(),
            created_at_ms: now_ms(),
            algorithm: RlAlgorithm::Ppo,
            mean_reward: 0.0,
            kl_divergence: 0.0,
            ewc_penalty: 0.0,
            file_size_bytes: 1024,
            sha256: "abc".into(),
        };
        let ckpt1 = CheckpointInfo {
            version: "v1-ppo".into(),
            onnx_path: "/tmp/v1-ppo.onnx".into(),
            created_at_ms: now_ms(),
            algorithm: RlAlgorithm::Ppo,
            mean_reward: 2.5,
            kl_divergence: 0.01,
            ewc_penalty: 0.02,
            file_size_bytes: 2048,
            sha256: "def".into(),
        };
        db.upsert_checkpoint("bot-test-1", &ckpt0, true).await.unwrap();
        db.upsert_checkpoint("bot-test-1", &ckpt1, false).await.unwrap();
        db.set_active_checkpoint("bot-test-1", "v1-ppo", "/tmp/v1-ppo.onnx")
            .await
            .unwrap();
        let (active, list) = db.list_checkpoints("bot-test-1").await.unwrap();
        assert_eq!(active.as_deref(), Some("v1-ppo"));
        assert_eq!(list.len(), 2);

        // 5. Telemetry capping
        for tick in 1..=220 {
            db.insert_telemetry("bot-test-1", &sample_telemetry(tick), now_ms())
                .await
                .unwrap();
        }
        let recent = db.get_recent_telemetry("bot-test-1", 200).await.unwrap();
        assert_eq!(recent.len(), 200);
        assert_eq!(recent.first().unwrap().tick, 21);
        assert_eq!(recent.last().unwrap().tick, 220);

        // 6. Cascade delete bot profile
        assert!(db.delete_bot_profile("bot-test-1").await.unwrap());
        assert!(db.get_bot_profile("bot-test-1").await.unwrap().is_none());
        assert!(db.get_tactical_rules("bot-test-1").await.unwrap().is_none());
        assert!(db.get_bot_mind("bot-test-1").await.unwrap().is_none());
    }
}
