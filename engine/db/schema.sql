-- Knowledge Graph Update System - Database Schema
-- PostgreSQL 12+
-- Concepts are identified by a stable code:
--   diseases  → ICD-10 code  (e.g. 'A00', 'C34', 'E05')
--   symptoms  → HPO code     (e.g. 'HP:0002014')
--             → LOCAL code   (e.g. 'LOCAL:rice_water_stool') when no HPO match exists

-- Drop existing tables (for clean reinstall)
DROP TABLE IF EXISTS update_history CASCADE;
DROP TABLE IF EXISTS evidence_records CASCADE;
DROP TABLE IF EXISTS extraction_queue CASCADE;
DROP TABLE IF EXISTS edges_symptom CASCADE;
DROP TABLE IF EXISTS disease_case_counts CASCADE;
DROP TABLE IF EXISTS concept_terms CASCADE;
DROP TABLE IF EXISTS concepts CASCADE;

-- 1. Concepts table
--    Primary key is a stable code:
--      diseases  → ICD-10 prefix from filename, e.g. 'A00', 'C34', 'E05'
--      symptoms  → HPO code 'HP:XXXXXXX', or 'LOCAL:normalized_name' fallback
--    The human-readable name is stored separately for display and fuzzy matching.
CREATE TABLE concepts (
    concept_id  VARCHAR(120)  PRIMARY KEY,
    name        VARCHAR(200) NOT NULL,
    type        TEXT,          -- 'Disease, Syndrome or Pathologic Function'
                               -- 'Sign, Symptom, or Finding'
    created_at  TIMESTAMP DEFAULT NOW()
);

CREATE INDEX idx_concepts_name ON concepts(name);
CREATE INDEX idx_concepts_type ON concepts(type);

-- 2. Edges table - Disease-symptom relationships with LR+ weight
--
-- Edge weight (lr_plus) is computed via Beta-Binomial smoothing:
--   p1  = (disease_count     + alpha) / (n_disease     + alpha + beta)
--   p0  = (non_disease_count + alpha) / (n_non_disease + alpha + beta)
--   LR+ = clip(p1 / max(p0, epsilon), min_lr, max_lr)
-- Default hyperparams: alpha=1, beta=1, epsilon=0.01, min=0.05, max=50.
CREATE TABLE edges_symptom (
    edge_id       SERIAL PRIMARY KEY,
    disease_id    VARCHAR(120) REFERENCES concepts(concept_id) ON DELETE CASCADE,
    symptom_id    VARCHAR(120) REFERENCES concepts(concept_id) ON DELETE CASCADE,
    relation      VARCHAR(50) DEFAULT 'have_symptom',

    disease_count     INT   NOT NULL DEFAULT 0,
    non_disease_count INT   NOT NULL DEFAULT 0,
    lr_plus           FLOAT NOT NULL DEFAULT 1.0,

    last_updated   TIMESTAMP NOT NULL DEFAULT NOW(),
    initial_source VARCHAR(20),
    evidence_count INT DEFAULT 0,

    UNIQUE(disease_id, symptom_id)
);

CREATE INDEX idx_edges_disease ON edges_symptom(disease_id);
CREATE INDEX idx_edges_symptom ON edges_symptom(symptom_id);
CREATE INDEX idx_edges_lr      ON edges_symptom(lr_plus DESC);
CREATE INDEX idx_edges_updated ON edges_symptom(last_updated DESC);

-- 3. Disease case counts table
CREATE TABLE disease_case_counts (
    disease_id   VARCHAR(120) PRIMARY KEY REFERENCES concepts(concept_id) ON DELETE CASCADE,
    case_count   INT NOT NULL DEFAULT 0,
    last_updated TIMESTAMP NOT NULL DEFAULT NOW()
);

-- 4. Evidence records table
CREATE TABLE evidence_records (
    evidence_id  SERIAL PRIMARY KEY,
    edge_id      INT REFERENCES edges_symptom(edge_id) ON DELETE CASCADE,

    source_type       VARCHAR(50) NOT NULL,
    source_id         VARCHAR(200),
    source_metadata   JSONB,
    evidence_text     TEXT,
    extraction_method VARCHAR(50),

    disease_count_delta INT NOT NULL DEFAULT 1,

    evidence_date DATE,
    extracted_at  TIMESTAMP DEFAULT NOW()
);

CREATE INDEX idx_evidence_edge     ON evidence_records(edge_id);
CREATE INDEX idx_evidence_source   ON evidence_records(source_type, source_id);
CREATE INDEX idx_evidence_date     ON evidence_records(evidence_date);
CREATE INDEX idx_evidence_metadata ON evidence_records USING GIN (source_metadata);

-- 5. Update history table
CREATE TABLE update_history (
    update_id   SERIAL PRIMARY KEY,
    edge_id     INT REFERENCES edges_symptom(edge_id) ON DELETE CASCADE,

    old_lr_plus  FLOAT,
    new_lr_plus  FLOAT,

    evidence_ids INT[],
    update_type  VARCHAR(50),

    updated_at TIMESTAMP DEFAULT NOW()
);

CREATE INDEX idx_history_edge    ON update_history(edge_id);
CREATE INDEX idx_history_updated ON update_history(updated_at DESC);

-- 6. Extraction queue table
CREATE TABLE extraction_queue (
    queue_id    SERIAL PRIMARY KEY,
    source_type VARCHAR(50)  NOT NULL,
    source_id   VARCHAR(200) NOT NULL,
    source_data JSONB        NOT NULL,

    status        VARCHAR(50) DEFAULT 'PENDING',
    error_message TEXT,
    retry_count   INT DEFAULT 0,

    created_at   TIMESTAMP DEFAULT NOW(),
    processed_at TIMESTAMP,

    UNIQUE(source_type, source_id)
);

CREATE INDEX idx_queue_status  ON extraction_queue(status);
CREATE INDEX idx_queue_source  ON extraction_queue(source_type);
CREATE INDEX idx_queue_created ON extraction_queue(created_at);

-- Utility views -----------------------------------------------------------

CREATE VIEW edge_statistics AS
SELECT
    COUNT(*)                                           AS total_edges,
    AVG(lr_plus)                                       AS avg_lr_plus,
    AVG(evidence_count)                                AS avg_evidence_count,
    COUNT(CASE WHEN evidence_count > 0 THEN 1 END)    AS edges_with_evidence,
    MAX(last_updated)                                  AS last_update_time
FROM edges_symptom;

CREATE VIEW evidence_source_summary AS
SELECT
    source_type,
    COUNT(*)                    AS evidence_count,
    SUM(disease_count_delta)    AS total_disease_count_delta,
    COUNT(DISTINCT edge_id)     AS edges_affected,
    MIN(evidence_date)          AS earliest_evidence,
    MAX(evidence_date)          AS latest_evidence
FROM evidence_records
GROUP BY source_type;

CREATE VIEW queue_status_summary AS
SELECT
    source_type,
    status,
    COUNT(*)          AS count,
    AVG(retry_count)  AS avg_retries
FROM extraction_queue
GROUP BY source_type, status;

COMMENT ON TABLE concepts            IS 'Disease/symptom entities keyed by ICD-10 (diseases) or HPO/LOCAL (symptoms)';
COMMENT ON TABLE edges_symptom       IS 'Disease-symptom relationships with LR+ edge weights';
COMMENT ON TABLE disease_case_counts IS 'Total case counts per disease (used in LR+ denominator)';
COMMENT ON TABLE evidence_records    IS 'Evidence trail with full provenance';
COMMENT ON TABLE update_history      IS 'Audit trail of all LR+ edge updates';
COMMENT ON TABLE extraction_queue    IS 'Processing queue for evidence sources';
