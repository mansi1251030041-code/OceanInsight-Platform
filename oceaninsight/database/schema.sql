-- =========================================================================
--  OceanInsight — MySQL schema
--  AI-Powered Marine Microorganism Analysis Platform
--
--  You do NOT need to run this file. `python -m backend.init_db` creates the
--  same schema from the SQLAlchemy models on either SQLite or MySQL. It is
--  provided for DBAs who want to review or provision the schema by hand, and
--  it was generated from those same models so the two cannot drift.
--
--  Usage:
--    CREATE DATABASE oceaninsight CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
--    mysql -u <user> -p oceaninsight < database/schema.sql
--
--  Then point the application at it in .env:
--    OI_DB_ENGINE=mysql
--    OI_MYSQL_USER=... OI_MYSQL_PASSWORD=... OI_MYSQL_DATABASE=oceaninsight
--
--  Tables
--    users                 analysts who create samples
--    organisms             reference classes (Diatom, Copepod, ... , Unknown)
--    samples               one analysed microscope image + its counts
--    images                original and analysed image files for a sample
--    detections            one row per detected organism, with its box
--    unknown_observations  unidentified detections + their feature embedding
--    historical_matches    similarity links between unknown observations
--    environmental_data    optional water parameters for a sample
--    reports               generated PDF research reports
--    reviews               human verification decisions (append-only audit trail)
--
--  detections.verification_state drives the reference library: only
--  HUMAN_VERIFIED, EXPERT_VERIFIED and REFERENCE_ELIGIBLE may act as reference
--  material for the knowledge boundary. See docs/VERIFICATION.md.
-- =========================================================================

SET NAMES utf8mb4;
SET FOREIGN_KEY_CHECKS = 1;

CREATE TABLE organisms (
  id INTEGER NOT NULL AUTO_INCREMENT, 
  name VARCHAR(64) NOT NULL, 
  group_name VARCHAR(64), 
  color_hex VARCHAR(9) NOT NULL, 
  description TEXT, 
  is_known_class BOOL NOT NULL, 
  PRIMARY KEY (id), 
  UNIQUE (name)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE users (
  id INTEGER NOT NULL AUTO_INCREMENT, 
  username VARCHAR(64) NOT NULL, 
  full_name VARCHAR(128), 
  email VARCHAR(160), 
  `role` VARCHAR(32) NOT NULL, 
  created_at DATETIME NOT NULL, 
  PRIMARY KEY (id), 
  UNIQUE (username)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE samples (
  id INTEGER NOT NULL AUTO_INCREMENT, 
  sample_id VARCHAR(32) NOT NULL, 
  created_at DATETIME NOT NULL, 
  collected_at DATETIME, 
  location_name VARCHAR(160), 
  latitude FLOAT, 
  longitude FLOAT, 
  sample_type VARCHAR(64), 
  image_source VARCHAR(64), 
  notes TEXT, 
  status VARCHAR(16) NOT NULL, 
  processing_stage VARCHAR(32), 
  stage_log TEXT, 
  error_message TEXT, 
  processing_time_ms INTEGER, 
  model_mode VARCHAR(16) NOT NULL, 
  model_name VARCHAR(96), 
  model_version VARCHAR(48), 
  dataset_version VARCHAR(48), 
  classification_source VARCHAR(48), 
  feature_version VARCHAR(32), 
  confidence_threshold FLOAT NOT NULL, 
  similarity_threshold FLOAT, 
  total_count INTEGER NOT NULL, 
  identified_count INTEGER NOT NULL, 
  unknown_count INTEGER NOT NULL, 
  flagged_count INTEGER NOT NULL, 
  mean_confidence FLOAT, 
  assessment_json TEXT, 
  image_quality_json TEXT, 
  image_stats_json TEXT, 
  domain_shift_json TEXT, 
  boundary_summary_json TEXT, 
  batch_id VARCHAR(32), 
  frame_mode VARCHAR(16), 
  duplicate_of VARCHAR(32), 
  created_by_id INTEGER, 
  PRIMARY KEY (id), 
  FOREIGN KEY(created_by_id) REFERENCES users (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE INDEX ix_samples_status ON samples (status);
CREATE INDEX ix_samples_batch_id ON samples (batch_id);
CREATE INDEX ix_samples_duplicate_of ON samples (duplicate_of);
CREATE INDEX ix_samples_location_name ON samples (location_name);
CREATE INDEX ix_samples_created_at ON samples (created_at);
CREATE UNIQUE INDEX ix_samples_sample_id ON samples (sample_id);

CREATE TABLE environmental_data (
  id INTEGER NOT NULL AUTO_INCREMENT, 
  sample_pk INTEGER NOT NULL, 
  temperature_c FLOAT, 
  ph FLOAT, 
  salinity_ppt FLOAT, 
  dissolved_oxygen_mgl FLOAT, 
  turbidity_ntu FLOAT, 
  depth_m FLOAT, 
  recorded_at DATETIME NOT NULL, 
  PRIMARY KEY (id), 
  UNIQUE (sample_pk), 
  FOREIGN KEY(sample_pk) REFERENCES samples (id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE images (
  id INTEGER NOT NULL AUTO_INCREMENT, 
  sample_pk INTEGER NOT NULL, 
  kind VARCHAR(16) NOT NULL, 
  file_path VARCHAR(255) NOT NULL, 
  original_filename VARCHAR(255), 
  width INTEGER, 
  height INTEGER, 
  file_size INTEGER, 
  checksum_sha256 VARCHAR(64), 
  created_at DATETIME NOT NULL, 
  PRIMARY KEY (id), 
  FOREIGN KEY(sample_pk) REFERENCES samples (id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE INDEX ix_images_sample_pk ON images (sample_pk);

CREATE TABLE reports (
  id INTEGER NOT NULL AUTO_INCREMENT, 
  report_id VARCHAR(32) NOT NULL, 
  sample_pk INTEGER NOT NULL, 
  file_path VARCHAR(255) NOT NULL, 
  format VARCHAR(8) NOT NULL, 
  file_size INTEGER, 
  model_mode VARCHAR(16), 
  model_version VARCHAR(48), 
  generated_at DATETIME NOT NULL, 
  PRIMARY KEY (id), 
  FOREIGN KEY(sample_pk) REFERENCES samples (id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE UNIQUE INDEX ix_reports_report_id ON reports (report_id);
CREATE INDEX ix_reports_sample_pk ON reports (sample_pk);

CREATE TABLE detections (
  id INTEGER NOT NULL AUTO_INCREMENT, 
  sample_pk INTEGER NOT NULL, 
  image_id INTEGER, 
  organism_id INTEGER, 
  index_in_sample INTEGER NOT NULL, 
  label VARCHAR(64) NOT NULL, 
  morphotype VARCHAR(64), 
  confidence FLOAT NOT NULL, 
  objectness FLOAT, 
  x1 INTEGER NOT NULL, 
  y1 INTEGER NOT NULL, 
  x2 INTEGER NOT NULL, 
  y2 INTEGER NOT NULL, 
  area_px FLOAT, 
  is_unknown BOOL NOT NULL, 
  requires_review BOOL NOT NULL, 
  review_reasons VARCHAR(255), 
  classification_source VARCHAR(48), 
  class_scores_json TEXT, 
  shape_features_json TEXT, 
  crop_path VARCHAR(255), 
  embedding_json TEXT, 
  feature_version VARCHAR(32), 
  embedding_dim INTEGER, 
  novelty_json TEXT, 
  boundary_status VARCHAR(24), 
  novelty_score FLOAT, 
  verification_state VARCHAR(24) NOT NULL, 
  verified_label VARCHAR(64), 
  verified_by VARCHAR(128), 
  verified_at DATETIME, 
  created_at DATETIME NOT NULL, 
  PRIMARY KEY (id), 
  FOREIGN KEY(sample_pk) REFERENCES samples (id) ON DELETE CASCADE, 
  FOREIGN KEY(image_id) REFERENCES images (id) ON DELETE SET NULL, 
  FOREIGN KEY(organism_id) REFERENCES organisms (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE INDEX ix_detections_label ON detections (label);
CREATE INDEX ix_detections_is_unknown ON detections (is_unknown);
CREATE INDEX ix_detections_boundary_status ON detections (boundary_status);
CREATE INDEX ix_detections_verification_state ON detections (verification_state);
CREATE INDEX ix_detections_organism_id ON detections (organism_id);
CREATE INDEX ix_detections_feature_version ON detections (feature_version);
CREATE INDEX ix_detections_sample_pk ON detections (sample_pk);

CREATE TABLE reviews (
  id INTEGER NOT NULL AUTO_INCREMENT, 
  detection_id INTEGER NOT NULL, 
  sample_pk INTEGER NOT NULL, 
  action VARCHAR(24) NOT NULL, 
  label VARCHAR(64), 
  resulting_state VARCHAR(24), 
  reviewer_role VARCHAR(16) NOT NULL, 
  previous_label VARCHAR(64), 
  previous_confidence FLOAT, 
  previous_status VARCHAR(24), 
  previous_state VARCHAR(24), 
  model_version VARCHAR(48), 
  feature_version VARCHAR(32), 
  reviewer VARCHAR(128) NOT NULL, 
  note TEXT, 
  created_at DATETIME NOT NULL, 
  PRIMARY KEY (id), 
  FOREIGN KEY(detection_id) REFERENCES detections (id) ON DELETE CASCADE, 
  FOREIGN KEY(sample_pk) REFERENCES samples (id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE INDEX ix_reviews_sample_pk ON reviews (sample_pk);
CREATE INDEX ix_reviews_created_at ON reviews (created_at);
CREATE INDEX ix_reviews_detection_id ON reviews (detection_id);

CREATE TABLE unknown_observations (
  id INTEGER NOT NULL AUTO_INCREMENT, 
  detection_id INTEGER NOT NULL, 
  sample_pk INTEGER NOT NULL, 
  observed_at DATETIME NOT NULL, 
  location_name VARCHAR(160), 
  latitude FLOAT, 
  longitude FLOAT, 
  crop_path VARCHAR(255), 
  embedding_json TEXT NOT NULL, 
  feature_version VARCHAR(32) NOT NULL, 
  embedding_dim INTEGER NOT NULL, 
  best_similarity FLOAT, 
  match_count INTEGER NOT NULL, 
  recurrence_status VARCHAR(32) NOT NULL, 
  created_at DATETIME NOT NULL, 
  PRIMARY KEY (id), 
  UNIQUE (detection_id), 
  FOREIGN KEY(detection_id) REFERENCES detections (id) ON DELETE CASCADE, 
  FOREIGN KEY(sample_pk) REFERENCES samples (id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE INDEX ix_unknown_observations_sample_pk ON unknown_observations (sample_pk);
CREATE INDEX ix_unknown_observations_observed_at ON unknown_observations (observed_at);

CREATE TABLE historical_matches (
  id INTEGER NOT NULL AUTO_INCREMENT, 
  query_observation_id INTEGER NOT NULL, 
  matched_observation_id INTEGER NOT NULL, 
  similarity FLOAT NOT NULL, 
  `rank` INTEGER NOT NULL, 
  above_threshold BOOL NOT NULL, 
  created_at DATETIME NOT NULL, 
  PRIMARY KEY (id), 
  CONSTRAINT uq_match_pair UNIQUE (query_observation_id, matched_observation_id), 
  FOREIGN KEY(query_observation_id) REFERENCES unknown_observations (id) ON DELETE CASCADE, 
  FOREIGN KEY(matched_observation_id) REFERENCES unknown_observations (id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE INDEX ix_match_similarity ON historical_matches (similarity);
CREATE INDEX ix_historical_matches_matched_observation_id ON historical_matches (matched_observation_id);
CREATE INDEX ix_historical_matches_query_observation_id ON historical_matches (query_observation_id);

-- -------------------------------------------------------------------------
--  Reference data (identical to backend/services/seed.py). Re-running is safe.
-- -------------------------------------------------------------------------
INSERT INTO organisms (name, group_name, color_hex, is_known_class, description) VALUES
  ('Diatom',         'Bacillariophyta',            '#3ddc84', 1, 'Unicellular algae with silica frustules; pennate (elongated) and centric (radial) forms.'),
  ('Copepod',        'Copepoda',                   '#4f8ef7', 1, 'Small crustacean zooplankton; segmented body with antennae and appendages.'),
  ('Dinoflagellate', 'Dinoflagellata',             '#b06bff', 1, 'Flagellated protists, often armoured (thecate) with horns or spines.'),
  ('Cyanobacteria',  'Cyanobacteria',              '#ff8a3d', 1, 'Photosynthetic bacteria; frequently filamentous or colonial. Presence should be laboratory-verified.'),
  ('Other',          'Other marine microorganisms','#5ec8c0', 1, 'Identified organism not belonging to the four primary classes.'),
  ('Unknown',        'Unclassified',               '#ffd43b', 0, 'The model could not confidently assign a class. Tracked by the unknown-organism intelligence module.')
ON DUPLICATE KEY UPDATE group_name = VALUES(group_name), color_hex = VALUES(color_hex);

INSERT INTO users (username, full_name, `role`, created_at) VALUES
  ('researcher', 'Research Analyst', 'researcher', NOW())
ON DUPLICATE KEY UPDATE full_name = VALUES(full_name);
