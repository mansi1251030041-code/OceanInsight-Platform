# Database

OceanInsight runs on **SQLite by default** (zero configuration) and on **MySQL**
when you ask it to. The schema is identical; it is defined once in
`backend/models.py` and created by `python -m backend.init_db`.

## SQLite (default)

Nothing to do. The database file is created at `database/oceaninsight.db` on
first run, with WAL journalling and foreign keys enabled.

## MySQL

```sql
CREATE DATABASE oceaninsight CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
CREATE USER 'oceaninsight'@'localhost' IDENTIFIED BY '<your password>';
GRANT ALL PRIVILEGES ON oceaninsight.* TO 'oceaninsight'@'localhost';
FLUSH PRIVILEGES;
```

Then in `.env`:

```
OI_DB_ENGINE=mysql
OI_MYSQL_HOST=127.0.0.1
OI_MYSQL_PORT=3306
OI_MYSQL_USER=oceaninsight
OI_MYSQL_PASSWORD=<your password>
OI_MYSQL_DATABASE=oceaninsight
```

and run `python -m backend.init_db`. Credentials are read from the environment
only — none are hard-coded anywhere in the source, and `init_db` prints the host
and database but never the URL, which would contain the password.

`schema.sql` is the same schema as explicit DDL, generated from the models for
DBAs who prefer to provision by hand. You do not need to run it.

## Tables

| Table | What it holds |
|---|---|
| `users` | analysts who create samples |
| `organisms` | the six reference classes and their display colours |
| `samples` | one analysed image: metadata, counts, model provenance, stage log |
| `images` | original and analysed files, dimensions, SHA-256 checksum |
| `detections` | one row per detected organism: box, label, confidence, features |
| `unknown_observations` | unidentified detections plus their feature embedding |
| `historical_matches` | similarity links between unknown observations |
| `environmental_data` | optional water parameters attached to a sample |
| `reports` | generated PDF reports and the model mode they were produced under |
| `reviews` | human verification decisions: an append-only audit trail |

`samples.duplicate_of` (added in 1.1.0) holds the `sample_id` of an earlier sample
whose original image has the same SHA-256. A duplicate is the same observation, so
it is left out of similarity matching, the discovery map and the review queue.

A sample that has rows in `reviews` cannot be deleted through the API: deleting it
would cascade through the audit trail and the verified reference library.

## Upgrading an existing database

`python -m backend.init_db` (also run at every server start) adds any column or
index that the models declare and the database lacks. It never drops, renames or
retypes anything and never touches existing rows. Back up the database file,
`uploads/` and `reports/` first. Changes that are not purely additive need a
proper migration tool (Alembic is the planned choice; it is not set up yet).

## Running the tests on MySQL / MariaDB

Point `OI_TEST_DATABASE_URL` at an **empty scratch** database and run pytest:

```
OI_TEST_DATABASE_URL=mysql+pymysql://user:password@127.0.0.1:3306/oi_test?charset=utf8mb4
```

Embeddings are stored as JSON alongside their `feature_version`. Observations
are only ever compared with others sharing the same feature version — vectors
from different extractors are not comparable, and silently mixing them would
produce similarity scores that mean nothing.

## Backups

Everything the platform knows lives in the database plus the `uploads/` and
`reports/` directories. Back up all three together: the database stores file
paths, so a database restored without its images will have dangling references.
