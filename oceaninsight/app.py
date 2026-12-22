"""Vercel entrypoint for OceanInsight's project-review demo.

The bundled application and trained model are read-only. Generated data lives
in /tmp, which is temporary and instance-local on Vercel.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRATCH = Path('/tmp/oceaninsight')

os.environ.setdefault('OI_ENVIRONMENT', 'production-vercel-demo')
os.environ.setdefault('OI_SQLITE_PATH', str(SCRATCH / 'database' / 'oceaninsight.db'))
os.environ.setdefault('OI_UPLOAD_DIR', str(SCRATCH / 'uploads'))
os.environ.setdefault('OI_REPORT_DIR', str(SCRATCH / 'reports'))
os.environ.setdefault('OI_DATA_DIR', str(SCRATCH / 'data'))
os.environ.setdefault('OI_MAX_UPLOAD_MB', '4')

# Assessment rules ship with the application, whereas runtime settings are
# mutable and must live on the writable filesystem.
data_dir = ROOT / Path(os.environ['OI_DATA_DIR'])
data_dir.mkdir(parents=True, exist_ok=True)
rules = data_dir / 'assessment_rules.json'
if not rules.exists():
    shutil.copyfile(ROOT / 'data' / 'assessment_rules.json', rules)

from backend.main import app  # noqa: E402,F401
