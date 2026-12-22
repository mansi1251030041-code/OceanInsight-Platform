"""PDF report generation and retrieval."""
from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import Report, Sample
from backend.services import storage
from backend.services.report_service import build_report, report_dict

router = APIRouter(prefix="/api/reports", tags=["reports"])


@router.get("")
def list_reports(db: Annotated[Session, Depends(get_db)], limit: int = Query(100, ge=1, le=500)):
    rows = db.query(Report).order_by(Report.generated_at.desc()).limit(limit).all()
    return {"items": [report_dict(r) for r in rows]}


@router.post("/{sample_id}", status_code=201)
def generate(sample_id: str, db: Annotated[Session, Depends(get_db)]):
    s = db.query(Sample).filter(Sample.sample_id == sample_id).first()
    if not s:
        raise HTTPException(404, detail={"code": "not_found", "message": "Sample not found."})
    if s.status != "completed":
        raise HTTPException(409, detail={"code": "not_ready", "message": f"Sample status is '{s.status}'; a report needs a completed analysis."})
    try:
        r = build_report(db, s)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, detail={"code": "report_failed", "message": f"Report generation failed: {type(exc).__name__}: {exc}"}) from exc
    return report_dict(r)


def _find(db: Session, report_id: str) -> Report:
    r = db.query(Report).filter(Report.report_id == report_id).first()
    if not r:
        raise HTTPException(404, detail={"code": "not_found", "message": "Report not found."})
    path = storage.to_absolute(r.file_path)
    if not path.exists():
        raise HTTPException(410, detail={"code": "file_missing", "message": "Report file is no longer on disk."})
    return r


@router.get("/{report_id}")
def get_report(report_id: str, db: Annotated[Session, Depends(get_db)]):
    return report_dict(_find(db, report_id))


@router.get("/{report_id}/download")
def download(report_id: str, db: Annotated[Session, Depends(get_db)]):
    r = _find(db, report_id)
    return FileResponse(str(storage.to_absolute(r.file_path)), media_type="application/pdf",
                        filename=f"{r.report_id}_{r.sample.sample_id}.pdf")


@router.get("/{report_id}/view")
def view(report_id: str, db: Annotated[Session, Depends(get_db)]):
    r = _find(db, report_id)
    return FileResponse(str(storage.to_absolute(r.file_path)), media_type="application/pdf",
                        headers={"Content-Disposition": "inline"})


@router.delete("/{report_id}")
def delete(report_id: str, db: Annotated[Session, Depends(get_db)]):
    r = db.query(Report).filter(Report.report_id == report_id).first()
    if not r:
        raise HTTPException(404, detail={"code": "not_found", "message": "Report not found."})
    path = storage.to_absolute(r.file_path)
    db.delete(r); db.commit()
    path.unlink(missing_ok=True)
    return {"deleted": report_id}
