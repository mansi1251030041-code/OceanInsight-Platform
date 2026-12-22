"""ORM models.

Tables: users, samples, images, detections, organisms, unknown_observations,
historical_matches, environmental_data, reports, reviews.
"""
from __future__ import annotations

import datetime as dt

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database import Base


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)


class VerificationState:
    """Explicit verification lifecycle for a detection.

    Only ``REFERENCE_STATES`` influence the trusted reference library. An
    unverified model prediction must never silently become ground truth.
    """
    UNVERIFIED = "UNVERIFIED"            # the model's own output, nothing more
    REVIEW_PENDING = "REVIEW_PENDING"    # queued for, or escalated to, a human
    HUMAN_VERIFIED = "HUMAN_VERIFIED"    # a reviewer confirmed the identification
    EXPERT_VERIFIED = "EXPERT_VERIFIED"  # an expert confirmed it
    REJECTED = "REJECTED"                # a human rejected it (artifact / wrong)
    REFERENCE_ELIGIBLE = "REFERENCE_ELIGIBLE"  # curated into the reference library

    ALL = (UNVERIFIED, REVIEW_PENDING, HUMAN_VERIFIED, EXPERT_VERIFIED, REJECTED, REFERENCE_ELIGIBLE)
    #: the ONLY states that may act as reference material
    REFERENCE_STATES = (HUMAN_VERIFIED, EXPERT_VERIFIED, REFERENCE_ELIGIBLE)
    #: states that take the detection out of the review queue
    SETTLED = (HUMAN_VERIFIED, EXPERT_VERIFIED, REJECTED, REFERENCE_ELIGIBLE)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    full_name: Mapped[str | None] = mapped_column(String(128))
    email: Mapped[str | None] = mapped_column(String(160))
    role: Mapped[str] = mapped_column(String(32), default="researcher")
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)

    samples: Mapped[list["Sample"]] = relationship(back_populates="created_by")


class Organism(Base):
    """Reference table of organism classes the platform can report."""

    __tablename__ = "organisms"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    group_name: Mapped[str | None] = mapped_column(String(64))
    color_hex: Mapped[str] = mapped_column(String(9), default="#5ec8c0")
    description: Mapped[str | None] = mapped_column(Text)
    is_known_class: Mapped[bool] = mapped_column(Boolean, default=True)

    detections: Mapped[list["Detection"]] = relationship(back_populates="organism")


class Sample(Base):
    __tablename__ = "samples"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sample_id: Mapped[str] = mapped_column(String(32), unique=True, nullable=False, index=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow, index=True)
    collected_at: Mapped[dt.datetime | None] = mapped_column(DateTime)
    location_name: Mapped[str | None] = mapped_column(String(160), index=True)
    latitude: Mapped[float | None] = mapped_column(Float)
    longitude: Mapped[float | None] = mapped_column(Float)
    sample_type: Mapped[str | None] = mapped_column(String(64))
    image_source: Mapped[str | None] = mapped_column(String(64))
    notes: Mapped[str | None] = mapped_column(Text)

    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)  # queued|processing|completed|failed
    processing_stage: Mapped[str | None] = mapped_column(String(32))
    stage_log: Mapped[str | None] = mapped_column(Text)  # JSON list of {stage,status,ms}
    error_message: Mapped[str | None] = mapped_column(Text)
    processing_time_ms: Mapped[int | None] = mapped_column(Integer)

    model_mode: Mapped[str] = mapped_column(String(16), default="DEMO")  # DEMO | ACTIVE
    model_name: Mapped[str | None] = mapped_column(String(96))
    model_version: Mapped[str | None] = mapped_column(String(48))
    dataset_version: Mapped[str | None] = mapped_column(String(48))
    classification_source: Mapped[str | None] = mapped_column(String(48))
    feature_version: Mapped[str | None] = mapped_column(String(32))
    confidence_threshold: Mapped[float] = mapped_column(Float, default=0.5)
    similarity_threshold: Mapped[float | None] = mapped_column(Float)

    total_count: Mapped[int] = mapped_column(Integer, default=0)
    identified_count: Mapped[int] = mapped_column(Integer, default=0)
    unknown_count: Mapped[int] = mapped_column(Integer, default=0)
    flagged_count: Mapped[int] = mapped_column(Integer, default=0)
    mean_confidence: Mapped[float | None] = mapped_column(Float)
    assessment_json: Mapped[str | None] = mapped_column(Text)
    image_quality_json: Mapped[str | None] = mapped_column(Text)   # ai.quality.assess_quality()
    image_stats_json: Mapped[str | None] = mapped_column(Text)     # ai.domain.image_statistics()
    domain_shift_json: Mapped[str | None] = mapped_column(Text)    # ai.domain.compare()
    boundary_summary_json: Mapped[str | None] = mapped_column(Text)  # counts per knowledge-boundary status
    batch_id: Mapped[str | None] = mapped_column(String(32), index=True)
    # How the frame is read when a trained classifier is registered: before the
    # analysis the mode that was asked for (auto | single | field), afterwards the
    # mode that was applied (single = whole image is one organism, field = objects
    # were located first). See ai.detector.FrameAwareDetector.
    frame_mode: Mapped[str | None] = mapped_column(String(16))
    # sample_id of an earlier sample whose ORIGINAL image has the same SHA-256.
    # A re-upload of the same image is the same observation, not a recurrence.
    duplicate_of: Mapped[str | None] = mapped_column(String(32), index=True)

    created_by_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    created_by: Mapped["User | None"] = relationship(back_populates="samples")

    images: Mapped[list["Image"]] = relationship(back_populates="sample", cascade="all, delete-orphan")
    detections: Mapped[list["Detection"]] = relationship(back_populates="sample", cascade="all, delete-orphan")
    unknown_observations: Mapped[list["UnknownObservation"]] = relationship(
        back_populates="sample", cascade="all, delete-orphan"
    )
    environmental_data: Mapped["EnvironmentalData | None"] = relationship(
        back_populates="sample", uselist=False, cascade="all, delete-orphan"
    )
    reports: Mapped[list["Report"]] = relationship(back_populates="sample", cascade="all, delete-orphan")


class Image(Base):
    __tablename__ = "images"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sample_pk: Mapped[int] = mapped_column(ForeignKey("samples.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(16))  # original | analyzed
    file_path: Mapped[str] = mapped_column(String(255))  # relative to project root
    original_filename: Mapped[str | None] = mapped_column(String(255))
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)
    file_size: Mapped[int | None] = mapped_column(Integer)
    checksum_sha256: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)

    sample: Mapped["Sample"] = relationship(back_populates="images")


class Detection(Base):
    __tablename__ = "detections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sample_pk: Mapped[int] = mapped_column(ForeignKey("samples.id", ondelete="CASCADE"), index=True)
    image_id: Mapped[int | None] = mapped_column(ForeignKey("images.id", ondelete="SET NULL"))
    organism_id: Mapped[int | None] = mapped_column(ForeignKey("organisms.id"), index=True)
    index_in_sample: Mapped[int] = mapped_column(Integer, default=0)
    label: Mapped[str] = mapped_column(String(64), index=True)
    morphotype: Mapped[str | None] = mapped_column(String(64))
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    objectness: Mapped[float | None] = mapped_column(Float)
    x1: Mapped[int] = mapped_column(Integer)
    y1: Mapped[int] = mapped_column(Integer)
    x2: Mapped[int] = mapped_column(Integer)
    y2: Mapped[int] = mapped_column(Integer)
    area_px: Mapped[float | None] = mapped_column(Float)
    is_unknown: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    requires_review: Mapped[bool] = mapped_column(Boolean, default=False)
    review_reasons: Mapped[str | None] = mapped_column(String(255))
    classification_source: Mapped[str | None] = mapped_column(String(48))
    class_scores_json: Mapped[str | None] = mapped_column(Text)
    shape_features_json: Mapped[str | None] = mapped_column(Text)
    crop_path: Mapped[str | None] = mapped_column(String(255))
    embedding_json: Mapped[str | None] = mapped_column(Text)        # feature vector, JSON float list
    feature_version: Mapped[str | None] = mapped_column(String(32), index=True)
    embedding_dim: Mapped[int | None] = mapped_column(Integer)
    novelty_json: Mapped[str | None] = mapped_column(Text)          # ai.novelty signals + decision
    boundary_status: Mapped[str | None] = mapped_column(String(24), index=True)  # KNOWN|UNCERTAIN|NOVEL|POTENTIAL_OOD|UNRESOLVED
    novelty_score: Mapped[float | None] = mapped_column(Float)
    # Verification lifecycle. Only VERIFIED_STATES may act as reference material
    # for the knowledge boundary — see ai/novelty.py and docs/NOVELTY_DETECTION.md.
    verification_state: Mapped[str] = mapped_column(String(24), default="UNVERIFIED", index=True)
    verified_label: Mapped[str | None] = mapped_column(String(64))
    verified_by: Mapped[str | None] = mapped_column(String(128))
    verified_at: Mapped[dt.datetime | None] = mapped_column(DateTime)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)

    sample: Mapped["Sample"] = relationship(back_populates="detections")
    organism: Mapped["Organism | None"] = relationship(back_populates="detections")
    unknown_observation: Mapped["UnknownObservation | None"] = relationship(
        back_populates="detection", uselist=False, cascade="all, delete-orphan"
    )
    reviews: Mapped[list["Review"]] = relationship(back_populates="detection", cascade="all, delete-orphan")

    def embedding(self) -> list[float] | None:
        import json as _json
        return _json.loads(self.embedding_json) if self.embedding_json else None


class UnknownObservation(Base):
    __tablename__ = "unknown_observations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    detection_id: Mapped[int] = mapped_column(ForeignKey("detections.id", ondelete="CASCADE"), unique=True)
    sample_pk: Mapped[int] = mapped_column(ForeignKey("samples.id", ondelete="CASCADE"), index=True)
    observed_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow, index=True)
    location_name: Mapped[str | None] = mapped_column(String(160))
    latitude: Mapped[float | None] = mapped_column(Float)
    longitude: Mapped[float | None] = mapped_column(Float)
    crop_path: Mapped[str | None] = mapped_column(String(255))
    embedding_json: Mapped[str] = mapped_column(Text)  # JSON float list
    feature_version: Mapped[str] = mapped_column(String(32))
    embedding_dim: Mapped[int] = mapped_column(Integer)
    best_similarity: Mapped[float | None] = mapped_column(Float)
    match_count: Mapped[int] = mapped_column(Integer, default=0)
    recurrence_status: Mapped[str] = mapped_column(String(32), default="NEW UNKNOWN")
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)

    detection: Mapped["Detection"] = relationship(back_populates="unknown_observation")
    sample: Mapped["Sample"] = relationship(back_populates="unknown_observations")
    matches: Mapped[list["HistoricalMatch"]] = relationship(
        back_populates="query_observation",
        foreign_keys="HistoricalMatch.query_observation_id",
        cascade="all, delete-orphan",
    )


class HistoricalMatch(Base):
    __tablename__ = "historical_matches"
    __table_args__ = (
        UniqueConstraint("query_observation_id", "matched_observation_id", name="uq_match_pair"),
        Index("ix_match_similarity", "similarity"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    query_observation_id: Mapped[int] = mapped_column(
        ForeignKey("unknown_observations.id", ondelete="CASCADE"), index=True
    )
    matched_observation_id: Mapped[int] = mapped_column(
        ForeignKey("unknown_observations.id", ondelete="CASCADE"), index=True
    )
    similarity: Mapped[float] = mapped_column(Float)
    rank: Mapped[int] = mapped_column(Integer)
    above_threshold: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)

    query_observation: Mapped["UnknownObservation"] = relationship(
        back_populates="matches", foreign_keys=[query_observation_id]
    )
    matched_observation: Mapped["UnknownObservation"] = relationship(foreign_keys=[matched_observation_id])


class EnvironmentalData(Base):
    __tablename__ = "environmental_data"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sample_pk: Mapped[int] = mapped_column(ForeignKey("samples.id", ondelete="CASCADE"), unique=True)
    temperature_c: Mapped[float | None] = mapped_column(Float)
    ph: Mapped[float | None] = mapped_column(Float)
    salinity_ppt: Mapped[float | None] = mapped_column(Float)
    dissolved_oxygen_mgl: Mapped[float | None] = mapped_column(Float)
    turbidity_ntu: Mapped[float | None] = mapped_column(Float)
    depth_m: Mapped[float | None] = mapped_column(Float)
    recorded_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)

    sample: Mapped["Sample"] = relationship(back_populates="environmental_data")

    def as_dict(self) -> dict:
        return {
            "temperature_c": self.temperature_c,
            "ph": self.ph,
            "salinity_ppt": self.salinity_ppt,
            "dissolved_oxygen_mgl": self.dissolved_oxygen_mgl,
            "turbidity_ntu": self.turbidity_ntu,
            "depth_m": self.depth_m,
        }


class Report(Base):
    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    report_id: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    sample_pk: Mapped[int] = mapped_column(ForeignKey("samples.id", ondelete="CASCADE"), index=True)
    file_path: Mapped[str] = mapped_column(String(255))
    format: Mapped[str] = mapped_column(String(8), default="pdf")
    file_size: Mapped[int | None] = mapped_column(Integer)
    model_mode: Mapped[str | None] = mapped_column(String(16))
    model_version: Mapped[str | None] = mapped_column(String(48))
    generated_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)

    sample: Mapped["Sample"] = relationship(back_populates="reports")


class Review(Base):
    """A human verification decision for one detection (append-only audit trail)."""
    __tablename__ = "reviews"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    detection_id: Mapped[int] = mapped_column(ForeignKey("detections.id", ondelete="CASCADE"), index=True)
    sample_pk: Mapped[int] = mapped_column(ForeignKey("samples.id", ondelete="CASCADE"), index=True)
    action: Mapped[str] = mapped_column(String(24))           # confirm|reject|relabel|uncertain|escalate|skip
    label: Mapped[str | None] = mapped_column(String(64))     # verified label (None where not applicable)
    resulting_state: Mapped[str | None] = mapped_column(String(24))  # verification_state after this action
    reviewer_role: Mapped[str] = mapped_column(String(16), default="reviewer")  # reviewer | expert
    previous_label: Mapped[str | None] = mapped_column(String(64))
    previous_confidence: Mapped[float | None] = mapped_column(Float)
    previous_status: Mapped[str | None] = mapped_column(String(24))
    previous_state: Mapped[str | None] = mapped_column(String(24))
    model_version: Mapped[str | None] = mapped_column(String(48))
    feature_version: Mapped[str | None] = mapped_column(String(32))
    reviewer: Mapped[str] = mapped_column(String(128))
    note: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow, index=True)

    detection: Mapped["Detection"] = relationship(back_populates="reviews")
