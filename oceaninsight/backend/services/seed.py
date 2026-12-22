"""Reference-data seeding (organism classes, default user)."""
from __future__ import annotations

from sqlalchemy.orm import Session

from backend.models import Organism, User

# Colour mapping is the single source of truth shared with the frontend
# (frontend/js/config.js mirrors it) and the PDF report.
ORGANISM_CLASSES = [
    ("Diatom", "Bacillariophyta", "#3ddc84", True,
     "Unicellular algae with silica frustules; pennate (elongated) and centric (radial) forms."),
    ("Copepod", "Copepoda", "#4f8ef7", True,
     "Small crustacean zooplankton; segmented body with antennae and appendages."),
    ("Dinoflagellate", "Dinoflagellata", "#b06bff", True,
     "Flagellated protists, often armoured (thecate) with horns or spines."),
    ("Cyanobacteria", "Cyanobacteria", "#ff8a3d", True,
     "Photosynthetic bacteria; frequently filamentous or colonial. Presence should be laboratory-verified."),
    ("Other", "Other marine microorganisms", "#5ec8c0", True,
     "Identified organism not belonging to the four primary classes."),
    ("Unknown", "Unclassified", "#ffd43b", False,
     "The model could not confidently assign a class. Tracked by the unknown-organism intelligence module."),
]

DEFAULT_USER = ("researcher", "Research Analyst", "researcher")


def seed_reference_data(db: Session) -> None:
    existing = {o.name for o in db.query(Organism).all()}
    for name, group, color, known, desc in ORGANISM_CLASSES:
        if name not in existing:
            db.add(Organism(name=name, group_name=group, color_hex=color, is_known_class=known, description=desc))
    if not db.query(User).filter(User.username == DEFAULT_USER[0]).first():
        db.add(User(username=DEFAULT_USER[0], full_name=DEFAULT_USER[1], role=DEFAULT_USER[2]))
    db.commit()


# --------------------------------------------------------------------------
# Class registry: the built-in classes plus the classes of a registered model
# --------------------------------------------------------------------------
_DEFAULT_COLOR = "#5ec8c0"


def _builtin_color(name: str) -> str:
    return next((c for n, _g, c, *_r in ORGANISM_CLASSES if n.lower() == name.lower()), _DEFAULT_COLOR)


def class_rows() -> list[dict]:
    """Every class the platform can report right now, in display order.

    The six built-in classes are always present.  When a trained model is
    registered, its classes are listed between the built-in organism classes and
    ``Other`` / ``Unknown``.  For a trained class ``group`` is the platform class
    it belongs to (``Skeletonema_marinoi`` -> ``Diatom``); for a built-in class it
    is the scientific group name, as before.
    """
    from backend import state  # late import: state builds the model manager

    rows = [{"name": n, "group": g, "color": c, "known": k, "description": d, "platform_group": n, "source": "built-in"}
            for n, g, c, k, d in ORGANISM_CLASSES]
    builtin = {r["name"].lower() for r in rows}
    model_rows = []
    for name, info in state.model_manager.class_info.items():
        if name.lower() in builtin:
            continue
        group = str(info.get("group") or "Other")
        model_rows.append({"name": name, "group": group, "color": str(info.get("color") or _builtin_color(group)),
                           "known": True, "description": str(info.get("description") or ""),
                           "platform_group": group, "source": "model"})
    cut = next(i for i, r in enumerate(rows) if r["name"] == "Other")
    return rows[:cut] + model_rows + rows[cut:]


def class_order() -> list[str]:
    return [r["name"] for r in class_rows()]


def color_for(name: str) -> str:
    for r in class_rows():
        if r["name"].lower() == (name or "").lower():
            return r["color"]
    return _DEFAULT_COLOR


def group_of(name: str | None) -> str | None:
    """Platform class of a label (``Diatom`` for a diatom species of a trained model)."""
    from backend import state

    return state.model_manager.group_of(name)


def ensure_organisms(db: Session, labels=None) -> dict[str, Organism]:
    """Organism rows by name, adding a row for every registered class that has none yet.

    The reference table only ever grows: classes of a model that is no longer
    registered stay, because stored detections still point at them.
    """
    organisms = {o.name: o for o in db.query(Organism).all()}
    wanted = set(labels or [])
    for r in class_rows():
        if r["name"] in organisms or (r["source"] != "model" and r["name"] not in wanted):
            continue
        row = Organism(name=r["name"], group_name=r["group"], color_hex=r["color"],
                       is_known_class=bool(r["known"]), description=r["description"] or None)
        db.add(row)
        organisms[r["name"]] = row
    db.flush()
    return organisms
