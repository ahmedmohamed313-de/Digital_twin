import os
import uuid
from datetime import datetime
from typing import Optional
from pathlib import Path
from fastapi import FastAPI, HTTPException, Depends
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy import create_engine, Column, Integer, String, Float, Boolean, DateTime, ForeignKey
from sqlalchemy.orm import declarative_base, sessionmaker, Session

from ai_engine import ai_engine

BASE_DIR = Path(__file__).resolve().parent
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR / 'digital_twin.db'}")
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# ==================== DATABASE MODELS ====================

class CandidateProfile(Base):
    __tablename__ = "candidates"
    id = Column(Integer, primary_key=True, index=True)
    pseudonym_id = Column(String, unique=True, index=True)
    display_name = Column(String)
    consent_granted = Column(Boolean, default=True)
    reaction_score = Column(Float)
    motor_precision_score = Column(Float)
    memory_score = Column(Float)
    focus_score = Column(Float)
    noise_tolerance_score = Column(Float)
    light_tolerance_score = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)

class WorkplaceRole(Base):
    __tablename__ = "workplaces"
    id = Column(Integer, primary_key=True, index=True)
    company_name = Column(String)
    role_type = Column(String)
    noise_db = Column(Float)
    light_lux = Column(Float)
    physical_effort = Column(String)
    task_pace = Column(String)
    instruction_mode = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow)

class PlacementCheckIn(Base):
    __tablename__ = "checkins"
    id = Column(Integer, primary_key=True, index=True)
    candidate_id = Column(Integer, ForeignKey("candidates.id"))
    workplace_id = Column(Integer, ForeignKey("workplaces.id"))
    day_number = Column(Integer)
    employee_emoji = Column(Integer)
    manager_emoji = Column(Integer)
    friction_tag = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

Base.metadata.create_all(bind=engine)

# ==================== PYDANTIC SCHEMAS ====================

class GameTelemetryInput(BaseModel):
    display_name: str
    consent_granted: bool
    avg_reaction_ms: float
    focus_accuracy_pct: float
    avg_drag_offset_px: float
    motor_completion_pct: float
    memory_sequence_pct: float
    distraction_performance_ratio: float
    bright_visual_comfort: float

class WorkplaceInput(BaseModel):
    company_name: str
    role_type: str
    noise_db: float
    light_lux: float
    physical_effort: str
    task_pace: str
    instruction_mode: str

class CheckInInput(BaseModel):
    candidate_id: int
    workplace_id: int
    employee_emoji: int
    manager_emoji: int
    friction_tag: Optional[str] = "None"

# ==================== APP & AI MATCHING ====================

app = FastAPI(title="Digital Twin Inclusion MVP (AI-Powered)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def evaluate_match_and_playbook(candidate: CandidateProfile, workplace: WorkplaceRole):
    raw_score, adapted_score, explanations, shap_top_features = ai_engine.predict_match_with_shap(
        candidate, workplace
    )

    playbook = []
    if workplace.noise_db > 68 and candidate.noise_tolerance_score < 70:
        playbook.append({
            "category": "Acoustic Adaptation",
            "action": "Provide comfortable noise-canceling headphones or assign station away from high-traffic machinery."
        })
    if workplace.light_lux > 650 and candidate.light_tolerance_score < 65:
        playbook.append({
            "category": "Lighting Adaptation",
            "action": "Use warm/anti-glare task lighting or position workstation away from direct fluorescent glare."
        })
    if workplace.task_pace == "Fast" and candidate.reaction_score < 72:
        playbook.append({
            "category": "Workflow Pacing",
            "action": "Start with self-paced batch bins (10 items/batch) and 5-minute sensory reset breaks every 90 minutes."
        })
    if workplace.instruction_mode == "Verbal" or candidate.memory_score < 75:
        playbook.append({
            "category": "Visual Micro-Steps",
            "action": "Replace multi-step verbal instructions with laminated color-coded visual task cards (3 micro-steps per card)."
        })
    if candidate.motor_precision_score < 68 and workplace.role_type in ["Packaging", "Sorting"]:
        playbook.append({
            "category": "Ergonomic Jig / Guide",
            "action": "Add physical alignment trays/guides on the packing table to reduce fine-motor strain."
        })
    if not playbook:
        playbook.append({
            "category": "Standard Inclusive Onboarding",
            "action": "Assign a consistent peer buddy for Week 1 and enable Daily 3-Emoji Check-ins."
        })

    return {
        "candidate_id": candidate.id,
        "pseudonym_id": candidate.pseudonym_id,
        "candidate_label": f"{candidate.display_name} ({candidate.pseudonym_id})",
        "workplace_id": workplace.id,
        "company_name": workplace.company_name,
        "role_type": workplace.role_type,
        "model_used": "GradientBoostingRegressor + SHAP Attribution",
        "compatibility_score": raw_score,
        "projected_score_with_playbook": adapted_score,
        "fit_summary": "High Durable Fit" if adapted_score >= 80 else "Moderate Fit (Requires Playbook)",
        "explanations": explanations,
        "shap_features": shap_top_features,
        "adaptation_playbook": playbook
    }

# ==================== FRONTEND STATIC ROUTES ====================

@app.get("/")
def serve_ui():
    return FileResponse(BASE_DIR / "index.html")

@app.get("/styles.css")
def serve_css():
    return FileResponse(BASE_DIR / "styles.css", media_type="text/css")

@app.get("/app.js")
def serve_js():
    return FileResponse(BASE_DIR / "app.js", media_type="application/javascript")

# ==================== API ENDPOINTS ====================

@app.post("/api/assess")
def submit_game_telemetry(data: GameTelemetryInput, db: Session = Depends(get_db)):
    if not data.consent_granted:
        raise HTTPException(status_code=400, detail="Accessible audio-visual consent is required under Law No. 151 of 2020.")

    reaction_score = max(30.0, min(100.0, 115.0 - (data.avg_reaction_ms / 14.0)))
    motor_score = max(30.0, min(100.0, (100.0 - data.avg_drag_offset_px * 1.1) * 0.6 + data.motor_completion_pct * 0.4))
    memory_score = max(30.0, min(100.0, data.memory_sequence_pct))
    focus_score = max(30.0, min(100.0, data.focus_accuracy_pct))
    noise_tolerance = max(25.0, min(100.0, data.distraction_performance_ratio * 100.0))
    light_tolerance = max(30.0, min(100.0, data.bright_visual_comfort * 100.0))

    pseudonym = f"DT-{uuid.uuid4().hex[:6].upper()}"
    profile = CandidateProfile(
        pseudonym_id=pseudonym,
        display_name=data.display_name.strip() or "Candidate",
        consent_granted=data.consent_granted,
        reaction_score=round(reaction_score, 1),
        motor_precision_score=round(motor_score, 1),
        memory_score=round(memory_score, 1),
        focus_score=round(focus_score, 1),
        noise_tolerance_score=round(noise_tolerance, 1),
        light_tolerance_score=round(light_tolerance, 1),
    )
    db.add(profile)
    db.commit()
    db.refresh(profile)

    return {
        "message": "Capability Digital Twin created securely.",
        "candidate_id": profile.id,
        "pseudonym_id": profile.pseudonym_id,
        "display_name": profile.display_name,
        "strengths_badges": [
            badge for badge, val in [
                ("Visual Focus", profile.focus_score),
                ("Steady Precision", profile.motor_precision_score),
                ("Sequence Memory", profile.memory_score),
                ("Quick Response", profile.reaction_score),
            ] if val >= 70
        ] or ["Dedicated Learner"]
    }

@app.get("/api/candidates")
def list_candidates(db: Session = Depends(get_db)):
    candidates = db.query(CandidateProfile).order_by(CandidateProfile.id.desc()).all()
    return [
        {
            "id": c.id,
            "pseudonym_id": c.pseudonym_id,
            "display_name": c.display_name,
            "created_at": c.created_at.strftime("%Y-%m-%d %H:%M")
        }
        for c in candidates
    ]

@app.post("/api/workplaces")
def create_workplace(data: WorkplaceInput, db: Session = Depends(get_db)):
    wp = WorkplaceRole(**data.model_dump())
    db.add(wp)
    db.commit()
    db.refresh(wp)
    return wp

@app.get("/api/workplaces")
def list_workplaces(db: Session = Depends(get_db)):
    return db.query(WorkplaceRole).order_by(WorkplaceRole.id.desc()).all()

@app.get("/api/match/{workplace_id}")
def match_candidates_for_workplace(workplace_id: int, db: Session = Depends(get_db)):
    workplace = db.query(WorkplaceRole).filter(WorkplaceRole.id == workplace_id).first()
    if not workplace:
        raise HTTPException(status_code=404, detail="Workplace not found")
    candidates = db.query(CandidateProfile).all()
    results = [evaluate_match_and_playbook(c, workplace) for c in candidates]
    results.sort(key=lambda x: x["projected_score_with_playbook"], reverse=True)
    return results

@app.post("/api/checkins")
def log_daily_checkin(data: CheckInInput, db: Session = Depends(get_db)):
    existing = db.query(PlacementCheckIn).filter(
        PlacementCheckIn.candidate_id == data.candidate_id,
        PlacementCheckIn.workplace_id == data.workplace_id
    ).order_by(PlacementCheckIn.day_number.asc()).all()

    next_day = (existing[-1].day_number + 1) if existing else 1
    entry = PlacementCheckIn(
        candidate_id=data.candidate_id,
        workplace_id=data.workplace_id,
        day_number=next_day,
        employee_emoji=data.employee_emoji,
        manager_emoji=data.manager_emoji,
        friction_tag=data.friction_tag
    )
    db.add(entry)
    db.commit()
    return get_retention_status(data.candidate_id, data.workplace_id, db)

@app.get("/api/checkins/{candidate_id}/{workplace_id}")
def get_retention_status(candidate_id: int, workplace_id: int, db: Session = Depends(get_db)):
    logs = db.query(PlacementCheckIn).filter(
        PlacementCheckIn.candidate_id == candidate_id,
        PlacementCheckIn.workplace_id == workplace_id
    ).order_by(PlacementCheckIn.day_number.asc()).all()

    risk_pct, risk_label = ai_engine.predict_retention_risk(logs)

    three_day_dip = False
    recommended_intervention = None
    if len(logs) >= 3:
        last_three = logs[-3:]
        if all(min(item.employee_emoji, item.manager_emoji) <= 2 for item in last_three):
            three_day_dip = True
            recent_tags = [item.friction_tag for item in last_three if item.friction_tag and item.friction_tag != "None"]
            primary_friction = recent_tags[-1] if recent_tags else "General Sensory/Task Friction"
            interventions = {
                "Noise": "Immediate Action: Issue noise-canceling headset & shift workstation 3m away from loud zone.",
                "Task Speed": "Immediate Action: Switch from timed quota to 10-unit visual batch tray & add 5-min reset break.",
                "Unclear Steps": "Immediate Action: Print 3-step visual photo guide at station & do 5-min buddy walkthrough.",
                "Fatigue": "Immediate Action: Add anti-fatigue mat / seated stool option & rotate heavy lifting tasks."
            }
            recommended_intervention = interventions.get(
                primary_friction,
                "Immediate Action: Hold 10-minute supportive check-in using visual cards & adjust shift micro-breaks."
            )

    return {
        "total_days_logged": len(logs),
        "retention_risk_pct": risk_pct,
        "retention_risk_label": risk_label,
        "model_used": "LogisticRegression + 3-Day Rule",
        "three_day_dip_alert": three_day_dip,
        "recommended_intervention": recommended_intervention,
        "history": [
            {
                "day": l.day_number,
                "employee_emoji": l.employee_emoji,
                "manager_emoji": l.manager_emoji,
                "friction_tag": l.friction_tag
            }
            for l in logs
        ]
    }

def seed_demo_data():
    db = SessionLocal()
    if db.query(CandidateProfile).count() == 0:
        db.add_all([
            CandidateProfile(
                pseudonym_id="DT-A104",
                display_name="Mariam",
                consent_granted=True,
                reaction_score=74.0,
                motor_precision_score=88.0,
                memory_score=82.0,
                focus_score=91.0,
                noise_tolerance_score=52.0,
                light_tolerance_score=78.0
            ),
            CandidateProfile(
                pseudonym_id="DT-B209",
                display_name="Youssef",
                consent_granted=True,
                reaction_score=81.0,
                motor_precision_score=72.0,
                memory_score=65.0,
                focus_score=79.0,
                noise_tolerance_score=84.0,
                light_tolerance_score=80.0
            )
        ])
    if db.query(WorkplaceRole).count() == 0:
        db.add(WorkplaceRole(
            company_name="Cairo Fresh Market",
            role_type="Shelf Stocking",
            noise_db=76.0,
            light_lux=550.0,
            physical_effort="Medium",
            task_pace="Moderate",
            instruction_mode="Verbal"
        ))
    db.commit()
    db.close()

seed_demo_data()