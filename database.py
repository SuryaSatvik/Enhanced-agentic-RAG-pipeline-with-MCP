"""
database.py — SQLite employee database setup and query helpers

Schema note: employees carry personalization fields (current_project,
reimbursement_eligibility) used to answer first-person HR questions directly.
"""

import sqlite3
import hashlib
from pathlib import Path

DB_PATH = Path(__file__).parent / "employees.db"


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def get_connection():
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    # Use memory journaling to avoid disk I/O issues on some mounted filesystems
    conn.execute("PRAGMA journal_mode=MEMORY")
    conn.execute("PRAGMA synchronous=OFF")
    return conn


def init_db():
    """Create tables and seed 5 employees if DB doesn't exist."""
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS employees (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            employee_id         TEXT UNIQUE NOT NULL,
            name                TEXT NOT NULL,
            password_hash       TEXT NOT NULL,
            email               TEXT NOT NULL,
            department          TEXT NOT NULL,
            designation         TEXT NOT NULL,
            grade               TEXT NOT NULL,
            join_date           TEXT NOT NULL,
            location            TEXT NOT NULL,
            manager_name        TEXT,

            -- Leave balances (annual quota)
            annual_leave_quota  INTEGER NOT NULL DEFAULT 18,
            annual_leave_used   INTEGER NOT NULL DEFAULT 0,
            sick_leave_quota    INTEGER NOT NULL DEFAULT 12,
            sick_leave_used     INTEGER NOT NULL DEFAULT 0,
            casual_leave_quota  INTEGER NOT NULL DEFAULT 6,
            casual_leave_used   INTEGER NOT NULL DEFAULT 0,

            -- Compensation
            salary_grade        TEXT NOT NULL,
            notice_period_days  INTEGER NOT NULL DEFAULT 60,

            -- Other HR fields
            probation_status    TEXT NOT NULL DEFAULT 'Confirmed',
            wfh_eligible        INTEGER NOT NULL DEFAULT 0,   -- boolean
            travel_eligible     INTEGER NOT NULL DEFAULT 0,   -- boolean
            performance_rating  TEXT,

            -- Assignment & benefits (personalization)
            current_project           TEXT,
            reimbursement_eligibility  TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS leave_requests (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            employee_id     TEXT NOT NULL,
            leave_type      TEXT NOT NULL,
            start_date      TEXT NOT NULL,
            end_date        TEXT NOT NULL,
            days            INTEGER NOT NULL,
            status          TEXT NOT NULL DEFAULT 'Pending',
            reason          TEXT,
            FOREIGN KEY (employee_id) REFERENCES employees(employee_id)
        )
    """)

    # Migrate an already-existing table to the current schema.
    _ensure_personalization_columns(cur)
    conn.commit()

    # Seed data — only insert if table is empty
    cur.execute("SELECT COUNT(*) FROM employees")
    if cur.fetchone()[0] == 0:
        employees = [
            {
                "employee_id": "EMP001",
                "name": "Arjun Sharma",
                "password": "arjun123",
                "email": "arjun.sharma@tatapowersl.com",
                "department": "Executive",
                "designation": "Chief Executive Officer",
                "grade": "L10",
                "join_date": "2010-04-01",
                "location": "Mumbai",
                "manager_name": "Board of Directors",
                "annual_leave_quota": 24,
                "annual_leave_used": 5,
                "sick_leave_quota": 12,
                "sick_leave_used": 1,
                "casual_leave_quota": 8,
                "casual_leave_used": 2,
                "salary_grade": "EX-A",
                "notice_period_days": 90,
                "probation_status": "Confirmed",
                "wfh_eligible": 1,
                "travel_eligible": 1,
                "performance_rating": "Exceptional",
            },
            {
                "employee_id": "EMP002",
                "name": "Bhavna Mehta",
                "password": "bhavna123",
                "email": "bhavna.mehta@tatapowersl.com",
                "department": "Human Resources",
                "designation": "Senior Manager - HR",
                "grade": "L7",
                "join_date": "2015-06-15",
                "location": "Mumbai",
                "manager_name": "Arjun Sharma",
                "annual_leave_quota": 20,
                "annual_leave_used": 8,
                "sick_leave_quota": 12,
                "sick_leave_used": 3,
                "casual_leave_quota": 6,
                "casual_leave_used": 3,
                "salary_grade": "M-A",
                "notice_period_days": 60,
                "probation_status": "Confirmed",
                "wfh_eligible": 1,
                "travel_eligible": 1,
                "performance_rating": "Exceeds Expectations",
            },
            {
                "employee_id": "EMP003",
                "name": "Chirag Desai",
                "password": "chirag123",
                "email": "chirag.desai@tatapowersl.com",
                "department": "Engineering",
                "designation": "Manager - Solar Projects",
                "grade": "L6",
                "join_date": "2018-02-20",
                "location": "Pune",
                "manager_name": "Bhavna Mehta",
                "annual_leave_quota": 18,
                "annual_leave_used": 10,
                "sick_leave_quota": 12,
                "sick_leave_used": 4,
                "casual_leave_quota": 6,
                "casual_leave_used": 1,
                "salary_grade": "M-B",
                "notice_period_days": 60,
                "probation_status": "Confirmed",
                "wfh_eligible": 0,
                "travel_eligible": 1,
                "performance_rating": "Meets Expectations",
            },
            {
                "employee_id": "EMP004",
                "name": "Deepika Nair",
                "password": "deepika123",
                "email": "deepika.nair@tatapowersl.com",
                "department": "Engineering",
                "designation": "Senior Engineer - Electrical",
                "grade": "L4",
                "join_date": "2021-08-01",
                "location": "Bangalore",
                "manager_name": "Chirag Desai",
                "annual_leave_quota": 18,
                "annual_leave_used": 12,
                "sick_leave_quota": 12,
                "sick_leave_used": 2,
                "casual_leave_quota": 6,
                "casual_leave_used": 4,
                "salary_grade": "E-A",
                "notice_period_days": 60,
                "probation_status": "Confirmed",
                "wfh_eligible": 0,
                "travel_eligible": 1,
                "performance_rating": "Exceeds Expectations",
            },
            {
                "employee_id": "EMP005",
                "name": "Eshan Kapoor",
                "password": "eshan123",
                "email": "eshan.kapoor@tatapowersl.com",
                "department": "Finance",
                "designation": "Junior Analyst - Finance",
                "grade": "L2",
                "join_date": "2024-01-15",
                "location": "Mumbai",
                "manager_name": "Bhavna Mehta",
                "annual_leave_quota": 15,
                "annual_leave_used": 3,
                "sick_leave_quota": 12,
                "sick_leave_used": 1,
                "casual_leave_quota": 6,
                "casual_leave_used": 2,
                "salary_grade": "A-A",
                "notice_period_days": 30,
                "probation_status": "Confirmed",
                "wfh_eligible": 0,
                "travel_eligible": 0,
                "performance_rating": "Meets Expectations",
            },
        ]

        for emp in employees:
            cur.execute("""
                INSERT INTO employees (
                    employee_id, name, password_hash, email, department,
                    designation, grade, join_date, location, manager_name,
                    annual_leave_quota, annual_leave_used,
                    sick_leave_quota, sick_leave_used,
                    casual_leave_quota, casual_leave_used,
                    salary_grade, notice_period_days,
                    probation_status, wfh_eligible, travel_eligible,
                    performance_rating, current_project, reimbursement_eligibility
                ) VALUES (
                    :employee_id, :name, :password_hash, :email, :department,
                    :designation, :grade, :join_date, :location, :manager_name,
                    :annual_leave_quota, :annual_leave_used,
                    :sick_leave_quota, :sick_leave_used,
                    :casual_leave_quota, :casual_leave_used,
                    :salary_grade, :notice_period_days,
                    :probation_status, :wfh_eligible, :travel_eligible,
                    :performance_rating, :current_project, :reimbursement_eligibility
                )
            """, {
                **emp,
                "password_hash": hash_password(emp["password"]),
                "current_project": PERSONALIZATION.get(emp["employee_id"], {}).get("current_project"),
                "reimbursement_eligibility": PERSONALIZATION.get(emp["employee_id"], {}).get("reimbursement_eligibility"),
            })

        conn.commit()
        print("Database seeded with 5 employees.")

    # Fill project/reimbursement for any rows still missing them (covers both
    # a fresh seed and a pre-existing DB migrated above).
    _backfill_personalization(cur)
    conn.commit()

    conn.close()


def seed_extra_employees():
    """Idempotently add employee records under the ``E-xxxxx`` id scheme used
    by the agentic Layers 2-5 (sessions like ``{"employee_id": "E-00042"}``),
    so the whole product -- legacy chatbot *and* the layered pipeline -- reads
    HR data from one real database instead of two disconnected identity
    spaces. Safe to call on every startup: existing rows are left untouched.
    """
    conn = get_connection()
    cur = conn.cursor()
    # Ensure the schema is current even when this runs before init_db has
    # migrated an old DB (e.g. a caller that only imports this helper).
    _ensure_personalization_columns(cur)
    conn.commit()

    extra = [
        {
            "employee_id": "E-00042", "name": "Surya Satvik", "password": "surya123",
            "email": "surya.satvik@tatapowersl.com", "department": "AI & Automation",
            "designation": "Software Engineer", "grade": "M3",
            "join_date": "2023-07-10", "location": "Bengaluru",
            "manager_name": "Priya Krishnan",
            "annual_leave_quota": 21, "annual_leave_used": 9,
            "sick_leave_quota": 12, "sick_leave_used": 2,
            "casual_leave_quota": 6, "casual_leave_used": 1,
            "salary_grade": "M-C", "notice_period_days": 60,
            "probation_status": "Confirmed", "wfh_eligible": 1, "travel_eligible": 0,
            "performance_rating": "Exceeds Expectations",
        },
        {
            "employee_id": "E-00921", "name": "Priya Krishnan", "password": "priya123",
            "email": "priya.krishnan@tatapowersl.com", "department": "AI & Automation",
            "designation": "Engineering Manager", "grade": "M5",
            "join_date": "2016-11-03", "location": "Bengaluru",
            "manager_name": "Arjun Sharma",
            "annual_leave_quota": 24, "annual_leave_used": 6,
            "sick_leave_quota": 12, "sick_leave_used": 0,
            "casual_leave_quota": 8, "casual_leave_used": 2,
            "salary_grade": "M-A", "notice_period_days": 90,
            "probation_status": "Confirmed", "wfh_eligible": 1, "travel_eligible": 1,
            "performance_rating": "Exceptional",
        },
        {
            "employee_id": "E-01010", "name": "Farah Ahmed", "password": "farah123",
            "email": "farah.ahmed@tatapowersl.com", "department": "Data Platform",
            "designation": "Data Engineer", "grade": "M2",
            "join_date": "2022-01-17", "location": "Hyderabad",
            "manager_name": "Priya Krishnan",
            "annual_leave_quota": 18, "annual_leave_used": 4,
            "sick_leave_quota": 12, "sick_leave_used": 1,
            "casual_leave_quota": 6, "casual_leave_used": 0,
            "salary_grade": "M-D", "notice_period_days": 60,
            "probation_status": "Confirmed", "wfh_eligible": 1, "travel_eligible": 0,
            "performance_rating": "Meets Expectations",
        },
        {
            "employee_id": "E-01187", "name": "Ravi Iyer", "password": "ravi123",
            "email": "ravi.iyer@tatapowersl.com", "department": "Solar Engineering",
            "designation": "Field Engineer", "grade": "L6",
            "join_date": "2019-09-09", "location": "Pune",
            "manager_name": "Chirag Desai",
            "annual_leave_quota": 18, "annual_leave_used": 11,
            "sick_leave_quota": 12, "sick_leave_used": 5,
            "casual_leave_quota": 6, "casual_leave_used": 3,
            "salary_grade": "M-B", "notice_period_days": 60,
            "probation_status": "Confirmed", "wfh_eligible": 0, "travel_eligible": 1,
            "performance_rating": "Meets Expectations",
        },
        {
            "employee_id": "E-01330", "name": "Meera Iyengar", "password": "meera123",
            "email": "meera.iyengar@tatapowersl.com", "department": "Finance",
            "designation": "Finance Manager", "grade": "M4",
            "join_date": "2017-03-22", "location": "Mumbai",
            "manager_name": "Arjun Sharma",
            "annual_leave_quota": 21, "annual_leave_used": 7,
            "sick_leave_quota": 12, "sick_leave_used": 2,
            "casual_leave_quota": 6, "casual_leave_used": 1,
            "salary_grade": "M-B", "notice_period_days": 60,
            "probation_status": "Confirmed", "wfh_eligible": 1, "travel_eligible": 0,
            "performance_rating": "Exceeds Expectations",
        },
        {
            "employee_id": "E-01455", "name": "Kabir Malhotra", "password": "kabir123",
            "email": "kabir.malhotra@tatapowersl.com", "department": "Solar Engineering",
            "designation": "Senior Engineer - Storage", "grade": "M2",
            "join_date": "2020-05-18", "location": "Pune",
            "manager_name": "Chirag Desai",
            "annual_leave_quota": 18, "annual_leave_used": 6,
            "sick_leave_quota": 12, "sick_leave_used": 2,
            "casual_leave_quota": 6, "casual_leave_used": 2,
            "salary_grade": "M-C", "notice_period_days": 60,
            "probation_status": "Confirmed", "wfh_eligible": 0, "travel_eligible": 1,
            "performance_rating": "Exceeds Expectations",
        },
        {
            "employee_id": "E-01562", "name": "Ananya Rao", "password": "ananya123",
            "email": "ananya.rao@tatapowersl.com", "department": "AI & Automation",
            "designation": "Frontend Engineer", "grade": "M2",
            "join_date": "2023-02-06", "location": "Bengaluru",
            "manager_name": "Priya Krishnan",
            "annual_leave_quota": 18, "annual_leave_used": 3,
            "sick_leave_quota": 12, "sick_leave_used": 1,
            "casual_leave_quota": 6, "casual_leave_used": 0,
            "salary_grade": "M-D", "notice_period_days": 60,
            "probation_status": "Confirmed", "wfh_eligible": 1, "travel_eligible": 0,
            "performance_rating": "Meets Expectations",
        },
        {
            "employee_id": "E-01699", "name": "Vikram Sethi", "password": "vikram123",
            "email": "vikram.sethi@tatapowersl.com", "department": "Legal & Compliance",
            "designation": "Procurement Specialist", "grade": "M3",
            "join_date": "2018-08-27", "location": "Mumbai",
            "manager_name": "Meera Iyengar",
            "annual_leave_quota": 21, "annual_leave_used": 8,
            "sick_leave_quota": 12, "sick_leave_used": 3,
            "casual_leave_quota": 6, "casual_leave_used": 2,
            "salary_grade": "M-C", "notice_period_days": 60,
            "probation_status": "Confirmed", "wfh_eligible": 1, "travel_eligible": 1,
            "performance_rating": "Meets Expectations",
        },
    ]

    inserted = 0
    for emp in extra:
        cur.execute("SELECT 1 FROM employees WHERE employee_id = ?", (emp["employee_id"],))
        if cur.fetchone():
            continue
        cur.execute("""
            INSERT INTO employees (
                employee_id, name, password_hash, email, department,
                designation, grade, join_date, location, manager_name,
                annual_leave_quota, annual_leave_used,
                sick_leave_quota, sick_leave_used,
                casual_leave_quota, casual_leave_used,
                salary_grade, notice_period_days,
                probation_status, wfh_eligible, travel_eligible,
                performance_rating, current_project, reimbursement_eligibility
            ) VALUES (
                :employee_id, :name, :password_hash, :email, :department,
                :designation, :grade, :join_date, :location, :manager_name,
                :annual_leave_quota, :annual_leave_used,
                :sick_leave_quota, :sick_leave_used,
                :casual_leave_quota, :casual_leave_used,
                :salary_grade, :notice_period_days,
                :probation_status, :wfh_eligible, :travel_eligible,
                :performance_rating, :current_project, :reimbursement_eligibility
            )
        """, {
            **emp,
            "password_hash": hash_password(emp["password"]),
            "current_project": PERSONALIZATION.get(emp["employee_id"], {}).get("current_project"),
            "reimbursement_eligibility": PERSONALIZATION.get(emp["employee_id"], {}).get("reimbursement_eligibility"),
        })
        inserted += 1

    _backfill_personalization(cur)
    conn.commit()
    conn.close()
    return inserted


def authenticate(name: str, password: str):
    """Return employee dict on success, None on failure. Matches by name (case-insensitive)."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT * FROM employees WHERE LOWER(name) = LOWER(?)",
        (name.strip(),)
    )
    row = cur.fetchone()
    conn.close()
    if row is None:
        return None
    emp = dict(zip(_employee_columns(), row))
    if emp["password_hash"] == hash_password(password):
        return emp
    return None


def get_employee_by_id(employee_id: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM employees WHERE employee_id = ?", (employee_id,))
    row = cur.fetchone()
    conn.close()
    if row:
        return dict(zip(_employee_columns(), row))
    return None


def _employee_columns():
    return [
        "id", "employee_id", "name", "password_hash", "email",
        "department", "designation", "grade", "join_date", "location",
        "manager_name", "annual_leave_quota", "annual_leave_used",
        "sick_leave_quota", "sick_leave_used", "casual_leave_quota",
        "casual_leave_used", "salary_grade", "notice_period_days",
        "probation_status", "wfh_eligible", "travel_eligible",
        "performance_rating", "current_project", "reimbursement_eligibility",
    ]


# Personalization data (project + reimbursement eligibility) keyed by
# employee_id. Kept in one place so the fresh-DB seed, the extra-members seed,
# and the migration/back-fill for an already-populated employees.db all stay
# in sync. Reimbursement text is grade/role appropriate and human-readable so
# the assistant can answer "what reimbursements can I opt for?" directly.
PERSONALIZATION = {
    "EMP001": {
        "current_project": "FY26 Corporate Strategy & Board Reporting",
        "reimbursement_eligibility": (
            "Executive travel (business class), full mobile & internet, club "
            "membership, annual health check-up, and driver/fuel allowance."
        ),
    },
    "EMP002": {
        "current_project": "HRMS Modernization & Annual Appraisal Cycle",
        "reimbursement_eligibility": (
            "Domestic travel & per diem, mobile & internet (up to Rs. 2,000/mo), "
            "learning & certification courses, and annual health check-up."
        ),
    },
    "EMP003": {
        "current_project": "50 MW Rajasthan Solar Park — EPC delivery",
        "reimbursement_eligibility": (
            "Site travel & per diem, mobile & internet (up to Rs. 1,500/mo), "
            "safety gear, and technical training/certifications."
        ),
    },
    "EMP004": {
        "current_project": "Rooftop Solar Inverter Efficiency Redesign",
        "reimbursement_eligibility": (
            "Project travel, mobile & internet (up to Rs. 1,200/mo), and "
            "technical training/certifications."
        ),
    },
    "EMP005": {
        "current_project": "Quarterly Financial Close & Vendor Reconciliation",
        "reimbursement_eligibility": (
            "Local conveyance and mobile reimbursement (up to Rs. 800/mo). "
            "Travel per diem is not applicable at this grade."
        ),
    },
    "E-00042": {
        "current_project": "Enhanced RAG HR Assistant — retrieval & security layers",
        "reimbursement_eligibility": (
            "Internet & mobile (up to Rs. 1,500/mo), home-office setup, and "
            "learning/cloud-certification courses (AWS, Azure)."
        ),
    },
    "E-00921": {
        "current_project": "AI Platform Roadmap & Team Delivery",
        "reimbursement_eligibility": (
            "Domestic travel & per diem, full mobile & internet, learning & "
            "conference budget, and annual health check-up."
        ),
    },
    "E-01010": {
        "current_project": "Central Data Lakehouse & Pipeline Migration",
        "reimbursement_eligibility": (
            "Mobile & internet (up to Rs. 1,500/mo), home-office setup, and "
            "data-engineering certifications."
        ),
    },
    "E-01187": {
        "current_project": "Pune Substation Commissioning — field operations",
        "reimbursement_eligibility": (
            "Site travel & per diem, mobile (up to Rs. 1,200/mo), safety gear, "
            "and field allowance."
        ),
    },
    "E-01330": {
        "current_project": "FY26 Budgeting & Capex Planning",
        "reimbursement_eligibility": (
            "Domestic travel & per diem, mobile & internet (up to Rs. 1,800/mo), "
            "and professional (CA/CPA) membership."
        ),
    },
    # New members added below.
    "E-01455": {
        "current_project": "Battery Storage Pilot — BESS integration",
        "reimbursement_eligibility": (
            "Site travel & per diem, mobile & internet (up to Rs. 1,500/mo), "
            "safety gear, and technical certifications."
        ),
    },
    "E-01562": {
        "current_project": "Customer Self-Service Portal Revamp",
        "reimbursement_eligibility": (
            "Mobile & internet (up to Rs. 1,200/mo), home-office setup, and "
            "UX/frontend training."
        ),
    },
    "E-01699": {
        "current_project": "Vendor Contracts & Procurement Compliance",
        "reimbursement_eligibility": (
            "Local conveyance, mobile (up to Rs. 1,000/mo), and legal/compliance "
            "training."
        ),
    },
}


def _ensure_personalization_columns(cur):
    """Add the personalization columns to an already-populated employees.db
    (CREATE TABLE IF NOT EXISTS won't add columns to an existing table)."""
    cur.execute("PRAGMA table_info(employees)")
    existing = {row[1] for row in cur.fetchall()}
    if "current_project" not in existing:
        cur.execute("ALTER TABLE employees ADD COLUMN current_project TEXT")
    if "reimbursement_eligibility" not in existing:
        cur.execute("ALTER TABLE employees ADD COLUMN reimbursement_eligibility TEXT")


def _backfill_personalization(cur):
    """Populate project/reimbursement for known employees whose rows predate
    the new columns (idempotent: only fills rows that are still NULL)."""
    for eid, data in PERSONALIZATION.items():
        cur.execute(
            "UPDATE employees SET current_project = ?, reimbursement_eligibility = ? "
            "WHERE employee_id = ? AND (current_project IS NULL "
            "OR reimbursement_eligibility IS NULL)",
            (data["current_project"], data["reimbursement_eligibility"], eid),
        )


def format_employee_context(emp: dict) -> str:
    """Return a natural-language summary of the employee for the LLM prompt."""
    annual_left = emp["annual_leave_quota"] - emp["annual_leave_used"]
    sick_left = emp["sick_leave_quota"] - emp["sick_leave_used"]
    casual_left = emp["casual_leave_quota"] - emp["casual_leave_used"]

    wfh = "eligible" if emp["wfh_eligible"] else "not eligible"
    travel = "eligible" if emp["travel_eligible"] else "not eligible"

    return f"""
EMPLOYEE PROFILE:
- Name: {emp['name']}
- Employee ID: {emp['employee_id']}
- Designation: {emp['designation']}
- Grade: {emp['grade']}
- Department: {emp['department']}
- Location: {emp['location']}
- Reporting Manager: {emp['manager_name']}
- Date of Joining: {emp['join_date']}
- Salary Grade: {emp['salary_grade']}
- Notice Period: {emp['notice_period_days']} days
- Probation Status: {emp['probation_status']}
- WFH Eligibility: {wfh}
- Business Travel Eligibility: {travel}
- Performance Rating: {emp['performance_rating']}
- Current Project: {emp.get('current_project') or 'Not currently assigned'}
- Reimbursement Eligibility: {emp.get('reimbursement_eligibility') or 'Standard company policy applies'}

LEAVE BALANCE (as of today):
- Annual Leave: {annual_left} days remaining (used {emp['annual_leave_used']} of {emp['annual_leave_quota']})
- Sick Leave: {sick_left} days remaining (used {emp['sick_leave_used']} of {emp['sick_leave_quota']})
- Casual Leave: {casual_left} days remaining (used {emp['casual_leave_used']} of {emp['casual_leave_quota']})
""".strip()


if __name__ == "__main__":
    init_db()
    seed_extra_employees()
    print("Database initialized successfully.")
