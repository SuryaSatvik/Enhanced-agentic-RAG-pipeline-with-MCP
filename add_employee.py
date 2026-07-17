import sqlite3
import hashlib
from tabulate import tabulate

DB_FILE = "employees.db"

# ── helpers ───────────────────────────────────────────────────────────────────

def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()

def prompt(label, default=None, required=True):
    """Prompt with an optional default value shown in brackets."""
    suffix = f" [{default}]" if default is not None else ""
    while True:
        val = input(f"  {label}{suffix}: ").strip()
        if val == "" and default is not None:
            return default
        if val == "" and required:
            print(f"    ⚠  {label} is required.")
            continue
        return val if val != "" else default

def prompt_int(label, default):
    while True:
        raw = input(f"  {label} [{default}]: ").strip()
        if raw == "":
            return default
        try:
            return int(raw)
        except ValueError:
            print("    ⚠  Please enter a whole number.")

def prompt_bool(label, default=False):
    default_str = "y" if default else "n"
    while True:
        raw = input(f"  {label} (y/n) [{default_str}]: ").strip().lower()
        if raw == "":
            return int(default)
        if raw in ("y", "yes", "1"):
            return 1
        if raw in ("n", "no", "0"):
            return 0
        print("    ⚠  Enter y or n.")

def show_table(db_file, table_name):
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    cursor.execute(f"SELECT * FROM {table_name}")
    rows = cursor.fetchall()
    headers = [d[0] for d in cursor.description]
    conn.close()
    print(tabulate(rows, headers=headers, tablefmt="grid"))

# ── main input flow ───────────────────────────────────────────────────────────

print("=" * 60)
print("        ADD NEW EMPLOYEE — HR Database")
print("=" * 60)

print("\n── Identity ──────────────────────────────────────────────")
employee_id   = prompt("Employee ID (e.g. EMP006)")
name          = prompt("Full Name")
password      = prompt("Password (will be hashed)")
email         = prompt("Email")

print("\n── Role & Organisation ───────────────────────────────────")
department    = prompt("Department")
designation   = prompt("Designation / Job Title")
grade         = prompt("Grade (e.g. L3, L5, L7)")
salary_grade  = prompt("Salary Grade (e.g. A-A, M-B, EX-A)")
manager_name  = prompt("Reporting Manager Name", default="N/A")

print("\n── Location & Dates ──────────────────────────────────────")
join_date     = prompt("Date of Joining (YYYY-MM-DD)")
location      = prompt("Work Location")

print("\n── Leave Quotas (press Enter to use company defaults) ────")
annual_quota  = prompt_int("Annual Leave Quota (days/year)",  18)
annual_used   = prompt_int("Annual Leave Already Used",        0)
sick_quota    = prompt_int("Sick Leave Quota (days/year)",    12)
sick_used     = prompt_int("Sick Leave Already Used",          0)
casual_quota  = prompt_int("Casual Leave Quota (days/year)",   6)
casual_used   = prompt_int("Casual Leave Already Used",        0)

print("\n── HR Details ────────────────────────────────────────────")
notice_period    = prompt_int("Notice Period (days)", 60)
probation_status = prompt("Probation Status", default="Confirmed")
wfh_eligible     = prompt_bool("WFH Eligible?", default=False)
travel_eligible  = prompt_bool("Travel Eligible?", default=False)
performance      = prompt("Performance Rating", default="Meets Expectations")

# ── confirmation ──────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("Review the details before saving:")
print("=" * 60)
preview = [
    ["Employee ID",       employee_id],
    ["Name",              name],
    ["Email",             email],
    ["Department",        department],
    ["Designation",       designation],
    ["Grade",             grade],
    ["Salary Grade",      salary_grade],
    ["Manager",           manager_name],
    ["Join Date",         join_date],
    ["Location",          location],
    ["Annual Leave",      f"{annual_quota} quota / {annual_used} used"],
    ["Sick Leave",        f"{sick_quota} quota / {sick_used} used"],
    ["Casual Leave",      f"{casual_quota} quota / {casual_used} used"],
    ["Notice Period",     f"{notice_period} days"],
    ["Probation Status",  probation_status],
    ["WFH Eligible",      "Yes" if wfh_eligible else "No"],
    ["Travel Eligible",   "Yes" if travel_eligible else "No"],
    ["Performance",       performance],
]
print(tabulate(preview, headers=["Field", "Value"], tablefmt="rounded_outline"))

confirm = input("\nSave this employee? (y/n): ").strip().lower()

# ── insert ────────────────────────────────────────────────────────────────────

if confirm in ("y", "yes"):
    try:
        conn = sqlite3.connect(DB_FILE)
        conn.execute("PRAGMA journal_mode=MEMORY")
        conn.execute("PRAGMA synchronous=OFF")
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO employees (
                employee_id, name, password_hash, email,
                department, designation, grade, join_date, location, manager_name,
                annual_leave_quota, annual_leave_used,
                sick_leave_quota,   sick_leave_used,
                casual_leave_quota, casual_leave_used,
                salary_grade, notice_period_days,
                probation_status, wfh_eligible, travel_eligible, performance_rating
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            employee_id, name, hash_password(password), email,
            department, designation, grade, join_date, location, manager_name,
            annual_quota, annual_used,
            sick_quota,   sick_used,
            casual_quota, casual_used,
            salary_grade, notice_period,
            probation_status, wfh_eligible, travel_eligible, performance
        ))
        conn.commit()
        conn.close()
        print(f"\n✅  '{name}' added successfully!\n")
    except sqlite3.IntegrityError:
        print(f"\n❌  Employee ID '{employee_id}' already exists. Choose a unique ID.")
    except sqlite3.Error as e:
        print(f"\n❌  Database error: {e}")
else:
    print("\n⚠  Cancelled — no changes saved.")

# ── show updated table ────────────────────────────────────────────────────────

print("\nCurrent employees table:")
show_table(DB_FILE, "employees")
