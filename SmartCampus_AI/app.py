import os
import pickle
import re
import math
import secrets
import sqlite3
from datetime import date, timedelta
from functools import wraps

import pandas as pd
from flask import Flask, current_app, flash, g, has_app_context, jsonify, redirect, render_template, request, session, url_for
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "smartcampus.db")
MODEL_PATH = os.path.join(BASE_DIR, "ml", "model.pkl")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
FEATURE_DESTINATIONS = {
    "records": {"admin": "admin_students", "student": "student_profile"},
    "attendance": {"admin": "admin_attendance", "student": "student_attendance"},
    "academics": {"admin": "admin_marks", "student": "student_marks"},
    "updates": {"admin": "admin_notices", "student": "student_notices"},
    "progress": {"admin": "admin_analytics", "student": "student_dashboard"},
    "ai": {"admin": "admin_predictions", "student": "student_prediction"},
    "admin": {"admin": "admin_dashboard", "student": "student_dashboard"},
}

app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.environ.get("SMARTCAMPUS_SECRET_KEY") or os.urandom(32),
    DB_PATH=DB_PATH,
    MODEL_PATH=MODEL_PATH,
    UPLOAD_FOLDER=UPLOAD_FOLDER,
    MAX_CONTENT_LENGTH=16 * 1024 * 1024,
    JSON_SORT_KEYS=False,
    PERMANENT_SESSION_LIFETIME=timedelta(days=14),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("SMARTCAMPUS_HTTPS") == "1",
)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def get_db():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.execute("PRAGMA busy_timeout = 30000")
    conn.row_factory = sqlite3.Row
    if has_app_context():
        g.setdefault("sqlite_connections", []).append(conn)
    return conn


def is_werkzeug_password_hash(value):
    if not isinstance(value, str) or value.count("$") < 2:
        return False
    algorithm = value.split("$", 1)[0]
    return algorithm.startswith("scrypt:") or algorithm.startswith("pbkdf2:")


@app.teardown_appcontext
def close_db_connections(error=None):
    for conn in g.pop("sqlite_connections", []):
        try:
            conn.close()
        except sqlite3.Error:
            current_app.logger.exception("Failed to close SQLite connection")


def login_required(view_func=None, *, role=None):
    if view_func is None:
        return lambda protected_view: login_required(protected_view, role=role)

    @wraps(view_func)
    def wrapper(*args, **kwargs):
        user_id = session.get("user_id")
        if user_id is None:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login"))

        conn = get_db()
        try:
            user = conn.execute("SELECT id, username, role FROM users WHERE id = ?", (user_id,)).fetchone()
        except sqlite3.Error:
            current_app.logger.exception("Unable to validate the current session")
            session.clear()
            flash("We could not validate your session. Please log in again.", "danger")
            return redirect(url_for("login"))
        finally:
            conn.close()

        if not user or user["role"] not in {"admin", "student"}:
            session.clear()
            flash("Your session has expired. Please log in again.", "warning")
            return redirect(url_for("login"))

        session["username"] = user["username"]
        session["role"] = user["role"]
        if role and user["role"] != role:
            flash("You do not have permission to open that page.", "danger")
            destination = "admin_dashboard" if user["role"] == "admin" else "student_dashboard"
            return redirect(url_for(destination))
        return view_func(*args, **kwargs)

    return wrapper


def admin_required(view_func):
    return login_required(view_func, role="admin")


def student_required(view_func):
    return login_required(view_func, role="student")


def build_demo_data():
    return [
        {
            "name": "Rahul Patil",
            "email": "rahul@example.com",
            "mobile": "9876543210",
            "department": "Computer Science",
            "year": "TYBSc",
            "division": "A",
            "dob": "2002-05-12",
            "address": "Nashik, Maharashtra",
            "gender": "Male",
            "admission_year": 2022,
            "attendance": 82,
            "internal_marks": 75,
            "assignment_completion": 80,
            "previous_marks": 72,
            "practical_marks": 79,
            "study_hours": 4,
            "risk": "Low Risk",
        },
        {
            "name": "Priya Sharma",
            "email": "priya@example.com",
            "mobile": "9876543211",
            "department": "Computer Science",
            "year": "TYBSc",
            "division": "A",
            "dob": "2003-01-20",
            "address": "Pune, Maharashtra",
            "gender": "Female",
            "admission_year": 2022,
            "attendance": 88,
            "internal_marks": 85,
            "assignment_completion": 95,
            "previous_marks": 82,
            "practical_marks": 90,
            "study_hours": 5,
            "risk": "Low Risk",
        },
        {
            "name": "Amit Jadhav",
            "email": "amit@example.com",
            "mobile": "9876543212",
            "department": "Information Technology",
            "year": "TYBSc",
            "division": "B",
            "dob": "2001-09-08",
            "address": "Aurangabad, Maharashtra",
            "gender": "Male",
            "admission_year": 2021,
            "attendance": 68,
            "internal_marks": 62,
            "assignment_completion": 70,
            "previous_marks": 61,
            "practical_marks": 66,
            "study_hours": 3,
            "risk": "Medium Risk",
        },
        {
            "name": "Sneha More",
            "email": "sneha@example.com",
            "mobile": "9876543213",
            "department": "BCA",
            "year": "TYBCA",
            "division": "A",
            "dob": "2002-11-15",
            "address": "Mumbai, Maharashtra",
            "gender": "Female",
            "admission_year": 2022,
            "attendance": 58,
            "internal_marks": 48,
            "assignment_completion": 52,
            "previous_marks": 49,
            "practical_marks": 50,
            "study_hours": 2,
            "risk": "High Risk",
        },
        {
            "name": "Akash Chavan",
            "email": "akash@example.com",
            "mobile": "9876543214",
            "department": "Computer Science",
            "year": "TYBSc",
            "division": "B",
            "dob": "2001-03-05",
            "address": "Kolhapur, Maharashtra",
            "gender": "Male",
            "admission_year": 2021,
            "attendance": 92,
            "internal_marks": 88,
            "assignment_completion": 98,
            "previous_marks": 86,
            "practical_marks": 91,
            "study_hours": 6,
            "risk": "Low Risk",
        },
    ]


def sync_student_progress(conn, student_id, reset_empty=False):
    attendance = conn.execute(
        "SELECT SUM(present) AS present, SUM(total_lectures) AS total FROM attendance WHERE student_id = ?",
        (student_id,),
    ).fetchone()
    attendance_percent = (
        round(attendance["present"] * 100 / attendance["total"], 2)
        if attendance["total"]
        else (0 if reset_empty else None)
    )

    marks = conn.execute(
        """
         SELECT COUNT(*) AS record_count,
             AVG(internal_marks) AS internal_marks,
               AVG(practical_marks) AS practical_marks,
               AVG(exam_marks) AS previous_marks
        FROM marks
        WHERE student_id = ?
        """,
        (student_id,),
    ).fetchone()

    assignment_counts = conn.execute(
        """
         SELECT (
                 SELECT COUNT(*)
                 FROM assignments a
                 INNER JOIN students st ON st.id = ?
                 WHERE (a.course IS NULL OR a.course = '' OR a.course = st.course)
                AND (a.year IS NULL OR a.year = '' OR a.year = st.year)
                AND (a.division IS NULL OR a.division = '' OR a.division = st.division)
             ) AS total,
             COUNT(DISTINCT CASE WHEN status IN ('Submitted', 'Completed', 'Late') THEN assignment_id END) AS submitted
        FROM assignment_submissions
        WHERE student_id = ?
        """,
         (student_id, student_id),
    ).fetchone()
    assignment_completion = (
        round(assignment_counts["submitted"] * 100 / assignment_counts["total"], 2)
        if assignment_counts["total"]
        else (0 if reset_empty else None)
    )
    internal_marks = marks["internal_marks"] if marks["record_count"] else (0 if reset_empty else None)
    practical_marks = marks["practical_marks"] if marks["record_count"] else (0 if reset_empty else None)
    previous_marks = marks["previous_marks"] if marks["record_count"] else (0 if reset_empty else None)

    conn.execute(
        """
        UPDATE students
        SET attendance = COALESCE(?, attendance),
            internal_marks = COALESCE(?, internal_marks),
            practical_marks = COALESCE(?, practical_marks),
            previous_marks = COALESCE(?, previous_marks),
            assignment_completion = COALESCE(?, assignment_completion)
        WHERE id = ?
        """,
        (
            attendance_percent,
            internal_marks,
            practical_marks,
            previous_marks,
            assignment_completion,
            student_id,
        ),
    )


def _initialize_db(conn):

    def ensure_column(table_name, column_name, column_sql):
        columns = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
        existing = {col[1] for col in columns}
        if column_name not in existing:
            conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_sql}")

    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS departments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL
        );

        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            username TEXT NOT NULL UNIQUE,
            email TEXT NOT NULL UNIQUE,
            password TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('admin','student')),
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS teachers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            department_id INTEGER,
            mobile TEXT,
            FOREIGN KEY (department_id) REFERENCES departments(id)
        );

        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            mobile TEXT,
            department_id INTEGER,
            year TEXT,
            division TEXT,
            dob TEXT,
            address TEXT,
            gender TEXT,
            admission_year INTEGER,
            attendance REAL DEFAULT 0,
            internal_marks REAL DEFAULT 0,
            assignment_completion REAL DEFAULT 0,
            previous_marks REAL DEFAULT 0,
            practical_marks REAL DEFAULT 0,
            study_hours REAL DEFAULT 0,
            profile_photo TEXT DEFAULT 'default-avatar.png',
            FOREIGN KEY (user_id) REFERENCES users(id),
            FOREIGN KEY (department_id) REFERENCES departments(id)
        );

        CREATE TABLE IF NOT EXISTS subjects (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            department_id INTEGER,
            FOREIGN KEY (department_id) REFERENCES departments(id)
        );

        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL,
            subject_id INTEGER NOT NULL,
            date TEXT NOT NULL,
            total_lectures INTEGER DEFAULT 0,
            present INTEGER DEFAULT 0,
            teacher_id INTEGER,
            FOREIGN KEY (student_id) REFERENCES students(id),
            FOREIGN KEY (subject_id) REFERENCES subjects(id),
            FOREIGN KEY (teacher_id) REFERENCES teachers(id)
        );

        CREATE TABLE IF NOT EXISTS marks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL,
            subject_id INTEGER NOT NULL,
            internal_marks REAL DEFAULT 0,
            practical_marks REAL DEFAULT 0,
            assignment_marks REAL DEFAULT 0,
            exam_marks REAL DEFAULT 0,
            total_marks REAL DEFAULT 0,
            percentage REAL DEFAULT 0,
            grade TEXT,
            FOREIGN KEY (student_id) REFERENCES students(id),
            FOREIGN KEY (subject_id) REFERENCES subjects(id)
        );

        CREATE TABLE IF NOT EXISTS assignments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            subject_id INTEGER NOT NULL,
            description TEXT,
            due_date TEXT,
            file_name TEXT,
            created_by INTEGER,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (subject_id) REFERENCES subjects(id),
            FOREIGN KEY (created_by) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS assignment_submissions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            assignment_id INTEGER NOT NULL,
            student_id INTEGER NOT NULL,
            file_name TEXT,
            submitted_at TEXT DEFAULT CURRENT_TIMESTAMP,
            status TEXT DEFAULT 'Pending',
            FOREIGN KEY (assignment_id) REFERENCES assignments(id),
            FOREIGN KEY (student_id) REFERENCES students(id)
        );

        CREATE TABLE IF NOT EXISTS timetable (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            day TEXT NOT NULL,
            subject_id INTEGER NOT NULL,
            teacher_id INTEGER NOT NULL,
            room TEXT,
            start_time TEXT,
            end_time TEXT,
            FOREIGN KEY (subject_id) REFERENCES subjects(id),
            FOREIGN KEY (teacher_id) REFERENCES teachers(id)
        );

        CREATE TABLE IF NOT EXISTS notices (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            message TEXT NOT NULL,
            notice_type TEXT DEFAULT 'General',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            event_date TEXT,
            event_time TEXT,
            venue TEXT,
            description TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL,
            predicted_score REAL,
            risk_level TEXT,
            recommendation TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (student_id) REFERENCES students(id)
        );

        CREATE TABLE IF NOT EXISTS recommendations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL,
            message TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (student_id) REFERENCES students(id)
        );
        """
    )

    legacy_student_columns = {column[1] for column in conn.execute("PRAGMA table_info(students)").fetchall()}
    legacy_attendance_columns = {column[1] for column in conn.execute("PRAGMA table_info(attendance)").fetchall()}
    legacy_marks_columns = {column[1] for column in conn.execute("PRAGMA table_info(marks)").fetchall()}
    user_columns = {column[1] for column in conn.execute("PRAGMA table_info(users)").fetchall()}
    if not {"id", "full_name", "username", "email", "password", "role", "created_at"}.issubset(user_columns):
        legacy_users = conn.execute("SELECT * FROM users").fetchall()
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute("DROP TABLE IF EXISTS users_migrated")
            conn.execute(
                """
                CREATE TABLE users_migrated (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    full_name TEXT NOT NULL,
                    username TEXT NOT NULL UNIQUE,
                    email TEXT NOT NULL UNIQUE,
                    password TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('admin','student')),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            migrated_users = []
            used_usernames = set()
            used_emails = set()
            for user in legacy_users:
                user_id = user["id"] if "id" in user.keys() else user["user_id"]
                username = (user["username"] if "username" in user.keys() else None) or f"user{user_id}"
                while username.lower() in used_usernames:
                    username = f"{username}_{user_id}"
                used_usernames.add(username.lower())

                email = (user["email"] if "email" in user.keys() else None) or f"{username}@smartcampus.local"
                email = email.strip().lower()
                if email in used_emails:
                    email = f"{username}.{user_id}@smartcampus.local"
                used_emails.add(email)

                candidates = [
                    user[column]
                    for column in ("password_hash", "password")
                    if column in user.keys() and user[column]
                ]
                stored_hash = next((value for value in candidates if is_werkzeug_password_hash(value)), None)
                if stored_hash:
                    password_value = stored_hash
                else:
                    legacy_password = candidates[0] if candidates else os.urandom(32).hex()
                    password_value = generate_password_hash(str(legacy_password))

                role = user["role"] if "role" in user.keys() and user["role"] in ("admin", "student") else "student"
                full_name = (
                    (user["full_name"] if "full_name" in user.keys() else None)
                    or (user["name"] if "name" in user.keys() else None)
                    or username
                )
                created_at = user["created_at"] if "created_at" in user.keys() and user["created_at"] else None
                migrated_users.append((user_id, full_name, username, email, password_value, role, created_at))

            conn.executemany(
                "INSERT INTO users_migrated (id, full_name, username, email, password, role, created_at) VALUES (?, ?, ?, ?, ?, ?, COALESCE(?, CURRENT_TIMESTAMP))",
                migrated_users,
            )
            conn.execute("DROP TABLE users")
            conn.execute("ALTER TABLE users_migrated RENAME TO users")
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.execute("PRAGMA foreign_keys = ON")

    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_users_username_nocase ON users(username COLLATE NOCASE)")
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email_nocase ON users(email COLLATE NOCASE)")
    for user in conn.execute("SELECT id, password FROM users").fetchall():
        if not is_werkzeug_password_hash(user["password"]):
            conn.execute(
                "UPDATE users SET password = ? WHERE id = ?",
                (generate_password_hash(user["password"] or os.urandom(32).hex()), user["id"]),
            )

    ensure_column("students", "user_id", "user_id INTEGER")
    ensure_column("students", "mobile", "mobile TEXT")
    ensure_column("students", "department_id", "department_id INTEGER")
    ensure_column("students", "dob", "dob TEXT")
    ensure_column("students", "address", "address TEXT")
    ensure_column("students", "gender", "gender TEXT")
    ensure_column("students", "admission_year", "admission_year INTEGER")
    ensure_column("students", "profile_photo", "profile_photo TEXT DEFAULT 'default-avatar.png'")
    ensure_column("students", "roll_number", "roll_number TEXT")
    ensure_column("students", "course", "course TEXT")
    if "course" not in legacy_student_columns:
        if "department" in legacy_student_columns:
            conn.execute("UPDATE students SET course = department WHERE course IS NULL OR course = ''")
        else:
            conn.execute("UPDATE students SET course = 'General' WHERE course IS NULL OR course = ''")
    ensure_column("students", "attendance", "attendance REAL DEFAULT 0")
    ensure_column("students", "internal_marks", "internal_marks REAL DEFAULT 0")
    ensure_column("students", "assignment_completion", "assignment_completion REAL DEFAULT 0")
    ensure_column("students", "previous_marks", "previous_marks REAL DEFAULT 0")
    ensure_column("students", "practical_marks", "practical_marks REAL DEFAULT 0")
    ensure_column("students", "study_hours", "study_hours REAL DEFAULT 0")

    used_roll_numbers = set()
    for student in conn.execute("SELECT id, roll_number FROM students ORDER BY id").fetchall():
        roll_number = (student["roll_number"] or "").strip()
        if not roll_number or roll_number.casefold() in used_roll_numbers:
            roll_number = f"SC{student['id']:05d}"
            suffix = 2
            while roll_number.casefold() in used_roll_numbers:
                roll_number = f"SC{student['id']:05d}-{suffix}"
                suffix += 1
            conn.execute("UPDATE students SET roll_number = ? WHERE id = ?", (roll_number, student["id"]))
        used_roll_numbers.add(roll_number.casefold())
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_students_roll_number_nocase ON students(roll_number COLLATE NOCASE)")

    ensure_column("attendance", "subject_id", "subject_id INTEGER")
    ensure_column("attendance", "date", "date TEXT")
    ensure_column("attendance", "teacher_id", "teacher_id INTEGER")
    ensure_column("marks", "subject_id", "subject_id INTEGER")
    ensure_column("marks", "internal_marks", "internal_marks REAL DEFAULT 0")
    ensure_column("marks", "practical_marks", "practical_marks REAL DEFAULT 0")
    ensure_column("marks", "assignment_marks", "assignment_marks REAL DEFAULT 0")
    ensure_column("marks", "exam_marks", "exam_marks REAL DEFAULT 0")
    ensure_column("marks", "total_marks", "total_marks REAL DEFAULT 0")
    ensure_column("marks", "percentage", "percentage REAL DEFAULT 0")
    ensure_column("marks", "grade", "grade TEXT")
    ensure_column("assignments", "course", "course TEXT")
    ensure_column("assignments", "year", "year TEXT")
    ensure_column("assignments", "division", "division TEXT")

    admin_user = conn.execute("SELECT * FROM users WHERE username = ?", ("admin",)).fetchone()
    if not admin_user:
        conn.execute(
            "INSERT INTO users (full_name, username, email, password, role) VALUES (?, ?, ?, ?, ?)",
            ("Campus Administrator", "admin", "admin@smartcampus.ai", generate_password_hash("admin123"), "admin"),
        )

    demo_admin = conn.execute("SELECT id FROM users WHERE username = ?", ("demo-admin",)).fetchone()
    if not demo_admin:
        conn.execute(
            "INSERT INTO users (full_name, username, email, password, role) VALUES (?, ?, ?, ?, ?)",
            ("Demo Administrator", "demo-admin", "demo-admin@smartcampus.ai", generate_password_hash("admin123"), "admin"),
        )

    if conn.execute("SELECT COUNT(*) FROM departments").fetchone()[0] == 0:
        departments = ["Computer Science", "Information Technology", "BCA", "Commerce"]
        for name in departments:
            conn.execute("INSERT INTO departments (name) VALUES (?)", (name,))

    if conn.execute("SELECT COUNT(*) FROM teachers").fetchone()[0] == 0:
        dept_map = {name: idx + 1 for idx, name in enumerate(departments)}
        teachers = [
            ("Prof. Asha Kulkarni", "asha@smartcampus.ai", dept_map["Computer Science"], "9876540001"),
            ("Dr. Nitin Shah", "nitin@smartcampus.ai", dept_map["Information Technology"], "9876540002"),
            ("Prof. Meera Joshi", "meera@smartcampus.ai", dept_map["BCA"], "9876540003"),
        ]
        conn.executemany("INSERT INTO teachers (name, email, department_id, mobile) VALUES (?, ?, ?, ?)", teachers)

    if conn.execute("SELECT COUNT(*) FROM subjects").fetchone()[0] == 0:
        subject_rows = [
            ("Data Structures", 1), ("DBMS", 1), ("Web Technology", 1),
            ("Networks", 2), ("OOP", 2), ("AI", 2),
            ("Java", 3), ("Python", 3), ("DBA", 3),
        ]
        conn.executemany("INSERT INTO subjects (name, department_id) VALUES (?, ?)", subject_rows)

    if conn.execute("SELECT COUNT(*) FROM students").fetchone()[0] == 0:
        for index, student in enumerate(build_demo_data(), start=1):
            username = student["email"].split("@")[0]
            user = conn.execute("SELECT * FROM users WHERE email = ?", (student["email"],)).fetchone()
            if not user:
                conn.execute(
                    "INSERT INTO users (full_name, username, email, password, role) VALUES (?, ?, ?, ?, ?)",
                    (student["name"], username, student["email"], generate_password_hash("student123"), "student"),
                )
                user_id = conn.execute("SELECT id FROM users WHERE email = ?", (student["email"],)).fetchone()[0]
            else:
                user_id = user["id"]

            department_id = conn.execute("SELECT id FROM departments WHERE name = ?", (student["department"],)).fetchone()[0]
            available_columns = {column[1] for column in conn.execute("PRAGMA table_info(students)")}
            student_values = {
                "user_id": user_id,
                "name": student["name"],
                "email": student["email"],
                "mobile": student["mobile"],
                "department": student["department"],
                "department_id": department_id,
                "year": student["year"],
                "division": student["division"],
                "dob": student["dob"],
                "address": student["address"],
                "gender": student["gender"],
                "admission_year": student["admission_year"],
                "course": student["department"],
                "attendance": student["attendance"],
                "internal_marks": student["internal_marks"],
                "assignment_completion": student["assignment_completion"],
                "previous_marks": student["previous_marks"],
                "practical_marks": student["practical_marks"],
                "study_hours": student["study_hours"],
            }
            insert_values = [(key, value) for key, value in student_values.items() if key in available_columns]
            columns = ", ".join(key for key, _ in insert_values)
            placeholders = ", ".join("?" for _ in insert_values)
            conn.execute(
                f"INSERT INTO students ({columns}) VALUES ({placeholders})",
                tuple(value for _, value in insert_values),
            )

    for student in conn.execute("SELECT id, name, email, user_id FROM students").fetchall():
        if "department" in legacy_student_columns:
            conn.execute(
                "UPDATE students SET department_id = (SELECT id FROM departments WHERE name = students.department) WHERE id = ? AND department_id IS NULL",
                (student["id"],),
            )
        user = conn.execute("SELECT id FROM users WHERE email = ? COLLATE NOCASE", (student["email"],)).fetchone()
        if user:
            user_id = user["id"]
        else:
            base_username = student["email"].split("@")[0].strip() or f"student{student['id']}"
            username = base_username
            if conn.execute("SELECT 1 FROM users WHERE username = ? COLLATE NOCASE", (username,)).fetchone():
                username = f"{base_username}_{student['id']}"
            password_hash = generate_password_hash("student123")
            user_id = conn.execute(
                "INSERT INTO users (full_name, username, email, password, role) VALUES (?, ?, ?, ?, 'student')",
                (student["name"], username, student["email"], password_hash),
            ).lastrowid
        if student["user_id"] != user_id:
            conn.execute("UPDATE students SET user_id = ? WHERE id = ?", (user_id, student["id"]))

    if "subject" in legacy_attendance_columns:
        conn.execute(
            """
            UPDATE attendance
            SET subject_id = (SELECT id FROM subjects WHERE lower(name) = lower(attendance.subject))
            WHERE subject_id IS NULL
            """
        )
    conn.execute("UPDATE attendance SET date = COALESCE(date, date('now'))")

    if "subject" in legacy_marks_columns:
        conn.execute(
            """
            UPDATE marks
            SET subject_id = (SELECT id FROM subjects WHERE lower(name) = lower(marks.subject))
            WHERE subject_id IS NULL
            """
        )
    if "marks" in legacy_marks_columns:
        conn.execute(
            "UPDATE marks SET exam_marks = marks, total_marks = marks, percentage = marks WHERE exam_marks = 0"
        )
    conn.execute(
        """
        UPDATE marks
        SET grade = CASE
            WHEN percentage >= 80 THEN 'A'
            WHEN percentage >= 70 THEN 'B'
            WHEN percentage >= 60 THEN 'C'
            ELSE 'D'
        END
        WHERE grade IS NULL OR grade = ''
        """
    )

    if conn.execute("SELECT COUNT(*) FROM notices").fetchone()[0] == 0:
        conn.executemany(
            "INSERT INTO notices (title, message, notice_type) VALUES (?, ?, ?)",
            [
                ("Orientation Week", "All students must attend the orientation week activities scheduled for this Friday.", "General"),
                ("Exam timetable released", "Final exam timetable has been published on the portal.", "Exam"),
                ("Holiday Notice", "The college will remain closed on Monday for the annual festival celebration.", "Holiday"),
            ],
        )

    if conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0:
        conn.executemany(
            "INSERT INTO events (name, event_date, event_time, venue, description) VALUES (?, ?, ?, ?, ?)",
            [
                ("AI Hackathon", "2026-11-02", "10:00:00", "Innovation Hall", "Build innovative solutions with AI and data science."),
                ("Career Fair", "2026-11-15", "09:30:00", "Main Auditorium", "Meet top recruiters and explore internship opportunities."),
            ],
        )

    if conn.execute("SELECT COUNT(*) FROM assignments").fetchone()[0] == 0:
        subject_id = conn.execute("SELECT id FROM subjects WHERE name = 'Data Structures' LIMIT 1").fetchone()[0]
        assignment_creator = conn.execute("SELECT id FROM users WHERE role = 'admin' ORDER BY id LIMIT 1").fetchone()[0]
        conn.execute(
            "INSERT INTO assignments (title, subject_id, description, due_date, created_by) VALUES (?, ?, ?, ?, ?)",
            ("Mini Project Submission", subject_id, "Prepare a short project on linked lists and stacks.", "2026-10-15", assignment_creator),
        )

    if conn.execute("SELECT COUNT(*) FROM timetable").fetchone()[0] == 0:
        subjects = conn.execute("SELECT id, name FROM subjects").fetchall()
        teacher_ids = [1, 2, 3]
        day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
        for idx, day in enumerate(day_names):
            for j, subject in enumerate(subjects[:3]):
                conn.execute(
                    "INSERT INTO timetable (day, subject_id, teacher_id, room, start_time, end_time) VALUES (?, ?, ?, ?, ?, ?)",
                    (day, subject["id"], teacher_ids[j % len(teacher_ids)], f"Room {101 + idx}", f"0{9 + j}:00", f"0{10 + j}:00"),
                )

    if conn.execute("SELECT COUNT(*) FROM attendance").fetchone()[0] == 0:
        students = conn.execute("SELECT id FROM students").fetchall()
        subjects = conn.execute("SELECT id FROM subjects").fetchall()
        date_value = "2026-10-02"
        for student in students:
            for idx, subject in enumerate(subjects[:3]):
                total = 40 + idx * 5
                present = round(total * (0.7 + (student["id"] % 5) * 0.04))
                conn.execute(
                    "INSERT INTO attendance (student_id, subject_id, date, total_lectures, present, teacher_id) VALUES (?, ?, ?, ?, ?, ?)",
                    (student["id"], subject["id"], date_value, total, present, (idx % 3) + 1),
                )

    if conn.execute("SELECT COUNT(*) FROM marks").fetchone()[0] == 0:
        students = conn.execute("SELECT id FROM students").fetchall()
        subjects = conn.execute("SELECT id FROM subjects").fetchall()
        for student in students:
            for subject in subjects[:3]:
                internal = 55 + (student["id"] * 5) % 35
                practical = 60 + (student["id"] * 7) % 30
                assignment = 70 + (student["id"] * 3) % 20
                exam = 65 + (student["id"] * 11) % 25
                total = internal + practical + assignment + exam
                percentage = min(100, round(total / 4, 2))
                grade = "A" if percentage >= 80 else "B" if percentage >= 70 else "C" if percentage >= 60 else "D"
                conn.execute(
                    "INSERT INTO marks (student_id, subject_id, internal_marks, practical_marks, assignment_marks, exam_marks, total_marks, percentage, grade) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (student["id"], subject["id"], internal, practical, assignment, exam, total, percentage, grade),
                )

    for student in conn.execute("SELECT id FROM students").fetchall():
        sync_student_progress(conn, student["id"])

    if conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 0:
        students = conn.execute("SELECT * FROM students").fetchall()
        for student in students:
            predicted_score, risk_level, recommendation = predict_student(student)
            conn.execute(
                "INSERT INTO predictions (student_id, predicted_score, risk_level, recommendation) VALUES (?, ?, ?, ?)",
                (student["id"], predicted_score, risk_level, recommendation),
            )

    conn.commit()


def init_db():
    conn = get_db()
    try:
        _initialize_db(conn)
    finally:
        conn.close()


def total_students():
    conn = get_db()
    total = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
    conn.close()
    return total


def department_stats():
    conn = get_db()
    rows = conn.execute(
        """
        SELECT d.name AS department, AVG(s.attendance) AS avg_attendance, AVG(s.internal_marks) AS avg_marks
        FROM students s
        INNER JOIN departments d ON d.id = s.department_id
        GROUP BY d.name
        ORDER BY d.name
        """
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_user_by_id(user_id):
    conn = get_db()
    user = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    conn.close()
    return dict(user) if user else None


def get_student_by_user_id(user_id):
    conn = get_db()
    student = conn.execute("SELECT * FROM students WHERE user_id = ?", (user_id,)).fetchone()
    conn.close()
    return dict(student) if student else None


def get_student_full_data(student_id):
    conn = get_db()
    student = conn.execute(
        """
        SELECT s.*, d.name AS department_name 
        FROM students s
        LEFT JOIN departments d ON d.id = s.department_id
        WHERE s.id = ?
        """,
        (student_id,),
    ).fetchone()
    conn.close()
    if not student:
        return None
    data = dict(student)
    data["attendance_percent"] = round(float(data.get("attendance", 0) or 0), 2)
    return data


def get_subject_name(subject_id):
    conn = get_db()
    row = conn.execute("SELECT name FROM subjects WHERE id = ?", (subject_id,)).fetchone()
    conn.close()
    return row["name"] if row else "Unknown"


def get_department_name(department_id):
    conn = get_db()
    row = conn.execute("SELECT name FROM departments WHERE id = ?", (department_id,)).fetchone()
    conn.close()
    return row["name"] if row else "Unknown"


def calculate_attendance_percent(present, total):
    if total == 0:
        return 0
    return round((present / total) * 100, 2)


def predict_student(student):
    if not isinstance(student, dict):
        student = dict(student)

    features = pd.DataFrame([{
        "attendance": float(student.get("attendance") or 0),
        "internal_marks": float(student.get("internal_marks") or 0),
        "assignment_completion": float(student.get("assignment_completion") or 0),
        "previous_marks": float(student.get("previous_marks") or 0),
        "practical_marks": float(student.get("practical_marks") or 0),
        "study_hours": float(student.get("study_hours") or 0),
    }])

    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as handle:
            model = pickle.load(handle)
        score = float(model.predict(features)[0])
    else:
        score = (
            float(student.get("attendance") or 0) * 0.20
            + float(student.get("internal_marks") or 0) * 0.25
            + float(student.get("assignment_completion") or 0) * 0.15
            + float(student.get("previous_marks") or 0) * 0.20
            + float(student.get("practical_marks") or 0) * 0.10
            + float(student.get("study_hours") or 0) * 2.5
        )
        score = min(100, max(0, score))

    score = round(score, 2)
    if score < 50:
        risk = "HIGH RISK"
        recommendation = "Improve your attendance to at least 75%, complete pending assignments, and follow a fixed study schedule."
    elif score < 70:
        risk = "MEDIUM RISK"
        recommendation = "Focus on weak subjects, improve internal marks, and keep up your assignment completion consistently."
    else:
        risk = "LOW RISK"
        recommendation = "Great progress. Keep revising regularly, maintain attendance, and continue your current study routine."

    return score, risk, recommendation


def ensure_model_exists():
    if os.path.exists(MODEL_PATH):
        return

    train_model()


def train_model():
    training_data = pd.DataFrame({
        "attendance": [45, 52, 60, 65, 70, 75, 80, 85, 90, 95, 55, 68, 73, 82, 88, 49, 58, 77, 91, 63],
        "internal_marks": [35, 42, 48, 50, 55, 60, 65, 70, 78, 85, 40, 52, 58, 68, 75, 38, 46, 64, 82, 54],
        "assignment_completion": [40, 50, 60, 65, 70, 75, 80, 85, 90, 100, 45, 65, 72, 88, 95, 35, 55, 78, 92, 68],
        "previous_marks": [40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 43, 57, 62, 72, 78, 39, 48, 69, 84, 58],
        "practical_marks": [42, 48, 52, 58, 62, 68, 72, 78, 83, 88, 46, 59, 64, 74, 80, 41, 50, 70, 86, 61],
        "study_hours": [1, 1.5, 2, 2, 2.5, 3, 3, 3.5, 4, 5, 1.5, 2.5, 3, 3.5, 4, 1, 2, 3, 4.5, 2.5],
    })
    training_data["target"] = (
        training_data["attendance"] * 0.20
        + training_data["internal_marks"] * 0.25
        + training_data["assignment_completion"] * 0.15
        + training_data["previous_marks"] * 0.20
        + training_data["practical_marks"] * 0.10
        + training_data["study_hours"] * 2.5
    ).clip(0, 100)

    feature_names = [
        "attendance",
        "internal_marks",
        "assignment_completion",
        "previous_marks",
        "practical_marks",
        "study_hours",
    ]
    train_features, test_features, train_target, test_target = train_test_split(
        training_data[feature_names], training_data["target"], test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(n_estimators=150, random_state=42)
    model.fit(train_features, train_target)
    predictions = model.predict(test_features)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "wb") as model_file:
        pickle.dump(model, model_file)

    print("MAE:", round(mean_absolute_error(test_target, predictions), 2))
    print("Model saved to", MODEL_PATH)
    return model


def save_prediction(student_id):
    conn = get_db()
    student = conn.execute("SELECT * FROM students WHERE id = ?", (student_id,)).fetchone()
    if student:
        score, risk, recommendation = predict_student(dict(student))
        conn.execute(
            "INSERT INTO predictions (student_id, predicted_score, risk_level, recommendation) VALUES (?, ?, ?, ?)",
            (student_id, score, risk, recommendation),
        )
        conn.execute(
            "INSERT INTO recommendations (student_id, message) VALUES (?, ?)",
            (student_id, recommendation),
        )
        conn.commit()
    conn.close()


@app.before_request
def validate_auth_csrf():
    if request.method != "POST" or request.endpoint not in {"login", "register", "logout"}:
        return None
    expected_token = session.get("_csrf_token", "")
    submitted_token = request.form.get("csrf_token", "")
    if not expected_token or not secrets.compare_digest(expected_token, submitted_token):
        flash("Your form expired. Please try again.", "danger")
        return redirect(url_for("register" if request.endpoint == "register" else "login"))
    return None


@app.context_processor
def inject_session_context():
    return {
        "session_user": session.get("user_id"),
        "session_role": session.get("role"),
        "csrf_token": session.setdefault("_csrf_token", secrets.token_urlsafe(32)),
    }


@app.route("/")
def home():
    if session.get("role") == "student":
        return redirect(url_for("student_dashboard"))
    if session.get("role") == "admin":
        return redirect(url_for("admin_dashboard"))
    conn = get_db()
    notices = conn.execute("SELECT * FROM notices ORDER BY id DESC LIMIT 3").fetchall()
    home_stats = conn.execute(
        """
        SELECT
            (SELECT COUNT(*) FROM students) AS total_students,
            COALESCE((SELECT ROUND(AVG(attendance), 1) FROM students), 0) AS average_attendance,
            COALESCE((SELECT ROUND(AVG(percentage), 1) FROM marks), 0) AS average_exam_result,
            (SELECT COUNT(*) FROM assignments) AS total_tasks,
            (SELECT COUNT(*) FROM assignment_submissions WHERE status = 'Submitted') AS submitted_tasks
        """
    ).fetchone()
    conn.close()
    return render_template("index.html", notices=notices, home_stats=home_stats)


@app.route("/login", methods=["GET", "POST"])
def login():
    requested_feature = request.values.get("feature", "").strip().lower()
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        remember = request.form.get("remember") == "on"
        if not username or not password:
            flash("Enter both your username/email and password.", "danger")
            return render_template("login.html", feature=requested_feature)

        conn = get_db()
        try:
            user = conn.execute(
                "SELECT id, username, email, password, role FROM users WHERE username = ? COLLATE NOCASE OR email = ? COLLATE NOCASE",
                (username, username),
            ).fetchone()
            password_valid = False
            if user:
                try:
                    password_valid = check_password_hash(user["password"], password)
                except (TypeError, ValueError):
                    current_app.logger.warning("Invalid password hash for user id %s", user["id"])
        except sqlite3.Error:
            current_app.logger.exception("Login database lookup failed")
            flash("Login is temporarily unavailable. Please try again.", "danger")
            return render_template("login.html", feature=requested_feature)
        finally:
            conn.close()

        if not user or not password_valid or user["role"] not in {"admin", "student"}:
            flash("Invalid username/email or password.", "danger")
            return render_template("login.html", feature=requested_feature)

        session.clear()
        session.permanent = remember
        session["user_id"] = user["id"]
        session["username"] = user["username"]
        session["role"] = user["role"]
        destination = FEATURE_DESTINATIONS.get(requested_feature, {}).get(user["role"])
        if destination:
            return redirect(url_for(destination))
        if user["role"] == "admin":
            return redirect(url_for("admin_dashboard"))
        return redirect(url_for("student_dashboard"))

    return render_template("login.html", feature=requested_feature)


@app.route("/register", methods=["GET", "POST"])
def register():
    form_data = request.form if request.method == "POST" else {}
    conn = get_db()
    try:
        departments = conn.execute("SELECT id, name FROM departments ORDER BY name").fetchall()
        if request.method == "GET":
            return render_template("register.html", departments=departments, form=form_data)

        full_name = request.form.get("full_name", "").strip()
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")
        role = request.form.get("role", "").strip().lower()
        errors = []

        if not all((full_name, username, email, password, confirm_password, role)):
            errors.append("Complete all required fields.")
        if role not in {"admin", "student"}:
            errors.append("Select a valid account role.")
        if email and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
            errors.append("Enter a valid email address.")
        if password and len(password) < 6:
            errors.append("Password must be at least 6 characters.")
        if password != confirm_password:
            errors.append("Passwords do not match.")

        student_data = {}
        department = None
        if role == "student":
            student_data = {
                "roll_number": request.form.get("roll_number", "").strip(),
                "course": request.form.get("course", "").strip(),
                "year": request.form.get("year", "").strip(),
                "division": request.form.get("division", "").strip(),
                "department_id": request.form.get("department_id", "").strip(),
            }
            if not all(student_data.values()):
                errors.append("Complete all student details, including roll number and department.")
            if student_data["department_id"]:
                department = conn.execute(
                    "SELECT id, name FROM departments WHERE id = ?",
                    (student_data["department_id"],),
                ).fetchone()
                if not department:
                    errors.append("Select a valid department.")
            if session.get("role") == "admin" and student_data["roll_number"]:
                if conn.execute(
                    "SELECT 1 FROM students WHERE roll_number = ? COLLATE NOCASE",
                    (student_data["roll_number"],),
                ).fetchone():
                    errors.append("That roll number is already registered.")
        elif role == "admin":
            admin_id = session.get("user_id")
            admin_user = conn.execute("SELECT role FROM users WHERE id = ?", (admin_id,)).fetchone() if admin_id else None
            if not admin_user or admin_user["role"] != "admin":
                errors.append("Only an authenticated admin can create another admin account.")

        if errors:
            for message in errors:
                flash(message, "danger")
            return render_template("register.html", departments=departments, form=form_data)

        try:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("SELECT 1 FROM users WHERE username = ? COLLATE NOCASE", (username,)).fetchone():
                flash("That username is already in use.", "danger")
                return render_template("register.html", departments=departments, form=form_data)
            if conn.execute("SELECT 1 FROM users WHERE email = ? COLLATE NOCASE", (email,)).fetchone():
                flash("That email is already registered.", "danger")
                return render_template("register.html", departments=departments, form=form_data)
            if role == "student" and conn.execute(
                "SELECT 1 FROM students WHERE email = ? COLLATE NOCASE", (email,)
            ).fetchone():
                flash("That email is already linked to a student record.", "danger")
                return render_template("register.html", departments=departments, form=form_data)
            if role == "student" and conn.execute(
                "SELECT 1 FROM students WHERE roll_number = ? COLLATE NOCASE", (student_data["roll_number"],)
            ).fetchone():
                flash("That roll number is already registered.", "danger")
                return render_template("register.html", departments=departments, form=form_data)

            password_hash = generate_password_hash(password)
            user_id = conn.execute(
                "INSERT INTO users (full_name, username, email, password, role) VALUES (?, ?, ?, ?, ?)",
                (full_name, username, email, password_hash, role),
            ).lastrowid

            if role == "student":
                available_columns = {column[1] for column in conn.execute("PRAGMA table_info(students)")}
                student_values = {
                    "user_id": user_id,
                    "name": full_name,
                    "email": email,
                    "department": department["name"],
                    "department_id": department["id"],
                    "roll_number": student_data["roll_number"],
                    "course": student_data["course"],
                    "year": student_data["year"],
                    "division": student_data["division"],
                    "attendance": 0,
                    "internal_marks": 0,
                    "assignment_completion": 0,
                    "previous_marks": 0,
                    "practical_marks": 0,
                    "study_hours": 0,
                }
                insert_values = [(key, value) for key, value in student_values.items() if key in available_columns]
                columns = ", ".join(key for key, _ in insert_values)
                placeholders = ", ".join("?" for _ in insert_values)
                conn.execute(
                    f"INSERT INTO students ({columns}) VALUES ({placeholders})",
                    tuple(value for _, value in insert_values),
                )
            conn.commit()
        except sqlite3.IntegrityError as error:
            conn.rollback()
            current_app.logger.info("Registration rejected by a database uniqueness constraint: %s", error)
            flash("Username, email, or roll number is already registered.", "danger")
            return render_template("register.html", departments=departments, form=form_data)
        except sqlite3.Error:
            conn.rollback()
            current_app.logger.exception("Registration database write failed")
            flash("We could not create the account. Please try again.", "danger")
            return render_template("register.html", departments=departments, form=form_data)

        flash("Account created successfully. You can now log in.", "success")
        return redirect(url_for("login"))
    except sqlite3.Error:
        current_app.logger.exception("Registration page database lookup failed")
        flash("Registration is temporarily unavailable. Please try again.", "danger")
        return redirect(url_for("login"))
    finally:
        conn.close()


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("home"))


@app.route("/admin/dashboard")
@admin_required
def admin_dashboard():
    ensure_model_exists()
    conn = get_db()
    students = conn.execute("SELECT * FROM students ORDER BY id").fetchall()
    total_students = len(students)
    avg_attendance = conn.execute(
        "SELECT COALESCE(ROUND(AVG(attendance), 1), 0) FROM students"
    ).fetchone()[0]
    avg_marks = conn.execute(
        "SELECT COALESCE(ROUND(AVG(percentage), 1), 0) FROM marks"
    ).fetchone()[0]
    pending_assignments = conn.execute(
        """
        SELECT COUNT(*)
        FROM assignments a
                WHERE EXISTS (
              SELECT 1 FROM students s
                            WHERE (a.course IS NULL OR a.course = '' OR a.course = s.course)
                                AND (a.year IS NULL OR a.year = '' OR a.year = s.year)
                                AND (a.division IS NULL OR a.division = '' OR a.division = s.division)
                                AND NOT EXISTS (
                                        SELECT 1 FROM assignment_submissions sub
                                        WHERE sub.assignment_id = a.id
                                            AND sub.student_id = s.id
                                            AND sub.status IN ('Submitted', 'Completed', 'Late')
                                )
                    )
        """
    ).fetchone()[0]
    notice_count = conn.execute("SELECT COUNT(*) FROM notices").fetchone()[0]

    high_risk = 0
    medium_risk = 0
    low_risk = 0
    risk_rows = []
    for student in students:
        score, risk, _ = predict_student(dict(student))
        if risk == "HIGH RISK":
            high_risk += 1
        elif risk == "MEDIUM RISK":
            medium_risk += 1
        else:
            low_risk += 1
        risk_rows.append({"name": student["name"], "score": score, "risk": risk})

    stats = department_stats()
    labels = [item["department"] for item in stats]
    values = [round(float(item["avg_attendance"] or 0), 2) for item in stats]
    marks_values = [round(float(item["avg_marks"] or 0), 2) for item in stats]

    conn.close()

    return render_template(
        "admin/dashboard.html",
        total_students=total_students,
        avg_attendance=avg_attendance,
        avg_marks=avg_marks,
        pending_assignments=pending_assignments,
        notice_count=notice_count,
        high_risk=high_risk,
        medium_risk=medium_risk,
        low_risk=low_risk,
        department_labels=labels,
        department_values=values,
        department_marks=marks_values,
        risk_rows=risk_rows,
        stats=stats,
    )


@app.route("/admin/students", methods=["GET", "POST"])
@admin_required
def admin_students():
    conn = get_db()
    try:
        departments = conn.execute("SELECT id, name FROM departments ORDER BY name").fetchall()
        if request.method == "POST":
            action = request.form.get("action", "").strip().lower()
            student_id = None
            try:
                if action in {"add", "edit"}:
                    full_name = request.form.get("full_name", "").strip()
                    username = request.form.get("username", "").strip()
                    email = request.form.get("email", "").strip().lower()
                    roll_number = request.form.get("roll_no", request.form.get("roll_number", "")).strip()
                    course = request.form.get("course", "").strip()
                    year = request.form.get("year", "").strip()
                    division = request.form.get("division", "").strip()
                    department_id = int(request.form.get("department_id", ""))
                    department = conn.execute(
                        "SELECT id, name FROM departments WHERE id = ?", (department_id,)
                    ).fetchone()

                    if not all((full_name, username, email, roll_number, course, year, division)) or not department:
                        raise ValueError("Complete every student field and choose a valid department.")
                    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
                        raise ValueError("Enter a valid student email address.")
                    if action == "add" and len(request.form.get("initial_password", "")) < 6:
                        raise ValueError("Student password must be at least 6 characters.")

                    if action == "edit":
                        student_id = int(request.form.get("student_id", ""))
                        existing = conn.execute(
                            "SELECT id, user_id FROM students WHERE id = ?", (student_id,)
                        ).fetchone()
                        if not existing:
                            raise ValueError("Student record was not found.")
                    else:
                        existing = None

                    conn.execute("BEGIN IMMEDIATE")
                    user_id = existing["user_id"] if existing else None
                    duplicate_user = conn.execute(
                        "SELECT id FROM users WHERE (username = ? COLLATE NOCASE OR email = ? COLLATE NOCASE) AND id != COALESCE(?, -1)",
                        (username, email, user_id),
                    ).fetchone()
                    if duplicate_user:
                        raise ValueError("That username or email is already in use.")
                    duplicate_roll = conn.execute(
                        "SELECT id FROM students WHERE roll_number = ? COLLATE NOCASE AND id != COALESCE(?, -1)",
                        (roll_number, student_id),
                    ).fetchone()
                    if duplicate_roll:
                        raise ValueError("That roll number is already in use.")

                    if action == "add":
                        password_hash = generate_password_hash(request.form["initial_password"])
                        user_id = conn.execute(
                            "INSERT INTO users (full_name, username, email, password, role) VALUES (?, ?, ?, ?, 'student')",
                            (full_name, username, email, password_hash),
                        ).lastrowid

                    conn.execute(
                        "UPDATE users SET full_name = ?, username = ?, email = ? WHERE id = ?",
                        (full_name, username, email, user_id),
                    ) if action == "edit" and user_id else None

                    available_columns = {column[1] for column in conn.execute("PRAGMA table_info(students)")}
                    student_values = {
                        "user_id": user_id,
                        "name": full_name,
                        "email": email,
                        "department": department["name"],
                        "department_id": department_id,
                        "roll_number": roll_number,
                        "course": course,
                        "year": year,
                        "division": division,
                    }
                    if action == "add":
                        student_values.update({
                            "attendance": 0,
                            "internal_marks": 0,
                            "assignment_completion": 0,
                            "previous_marks": 0,
                            "practical_marks": 0,
                            "study_hours": 0,
                        })
                        insert_values = [(key, value) for key, value in student_values.items() if key in available_columns]
                        columns = ", ".join(key for key, _ in insert_values)
                        placeholders = ", ".join("?" for _ in insert_values)
                        conn.execute(
                            f"INSERT INTO students ({columns}) VALUES ({placeholders})",
                            tuple(value for _, value in insert_values),
                        )
                    else:
                        update_values = [(key, value) for key, value in student_values.items() if key in available_columns and key != "user_id"]
                        assignments = ", ".join(f"{key} = ?" for key, _ in update_values)
                        conn.execute(
                            f"UPDATE students SET {assignments} WHERE id = ?",
                            tuple(value for _, value in update_values) + (student_id,),
                        )
                    conn.commit()
                    flash("Student account created." if action == "add" else "Student record updated.", "success")
                elif action == "delete":
                    student_id = int(request.form.get("student_id", ""))
                    conn.execute("BEGIN IMMEDIATE")
                    student = conn.execute("SELECT user_id FROM students WHERE id = ?", (student_id,)).fetchone()
                    if not student:
                        raise ValueError("Student record was not found.")
                    for table in ("assignment_submissions", "attendance", "marks", "predictions", "recommendations"):
                        conn.execute(f"DELETE FROM {table} WHERE student_id = ?", (student_id,))
                    conn.execute("DELETE FROM students WHERE id = ?", (student_id,))
                    if student["user_id"]:
                        conn.execute("DELETE FROM users WHERE id = ? AND role = 'student'", (student["user_id"],))
                    conn.commit()
                    flash("Student and linked academic records deleted.", "success")
                else:
                    raise ValueError("Choose a valid student action.")
            except ValueError as error:
                conn.rollback()
                flash(str(error), "danger")
            except sqlite3.IntegrityError:
                conn.rollback()
                flash("That student conflicts with an existing username, email, roll number, or linked record.", "danger")
            except sqlite3.Error:
                conn.rollback()
                current_app.logger.exception("Student management database operation failed")
                flash("Student records could not be saved. Please try again.", "danger")
            return redirect(url_for("admin_students"))

        search_query = request.args.get("q", "").strip()
        student_query = """
            SELECT s.*, d.name AS department_name, u.username
            FROM students s
            LEFT JOIN departments d ON d.id = s.department_id
            LEFT JOIN users u ON u.id = s.user_id
        """
        if search_query:
            search_pattern = f"%{search_query}%"
            rows = conn.execute(
                student_query + """
                WHERE s.name LIKE ? COLLATE NOCASE
                   OR s.email LIKE ? COLLATE NOCASE
                   OR s.roll_number LIKE ? COLLATE NOCASE
                   OR s.course LIKE ? COLLATE NOCASE
                   OR u.username LIKE ? COLLATE NOCASE
                   OR d.name LIKE ? COLLATE NOCASE
                ORDER BY s.name COLLATE NOCASE
                """,
                (search_pattern,) * 6,
            ).fetchall()
        else:
            rows = conn.execute(student_query + " ORDER BY s.name COLLATE NOCASE").fetchall()
        return render_template(
            "admin/students.html",
            students=rows,
            departments=departments,
            search_query=search_query,
        )
    except sqlite3.Error:
        current_app.logger.exception("Unable to load student management page")
        flash("Student records are temporarily unavailable.", "danger")
        return redirect(url_for("admin_dashboard"))
    finally:
        conn.close()


@app.route("/admin/attendance", methods=["GET", "POST"])
@admin_required
def admin_attendance():
    conn = get_db()
    if request.method == "POST":
        action = request.form.get("action", "add").strip().lower()
        try:
            if action not in {"add", "edit", "delete"}:
                raise ValueError
            if action == "delete":
                attendance_id = int(request.form.get("attendance_id", ""))
                existing_record = conn.execute(
                    "SELECT id, student_id, subject_id FROM attendance WHERE id = ?",
                    (attendance_id,),
                ).fetchone()
                if not existing_record:
                    raise ValueError("Attendance record was not found.")
                student_id = existing_record["student_id"]
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("DELETE FROM attendance WHERE id = ?", (attendance_id,))
                sync_student_progress(conn, student_id, reset_empty=True)
                conn.commit()
                flash("Attendance record deleted.", "success")
            else:
                date_value = date.fromisoformat(request.form.get("date", "")).isoformat()
                total = int(request.form.get("total_lectures", "1"))
                status = request.form.get("attendance_status", "").strip().lower()
                if status in {"present", "absent"}:
                    present = total if status == "present" else 0
                else:
                    present = int(request.form.get("present", ""))
                if total < 1 or present < 0 or present > total:
                    raise ValueError("Present classes must be between zero and total classes, and total must be positive.")
                if action == "edit":
                    attendance_id = int(request.form.get("attendance_id", ""))
                    existing_record = conn.execute(
                        "SELECT id, student_id, subject_id FROM attendance WHERE id = ?",
                        (attendance_id,),
                    ).fetchone()
                    if not existing_record:
                        raise ValueError("Attendance record was not found.")
                    student_id = existing_record["student_id"]
                    subject_id = existing_record["subject_id"]
                else:
                    student_id = int(request.form.get("student_id", ""))
                    subject_id = int(request.form.get("subject_id", ""))
        except (TypeError, ValueError):
            flash("Enter a valid attendance record and lecture counts; present must be between 0 and total.", "danger")
        except sqlite3.Error:
            conn.rollback()
            current_app.logger.exception("Attendance database operation failed")
            flash("Attendance could not be updated. Please try again.", "danger")
        else:
            if action == "delete":
                pass
            else:
                student_exists = conn.execute("SELECT 1 FROM students WHERE id = ?", (student_id,)).fetchone()
                subject_exists = conn.execute("SELECT 1 FROM subjects WHERE id = ?", (subject_id,)).fetchone()
                if not student_exists or not subject_exists:
                    flash("Select a valid student and subject.", "danger")
                else:
                    conn.execute("BEGIN IMMEDIATE")
                    if action == "edit":
                        duplicate = conn.execute(
                            "SELECT 1 FROM attendance WHERE student_id = ? AND subject_id = ? AND date = ? AND id != ?",
                            (student_id, subject_id, date_value, attendance_id),
                        ).fetchone()
                        if duplicate:
                            conn.rollback()
                            flash("An attendance record already exists for this student, subject, and date.", "danger")
                        else:
                            conn.execute(
                                "UPDATE attendance SET date = ?, total_lectures = ?, present = ? WHERE id = ?",
                                (date_value, total, present, attendance_id),
                            )
                            sync_student_progress(conn, student_id, reset_empty=True)
                            conn.commit()
                            flash("Attendance record updated.", "success")
                    else:
                        existing_record = conn.execute(
                            "SELECT id FROM attendance WHERE student_id = ? AND subject_id = ? AND date = ? ORDER BY id DESC LIMIT 1",
                            (student_id, subject_id, date_value),
                        ).fetchone()
                        if existing_record:
                            conn.execute(
                                "UPDATE attendance SET total_lectures = ?, present = ? WHERE id = ?",
                                (total, present, existing_record["id"]),
                            )
                        else:
                            conn.execute(
                                "INSERT INTO attendance (student_id, subject_id, date, total_lectures, present, teacher_id) VALUES (?, ?, ?, ?, ?, 1)",
                                (student_id, subject_id, date_value, total, present),
                            )
                        sync_student_progress(conn, student_id, reset_empty=True)
                        conn.commit()
                        flash("Attendance record saved.", "success")

    students = conn.execute("SELECT * FROM students ORDER BY name").fetchall()
    subjects = conn.execute("SELECT * FROM subjects ORDER BY name").fetchall()
    attendance_rows = conn.execute(
        """
         SELECT a.*, s.name AS student_name, sub.name AS subject_name,
             ROUND(100.0 * a.present / NULLIF(a.total_lectures, 0), 1) AS attendance_percent
        FROM attendance a
        INNER JOIN students s ON s.id = a.student_id
        INNER JOIN subjects sub ON sub.id = a.subject_id
        ORDER BY a.date DESC, a.id DESC
        """
    ).fetchall()
    conn.close()
    return render_template("admin/attendance.html", students=students, subjects=subjects, attendance_rows=attendance_rows)


@app.route("/admin/marks", methods=["GET", "POST"])
@admin_required
def admin_marks():
    conn = get_db()
    if request.method == "POST":
        action = request.form.get("action", "add").strip().lower()
        try:
            if action not in {"add", "edit", "delete"}:
                raise ValueError("Choose a valid marks action.")
            if action == "delete":
                mark_id = int(request.form.get("mark_id", ""))
                existing = conn.execute("SELECT student_id FROM marks WHERE id = ?", (mark_id,)).fetchone()
                if not existing:
                    raise ValueError("Marks record was not found.")
                student_ids = {existing["student_id"]}
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("DELETE FROM marks WHERE id = ?", (mark_id,))
                for affected_student_id in student_ids:
                    sync_student_progress(conn, affected_student_id, reset_empty=True)
                conn.commit()
                flash("Marks record deleted.", "success")
            else:
                student_id = int(request.form.get("student_id", ""))
                subject_id = int(request.form.get("subject_id", ""))
                mark_values = {
                    "internal_marks": float(request.form.get("internal_marks", "")),
                    "practical_marks": float(request.form.get("practical_marks", "")),
                    "assignment_marks": float(request.form.get("assignment_marks", "")),
                    "exam_marks": float(request.form.get("exam_marks", "")),
                }
                if any(not math.isfinite(value) or value < 0 or value > 100 for value in mark_values.values()):
                    raise ValueError("Each mark must be a number between 0 and 100.")
                if not conn.execute("SELECT 1 FROM students WHERE id = ?", (student_id,)).fetchone():
                    raise ValueError("Select a valid student.")
                if not conn.execute("SELECT 1 FROM subjects WHERE id = ?", (subject_id,)).fetchone():
                    raise ValueError("Select a valid subject.")

                old_student_id = None
                mark_id = None
                if action == "edit":
                    mark_id = int(request.form.get("mark_id", ""))
                    existing = conn.execute("SELECT student_id FROM marks WHERE id = ?", (mark_id,)).fetchone()
                    if not existing:
                        raise ValueError("Marks record was not found.")
                    old_student_id = existing["student_id"]

                total = sum(mark_values.values())
                percentage = round(total / len(mark_values), 2)
                grade = "A" if percentage >= 80 else "B" if percentage >= 70 else "C" if percentage >= 60 else "D"
                conn.execute("BEGIN IMMEDIATE")
                if action == "add":
                    conn.execute(
                        "INSERT INTO marks (student_id, subject_id, internal_marks, practical_marks, assignment_marks, exam_marks, total_marks, percentage, grade) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (student_id, subject_id, *mark_values.values(), total, percentage, grade),
                    )
                else:
                    conn.execute(
                        "UPDATE marks SET student_id = ?, subject_id = ?, internal_marks = ?, practical_marks = ?, assignment_marks = ?, exam_marks = ?, total_marks = ?, percentage = ?, grade = ? WHERE id = ?",
                        (student_id, subject_id, *mark_values.values(), total, percentage, grade, mark_id),
                    )
                if old_student_id is not None and old_student_id != student_id:
                    sync_student_progress(conn, old_student_id, reset_empty=True)
                sync_student_progress(conn, student_id, reset_empty=True)
                conn.commit()
                flash("Marks record added." if action == "add" else "Marks record updated.", "success")
        except ValueError as error:
            conn.rollback()
            flash(str(error) or "Enter valid marks and student details.", "danger")
        except sqlite3.IntegrityError:
            conn.rollback()
            flash("The marks record conflicts with an existing student or subject.", "danger")
        except sqlite3.Error:
            conn.rollback()
            current_app.logger.exception("Marks management database operation failed")
            flash("Marks could not be saved. Please try again.", "danger")

    students = conn.execute("SELECT * FROM students ORDER BY name").fetchall()
    subjects = conn.execute("SELECT * FROM subjects ORDER BY name").fetchall()
    rows = conn.execute(
        """
        SELECT m.*, s.name AS student_name, sub.name AS subject_name
        FROM marks m
        INNER JOIN students s ON s.id = m.student_id
        INNER JOIN subjects sub ON sub.id = m.subject_id
        ORDER BY m.id DESC
        """
    ).fetchall()
    conn.close()
    return render_template("admin/marks.html", students=students, subjects=subjects, rows=rows)


@app.route("/admin/assignments", methods=["GET", "POST"])
@admin_required
def admin_assignments():
    conn = get_db()
    try:
        if request.method == "POST":
            action = request.form.get("action", "add").strip().lower()
            try:
                if action not in {"add", "edit", "delete"}:
                    raise ValueError("Choose a valid assignment action.")
                if action == "delete":
                    assignment_id = int(request.form.get("assignment_id", ""))
                    conn.execute("BEGIN IMMEDIATE")
                    assignment = conn.execute("SELECT id FROM assignments WHERE id = ?", (assignment_id,)).fetchone()
                    if not assignment:
                        raise ValueError("Assignment was not found.")
                    conn.execute("DELETE FROM assignment_submissions WHERE assignment_id = ?", (assignment_id,))
                    conn.execute("DELETE FROM assignments WHERE id = ?", (assignment_id,))
                    for student in conn.execute("SELECT id FROM students").fetchall():
                        sync_student_progress(conn, student["id"], reset_empty=True)
                    conn.commit()
                    flash("Assignment and its submissions deleted.", "success")
                else:
                    title = request.form.get("title", "").strip()
                    description = request.form.get("description", "").strip()
                    subject_id = int(request.form.get("subject_id", ""))
                    due_date = date.fromisoformat(request.form.get("due_date", "")).isoformat()
                    course = request.form.get("course", "").strip() or None
                    year = request.form.get("year", "").strip() or None
                    division = request.form.get("division", "").strip() or None
                    if not title:
                        raise ValueError("Assignment title is required.")
                    if not conn.execute("SELECT 1 FROM subjects WHERE id = ?", (subject_id,)).fetchone():
                        raise ValueError("Select a valid subject.")
                    assignment_id = None
                    if action == "edit":
                        assignment_id = int(request.form.get("assignment_id", ""))
                        if not conn.execute("SELECT 1 FROM assignments WHERE id = ?", (assignment_id,)).fetchone():
                            raise ValueError("Assignment was not found.")

                    conn.execute("BEGIN IMMEDIATE")
                    if action == "add":
                        conn.execute(
                            "INSERT INTO assignments (title, subject_id, description, due_date, created_by, course, year, division) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            (title, subject_id, description, due_date, session["user_id"], course, year, division),
                        )
                        flash("Assignment created successfully.", "success")
                    else:
                        conn.execute(
                            "UPDATE assignments SET title = ?, subject_id = ?, description = ?, due_date = ?, course = ?, year = ?, division = ? WHERE id = ?",
                            (title, subject_id, description, due_date, course, year, division, assignment_id),
                        )
                        flash("Assignment updated successfully.", "success")
                    for student in conn.execute("SELECT id FROM students").fetchall():
                        sync_student_progress(conn, student["id"], reset_empty=True)
                    conn.commit()
            except ValueError as error:
                conn.rollback()
                flash(str(error), "danger")
            except sqlite3.IntegrityError:
                conn.rollback()
                flash("Assignment could not be saved because related records conflict.", "danger")
            except sqlite3.Error:
                conn.rollback()
                current_app.logger.exception("Assignment management database operation failed")
                flash("Assignments are temporarily unavailable. Please try again.", "danger")

        subjects = conn.execute("SELECT * FROM subjects ORDER BY name").fetchall()
        search_query = request.args.get("q", "").strip()
        query = """
            SELECT a.*,
                   sub.name AS subject_name,
                   (SELECT COUNT(*) FROM students st
                    WHERE (a.course IS NULL OR a.course = '' OR st.course = a.course)
                      AND (a.year IS NULL OR a.year = '' OR st.year = a.year)
                      AND (a.division IS NULL OR a.division = '' OR st.division = a.division)
                   ) AS eligible_count,
                   (SELECT COUNT(DISTINCT subm.student_id)
                    FROM assignment_submissions subm
                    INNER JOIN students st ON st.id = subm.student_id
                    WHERE subm.assignment_id = a.id
                      AND subm.status IN ('Submitted', 'Completed', 'Late')
                      AND (a.course IS NULL OR a.course = '' OR st.course = a.course)
                      AND (a.year IS NULL OR a.year = '' OR st.year = a.year)
                      AND (a.division IS NULL OR a.division = '' OR st.division = a.division)
                   ) AS submitted_count
            FROM assignments a
            INNER JOIN subjects sub ON sub.id = a.subject_id
        """
        if search_query:
            pattern = f"%{search_query}%"
            rows = conn.execute(
                query + " WHERE a.title LIKE ? COLLATE NOCASE OR sub.name LIKE ? COLLATE NOCASE OR a.course LIKE ? COLLATE NOCASE OR a.year LIKE ? COLLATE NOCASE OR a.division LIKE ? COLLATE NOCASE ORDER BY a.due_date ASC",
                (pattern, pattern, pattern, pattern, pattern),
            ).fetchall()
        else:
            rows = conn.execute(query + " ORDER BY a.due_date ASC").fetchall()
        return render_template("admin/assignments.html", subjects=subjects, rows=rows, search_query=search_query)
    except sqlite3.Error:
        current_app.logger.exception("Unable to load assignments management page")
        flash("Assignments are temporarily unavailable.", "danger")
        return redirect(url_for("admin_dashboard"))
    finally:
        conn.close()


@app.route("/admin/analytics")
@admin_required
def admin_analytics():
    stats = department_stats()
    risk_distribution = {
        "HIGH RISK": 0,
        "MEDIUM RISK": 0,
        "LOW RISK": 0,
    }
    conn = get_db()
    students = conn.execute("SELECT * FROM students").fetchall()
    for student in students:
        score, risk, _ = predict_student(dict(student))
        risk_distribution[risk] = risk_distribution.get(risk, 0) + 1
    conn.close()
    return render_template("admin/analytics.html", stats=stats, risk_distribution=risk_distribution)


@app.route("/admin/predictions")
@admin_required
def admin_predictions():
    conn = get_db()
    rows = conn.execute(
        """
        SELECT p.*, s.name AS student_name
        FROM predictions p
        INNER JOIN students s ON s.id = p.student_id
        ORDER BY p.created_at DESC
        """
    ).fetchall()
    conn.close()
    return render_template("admin/predictions.html", rows=rows)


@app.route("/admin/notices", methods=["GET", "POST"])
@admin_required
def admin_notices():
    conn = get_db()
    if request.method == "POST":
        title = request.form.get("title")
        notice_type = request.form.get("notice_type")
        message = request.form.get("message")
        conn.execute(
            "INSERT INTO notices (title, message, notice_type) VALUES (?, ?, ?)",
            (title, message, notice_type),
        )
        conn.commit()
        flash("Notice published successfully.", "success")

    notices = conn.execute("SELECT * FROM notices ORDER BY id DESC").fetchall()
    conn.close()
    return render_template("admin/notices.html", notices=notices)


@app.route("/admin/events", methods=["GET", "POST"])
@admin_required
def admin_events():
    conn = get_db()
    if request.method == "POST":
        name = request.form.get("name")
        event_date = request.form.get("event_date")
        event_time = request.form.get("event_time")
        venue = request.form.get("venue")
        description = request.form.get("description")
        conn.execute(
            "INSERT INTO events (name, event_date, event_time, venue, description) VALUES (?, ?, ?, ?, ?)",
            (name, event_date, event_time, venue, description),
        )
        conn.commit()
        flash("Event created successfully.", "success")

    events = conn.execute("SELECT * FROM events ORDER BY event_date ASC").fetchall()
    conn.close()
    return render_template("admin/events.html", events=events)


@app.route("/admin/settings")
@admin_required
def admin_settings():
    return render_template("admin/settings.html")


@app.route("/student/dashboard")
@student_required
def student_dashboard():
    user_id = session["user_id"]
    student = get_student_by_user_id(user_id)
    if not student:
        flash("Student profile not found.", "warning")
        return redirect(url_for("logout"))
    student_data = get_student_full_data(student["id"])
    predicted_score, risk_level, recommendation = predict_student(student)
    conn = get_db()
    attendance_rows = conn.execute(
        """
        SELECT s.name AS subject_name, SUM(a.present) AS present, SUM(a.total_lectures) AS total_lectures,
               ROUND(100.0 * SUM(a.present) / NULLIF(SUM(a.total_lectures), 0), 1) AS attendance_percent
        FROM attendance a
        INNER JOIN subjects s ON s.id = a.subject_id
        WHERE a.student_id = ?
        GROUP BY s.id, s.name
        ORDER BY s.name
        """,
        (student["id"],),
    ).fetchall()
    daily_progress = conn.execute(
        """
        SELECT date, SUM(present) AS present, SUM(total_lectures) AS total_lectures,
               ROUND(100.0 * SUM(present) / NULLIF(SUM(total_lectures), 0), 1) AS attendance_percent
        FROM attendance
        WHERE student_id = ?
        GROUP BY date
        ORDER BY date DESC
        LIMIT 7
        """,
        (student["id"],),
    ).fetchall()
    marks_rows = conn.execute(
        """
        SELECT m.*, s.name AS subject_name
        FROM marks m
        INNER JOIN subjects s ON s.id = m.subject_id
        WHERE m.student_id = ?
        ORDER BY s.name
        """,
        (student["id"],),
    ).fetchall()
    assignment_rows = conn.execute(
        """
        SELECT a.id, a.title, a.due_date, s.name AS subject_name,
               submission.status, submission.submitted_at,
               CASE
                   WHEN submission.status = 'Completed' THEN 'Completed'
                   WHEN submission.status IN ('Submitted', 'Late')
                       AND (a.due_date IS NULL OR date(submission.submitted_at) <= date(a.due_date)) THEN 'Submitted'
                   WHEN submission.status IN ('Submitted', 'Late') THEN 'Late'
                   WHEN a.due_date IS NOT NULL AND date(a.due_date) < date('now') THEN 'Late'
                   ELSE 'Pending'
               END AS display_status
        FROM assignments a
        INNER JOIN subjects s ON s.id = a.subject_id
        LEFT JOIN assignment_submissions submission ON submission.id = (
            SELECT MAX(sub.id)
            FROM assignment_submissions sub
            WHERE sub.assignment_id = a.id AND sub.student_id = ?
        )
                WHERE (a.course IS NULL OR a.course = '' OR a.course = ?)
                    AND (a.year IS NULL OR a.year = '' OR a.year = ?)
                    AND (a.division IS NULL OR a.division = '' OR a.division = ?)
                ORDER BY CASE WHEN a.due_date IS NOT NULL AND date(a.due_date) < date('now') THEN 1 ELSE 0 END,
                                 a.due_date ASC
        LIMIT 5
        """,
                (student["id"], student.get("course"), student.get("year"), student.get("division")),
    ).fetchall()
    assignment_counts = conn.execute(
        """
                SELECT COUNT(*) AS total,
                             SUM(CASE WHEN EXISTS (
                                     SELECT 1 FROM assignment_submissions submission
                                     WHERE submission.assignment_id = a.id
                                         AND submission.student_id = ?
                                         AND submission.status IN ('Submitted', 'Completed', 'Late')
                             ) THEN 1 ELSE 0 END) AS submitted
                FROM assignments a
                WHERE (a.course IS NULL OR a.course = '' OR a.course = ?)
                    AND (a.year IS NULL OR a.year = '' OR a.year = ?)
                    AND (a.division IS NULL OR a.division = '' OR a.division = ?)
        """,
                (student["id"], student.get("course"), student.get("year"), student.get("division")),
    ).fetchone()
    notices = conn.execute("SELECT * FROM notices ORDER BY id DESC LIMIT 5").fetchall()
    conn.close()
    total_present = sum(row["present"] or 0 for row in attendance_rows)
    total_lectures = sum(row["total_lectures"] or 0 for row in attendance_rows)
    attendance_percent = round(total_present * 100 / total_lectures, 1) if total_lectures else 0
    average_result = round(sum(float(row["percentage"] or 0) for row in marks_rows) / len(marks_rows), 1) if marks_rows else 0
    exam_average = round(sum(float(row["exam_marks"] or 0) for row in marks_rows) / len(marks_rows), 1) if marks_rows else 0
    assignment_rows = [dict(row) for row in assignment_rows]
    for assignment in assignment_rows:
        assignment["status"] = assignment["display_status"]
    total_assignments = assignment_counts["total"] or 0
    submitted_assignments = assignment_counts["submitted"] or 0
    return render_template(
        "student/dashboard.html",
        student=student_data,
        attendance_rows=attendance_rows,
        daily_progress=daily_progress,
        marks_rows=marks_rows,
        assignment_rows=assignment_rows,
        upcoming_assignments=assignment_rows[:2],
        attendance_percent=attendance_percent,
        average_result=average_result,
        exam_average=exam_average,
        submitted_assignments=submitted_assignments,
        total_assignments=total_assignments,
        predicted_score=predicted_score,
        risk_level=risk_level,
        recommendation=recommendation,
        notices=notices,
    )


@app.route("/student/profile", methods=["GET", "POST"])
@student_required
def student_profile():
    user_id = session["user_id"]
    student = get_student_by_user_id(user_id)
    if request.method == "POST":
        conn = get_db()
        conn.execute(
            """
            UPDATE students
            SET name = ?, mobile = ?, department_id = ?, year = ?, division = ?, dob = ?,
                address = ?, gender = ?, admission_year = ?
            WHERE user_id = ?
            """,
            (
                request.form.get("name"),
                request.form.get("mobile"),
                request.form.get("department_id"),
                request.form.get("year"),
                request.form.get("division"),
                request.form.get("dob"),
                request.form.get("address"),
                request.form.get("gender"),
                request.form.get("admission_year"),
                user_id,
            ),
        )
        conn.commit()
        conn.close()
        flash("Profile updated successfully.", "success")
        return redirect(url_for("student_profile"))

    conn = get_db()
    departments = conn.execute("SELECT * FROM departments ORDER BY name").fetchall()
    student_data = get_student_full_data(student["id"])
    conn.close()
    return render_template("student/profile.html", student=student_data, departments=departments)


@app.route("/student/attendance")
@student_required
def student_attendance():
    student = get_student_by_user_id(session["user_id"])
    conn = get_db()
    rows = conn.execute(
        """
        SELECT a.*, s.name AS subject_name
        FROM attendance a
        INNER JOIN subjects s ON s.id = a.subject_id
        WHERE a.student_id = ?
        ORDER BY a.date DESC
        """,
        (student["id"],),
    ).fetchall()
    conn.close()
    return render_template("student/attendance.html", rows=rows)


@app.route("/student/marks")
@student_required
def student_marks():
    student = get_student_by_user_id(session["user_id"])
    conn = get_db()
    rows = conn.execute(
        """
        SELECT m.*, s.name AS subject_name
        FROM marks m
        INNER JOIN subjects s ON s.id = m.subject_id
        WHERE m.student_id = ?
        ORDER BY s.name
        """,
        (student["id"],),
    ).fetchall()
    conn.close()
    return render_template("student/marks.html", rows=rows)


@app.route("/student/assignments")
@student_required
def student_assignments():
    student = get_student_by_user_id(session["user_id"])
    conn = get_db()
    assignments = conn.execute(
        """
        SELECT a.*, s.name AS subject_name
        FROM assignments a
        INNER JOIN subjects s ON s.id = a.subject_id
        ORDER BY a.due_date ASC
        """
    ).fetchall()
    submissions = conn.execute(
        "SELECT assignment_id, status FROM assignment_submissions WHERE student_id = ?",
        (student["id"],),
    ).fetchall()
    conn.close()
    return render_template("student/assignments.html", assignments=assignments, submissions=submissions)


@app.route("/student/assignments/submit", methods=["POST"])
@student_required
def submit_assignment():
    assignment_id = request.form.get("assignment_id")
    student = get_student_by_user_id(session["user_id"])
    file = request.files.get("file")
    status = "Submitted"
    if file:
        filename = secure_filename(file.filename)
        upload_dir = os.path.join(app.config["UPLOAD_FOLDER"], "assignments")
        os.makedirs(upload_dir, exist_ok=True)
        file_path = os.path.join(upload_dir, filename)
        file.save(file_path)
    else:
        filename = None

    conn = get_db()
    conn.execute(
        "INSERT INTO assignment_submissions (assignment_id, student_id, file_name, status) VALUES (?, ?, ?, ?)",
        (assignment_id, student["id"], filename, status),
    )
    sync_student_progress(conn, student["id"])
    conn.commit()
    conn.close()
    flash("Assignment submitted successfully.", "success")
    return redirect(url_for("student_assignments"))


@app.route("/student/timetable")
@student_required
def student_timetable():
    conn = get_db()
    rows = conn.execute(
        """
        SELECT t.*, s.name AS subject_name, te.name AS teacher_name
        FROM timetable t
        INNER JOIN subjects s ON s.id = t.subject_id
        INNER JOIN teachers te ON te.id = t.teacher_id
        ORDER BY CASE t.day
            WHEN 'Monday' THEN 1
            WHEN 'Tuesday' THEN 2
            WHEN 'Wednesday' THEN 3
            WHEN 'Thursday' THEN 4
            WHEN 'Friday' THEN 5
            WHEN 'Saturday' THEN 6
            ELSE 7
        END, t.start_time
        """
    ).fetchall()
    conn.close()
    return render_template("student/timetable.html", rows=rows)


@app.route("/student/prediction")
@student_required
def student_prediction():
    student = get_student_by_user_id(session["user_id"])
    predicted_score, risk_level, recommendation = predict_student(student)
    return render_template("student/prediction.html", predicted_score=predicted_score, risk_level=risk_level, recommendation=recommendation)


@app.route("/student/recommendations")
@student_required
def student_recommendations():
    student = get_student_by_user_id(session["user_id"])
    preds = get_db().execute("SELECT * FROM recommendations WHERE student_id = ? ORDER BY id DESC", (student["id"],)).fetchall()
    return render_template("student/recommendations.html", recommendations=preds)


@app.route("/student/notices")
@student_required
def student_notices():
    conn = get_db()
    notices = conn.execute("SELECT * FROM notices ORDER BY id DESC").fetchall()
    conn.close()
    return render_template("student/notices.html", notices=notices)


@app.route("/student/events")
@student_required
def student_events():
    conn = get_db()
    events = conn.execute("SELECT * FROM events ORDER BY event_date ASC").fetchall()
    conn.close()
    return render_template("student/events.html", events=events)


@app.route("/api/admin/chart-data")
@admin_required
def admin_chart_data():
    stats = department_stats()
    departments = [item["department"] for item in stats]
    attendance = [float(item["avg_attendance"] or 0) for item in stats]
    marks = [float(item["avg_marks"] or 0) for item in stats]
    conn = get_db()
    students = conn.execute("SELECT * FROM students").fetchall()
    conn.close()
    risk = {"HIGH RISK": 0, "MEDIUM RISK": 0, "LOW RISK": 0}
    for student in students:
        score, level, _ = predict_student(dict(student))
        risk[level] = risk.get(level, 0) + 1
    return jsonify({"departments": departments, "attendance": attendance, "marks": marks, "risk": risk})


@app.route("/api/student/prediction")
@student_required
def api_prediction():
    student = get_student_by_user_id(session["user_id"])
    predicted_score, risk_level, recommendation = predict_student(student)
    return jsonify({"predicted_score": predicted_score, "risk_level": risk_level, "recommendation": recommendation})


if __name__ == "__main__":
    init_db()
    app.run(debug=True, host="127.0.0.1", port=5000)
