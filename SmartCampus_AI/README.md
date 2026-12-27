# SmartCampus AI

A final-year project starter for an Intelligent Campus Management & Student Performance Prediction System.

## Features
- Student and Admin login
- Student dashboard
- Attendance and marks
- Admin analytics dashboard
- At-risk student identification
- Random Forest ML prediction
- AI-style recommendations
- SQLite database for zero-configuration local development
- MySQL schema included for future migration

## Requirements
- Python 3.10+
- VS Code

## Run in VS Code

### Windows PowerShell
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Open:
http://127.0.0.1:5000

## Demo Login
Development-only demo credentials for local testing:
- Admin: `demo-admin` / `admin123`
- Student: `rahul` / `student123`

The login page does not display these credentials. New student accounts must be created through the registration form.

## Important
The included ML dataset is demonstration/synthetic data. Do not claim that its accuracy represents real college data. Replace it with anonymized real or properly collected data for the final evaluation.

## Suggested next upgrades
- Real MySQL integration
- CRUD for students/attendance/marks
- Faculty module
- Timetable
- Assignment upload
- Charts with Chart.js
- Resume/skill module
- Explainable AI (feature importance/SHAP)
- PDF report generation
- Deployment
