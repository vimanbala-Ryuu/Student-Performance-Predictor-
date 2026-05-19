# EduPredict — Student Performance Prediction

ML-powered student analytics dashboard with authentication, class management, and real UCI dataset training.

## Project Structure

```
student_performance/
├── app.py                    ← Flask backend (ML + Auth + API)
├── data/
│   ├── student-mat.csv       ← UCI Math dataset (395 students)
│   └── student-por.csv       ← UCI Portuguese dataset (649 students)
├── templates/
│   ├── auth.html             ← Login / Register page
│   └── index.html            ← Main dashboard
├── static/
│   ├── css/style.css
│   └── js/app.js
└── instance/
    └── app.db                ← SQLite DB (auto-created on first run)
```

## Local Setup

```bash
# 1. Install dependencies
pip install flask scikit-learn pandas numpy werkzeug

# 2. Run
python app.py

# 3. Open browser
http://localhost:5000
```

- First run trains all 5 ML models on the real UCI datasets (~5-10 seconds)
- SQLite DB is created automatically at instance/app.db
- Register an account, then log in

## Deployment (Neon PostgreSQL)

Set environment variables before running:

```bash
export DATABASE_URL="postgresql://user:password@host/dbname"  # Neon connection string
export SECRET_KEY="your-random-secret-key"
pip install psycopg2-binary
python app.py
```

When `DATABASE_URL` is set, the app automatically uses PostgreSQL instead of SQLite.

## Features

| Feature | Description |
|---|---|
| **Auth** | Register / Login with hashed passwords (werkzeug) |
| **Dashboard** | Live stats from your own data + ML model charts |
| **Predict** | One-off prediction using all 5 models |
| **My Classes** | Create classes, add/edit/delete students, auto-predict performance |
| **ML Models** | Accuracy, F1, Precision, Recall for all 5 models |
| **Feature Insights** | Top 10 feature importances from Random Forest |

## ML Models

| Model | ~Accuracy |
|---|---|
| Random Forest | ~86% |
| SVM | ~86% |
| Neural Network | ~84% |
| Logistic Regression | ~85% |
| Decision Tree | ~80% |

Trained on combined Math + Portuguese datasets (1,044 records, 33 features).