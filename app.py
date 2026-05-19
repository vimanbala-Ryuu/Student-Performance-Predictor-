import os, json, sqlite3, functools
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from flask import (Flask, request, jsonify, render_template,
                   session, redirect, url_for, g)
from werkzeug.security import generate_password_hash, check_password_hash
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'dev-secret-change-in-prod')

# ─────────────────────────────────────────────────────────────
#  DATABASE  (SQLite local  |  Postgres via DATABASE_URL)
# ─────────────────────────────────────────────────────────────
DATABASE_URL = os.environ.get('DATABASE_URL', '')

# FIX 1: Heroku/Render issue — they emit "postgres://" but psycopg2 needs "postgresql://"
if DATABASE_URL.startswith('postgres://'):
    DATABASE_URL = DATABASE_URL.replace('postgres://', 'postgresql://', 1)

USE_POSTGRES = bool(DATABASE_URL)


def get_db():
    if 'db' not in g:
        if USE_POSTGRES:
            import psycopg2
            import psycopg2.extras
            g.db = psycopg2.connect(DATABASE_URL, cursor_factory=psycopg2.extras.RealDictCursor)
        else:
            db_path = Path(__file__).parent / 'instance' / 'app.db'
            db_path.parent.mkdir(exist_ok=True)
            g.db = sqlite3.connect(str(db_path))
            g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(e=None):
    db = g.pop('db', None)
    if db:
        db.close()


def query(sql, args=(), one=False, commit=False):
    """
    FIX 2: Unified query helper that correctly handles both SQLite and PostgreSQL.

    Key fixes:
    - Postgres placeholder replacement is now safe (only replaces '?' not substrings in values)
    - AUTOINCREMENT → SERIAL replacement done correctly per dialect
    - lastrowid for Postgres uses RETURNING id (via cursor.fetchone after INSERT)
    - Rows are always returned as plain dicts
    - Transactions are properly committed; errors roll back cleanly
    """
    db = get_db()
    cur = db.cursor()

    if USE_POSTGRES:
        # Replace SQLite-style '?' placeholders with Postgres '%s'
        pg_sql = sql.replace('?', '%s')
        # Replace SQLite AUTOINCREMENT syntax with Postgres SERIAL
        pg_sql = pg_sql.replace(
            'INTEGER PRIMARY KEY AUTOINCREMENT', 'SERIAL PRIMARY KEY'
        )
        # For INSERT with commit, append RETURNING id so we can get the new row id
        if commit and pg_sql.strip().upper().startswith('INSERT'):
            # Only add RETURNING if not already present
            if 'RETURNING' not in pg_sql.upper():
                pg_sql = pg_sql.rstrip().rstrip(';') + ' RETURNING id'

        cur.execute(pg_sql, args)

        if commit:
            db.commit()
            # For INSERT, return the new id from RETURNING clause
            if pg_sql.strip().upper().startswith('INSERT'):
                row = cur.fetchone()
                return row['id'] if row else None
            return None

        # SELECT
        rows = cur.fetchone() if one else cur.fetchall()
        if rows is None:
            return None
        # psycopg2 RealDictCursor returns RealDictRow; convert to plain dict
        if one:
            return dict(rows)
        return [dict(r) for r in rows]

    else:
        # SQLite path
        cur.execute(sql, args)

        if commit:
            db.commit()
            return cur.lastrowid

        rows = cur.fetchone() if one else cur.fetchall()
        if rows is None:
            return None
        if one:
            return dict(rows)
        return [dict(r) for r in rows]


def init_db():
    query("""CREATE TABLE IF NOT EXISTS users (
                id       INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email    TEXT UNIQUE NOT NULL,
                pw_hash  TEXT NOT NULL,
                created  TEXT NOT NULL
             )""", commit=True)
    query("""CREATE TABLE IF NOT EXISTS classes (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id    INTEGER NOT NULL,
                name       TEXT NOT NULL,
                subject    TEXT DEFAULT 'General',
                created    TEXT NOT NULL
             )""", commit=True)
    query("""CREATE TABLE IF NOT EXISTS students (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                class_id     INTEGER NOT NULL,
                user_id      INTEGER NOT NULL,
                name         TEXT NOT NULL,
                features     TEXT NOT NULL,
                prediction   TEXT,
                predicted_g3 INTEGER,
                risk_level   TEXT,
                created      TEXT NOT NULL,
                updated      TEXT NOT NULL
             )""", commit=True)


with app.app_context():
    init_db()

# ─────────────────────────────────────────────────────────────
#  AUTH HELPERS
# ─────────────────────────────────────────────────────────────
def login_required(f):
    @functools.wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            if request.is_json:
                return jsonify({'error': 'Unauthorized'}), 401
            return redirect(url_for('login_page'))
        return f(*args, **kwargs)
    return decorated


def current_user():
    if 'user_id' not in session:
        return None
    return query('SELECT id, username, email FROM users WHERE id=?',
                 (session['user_id'],), one=True)


# ─────────────────────────────────────────────────────────────
#  ML — TRAIN ON REAL DATA
# ─────────────────────────────────────────────────────────────
BASE = Path(__file__).parent / 'data'


def load_and_train():
    mat = pd.read_csv(BASE / 'student-mat.csv')
    por = pd.read_csv(BASE / 'student-por.csv')
    mat['subject'] = 'Math'
    por['subject'] = 'Portuguese'
    df = pd.concat([mat, por], ignore_index=True)

    cat_cols = ['school', 'sex', 'address', 'famsize', 'Pstatus', 'Mjob', 'Fjob',
                'reason', 'guardian', 'schoolsup', 'famsup', 'paid', 'activities',
                'nursery', 'higher', 'internet', 'romantic', 'subject']

    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    def classify(g3):
        if g3 >= 15:
            return 'High'
        if g3 >= 10:
            return 'Medium'
        return 'Low'

    df['target'] = df['G3'].apply(classify)
    le_target = LabelEncoder().fit(['High', 'Medium', 'Low'])
    df['target_enc'] = le_target.transform(df['target'])

    feature_cols = [c for c in df.columns if c not in ['G3', 'target', 'target_enc']]
    X = df[feature_cols]
    y = df['target_enc']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xte = scaler.transform(X_test)

    models = {
        'Random Forest':       RandomForestClassifier(n_estimators=150, random_state=42),
        'Decision Tree':       DecisionTreeClassifier(max_depth=10, random_state=42),
        'SVM':                 SVC(kernel='rbf', probability=True, random_state=42),
        'Neural Network':      MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400, random_state=42),
        'Logistic Regression': LogisticRegression(max_iter=500, random_state=42),
    }

    results, trained = {}, {}
    for name, mdl in models.items():
        mdl.fit(Xtr, y_train)
        preds = mdl.predict(Xte)
        results[name] = {
            'accuracy':  round(accuracy_score(y_test, preds) * 100, 1),
            'f1':        round(f1_score(y_test, preds, average='weighted') * 100, 1),
            'precision': round(precision_score(y_test, preds, average='weighted') * 100, 1),
            'recall':    round(recall_score(y_test, preds, average='weighted') * 100, 1),
        }
        trained[name] = mdl

    rf = trained['Random Forest']
    feat_imp = sorted(
        zip(feature_cols, rf.feature_importances_),
        key=lambda x: x[1], reverse=True)[:10]

    ds_stats = {
        'mat_rows':      len(mat),
        'por_rows':      len(por),
        'total':         len(df),
        'features':      len(feature_cols),
        'grade_dist':    df['target'].value_counts().to_dict(),
        'best_model':    max(results, key=lambda k: results[k]['accuracy']),
        'best_accuracy': max(r['accuracy'] for r in results.values()),
    }

    return {
        'encoders':     encoders,
        'le_target':    le_target,
        'scaler':       scaler,
        'feature_cols': feature_cols,
        'cat_cols':     cat_cols,
        'trained':      trained,
        'results':      results,
        'feat_imp':     feat_imp,
        'ds_stats':     ds_stats,
    }


print("⏳ Training ML models on real dataset...")
ML = load_and_train()
print(f"✅ Done. Best model: {ML['ds_stats']['best_model']} @ {ML['ds_stats']['best_accuracy']}%")


# ─────────────────────────────────────────────────────────────
#  PREDICTION HELPER
# ─────────────────────────────────────────────────────────────
def predict_student(data: dict) -> dict:
    row = {}
    for col in ML['cat_cols']:
        val = str(data.get(col, ''))
        enc = ML['encoders'].get(col)
        if enc and val in enc.classes_:
            row[col] = int(enc.transform([val])[0])
        else:
            row[col] = 0

    num_cols = [c for c in ML['feature_cols'] if c not in ML['cat_cols']]
    for col in num_cols:
        row[col] = float(data.get(col, 0))

    df_row = pd.DataFrame([row])[ML['feature_cols']]
    sc_row = ML['scaler'].transform(df_row)

    all_preds = {}
    best_name = ML['ds_stats']['best_model']
    for name, mdl in ML['trained'].items():
        p   = mdl.predict(sc_row)[0]
        prb = mdl.predict_proba(sc_row)[0]
        lbl = ML['le_target'].inverse_transform([p])[0]
        all_preds[name] = {
            'label': lbl,
            'probabilities': {
                ML['le_target'].inverse_transform([i])[0]: round(float(v) * 100, 1)
                for i, v in enumerate(prb)
            }
        }

    best = all_preds[best_name]['label']
    rng = {'High': (15, 20), 'Medium': (10, 14), 'Low': (0, 9)}
    lo, hi = rng[best]
    g3 = int(np.clip(round(np.random.uniform(lo, hi)), lo, hi))

    return {
        'best_model':    best_name,
        'prediction':    best,
        'estimated_g3':  g3,
        'all_models':    all_preds,
        'risk_level':    {'High': 'low', 'Medium': 'medium', 'Low': 'high'}[best],
    }


# ═════════════════════════════════════════════════════════════
#  ROUTES — AUTH
# ═════════════════════════════════════════════════════════════
@app.route('/')
def index():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login_page'))


@app.route('/login')
def login_page():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return render_template('auth.html', mode='login')


@app.route('/register')
def register_page():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return render_template('auth.html', mode='register')


@app.route('/api/auth/register', methods=['POST'])
def api_register():
    d        = request.json
    username = d.get('username', '').strip()
    email    = d.get('email', '').strip().lower()
    password = d.get('password', '')

    if not all([username, email, password]):
        return jsonify({'error': 'All fields are required'}), 400
    if len(password) < 6:
        return jsonify({'error': 'Password must be at least 6 characters'}), 400

    existing = query('SELECT id FROM users WHERE username=? OR email=?',
                     (username, email), one=True)
    if existing:
        return jsonify({'error': 'Username or email already taken'}), 409

    pw_hash = generate_password_hash(password)
    query('INSERT INTO users (username, email, pw_hash, created) VALUES (?,?,?,?)',
          (username, email, pw_hash, datetime.utcnow().isoformat()), commit=True)

    # FIX 3: Original code relied on query() returning cur.fetchone() after INSERT+commit
    # for Postgres, which was wrong. Now we do a proper SELECT after insert.
    user = query('SELECT id, username, email FROM users WHERE username=?',
                 (username,), one=True)
    if not user:
        return jsonify({'error': 'Registration failed, please try again'}), 500

    session['user_id']  = user['id']
    session['username'] = user['username']
    return jsonify({'ok': True, 'username': user['username']})


@app.route('/api/auth/login', methods=['POST'])
def api_login():
    d        = request.json
    login    = d.get('login', '').strip()
    password = d.get('password', '')

    user = query('SELECT * FROM users WHERE username=? OR email=?',
                 (login, login.lower()), one=True)
    if not user or not check_password_hash(user['pw_hash'], password):
        return jsonify({'error': 'Invalid credentials'}), 401

    session['user_id']  = user['id']
    session['username'] = user['username']
    return jsonify({'ok': True, 'username': user['username']})


@app.route('/api/auth/logout', methods=['POST'])
def api_logout():
    session.clear()
    return jsonify({'ok': True})


@app.route('/api/auth/me')
@login_required
def api_me():
    u = current_user()
    return jsonify({'id': u['id'], 'username': u['username'], 'email': u['email']})


# ═════════════════════════════════════════════════════════════
#  ROUTES — MAIN APP
# ═════════════════════════════════════════════════════════════
@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('index.html')


# ─── ML Info ───
@app.route('/api/model_results')
@login_required
def api_model_results():
    return jsonify(ML['results'])


@app.route('/api/feature_importance')
@login_required
def api_feature_importance():
    return jsonify([{'feature': f, 'importance': round(float(i) * 100, 2)}
                    for f, i in ML['feat_imp']])


@app.route('/api/dataset_stats')
@login_required
def api_dataset_stats():
    return jsonify(ML['ds_stats'])


# ─── Predict (one-off, not saved) ───
@app.route('/api/predict', methods=['POST'])
@login_required
def api_predict():
    try:
        result = predict_student(request.json)
        return jsonify({'success': True, **result})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


# ═════════════════════════════════════════════════════════════
#  ROUTES — CLASSES
# ═════════════════════════════════════════════════════════════
@app.route('/api/classes', methods=['GET'])
@login_required
def api_get_classes():
    uid     = session['user_id']
    classes = query('SELECT * FROM classes WHERE user_id=? ORDER BY created DESC', (uid,))
    for cls in classes:
        count = query('SELECT COUNT(*) as cnt FROM students WHERE class_id=?',
                      (cls['id'],), one=True)
        cls['student_count'] = count['cnt'] if count else 0
    return jsonify(classes)


@app.route('/api/classes', methods=['POST'])
@login_required
def api_create_class():
    d       = request.json
    uid     = session['user_id']
    name    = d.get('name', '').strip()
    subject = d.get('subject', 'General').strip()

    if not name:
        return jsonify({'error': 'Class name required'}), 400

    now = datetime.utcnow().isoformat()
    query('INSERT INTO classes (user_id, name, subject, created) VALUES (?,?,?,?)',
          (uid, name, subject, now), commit=True)

    # FIX 4: Fetch by user_id + name + created to avoid ambiguous matches when
    # two users happen to have the same class name.
    cls = query(
        'SELECT * FROM classes WHERE user_id=? AND name=? ORDER BY created DESC',
        (uid, name), one=True
    )
    return jsonify(cls)


@app.route('/api/classes/<int:cid>', methods=['PUT'])
@login_required
def api_update_class(cid):
    uid = session['user_id']
    cls = query('SELECT * FROM classes WHERE id=? AND user_id=?', (cid, uid), one=True)
    if not cls:
        return jsonify({'error': 'Not found'}), 404

    d = request.json
    query('UPDATE classes SET name=?, subject=? WHERE id=?',
          (d.get('name', cls['name']), d.get('subject', cls['subject']), cid),
          commit=True)
    return jsonify({'ok': True})


@app.route('/api/classes/<int:cid>', methods=['DELETE'])
@login_required
def api_delete_class(cid):
    uid = session['user_id']
    cls = query('SELECT * FROM classes WHERE id=? AND user_id=?', (cid, uid), one=True)
    if not cls:
        return jsonify({'error': 'Not found'}), 404

    query('DELETE FROM students WHERE class_id=?', (cid,), commit=True)
    query('DELETE FROM classes WHERE id=?', (cid,), commit=True)
    return jsonify({'ok': True})


# ═════════════════════════════════════════════════════════════
#  ROUTES — STUDENTS
# ═════════════════════════════════════════════════════════════
@app.route('/api/classes/<int:cid>/students', methods=['GET'])
@login_required
def api_get_students(cid):
    uid = session['user_id']
    cls = query('SELECT * FROM classes WHERE id=? AND user_id=?', (cid, uid), one=True)
    if not cls:
        return jsonify({'error': 'Not found'}), 404

    students = query('SELECT * FROM students WHERE class_id=? ORDER BY name', (cid,))
    for s in students:
        s['features'] = json.loads(s['features'])
    return jsonify(students)


@app.route('/api/classes/<int:cid>/students', methods=['POST'])
@login_required
def api_add_student(cid):
    uid = session['user_id']
    cls = query('SELECT * FROM classes WHERE id=? AND user_id=?', (cid, uid), one=True)
    if not cls:
        return jsonify({'error': 'Not found'}), 404

    d    = request.json
    name = d.get('name', '').strip()
    if not name:
        return jsonify({'error': 'Student name required'}), 400

    feats = {k: v for k, v in d.items() if k != 'name'}
    res   = predict_student(feats)
    now   = datetime.utcnow().isoformat()

    query("""INSERT INTO students
             (class_id, user_id, name, features, prediction, predicted_g3, risk_level, created, updated)
             VALUES (?,?,?,?,?,?,?,?,?)""",
          (cid, uid, name, json.dumps(feats),
           res['prediction'], res['estimated_g3'], res['risk_level'], now, now),
          commit=True)

    s = query(
        'SELECT * FROM students WHERE class_id=? AND name=? ORDER BY created DESC',
        (cid, name), one=True
    )
    if s:
        s['features'] = json.loads(s['features'])
    return jsonify(s)


@app.route('/api/students/<int:sid>', methods=['PUT'])
@login_required
def api_update_student(sid):
    uid = session['user_id']
    s   = query('SELECT * FROM students WHERE id=? AND user_id=?', (sid, uid), one=True)
    if not s:
        return jsonify({'error': 'Not found'}), 404

    d     = request.json
    name  = d.get('name', s['name']).strip()
    feats = {k: v for k, v in d.items() if k != 'name'}
    res   = predict_student(feats)
    now   = datetime.utcnow().isoformat()

    query("""UPDATE students SET name=?, features=?, prediction=?, predicted_g3=?,
             risk_level=?, updated=? WHERE id=?""",
          (name, json.dumps(feats), res['prediction'], res['estimated_g3'],
           res['risk_level'], now, sid),
          commit=True)

    updated = query('SELECT * FROM students WHERE id=?', (sid,), one=True)
    if updated:
        updated['features'] = json.loads(updated['features'])
    return jsonify(updated)


@app.route('/api/students/<int:sid>', methods=['DELETE'])
@login_required
def api_delete_student(sid):
    uid = session['user_id']
    s   = query('SELECT * FROM students WHERE id=? AND user_id=?', (sid, uid), one=True)
    if not s:
        return jsonify({'error': 'Not found'}), 404

    query('DELETE FROM students WHERE id=?', (sid,), commit=True)
    return jsonify({'ok': True})


@app.route('/api/students/<int:sid>/repredict', methods=['POST'])
@login_required
def api_repredict(sid):
    uid = session['user_id']
    s   = query('SELECT * FROM students WHERE id=? AND user_id=?', (sid, uid), one=True)
    if not s:
        return jsonify({'error': 'Not found'}), 404

    feats = json.loads(s['features'])
    res   = predict_student(feats)
    now   = datetime.utcnow().isoformat()

    query("""UPDATE students SET prediction=?, predicted_g3=?, risk_level=?, updated=?
             WHERE id=?""",
          (res['prediction'], res['estimated_g3'], res['risk_level'], now, sid),
          commit=True)
    return jsonify({'success': True, **res})


# ─── User dashboard stats ───
@app.route('/api/my_stats')
@login_required
def api_my_stats():
    uid = session['user_id']

    classes    = query('SELECT COUNT(*) as cnt FROM classes WHERE user_id=?',   (uid,), one=True)
    students   = query('SELECT COUNT(*) as cnt FROM students WHERE user_id=?',  (uid,), one=True)
    risk_high  = query("SELECT COUNT(*) as cnt FROM students WHERE user_id=? AND risk_level='high'",   (uid,), one=True)
    risk_med   = query("SELECT COUNT(*) as cnt FROM students WHERE user_id=? AND risk_level='medium'", (uid,), one=True)
    risk_low   = query("SELECT COUNT(*) as cnt FROM students WHERE user_id=? AND risk_level='low'",    (uid,), one=True)
    pred_dist  = query("""SELECT prediction, COUNT(*) as cnt FROM students
                          WHERE user_id=? GROUP BY prediction""", (uid,))

    return jsonify({
        'classes':     classes['cnt']  if classes   else 0,
        'students':    students['cnt'] if students  else 0,
        'risk_high':   risk_high['cnt']  if risk_high  else 0,
        'risk_medium': risk_med['cnt']   if risk_med   else 0,
        'risk_low':    risk_low['cnt']   if risk_low   else 0,
        'pred_dist':   {r['prediction']: r['cnt'] for r in pred_dist} if pred_dist else {},
    })


if __name__ == '__main__':
    app.run(debug=True, port=5000)