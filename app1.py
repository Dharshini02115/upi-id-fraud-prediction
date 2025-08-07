from flask import Flask, render_template, request, redirect, url_for, session, flash
import sqlite3, os, joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OrdinalEncoder

app = Flask(__name__)
app.secret_key = 'your_secret_key'

def init_db():
    if not os.path.exists('database.db'):
        conn = sqlite3.connect('database.db')
        c = conn.cursor()
        c.execute('''CREATE TABLE users (id INTEGER PRIMARY KEY, username TEXT UNIQUE, password TEXT)''')
        conn.commit()
        conn.close()

# Load model and encoder
model = joblib.load('rf_model.pkl')
encoder = joblib.load('encoder.pkl')

@app.route('/')
def home():
    return redirect(url_for('login'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        conn = sqlite3.connect('database.db')
        c = conn.cursor()
        try:
            c.execute("INSERT INTO users (username, password) VALUES (?, ?)", 
                      (request.form['username'], request.form['password']))
            conn.commit()
            flash('Registration successful.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Username already exists.', 'error')
        finally:
            conn.close()
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        conn = sqlite3.connect('database.db')
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE username = ? AND password = ?", 
                  (request.form['username'], request.form['password']))
        user = c.fetchone()
        conn.close()
        if user:
            session['username'] = request.form['username']
            return redirect(url_for('index'))
        flash('Invalid credentials.', 'error')
    return render_template('login.html')

@app.route('/index', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        data = {
            'trans_hour': int(request.form['trans_hour']),
            'trans_day': int(request.form['trans_day']),
            'trans_month': int(request.form['trans_month']),
            'trans_year': int(request.form['trans_year']),
            'category': request.form['category'],
            'upi_number': request.form['upi_number'],
            'age': int(request.form['age']),
            'trans_amount': float(request.form['trans_amount']),
            'state': request.form['state'],
            'zip': int(request.form['zip_code'])
        }

        input_df = pd.DataFrame([data])
        input_df[['upi_number', 'category', 'state']] = encoder.transform(input_df[['upi_number', 'category', 'state']])
        input_df = input_df[model.feature_names_in_]

        prediction = model.predict(input_df)[0]

        return render_template('result.html', pred_rf=prediction)
    return render_template('index.html')

if __name__ == '__main__':
    init_db()
    app.run(debug=True)