#!/usr/bin/env python3
"""
Web Vulnerability Scanner - Fixed Full Setup and Runner Script
This script creates the environment, files, and launches the Flask server.
"""

import os
import sys
import subprocess
import sqlite3
from pathlib import Path

# --- Configuration ---
PROJECT_NAME = "web-vuln-scanner"
DB_NAME = "vuln_scanner.db"

def check_dependencies():
    """Check if required packages are installed"""
    required_packages = ['flask', 'requests', 'beautifulsoup4']
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing_packages.append(package)
    return missing_packages

def install_dependencies(missing_packages):
    """Install missing Python packages"""
    if missing_packages:
        print(f"[*] Installing missing packages: {', '.join(missing_packages)}")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install"] + missing_packages)
            return True
        except Exception as e:
            print(f"[!] Error installing dependencies: {e}")
            return False
    return True

def create_project_structure():
    """Create the project directory structure and files"""
    print("[*] Creating project structure...")
    
    directories = [
        PROJECT_NAME,
        f'{PROJECT_NAME}/templates',
        f'{PROJECT_NAME}/static'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)

    files_content = {
        # --- APP.PY ---
        f'{PROJECT_NAME}/app.py': r'''from flask import Flask, render_template, request, redirect, url_for
import scanner
import database
import threading
import sqlite3

app = Flask(__name__)
database.init_db()

@app.route('/')
def index():
    websites = database.get_all_websites()
    return render_template('index.html', websites=websites)

@app.route('/scan', methods=['GET', 'POST'])
def scan_page():
    if request.method == 'POST':
        url = request.form.get('url')
        if url:
            if not url.startswith(('http://', 'https://')):
                url = 'http://' + url
            thread = threading.Thread(target=run_scan, args=(url,))
            thread.daemon = True
            thread.start()
            return redirect(url_for('index'))
    return render_template('scan.html')

def run_scan(url):
    scanner_obj = scanner.VulnerabilityScanner(url)
    scanner_obj.scan()

@app.route('/results/<int:website_id>')
def show_results(website_id):
    website = database.get_website_by_id(website_id)
    vulnerabilities = database.get_vulnerabilities(website_id)
    return render_template('results.html', website=website, vulnerabilities=vulnerabilities)

@app.route('/clear')
def clear_database():
    conn = sqlite3.connect('vuln_scanner.db')
    cursor = conn.cursor()
    cursor.execute('DELETE FROM websites')
    cursor.execute('DELETE FROM vulnerabilities')
    conn.commit()
    conn.close()
    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)''',

        # --- DATABASE.PY ---
        f'{PROJECT_NAME}/database.py': r'''import sqlite3
from datetime import datetime

def init_db():
    conn = sqlite3.connect('vuln_scanner.db')
    cursor = conn.cursor()
    cursor.execute("""CREATE TABLE IF NOT EXISTS websites (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        url TEXT NOT NULL,
        scan_date TIMESTAMP,
        status_code INTEGER,
        title TEXT
    )""")
    cursor.execute("""CREATE TABLE IF NOT EXISTS vulnerabilities (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        website_id INTEGER,
        vulnerability_type TEXT NOT NULL,
        severity TEXT,
        description TEXT,
        location TEXT,
        FOREIGN KEY (website_id) REFERENCES websites (id)
    )""")
    conn.commit()
    conn.close()

def add_website(url, status_code=None, title=None):
    conn = sqlite3.connect('vuln_scanner.db')
    cursor = conn.cursor()
    cursor.execute("INSERT INTO websites (url, scan_date, status_code, title) VALUES (?, ?, ?, ?)",
                   (url, datetime.now(), status_code, title))
    conn.commit()
    wid = cursor.lastrowid
    conn.close()
    return wid

def add_vulnerability(website_id, v_type, severity, desc, loc):
    conn = sqlite3.connect('vuln_scanner.db')
    cursor = conn.cursor()
    cursor.execute("INSERT INTO vulnerabilities (website_id, vulnerability_type, severity, description, location) VALUES (?, ?, ?, ?, ?)",
                   (website_id, v_type, severity, desc, loc))
    conn.commit()
    conn.close()

def get_all_websites():
    conn = sqlite3.connect('vuln_scanner.db')
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM websites ORDER BY id DESC')
    res = cursor.fetchall()
    conn.close()
    return res

def get_vulnerabilities(wid):
    conn = sqlite3.connect('vuln_scanner.db')
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM vulnerabilities WHERE website_id = ?', (wid,))
    res = cursor.fetchall()
    conn.close()
    return res

def get_website_by_id(wid):
    conn = sqlite3.connect('vuln_scanner.db')
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM websites WHERE id = ?', (wid,))
    res = cursor.fetchone()
    conn.close()
    return res''',

        # --- SCANNER.PY ---
        f'{PROJECT_NAME}/scanner.py': r'''import requests
from bs4 import BeautifulSoup
import database
import re
from urllib.parse import urljoin

class VulnerabilityScanner:
    def __init__(self, target_url):
        self.target_url = target_url
        self.session = requests.Session()

    def scan(self):
        try:
            res = self.session.get(self.target_url, timeout=10)
            soup = BeautifulSoup(res.text, 'html.parser')
            title = soup.title.string if soup.title else "No Title"
            wid = database.add_website(self.target_url, res.status_code, title)

            # 1. Header Checks
            headers = {'X-Frame-Options': 'Clickjacking', 'Content-Security-Policy': 'CSP'}
            for h, name in headers.items():
                if h not in res.headers:
                    database.add_vulnerability(wid, f"Missing {name}", "Low", f"Missing {h} header", "Headers")

            # 2. Basic XSS Check
            if "<script>" in res.text:
                 database.add_vulnerability(wid, "Potential XSS", "Medium", "Script tags detected", "Body")
            
            # 3. Sensitive Data Exposure
            patterns = [r'api_key', r'password', r'secret']
            for p in patterns:
                if re.search(p, res.text, re.I):
                    database.add_vulnerability(wid, "Sensitive Info", "High", f"Found keyword: {p}", "Body")
                    
        except Exception as e:
            print(f"Error: {e}")''',

        # --- INDEX.HTML ---
        f'{PROJECT_NAME}/templates/index.html': r'''<!DOCTYPE html>
<html>
<head>
    <title>VulnScanner</title>
    <link rel="stylesheet" href="{{ url_for('static', filename='style.css') }}">
</head>
<body>
    <div class="container">
        <h1>🔍 Web Vulnerability Scanner</h1>
        <div class="card">
            <form action="/scan" method="POST">
                <input type="url" name="url" placeholder="http://example.com" required>
                <button type="submit">Start Scan</button>
            </form>
        </div>
        <hr>
        <h3>Scan History</h3>
        {% for site in websites %}
        <div class="card">
            <strong>{{ site[1] }}</strong> ({{ site[3] }})
            <br><small>{{ site[2] }}</small>
            <br><a href="/results/{{ site[0] }}">View Vulnerabilities</a>
        </div>
        {% endfor %}
        <br>
        <a href="/clear" style="color:red">Clear History</a>
    </div>
</body>
</html>''',

        # --- RESULTS.HTML ---
        f'{PROJECT_NAME}/templates/results.html': r'''<!DOCTYPE html>
<html>
<head><title>Scan Results</title><link rel="stylesheet" href="{{ url_for('static', filename='style.css') }}"></head>
<body>
    <div class="container">
        <h1>Results for {{ website[1] }}</h1>
        <a href="/">← Back Home</a>
        {% for v in vulnerabilities %}
        <div class="card" style="border-left: 5px solid red;">
            <h3>{{ v[2] }} [{{ v[3] }}]</h3>
            <p>{{ v[4] }}</p>
            <code>Location: {{ v[5] }}</code>
        </div>
        {% endfor %}
    </div>
</body>
</html>''',

        # --- SCAN.HTML ---
        f'{PROJECT_NAME}/templates/scan.html': r'''<!DOCTYPE html>
<html>
<head><title>Scanning...</title><link rel="stylesheet" href="{{ url_for('static', filename='style.css') }}"></head>
<body>
    <div class="container"><h1>Scan Initiated</h1><p>Returning to home...</p>
    <script>setTimeout(function(){ window.location.href = "/"; }, 2000);</script>
    </div>
</body>
</html>''',

        # --- STYLE.CSS ---
        f'{PROJECT_NAME}/static/style.css': r'''
        body { font-family: 'Segoe UI', sans-serif; background: #f0f2f5; padding: 20px; }
        .container { max-width: 800px; margin: auto; background: white; padding: 30px; border-radius: 12px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }
        .card { background: #fafafa; border: 1px solid #eee; padding: 15px; margin-bottom: 15px; border-radius: 8px; }
        input[type="url"] { width: 70%; padding: 10px; border-radius: 5px; border: 1px solid #ccc; }
        button { padding: 10px 20px; background: #007bff; color: white; border: none; border-radius: 5px; cursor: pointer; }
        '''
    }

    for path, content in files_content.items():
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)
    print("[+] Files created successfully.")

def run_app():
    """Start the Flask application"""
    print("\n" + "="*50)
    print("🔥 SCANNER READY")
    print("👉 URL: http://127.0.0.1:5000")
    print("="*50 + "\n")
    os.chdir(PROJECT_NAME)
    subprocess.run([sys.executable, "app.py"])

if __name__ == "__main__":
    # 1. Dependency Check
    missing = check_dependencies()
    if missing:
        if not install_dependencies(missing):
            print("[!] Critical: Could not install dependencies. Exit.")
            sys.exit(1)
            
    # 2. Setup Files
    create_project_structure()
    
    # 3. Launch
    run_app()