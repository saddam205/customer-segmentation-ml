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
            print("[+] Dependencies installed successfully!")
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
        print(f"[+] Created directory: {directory}")

    # Define all file contents
    files_content = {
        # --- APP.PY ---
        f'{PROJECT_NAME}/app.py': '''from flask import Flask, render_template, request, redirect, url_for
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
    print("[*] Starting Web Vulnerability Scanner...")
    print("[*] Access the application at: http://127.0.0.1:5000")
    print("[*] Press Ctrl+C to stop the server")
    app.run(host='0.0.0.0', port=5000, debug=True)''',

        # --- DATABASE.PY ---
        f'{PROJECT_NAME}/database.py': '''import sqlite3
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
    print("[+] Database initialized successfully")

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
        f'{PROJECT_NAME}/scanner.py': '''import requests
from bs4 import BeautifulSoup
import database
import re
from urllib.parse import urljoin

class VulnerabilityScanner:
    def __init__(self, target_url):
        self.target_url = target_url
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })

    def scan(self):
        try:
            print(f"[*] Scanning {self.target_url}...")
            res = self.session.get(self.target_url, timeout=10)
            soup = BeautifulSoup(res.text, 'html.parser')
            title = soup.title.string if soup.title else "No Title"
            wid = database.add_website(self.target_url, res.status_code, title)

            # 1. Header Checks
            headers = {'X-Frame-Options': 'Clickjacking', 
                      'Content-Security-Policy': 'CSP',
                      'X-XSS-Protection': 'XSS Protection'}
            for h, name in headers.items():
                if h not in res.headers:
                    database.add_vulnerability(wid, f"Missing {name}", "Low", f"Missing {h} header", "HTTP Headers")

            # 2. Basic XSS Check
            if "<script>" in res.text.lower():
                 database.add_vulnerability(wid, "Potential XSS", "Medium", "Script tags detected in response", "Page Body")
            
            # 3. Sensitive Data Exposure
            patterns = [r'api_key', r'password', r'secret', r'token']
            for p in patterns:
                if re.search(p, res.text, re.I):
                    database.add_vulnerability(wid, "Sensitive Info Exposure", "High", f"Found keyword: {p}", "Page Body")
                    
            print(f"[+] Scan completed for {self.target_url}")
        except Exception as e:
            print(f"[!] Error scanning {self.target_url}: {e}")
            database.add_website(self.target_url, None, None)''',

        # --- INDEX.HTML ---
        f'{PROJECT_NAME}/templates/index.html': '''<!DOCTYPE html>
<html>
<head>
    <title>VulnScanner</title>
    <link rel="stylesheet" href="{{ url_for('static', filename='style.css') }}">
    <meta name="viewport" content="width=device-width, initial-scale=1">
</head>
<body>
    <div class="container">
        <h1>🔍 Web Vulnerability Scanner</h1>
        <div class="card">
            <h3>Quick Scan</h3>
            <form action="/scan" method="POST">
                <input type="url" name="url" placeholder="http://example.com" required>
                <button type="submit">Start Scan</button>
            </form>
            <p class="note">Enter a website URL to scan for vulnerabilities</p>
        </div>
        
        <hr>
        
        <h3>Scan History</h3>
        {% if websites %}
            {% for site in websites %}
            <div class="card history-item">
                <div class="site-header">
                    <strong>{{ site[1] }}</strong>
                    <span class="status {{ 'success' if site[3] and site[3] == 200 else 'warning' }}">
                        {{ site[3] if site[3] else 'N/A' }}
                    </span>
                </div>
                <p><strong>Title:</strong> {{ site[4] if site[4] else 'No title' }}</p>
                <p><strong>Scanned:</strong> {{ site[2] if site[2] else 'Unknown' }}</p>
                <a href="/results/{{ site[0] }}" class="btn">View Results</a>
            </div>
            {% endfor %}
        {% else %}
            <p>No scan history yet. Start your first scan!</p>
        {% endif %}
        
        <br>
        <a href="/clear" class="clear-btn" onclick="return confirm('Clear all scan results?')">Clear History</a>
    </div>
</body>
</html>''',

        # --- RESULTS.HTML ---
        f'{PROJECT_NAME}/templates/results.html': '''<!DOCTYPE html>
<html>
<head>
    <title>Scan Results</title>
    <link rel="stylesheet" href="{{ url_for('static', filename='style.css') }}">
</head>
<body>
    <div class="container">
        <h1>Scan Results for {{ website[1] }}</h1>
        <a href="/" class="back-btn">← Back Home</a>
        
        <div class="info-card">
            <h3>Website Information</h3>
            <p><strong>URL:</strong> {{ website[1] }}</p>
            <p><strong>Status Code:</strong> {{ website[3] if website[3] else 'N/A' }}</p>
            <p><strong>Title:</strong> {{ website[4] if website[4] else 'No title' }}</p>
            <p><strong>Scan Date:</strong> {{ website[2] if website[2] else 'Unknown' }}</p>
        </div>
        
        {% if vulnerabilities %}
            <h2>Detected Vulnerabilities ({{ vulnerabilities|length }})</h2>
            {% for v in vulnerabilities %}
            <div class="vuln-card severity-{{ v[3].lower() if v[3] else 'unknown' }}">
                <h3>{{ v[2] }}</h3>
                <span class="severity-badge">{{ v[3] if v[3] else 'Unknown' }}</span>
                <p>{{ v[4] }}</p>
                <code>Location: {{ v[5] }}</code>
            </div>
            {% endfor %}
        {% else %}
            <div class="no-vuln">
                <h3>✅ No Vulnerabilities Detected</h3>
                <p>Basic security checks passed. Note: This is not a comprehensive security audit.</p>
            </div>
        {% endif %}
    </div>
</body>
</html>''',

        # --- SCAN.HTML ---
        f'{PROJECT_NAME}/templates/scan.html': '''<!DOCTYPE html>
<html>
<head>
    <title>Scan Initiated</title>
    <link rel="stylesheet" href="{{ url_for('static', filename='style.css') }}">
</head>
<body>
    <div class="container">
        <h1>Scan Initiated!</h1>
        <div class="card">
            <p>Scanning has started in the background...</p>
            <p>You will be redirected to the homepage in a few seconds.</p>
            <div class="loading"></div>
        </div>
        <script>
            setTimeout(function(){ 
                window.location.href = "/"; 
            }, 3000);
        </script>
    </div>
</body>
</html>''',

        # --- STYLE.CSS ---
        f'{PROJECT_NAME}/static/style.css': '''* {
    margin: 0;
    padding: 0;
    box-sizing: border-box;
}

body {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    min-height: 100vh;
    padding: 20px;
}

.container {
    max-width: 800px;
    margin: auto;
    background: white;
    padding: 30px;
    border-radius: 12px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.2);
}

h1 {
    color: #1a2980;
    margin-bottom: 20px;
    text-align: center;
}

h2, h3 {
    color: #333;
    margin: 20px 0 10px 0;
}

.card {
    background: #f8f9fa;
    border: 1px solid #e3e3e3;
    padding: 20px;
    margin-bottom: 20px;
    border-radius: 8px;
    transition: transform 0.3s;
}

.card:hover {
    transform: translateY(-2px);
}

input[type="url"] {
    width: 100%;
    padding: 12px;
    border: 2px solid #ddd;
    border-radius: 6px;
    font-size: 16px;
    margin-bottom: 10px;
}

input[type="url"]:focus {
    border-color: #667eea;
    outline: none;
}

button {
    padding: 12px 30px;
    background: linear-gradient(135deg, #667eea, #764ba2);
    color: white;
    border: none;
    border-radius: 6px;
    cursor: pointer;
    font-size: 16px;
    font-weight: bold;
    transition: transform 0.3s;
}

button:hover {
    transform: translateY(-2px);
}

.back-btn, .btn, .clear-btn {
    display: inline-block;
    padding: 10px 20px;
    background: #6c757d;
    color: white;
    text-decoration: none;
    border-radius: 6px;
    margin: 5px;
    transition: background 0.3s;
}

.back-btn:hover, .btn:hover {
    background: #5a6268;
}

.clear-btn {
    background: #dc3545;
}

.clear-btn:hover {
    background: #c82333;
}

.history-item {
    border-left: 4px solid #007bff;
}

.site-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
}

.status {
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 14px;
    font-weight: bold;
}

.status.success {
    background: #d4edda;
    color: #155724;
}

.status.warning {
    background: #fff3cd;
    color: #856404;
}

.vuln-card {
    border-left: 5px solid #ddd;
    margin: 15px 0;
    padding: 15px;
}

.vuln-card.severity-high {
    border-left-color: #dc3545;
    background: #f8d7da;
}

.vuln-card.severity-medium {
    border-left-color: #ffc107;
    background: #fff3cd;
}

.vuln-card.severity-low {
    border-left-color: #28a745;
    background: #d4edda;
}

.severity-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: bold;
    margin-left: 10px;
    text-transform: uppercase;
}

.no-vuln {
    background: #d4edda;
    border: 1px solid #c3e6cb;
    color: #155724;
    padding: 20px;
    border-radius: 8px;
    text-align: center;
}

.note {
    color: #666;
    font-size: 14px;
    margin-top: 10px;
}

.loading {
    width: 40px;
    height: 40px;
    border: 4px solid #f3f3f3;
    border-top: 4px solid #3498db;
    border-radius: 50%;
    animation: spin 1s linear infinite;
    margin: 20px auto;
}

@keyframes spin {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}

hr {
    border: none;
    border-top: 2px solid #eee;
    margin: 30px 0;
}

@media (max-width: 600px) {
    .container {
        padding: 15px;
    }
    
    input[type="url"] {
        width: 100%;
    }
    
    button {
        width: 100%;
    }
}'''
    }

    # Create all files
    for path, content in files_content.items():
        try:
            with open(path, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"[+] Created file: {path}")
        except Exception as e:
            print(f"[!] Error creating {path}: {e}")
    
    print("[+] Project structure created successfully!")

def run_app():
    """Start the Flask application"""
    print("\n" + "="*50)
    print("🔥 WEB VULNERABILITY SCANNER READY")
    print("👉 Access at: http://127.0.0.1:5000")
    print("👉 Press Ctrl+C to stop the server")
    print("="*50 + "\n")
    try:
        os.chdir(PROJECT_NAME)
        subprocess.run([sys.executable, "app.py"])
    except KeyboardInterrupt:
        print("\n[!] Server stopped by user")
    except Exception as e:
        print(f"[!] Error running application: {e}")

if __name__ == "__main__":
    print("\n" + "="*50)
    print("🌐 WEB VULNERABILITY SCANNER - SETUP")
    print("="*50 + "\n")
    
    # 1. Dependency Check
    missing = check_dependencies()
    if missing:
        print(f"[*] Found missing packages: {', '.join(missing)}")
        if not install_dependencies(missing):
            print("[!] Critical: Could not install dependencies.")
            print("[!] Please install manually: pip install flask requests beautifulsoup4")
            sys.exit(1)
    else:
        print("[+] All dependencies are already installed!")
    
    # 2. Setup Files
    create_project_structure()
    
    # 3. Launch
    run_app()