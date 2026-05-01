import os
import re
import socket
import threading
import logging
import ipaddress
import sqlite3
import secrets
import requests
from urllib.parse import urlparse, urljoin
from datetime import datetime
import time
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from flask_wtf.csrf import CSRFProtect
from bs4 import BeautifulSoup

# Configure logging
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# --- CONFIGURATION ---

# Security: Generate a secret key if not in environment
secret_key = os.environ.get('SECRET_KEY')
if not secret_key:
    secret_key = secrets.token_hex(32)
    logger.warning("Using auto-generated secret key for development. Set SECRET_KEY env var for production.")
    
app.secret_key = secret_key
# Enable CSRF Protection
csrf = CSRFProtect(app)
# Security: Disable debug mode in production
app.config['DEBUG'] = os.environ.get('FLASK_DEBUG', 'False').lower() == 'true'

# Store active scans to prevent duplicates
active_scans = {}
scan_lock = threading.Lock()

# Impact map for vulnerability descriptions
IMPACT_MAP = {
    "Missing CSP": "High - Allows Cross-Site Scripting (XSS) and data injection.",
    "Sensitive Info Exposure": "Critical - Direct leakage of credentials or API keys.",
    "SQL Injection Pattern": "Critical - Could allow full database access.",
    "Clickjacking Risk": "Medium - Allows attackers to overlay malicious frames."
}

# --- DATABASE FUNCTIONS ---

def init_db():
    """Initialize the database with required tables."""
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
    """Add a website to the database."""
    conn = sqlite3.connect('vuln_scanner.db')
    cursor = conn.cursor()
    cursor.execute("INSERT INTO websites (url, scan_date, status_code, title) VALUES (?, ?, ?, ?)",
                   (url, datetime.now(), status_code, title))
    conn.commit()
    wid = cursor.lastrowid
    conn.close()
    return wid

def add_vulnerability(website_id, v_type, severity, desc, loc):
    """Add a vulnerability finding to the database."""
    conn = sqlite3.connect('vuln_scanner.db')
    cursor = conn.cursor()
    cursor.execute("INSERT INTO vulnerabilities (website_id, vulnerability_type, severity, description, location) VALUES (?, ?, ?, ?, ?)",
                   (website_id, v_type, severity, desc, loc))
    conn.commit()
    conn.close()

def clear_all_data():
    """Wipes all scan history."""
    conn = sqlite3.connect('vuln_scanner.db')
    cursor = conn.cursor()
    try:
        # Delete vulnerabilities first (Foreign Key constraint)
        cursor.execute("DELETE FROM vulnerabilities")
        cursor.execute("DELETE FROM websites")
        # Reset IDs back to 1
        cursor.execute("DELETE FROM sqlite_sequence WHERE name='vulnerabilities'")
        cursor.execute("DELETE FROM sqlite_sequence WHERE name='websites'")
        conn.commit()
    except Exception as e:
        logger.error(f"Database reset error: {e}")
        raise
    finally:
        conn.close()

def get_all_websites():
    """Retrieve all websites from database."""
    conn = sqlite3.connect('vuln_scanner.db')
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM websites ORDER BY id DESC')
    res = cursor.fetchall()
    conn.close()
    return res

def get_vulnerabilities(wid):
    """Get vulnerabilities for a specific website."""
    conn = sqlite3.connect('vuln_scanner.db')
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM vulnerabilities WHERE website_id = ?', (wid,))
    res = cursor.fetchall()
    conn.close()
    return res

def get_website_by_id(wid):
    """Get website by ID."""
    conn = sqlite3.connect('vuln_scanner.db')
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM websites WHERE id = ?', (wid,))
    res = cursor.fetchone()
    conn.close()
    return res

# --- SCANNER CLASS ---

class VulnerabilityScanner:
    def __init__(self, target_url):
        self.target_url = target_url
        self.session = requests.Session()
        # Custom User-Agent to avoid simple bot blockers
        self.session.headers.update({'User-Agent': 'Mozilla/5.0 (Security-Scanner-v2)'})
        self.timeout = 15

    def scan(self):
        """Main scanning function."""
        try:
            res = self.session.get(self.target_url, timeout=self.timeout, verify=True)
            soup = BeautifulSoup(res.text, 'html.parser')
            title = soup.title.string if soup.title else "No Title"
            wid = add_website(self.target_url, res.status_code, title)

            # 1. Advanced Header Checks
            headers_to_check = {
                'Content-Security-Policy': ('Missing CSP', 'High'),
                'X-Frame-Options': ('Clickjacking Risk', 'Medium'),
                'X-Content-Type-Options': ('MIME Sniffing Risk', 'Low'),
                'Strict-Transport-Security': ('No HSTS', 'Medium')
            }
            for header, (name, severity) in headers_to_check.items():
                if header not in res.headers:
                    add_vulnerability(wid, name, severity, f"Missing {header} header", "Headers")

            # 2. SQL Injection Pattern Check in URL/Forms
            sql_patterns = [r"SQL syntax", r"mysql_fetch", r"sqlite3.Error", r"PostgreSQL query"]
            for pattern in sql_patterns:
                if re.search(pattern, res.text, re.I):
                    add_vulnerability(wid, "Potential SQLi", "Critical", 
                                     f"Database error leak: {pattern}", "Body")

            # 3. Sensitive Data Exposure (Enhanced Regex)
            patterns = {
                'API Key': r'(?:api_key|secret|token|auth)\s*[:=]\s*["\'][a-zA-Z0-9\-_]{20,}["\']',
                'Password Field': r'type=["\']password["\']',
                'Email Leak': r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
            }
            for name, pattern in patterns.items():
                if re.search(pattern, res.text, re.I):
                    add_vulnerability(wid, "Sensitive Info", "High", 
                                     f"Found: {name}", "Body/Source")
                    
            # 4. Check for common admin interfaces
            admin_paths = ['/admin', '/wp-admin', '/administrator', '/login', '/dashboard']
            for path in admin_paths:
                try:
                    admin_url = urljoin(self.target_url, path)
                    admin_res = self.session.get(admin_url, timeout=5, verify=True)
                    if admin_res.status_code < 400:
                        add_vulnerability(wid, "Admin Interface Exposed", "Medium",
                                         f"Admin panel accessible at: {path}", "Path Discovery")
                except:
                    continue
                    
            logger.info(f"Completed scan for {self.target_url}")
            
        except requests.exceptions.Timeout:
            logger.error(f"Timeout scanning {self.target_url}")
            # Still add website record even if scan timed out
            add_website(self.target_url, 0, "Scan Timeout")
        except requests.exceptions.SSLError:
            logger.error(f"SSL error for {self.target_url}")
            add_vulnerability(add_website(self.target_url, 0, "SSL Error"), 
                            "SSL Certificate Issue", "Medium", 
                            "Invalid or self-signed SSL certificate", "SSL")
        except Exception as e:
            logger.error(f"Scan error for {self.target_url}: {e}")
            # Add website with error status
            add_website(self.target_url, 0, f"Error: {str(e)[:50]}")

# --- UTILITIES ---

def is_valid_url(url):
    """Validate URL to prevent SSRF and malformed requests."""
    try:
        result = urlparse(url)
        
        # Basic validation: Must have scheme and domain
        if not all([result.scheme, result.netloc]):
            return False
            
        # Restrict to HTTP/HTTPS only
        if result.scheme not in ('http', 'https'):
            return False
            
        hostname = result.hostname
        if not hostname:
            return False

        # 1. Block known local string patterns
        if hostname.lower() in ('localhost', '127.0.0.1', '::1', '0.0.0.0'):
            return False
            
        # 2. Resolve DNS and check against private IP ranges
        try:
            ip_str = socket.gethostbyname(hostname)
            ip_obj = ipaddress.ip_address(ip_str)
            
            # This covers 10.x, 172.16-31.x, 192.168.x, 127.x, etc.
            if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local:
                return False
        except (socket.gaierror, socket.error):
            # If we can't resolve it, don't trust it
            return False
                
        return True
    except Exception as e:
        logger.error(f"URL validation error: {e}")
        return False

def normalize_url(url):
    """Normalize URL by adding scheme if missing."""
    url = url.strip()
    if not url.startswith(('http://', 'https://')):
        url = 'https://' + url
    return url

def run_scan(url):
    """Worker function for the scanner with error handling."""
    try:
        scanner_obj = VulnerabilityScanner(url)
        scanner_obj.scan()
        logger.info(f"Completed scan for {url}")
    except Exception as e:
        logger.error(f"Background scan error for {url}: {e}")
    finally:
        # Remove from active scans after completion
        with scan_lock:
            if url in active_scans:
                del active_scans[url]

# --- ROUTES ---

@app.route('/')
def index():
    """Main dashboard showing scan history."""
    try:
        websites = get_all_websites()
        total_scans = len(websites)
        recent_scans = websites[:10]  # Show only recent 10 scans
    except Exception as e:
        logger.error(f"Failed to get websites: {e}")
        websites = []
        recent_scans = []
        total_scans = 0
        flash("Failed to load scan history.", "danger")
    
    return render_template('index.html', 
                         websites=recent_scans, 
                         total_scans=total_scans)

@app.route('/scan', methods=['POST'])
def scan_page():
    """Initiates the background scan thread with validation."""
    url = request.form.get('url', '').strip()
    
    if not url:
        flash("Please enter a valid URL to scan.", "warning")
        return redirect(url_for('index'))
    
    # Normalize URL
    url = normalize_url(url)
    
    # Security: Validate URL
    if not is_valid_url(url):
        flash("Invalid or restricted URL (Private/Internal IPs blocked).", "danger")
        return redirect(url_for('index'))
    
    # Security: Limit URL length
    if len(url) > 2048:
        flash("URL is too long.", "warning")
        return redirect(url_for('index'))
    
    # Check if scan is already in progress for this URL
    with scan_lock:
        if url in active_scans:
            if time.time() - active_scans[url] < 300:  # 5 minutes cooldown
                flash(f"Scan for {url} is already in progress or was recently completed.", "info")
                return redirect(url_for('index'))
    
    # Add to active scans
    with scan_lock:
        active_scans[url] = time.time()
    
    # Start scanning in a separate thread
    try:
        thread = threading.Thread(target=run_scan, args=(url,))
        thread.daemon = True
        thread.start()
        
        flash(f"Scan started for {url}. This may take a few moments.", "info")
        return render_template('scan.html', url=url)
    
    except Exception as e:
        logger.error(f"Failed to start scan: {e}")
        flash("Failed to start scan. Please try again.", "danger")
        return redirect(url_for('index'))

@app.route('/scan-status')
def scan_status():
    """Check scan status for AJAX polling."""
    url = request.args.get('url', '')
    if url in active_scans:
        return jsonify({'status': 'scanning'})
    return jsonify({'status': 'completed'})

@app.route('/results/<int:website_id>')
def show_results(website_id):
    """Displays detailed vulnerability report."""
    if not isinstance(website_id, int) or website_id <= 0:
        flash("Invalid website ID.", "danger")
        return redirect(url_for('index'))
    
    try:
        website = get_website_by_id(website_id)
        if not website:
            flash("Website record not found.", "danger")
            return redirect(url_for('index'))
            
        vulnerabilities = get_vulnerabilities(website_id)
        
        # Count vulnerabilities by severity
        severity_counts = {'CRITICAL': 0, 'HIGH': 0, 'MEDIUM': 0, 'LOW': 0, 'INFO': 0}
        for vuln in vulnerabilities:
            if vuln[3] in severity_counts:  # severity column
                severity_counts[vuln[3]] += 1
        
        return render_template('results.html', 
                               website=website, 
                               vulnerabilities=vulnerabilities,
                               severity_counts=severity_counts,
                               impact_map=IMPACT_MAP)
    except Exception as e:
        logger.error(f"Failed to get results: {e}")
        flash("Failed to load scan results.", "danger")
        return redirect(url_for('index'))

@app.route('/scan-history')
def scan_history():
    """Show complete scan history with pagination."""
    try:
        page = int(request.args.get('page', 1))
        per_page = 20
        
        websites = get_all_websites()
        total_pages = max(1, (len(websites) + per_page - 1) // per_page)
        start_idx = (page - 1) * per_page
        end_idx = start_idx + per_page
        
        paginated_websites = websites[start_idx:end_idx]
        
        return render_template('history.html',
                             websites=paginated_websites,
                             current_page=page,
                             total_pages=total_pages,
                             total_scans=len(websites))
    except Exception as e:
        logger.error(f"Failed to load scan history: {e}")
        flash("Failed to load scan history.", "danger")
        return redirect(url_for('index'))

@app.route('/clear', methods=['POST'])
def clear_database():
    """Wipes scan history."""
    try:
        clear_all_data()
        with scan_lock:
            active_scans.clear()
        flash("Database history cleared successfully.", "info")
    except Exception as e:
        logger.error(f"Failed to clear database: {e}")
        flash("Failed to clear database.", "danger")
    return redirect(url_for('index'))

@app.route('/wifi-scan')
def wifi_scan():
    """Wi-Fi scanning interface."""
    return render_template('wifi_scan.html')

# --- ERROR HANDLERS ---

@app.errorhandler(404)
def not_found_error(error):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    logger.error(f"Server Error: {error}")
    flash("An internal error occurred.", "danger")
    return redirect(url_for('index'))

# --- INITIALIZATION ---

if __name__ == '__main__':
    # Initialize database
    try:
        init_db()
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
    
    # Start the application
    host = os.environ.get('HOST', '127.0.0.1')
    port = int(os.environ.get('PORT', 5000))
    debug_mode = app.config['DEBUG']
    
    print(f"Starting VulnScanner on https://{host}:{port}")
    print(f"CSRF Protection: {'Enabled' if app.secret_key else 'Disabled'}")
    
    app.run(
        host=host,
        port=port,
        debug=debug_mode,
        threaded=True,
        ssl_context='adhoc'  # This enables HTTPS
    )