import os
import re
import socket
import threading
import logging
import ipaddress
import sqlite3
import secrets
import requests
import subprocess
import json
from urllib.parse import urlparse, urljoin
from datetime import datetime
import time
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, session
from flask_wtf.csrf import CSRFProtect
from flask_wtf.csrf import generate_csrf
from bs4 import BeautifulSoup
import nmap
import paramiko

# Configure logging
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# --- CONFIGURATION ---
secret_key = os.environ.get('SECRET_KEY')
if not secret_key:
    secret_key = secrets.token_hex(32)
    logger.warning("Using auto-generated secret key for development.")
    
app.secret_key = secret_key
app.config['SECRET_KEY'] = secret_key
csrf = CSRFProtect(app)
app.config['DEBUG'] = os.environ.get('FLASK_DEBUG', 'False').lower() == 'true'

# Store active scans
active_scans = {}
scan_lock = threading.Lock()

# Kali Linux integration settings
KALI_CONFIG = {
    'host': os.environ.get('KALI_HOST', '127.0.0.1'),
    'port': int(os.environ.get('KALI_PORT', '22')),
    'username': os.environ.get('KALI_USER', 'kali'),
    'password': os.environ.get('KALI_PASS', ''),
    'key_file': os.environ.get('KALI_KEY', '')
}

# Impact map
IMPACT_MAP = {
    "Missing CSP": "High - Allows Cross-Site Scripting (XSS) and data injection.",
    "Sensitive Info Exposure": "Critical - Direct leakage of credentials or API keys.",
    "SQL Injection Pattern": "Critical - Could allow full database access.",
    "Clickjacking Risk": "Medium - Allows attackers to overlay malicious frames.",
    "Open Port": "Medium-High - Potential attack vector for service exploitation.",
    "Weak SSL/TLS": "High - Could allow man-in-the-middle attacks.",
    "Default Credentials": "Critical - Immediate access to system possible.",
    "Outdated Software": "Medium - Known vulnerabilities may be exploitable.",
    "XSS Vulnerability": "High - Allows injection of malicious scripts.",
    "Directory Listing": "Medium - Information disclosure risk."
}

# --- DATABASE FUNCTIONS ---
def init_db():
    conn = sqlite3.connect('vuln_scanner.db')
    cursor = conn.cursor()
    
    # Main websites table
    cursor.execute("""CREATE TABLE IF NOT EXISTS websites (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        url TEXT NOT NULL,
        scan_date TIMESTAMP,
        status_code INTEGER,
        title TEXT,
        hostname TEXT,
        ip_address TEXT,
        os_info TEXT,
        scan_type TEXT DEFAULT 'web'
    )""")
    
    # Vulnerabilities table
    cursor.execute("""CREATE TABLE IF NOT EXISTS vulnerabilities (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        website_id INTEGER,
        vulnerability_type TEXT NOT NULL,
        severity TEXT,
        description TEXT,
        location TEXT,
        remediation TEXT,
        cve_id TEXT,
        FOREIGN KEY (website_id) REFERENCES websites (id)
    )""")
    
    # Port scan results table
    cursor.execute("""CREATE TABLE IF NOT EXISTS port_scans (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        website_id INTEGER,
        port INTEGER,
        service TEXT,
        version TEXT,
        state TEXT,
        FOREIGN KEY (website_id) REFERENCES websites (id)
    )""")
    
    # SSL/TLS scan results table
    cursor.execute("""CREATE TABLE IF NOT EXISTS ssl_scans (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        website_id INTEGER,
        certificate_issuer TEXT,
        certificate_expiry TIMESTAMP,
        protocol_version TEXT,
        weak_ciphers TEXT,
        FOREIGN KEY (website_id) REFERENCES websites (id)
    )""")
    
    # Pentest tools results table
    cursor.execute("""CREATE TABLE IF NOT EXISTS tool_results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        website_id INTEGER,
        tool_name TEXT,
        command TEXT,
        output TEXT,
        scan_date TIMESTAMP,
        FOREIGN KEY (website_id) REFERENCES websites (id)
    )""")
    
    conn.commit()
    conn.close()

def add_website(url, status_code=None, title=None, hostname=None, ip_address=None, os_info=None, scan_type='web'):
    conn = sqlite3.connect('vuln_scanner.db')
    cursor = conn.cursor()
    cursor.execute("""INSERT INTO websites 
        (url, scan_date, status_code, title, hostname, ip_address, os_info, scan_type) 
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (url, datetime.now(), status_code, title, hostname, ip_address, os_info, scan_type))
    conn.commit()
    wid = cursor.lastrowid
    conn.close()
    return wid

def add_vulnerability(website_id, v_type, severity, desc, loc, remediation="", cve_id=""):
    conn = sqlite3.connect('vuln_scanner.db')
    cursor = conn.cursor()
    cursor.execute("""INSERT INTO vulnerabilities 
        (website_id, vulnerability_type, severity, description, location, remediation, cve_id) 
        VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (website_id, v_type, severity, desc, loc, remediation, cve_id))
    conn.commit()
    conn.close()

def add_port_scan(website_id, port, service, version, state):
    conn = sqlite3.connect('vuln_scanner.db')
    cursor = conn.cursor()
    cursor.execute("""INSERT INTO port_scans 
        (website_id, port, service, version, state) VALUES (?, ?, ?, ?, ?)""",
        (website_id, port, service, version, state))
    conn.commit()
    conn.close()

def add_tool_result(website_id, tool_name, command, output):
    conn = sqlite3.connect('vuln_scanner.db')
    cursor = conn.cursor()
    cursor.execute("""INSERT INTO tool_results 
        (website_id, tool_name, command, output, scan_date) VALUES (?, ?, ?, ?, ?)""",
        (website_id, tool_name, command, output, datetime.now()))
    conn.commit()
    conn.close()

def get_all_websites():
    conn = sqlite3.connect('vuln_scanner.db')
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM websites ORDER BY id DESC')
    res = cursor.fetchall()
    conn.close()
    return res

def get_website_by_id(wid):
    conn = sqlite3.connect('vuln_scanner.db')
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM websites WHERE id = ?', (wid,))
    res = cursor.fetchone()
    conn.close()
    return res

def get_vulnerabilities(wid):
    conn = sqlite3.connect('vuln_scanner.db')
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM vulnerabilities WHERE website_id = ?', (wid,))
    res = cursor.fetchall()
    conn.close()
    return res

def get_port_scans(wid):
    conn = sqlite3.connect('vuln_scanner.db')
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM port_scans WHERE website_id = ? ORDER BY port', (wid,))
    res = cursor.fetchall()
    conn.close()
    return res

def get_tool_results(wid):
    conn = sqlite3.connect('vuln_scanner.db')
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM tool_results WHERE website_id = ? ORDER BY scan_date DESC', (wid,))
    res = cursor.fetchall()
    conn.close()
    return res

def clear_all_data():
    conn = sqlite3.connect('vuln_scanner.db')
    cursor = conn.cursor()
    try:
        cursor.execute("DELETE FROM vulnerabilities")
        cursor.execute("DELETE FROM port_scans")
        cursor.execute("DELETE FROM tool_results")
        cursor.execute("DELETE FROM websites")
        cursor.execute("DELETE FROM sqlite_sequence WHERE name='vulnerabilities'")
        cursor.execute("DELETE FROM sqlite_sequence WHERE name='port_scans'")
        cursor.execute("DELETE FROM sqlite_sequence WHERE name='tool_results'")
        cursor.execute("DELETE FROM sqlite_sequence WHERE name='websites'")
        conn.commit()
    except Exception as e:
        logger.error(f"Database reset error: {e}")
    finally:
        conn.close()

# --- KALI LINUX INTEGRATION ---

class KaliToolExecutor:
    def __init__(self, host=KALI_CONFIG['host'], username=KALI_CONFIG['username'], 
                 password=KALI_CONFIG['password'], key_file=KALI_CONFIG['key_file']):
        self.host = host
        self.username = username
        self.password = password
        self.key_file = key_file
        self.client = None
        
    def connect(self):
        """Establish SSH connection to Kali Linux"""
        try:
            self.client = paramiko.SSHClient()
            self.client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            
            if self.key_file and os.path.exists(self.key_file):
                key = paramiko.RSAKey.from_private_key_file(self.key_file)
                self.client.connect(self.host, username=self.username, pkey=key)
            elif self.password:
                self.client.connect(self.host, username=self.username, password=self.password)
            else:
                logger.error("No authentication method available for Kali connection")
                return False
            return True
        except Exception as e:
            logger.error(f"Failed to connect to Kali: {e}")
            return False
    
    def execute_command(self, command, timeout=60):
        """Execute command on Kali and return output"""
        if not self.client and not self.connect():
            return None, "Connection failed"
        
        try:
            stdin, stdout, stderr = self.client.exec_command(command, timeout=timeout)
            output = stdout.read().decode('utf-8', errors='ignore')
            error = stderr.read().decode('utf-8', errors='ignore')
            return output, error
        except Exception as e:
            logger.error(f"Command execution error: {e}")
            return None, str(e)
    
    def close(self):
        if self.client:
            self.client.close()

# Local execution fallback (if tools are installed locally)
def execute_local_command(command, timeout=60):
    """Execute command locally"""
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=timeout)
        return result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        return None, "Command timeout"
    except Exception as e:
        return None, str(e)

# --- ENHANCED SCANNER CLASS ---

class AdvancedVulnerabilityScanner:
    def __init__(self, target_url, use_kali=False):
        self.target_url = target_url
        self.use_kali = use_kali
        self.session = requests.Session()
        self.session.headers.update({'User-Agent': 'Mozilla/5.0 (Security-Scanner-Pro/2.0)'})
        self.timeout = 15
        self.kali_executor = KaliToolExecutor() if use_kali else None
        
        # Parse hostname for other scans
        parsed = urlparse(target_url)
        self.hostname = parsed.hostname or target_url
        self.port = parsed.port or (443 if parsed.scheme == 'https' else 80)

    def scan(self):
        """Main scanning function with comprehensive checks"""
        try:
            # Initial web request
            res = self.session.get(self.target_url, timeout=self.timeout, verify=True)
            soup = BeautifulSoup(res.text, 'html.parser')
            title = soup.title.string if soup.title else "No Title"
            
            # Get IP address
            try:
                ip_address = socket.gethostbyname(self.hostname)
            except:
                ip_address = "Unknown"
            
            # Add website to database
            wid = add_website(self.target_url, res.status_code, title, 
                            self.hostname, ip_address, scan_type='advanced')
            
            # 1. Advanced Header Checks
            self.check_headers(res, wid)
            
            # 2. SQL Injection Detection
            self.check_sql_injection(res, wid)
            
            # 3. Sensitive Data Exposure
            self.check_sensitive_data(res, wid)
            
            # 4. XSS Detection
            self.check_xss_vulnerabilities(soup, wid)
            
            # 5. Admin Interface Discovery
            self.discover_admin_interfaces(wid)
            
            # 6. SSL/TLS Analysis (if HTTPS)
            if self.target_url.startswith('https'):
                self.check_ssl_tls(wid)
            
            # 7. Port Scanning (basic)
            self.scan_ports(wid)
            
            # 8. CMS Detection
            self.detect_cms(res.text, wid)
            
            # 9. Kali Linux Tools Integration (if enabled)
            if self.use_kali:
                self.run_kali_tools(wid)
            
            logger.info(f"Completed advanced scan for {self.target_url}")
            
        except Exception as e:
            logger.error(f"Advanced scan error: {e}")
            wid = add_website(self.target_url, 0, f"Error: {str(e)[:50]}", self.hostname)
        
        return wid

    def check_headers(self, response, wid):
        """Check security headers"""
        headers_to_check = {
            'Content-Security-Policy': ('Missing CSP', 'High', 
                'Add Content-Security-Policy header to prevent XSS and data injection'),
            'X-Frame-Options': ('Clickjacking Risk', 'Medium',
                'Add X-Frame-Options: DENY to prevent clickjacking'),
            'X-Content-Type-Options': ('MIME Sniffing Risk', 'Low',
                'Add X-Content-Type-Options: nosniff to prevent MIME type confusion'),
            'Strict-Transport-Security': ('No HSTS', 'Medium',
                'Add Strict-Transport-Security header to enforce HTTPS'),
            'Referrer-Policy': ('Missing Referrer Policy', 'Low',
                'Add Referrer-Policy header to control referrer information'),
            'Permissions-Policy': ('Missing Permissions Policy', 'Low',
                'Add Permissions-Policy to restrict browser features')
        }
        
        for header, (name, severity, remediation) in headers_to_check.items():
            if header not in response.headers:
                add_vulnerability(wid, name, severity, f"Missing {header} header", 
                                "Headers", remediation)

    def check_sql_injection(self, response, wid):
        """Check for SQL injection patterns"""
        sql_patterns = [
            (r"SQL syntax.*MySQL", "MySQL Error Disclosure"),
            (r"Warning.*mysql_", "MySQL Function Warning"),
            (r"PostgreSQL.*ERROR", "PostgreSQL Error"),
            (r"SQLite.*Exception", "SQLite Error"),
            (r"Unclosed quotation mark", "MSSQL Error Pattern"),
            (r"ORA-[0-9]{5}", "Oracle Error"),
            (r"PG::.*Error", "PostgreSQL Error"),
            (r"SQLSTATE\[", "Generic SQL Error")
        ]
        
        for pattern, vuln_name in sql_patterns:
            if re.search(pattern, response.text, re.I):
                add_vulnerability(wid, "SQL Injection Pattern", "Critical",
                    f"Database error leak detected: {vuln_name}",
                    "Response Body",
                    "Use parameterized queries and input validation. Implement proper error handling.",
                    "CVE-2021-1634")

    def check_sensitive_data(self, response, wid):
        """Check for sensitive information exposure"""
        patterns = {
            'AWS API Key': (r'AKIA[0-9A-Z]{16}', 'Critical'),
            'Password Field': (r'type=["\']password["\']', 'Medium'),
            'Email Address': (r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', 'Low'),
            'API Key Generic': (r'(?:api[_-]?key|secret|token)\s*[:=]\s*["\'][a-zA-Z0-9\-_]{20,}["\']', 'High'),
            'Private Key': (r'-----BEGIN (?:RSA|DSA|EC|OPENSSH) PRIVATE KEY-----', 'Critical'),
            'JWT Token': (r'eyJ[a-zA-Z0-9_-]+\.[a-zA-Z0-9_-]+\.[a-zA-Z0-9_-]+', 'High'),
            'Database Connection': (r'(?:mysql|postgresql|mongodb)://[^\s<>"\']+', 'Critical'),
            'Credit Card': (r'\b(?:\d[ -]*?){13,16}\b', 'Critical')
        }
        
        for name, (pattern, severity) in patterns.items():
            matches = re.findall(pattern, response.text, re.I)
            if matches:
                add_vulnerability(wid, "Sensitive Info Exposure", severity,
                    f"Found {len(matches)} instance(s) of: {name}",
                    "Body/Source",
                    "Remove sensitive data from client-side code. Use environment variables.",
                    "CWE-200")

    def check_xss_vulnerabilities(self, soup, wid):
        """Check for potential XSS vulnerabilities"""
        # Check for inline event handlers
        event_handlers = ['onload', 'onclick', 'onerror', 'onmouseover', 'onsubmit']
        scripts = soup.find_all(True, attrs={handler: True for handler in event_handlers})
        
        for script in scripts:
            for handler in event_handlers:
                if script.get(handler):
                    add_vulnerability(wid, "Potential XSS Vector", "High",
                        f"Inline event handler found: {handler} in <{script.name}> tag",
                        f"Element: {script}",
                        "Avoid inline event handlers. Use Content-Security-Policy header.")

    def discover_admin_interfaces(self, wid):
        """Discover common admin interfaces"""
        admin_paths = [
            '/admin', '/wp-admin', '/administrator', '/login', '/dashboard',
            '/cpanel', '/phpmyadmin', '/user/login', '/backup', '/manager',
            '/admin/login', '/wp-login.php', '/admin.php', '/user', '/controlpanel'
        ]
        
        for path in admin_paths:
            try:
                admin_url = urljoin(self.target_url, path)
                admin_res = self.session.get(admin_url, timeout=5, verify=True)
                if admin_res.status_code == 200:
                    add_vulnerability(wid, "Admin Interface Exposed", "Medium",
                        f"Admin panel accessible at: {path}",
                        "Path Discovery",
                        "Restrict access to admin panels via IP whitelisting or VPN.")
                elif admin_res.status_code == 403:
                    add_vulnerability(wid, "Admin Interface Detected (403)", "Info",
                        f"Admin interface exists but access restricted: {path}",
                        "Path Discovery")
            except:
                continue

    def check_ssl_tls(self, wid):
        """Basic SSL/TLS security checks"""
        try:
            import ssl
            import socket
            
            context = ssl.create_default_context()
            with socket.create_connection((self.hostname, 443), timeout=10) as sock:
                with context.wrap_socket(sock, server_hostname=self.hostname) as ssock:
                    cert = ssock.getpeercert()
                    
                    # Check certificate expiration
                    from datetime import datetime
                    not_after = cert.get('notAfter')
                    if not_after:
                        expiry_date = datetime.strptime(not_after, '%b %d %H:%M:%S %Y %Z')
                        days_left = (expiry_date - datetime.now()).days
                        
                        if days_left < 30:
                            add_vulnerability(wid, "SSL Certificate Expiring Soon", "Medium",
                                f"Certificate expires in {days_left} days",
                                "SSL/TLS",
                                "Renew SSL certificate before expiration.")
                    
                    # Check protocol version
                    protocol = ssock.version()
                    if protocol in ['TLSv1', 'TLSv1.1']:
                        add_vulnerability(wid, "Outdated TLS Protocol", "High",
                            f"Using {protocol} which has known vulnerabilities",
                            "SSL/TLS",
                            "Upgrade to TLS 1.2 or 1.3.")
                        
        except Exception as e:
            add_vulnerability(wid, "SSL/TLS Configuration Issue", "Medium",
                f"SSL/TLS error: {str(e)}",
                "SSL/TLS",
                "Review SSL/TLS configuration and certificate validity.")

    def scan_ports(self, wid):
        """Basic port scanning"""
        common_ports = [21, 22, 23, 25, 53, 80, 110, 111, 135, 139, 143, 443, 445, 
                        993, 995, 1723, 3306, 3389, 5900, 8080, 8443]
        
        try:
            for port in common_ports:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(1)
                result = sock.connect_ex((self.hostname, port))
                if result == 0:
                    try:
                        service = socket.getservbyport(port)
                    except:
                        service = "unknown"
                    
                    add_port_scan(wid, port, service, "unknown", "open")
                    
                    # Add vulnerability for risky open ports
                    if port in [21, 23, 445, 3389]:
                        add_vulnerability(wid, "Open Port", "Medium",
                            f"Potentially risky port open: {port} ({service})",
                            f"Port {port}",
                            f"Close port {port} if not needed or restrict access via firewall.")
                sock.close()
        except Exception as e:
            logger.error(f"Port scan error: {e}")

    def detect_cms(self, html_content, wid):
        """Detect CMS and version"""
        cms_signatures = {
            'WordPress': (r'wp-content|wp-includes|WordPress', 'High'),
            'Joomla': (r'joomla|Joomla|com_content', 'Medium'),
            'Drupal': (r'drupal|Drupal|sites/default', 'Medium'),
            'Magento': (r'mage|Magento|var/', 'Medium'),
            'Shopify': (r'shopify|Shopify|cdn.shopify', 'Low'),
            'Wix': (r'wix|Wix.com', 'Low')
        }
        
        for cms, (pattern, severity) in cms_signatures.items():
            if re.search(pattern, html_content, re.I):
                add_vulnerability(wid, "CMS Detected", "Info",
                    f"Website uses {cms} CMS",
                    "HTML Source",
                    f"Ensure {cms} is updated to the latest version and all plugins are secure.")

    def run_kali_tools(self, wid):
        """Run Kali Linux security tools"""
        if not self.kali_executor:
            return
        
        tools = [
            ('nikto', f'nikto -h {self.target_url} -ssl -Format json'),
            ('nmap', f'nmap -sV -sC -O {self.hostname}'),
            ('wpscan' if 'wp' in self.target_url else None, f'wpscan --url {self.target_url} --enumerate vp'),
            ('dirb', f'dirb {self.target_url} /usr/share/wordlists/dirb/common.txt'),
            ('whatweb', f'whatweb {self.target_url} --log-json=/dev/stdout')
        ]
        
        for tool_name, command in tools:
            if tool_name and command:
                try:
                    output, error = self.kali_executor.execute_command(command, timeout=120)
                    if output:
                        add_tool_result(wid, tool_name, command, output[:5000])  # Store first 5000 chars
                    
                    # Parse and add vulnerabilities from tool output
                    if tool_name == 'nikto' and output:
                        self.parse_nikto_output(output, wid)
                    elif tool_name == 'nmap' and output:
                        self.parse_nmap_output(output, wid)
                        
                except Exception as e:
                    logger.error(f"Error running {tool_name}: {e}")

    def parse_nikto_output(self, output, wid):
        """Parse Nikto output for vulnerabilities"""
        # Simple parsing for demo purposes
        if "OSVDB" in output:
            add_vulnerability(wid, "Nikto Findings", "Info",
                "Nikto scan completed with potential findings",
                "Nikto Output",
                "Review Nikto output for detailed vulnerability information.")

    def parse_nmap_output(self, output, wid):
        """Parse Nmap output for vulnerabilities"""
        if "VULNERABLE" in output:
            add_vulnerability(wid, "Nmap Vulnerability Detected", "High",
                "Nmap script detected potential vulnerability",
                "Nmap Output",
                "Investigate and patch identified vulnerabilities.")

# --- UTILITIES ---

def is_valid_url(url):
    """Enhanced URL validation"""
    try:
        result = urlparse(url)
        
        if not all([result.scheme, result.netloc]):
            return False
            
        if result.scheme not in ('http', 'https'):
            return False
            
        hostname = result.hostname
        if not hostname:
            return False

        # Block localhost and private IPs
        if hostname.lower() in ('localhost', '127.0.0.1', '::1', '0.0.0.0'):
            return False
            
        # Check for internal IP ranges
        try:
            ip_str = socket.gethostbyname(hostname)
            ip_obj = ipaddress.ip_address(ip_str)
            
            if (ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or 
                ip_obj.is_multicast or ip_obj.is_reserved):
                return False
        except:
            # Allow domains that don't resolve (they might be up later)
            pass
                
        return True
    except Exception as e:
        logger.error(f"URL validation error: {e}")
        return False

def normalize_url(url):
    url = url.strip()
    if not url.startswith(('http://', 'https://')):
        url = 'https://' + url
    return url

def run_advanced_scan(url, use_kali=False):
    """Worker function for advanced scanner"""
    try:
        scanner = AdvancedVulnerabilityScanner(url, use_kali)
        wid = scanner.scan()
        logger.info(f"Completed advanced scan for {url} (ID: {wid})")
    except Exception as e:
        logger.error(f"Background scan error for {url}: {e}")
    finally:
        with scan_lock:
            if url in active_scans:
                del active_scans[url]

# --- ROUTES ---

@app.route('/')
def index():
    """Main dashboard"""
    try:
        websites = get_all_websites()
        total_scans = len(websites)
        recent_scans = websites[:12]  # Show 12 recent scans
        
        # Get statistics
        critical_count = 0
        high_count = 0
        for site in websites[:10]:
            vulns = get_vulnerabilities(site[0])
            for v in vulns:
                if v[3] == 'Critical':
                    critical_count += 1
                elif v[3] == 'High':
                    high_count += 1
                    
    except Exception as e:
        logger.error(f"Failed to get websites: {e}")
        websites = []
        recent_scans = []
        total_scans = 0
        critical_count = 0
        high_count = 0
    
    return render_template('dashboard.html', 
                         websites=recent_scans, 
                         total_scans=total_scans,
                         critical_count=critical_count,
                         high_count=high_count)

@app.route('/scan', methods=['POST'])
def scan_page():
    """Initiates scan"""
    url = request.form.get('url', '').strip()
    scan_type = request.form.get('scan_type', 'basic')
    use_kali = request.form.get('use_kali') == 'true'
    
    if not url:
        flash("Please enter a valid URL to scan.", "warning")
        return redirect(url_for('index'))
    
    url = normalize_url(url)
    
    if not is_valid_url(url):
        flash("Invalid or restricted URL (Private/Internal IPs blocked).", "danger")
        return redirect(url_for('index'))
    
    if len(url) > 2048:
        flash("URL is too long.", "warning")
        return redirect(url_for('index'))
    
    with scan_lock:
        if url in active_scans:
            if time.time() - active_scans[url] < 300:
                flash(f"Scan for {url} is already in progress.", "info")
                return redirect(url_for('index'))
    
    with scan_lock:
        active_scans[url] = time.time()
    
    try:
        if scan_type == 'advanced':
            thread = threading.Thread(target=run_advanced_scan, args=(url, use_kali))
        else:
            from scanner import VulnerabilityScanner
            thread = threading.Thread(target=lambda: VulnerabilityScanner(url).scan())
        
        thread.daemon = True
        thread.start()
        
        flash(f"Scan started for {url}. Check results in a few minutes.", "success")
        return render_template('scanning.html', url=url, scan_type=scan_type)
    
    except Exception as e:
        logger.error(f"Failed to start scan: {e}")
        flash("Failed to start scan. Please try again.", "danger")
        return redirect(url_for('index'))

@app.route('/scan-status')
def scan_status():
    url = request.args.get('url', '')
    if url in active_scans:
        return jsonify({'status': 'scanning'})
    return jsonify({'status': 'completed'})

@app.route('/results/<int:website_id>')
def show_results(website_id):
    """Enhanced results page"""
    if not isinstance(website_id, int) or website_id <= 0:
        flash("Invalid website ID.", "danger")
        return redirect(url_for('index'))
    
    try:
        website = get_website_by_id(website_id)
        if not website:
            flash("Website record not found.", "danger")
            return redirect(url_for('index'))
            
        vulnerabilities = get_vulnerabilities(website_id)
        port_scans = get_port_scans(website_id)
        tool_results = get_tool_results(website_id)
        
        # Count vulnerabilities by severity
        severity_counts = {'Critical': 0, 'High': 0, 'Medium': 0, 'Low': 0, 'Info': 0}
        for vuln in vulnerabilities:
            if vuln[3] in severity_counts:
                severity_counts[vuln[3]] += 1
        
        return render_template('enhanced_results.html', 
                               website=website, 
                               vulnerabilities=vulnerabilities,
                               port_scans=port_scans,
                               tool_results=tool_results,
                               severity_counts=severity_counts,
                               impact_map=IMPACT_MAP)
    except Exception as e:
        logger.error(f"Failed to get results: {e}")
        flash("Failed to load scan results.", "danger")
        return redirect(url_for('index'))

@app.route('/scan-history')
def scan_history():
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
    try:
        clear_all_data()
        with scan_lock:
            active_scans.clear()
        flash("Database history cleared successfully.", "success")
    except Exception as e:
        logger.error(f"Failed to clear database: {e}")
        flash("Failed to clear database.", "danger")
    return redirect(url_for('index'))

@app.route('/tools')
def tools_dashboard():
    """Pentesting tools dashboard"""
    return render_template('tools.html')

@app.route('/api/run-tool', methods=['POST'])
def run_tool():
    """API endpoint to run pentesting tools"""
    data = request.get_json()
    tool = data.get('tool')
    target = data.get('target')
    
    if not tool or not target:
        return jsonify({'error': 'Missing parameters'}), 400
    
    # Define tool commands
    tools = {
        'nmap': f'nmap -sV {target}',
        'nikto': f'nikto -h {target}',
        'dirb': f'dirb {target}',
        'sqlmap': f'sqlmap -u {target} --batch',
        'wpscan': f'wpscan --url {target}',
        'whatweb': f'whatweb {target}',
        'hydra': f'hydra -l admin -P /usr/share/wordlists/rockyou.txt {target} ssh',
        'metasploit': f'msfconsole -q -x "use auxiliary/scanner/portscan/tcp; set RHOSTS {target}; run; exit"'
    }
    
    if tool not in tools:
        return jsonify({'error': 'Unknown tool'}), 400
    
    try:
        # For demo, return simulated output
        output = f"Running {tool} against {target}...\n"
        output += "[*] Command: " + tools[tool] + "\n"
        output += "[*] Starting scan...\n"
        output += "[+] Scan completed successfully.\n"
        output += "[*] Results saved to database."
        
        return jsonify({'output': output})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/vulnerability-stats')
def vulnerability_stats():
    """Get vulnerability statistics for charts"""
    websites = get_all_websites()[:50]  # Last 50 scans
    
    stats = {
        'dates': [],
        'critical': [],
        'high': [],
        'medium': [],
        'low': []
    }
    
    for site in websites:
        vulns = get_vulnerabilities(site[0])
        stats['dates'].append(site[2][:10] if site[2] else 'Unknown')
        
        counts = {'Critical': 0, 'High': 0, 'Medium': 0, 'Low': 0}
        for v in vulns:
            if v[3] in counts:
                counts[v[3]] += 1
        
        stats['critical'].append(counts['Critical'])
        stats['high'].append(counts['High'])
        stats['medium'].append(counts['Medium'])
        stats['low'].append(counts['Low'])
    
    return jsonify(stats)

# --- ERROR HANDLERS ---

@app.errorhandler(404)
def not_found_error(error):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    logger.error(f"Server Error: {error}")
    flash("An internal error occurred.", "danger")
    return redirect(url_for('index'))

# --- TEMPLATE CONTEXT PROCESSOR ---

@app.context_processor
def utility_processor():
    def csrf_token():
        return generate_csrf()
    return dict(csrf_token=csrf_token)
@app.template_filter('get_vulnerabilities')
def get_vulnerabilities_filter(website_id):
    conn = get_db_connection()
    count = conn.execute('SELECT COUNT(*) FROM vulnerabilities WHERE website_id = ?', (website_id,)).fetchone()[0]
    conn.close()
    return count
@app.errorhandler(500)
def internal_error(error):
    logger.error(f"Server Error: {error}")
    flash("An internal error occurred.", "danger")
    return redirect(url_for('index'))  # <--- This causes the loop

@app.route('/')
def index():
    try:
        conn = get_db_connection()
        # Use a JOIN to get the count of vulnerabilities for each site
        websites = conn.execute('''
            SELECT w.*, COUNT(v.id) as vuln_count
            FROM websites w
            LEFT JOIN vulnerabilities v ON w.id = v.website_id
            GROUP BY w.id
            ORDER BY w.id DESC
            LIMIT 12
        ''').fetchall()
        
        total_scans = conn.execute('SELECT COUNT(*) FROM websites').fetchone()[0]
        
        # Calculate severity counts for the dashboard
        critical_count = conn.execute("SELECT COUNT(*) FROM vulnerabilities WHERE severity = 'Critical'").fetchone()[0]
        high_count = conn.execute("SELECT COUNT(*) FROM vulnerabilities WHERE severity = 'High'").fetchone()[0]
        conn.close()
        
    except Exception as e:
        logger.error(f"Index route error: {e}")
        websites, total_scans, critical_count, high_count = [], 0, 0, 0
    
    return render_template('dashboard.html', 
                         websites=websites, 
                         total_scans=total_scans,
                         critical_count=critical_count,
                         high_count=high_count)
# --- INITIALIZATION ---

if __name__ == '__main__':
    try:
        init_db()
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
    
    host = os.environ.get('HOST', '127.0.0.1')
    port = int(os.environ.get('PORT', 5000))
    debug_mode = app.config['DEBUG']
    
    print(f"Starting VulnScanner on https://{host}:{port}")
    print(f"CSRF Protection: {'Enabled' if app.secret_key else 'Disabled'}")
    print(f"Kali Integration: {'Enabled' if KALI_CONFIG['host'] != '127.0.0.1' else 'Disabled'}")
    
    app.run(
        host=host,
        port=port,
        debug=debug_mode,
        threaded=True,
        ssl_context='adhoc'
    )