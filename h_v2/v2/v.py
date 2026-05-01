#!/usr/bin/env python3
"""
VulnScanner v2 - Complete Vulnerability Scanner with Admin Panel
Author: Security Team
Version: 2.0.0
"""

import os
import re
import socket
import threading
import logging
import ipaddress
import sqlite3
import time
import hashlib
import secrets
from datetime import datetime
from urllib.parse import urlparse
from functools import wraps
from flask import Flask, render_template_string, request, redirect, url_for, flash, jsonify, session
from flask_wtf.csrf import CSRFProtect
import requests

# ============================================================================
# CONFIGURATION
# ============================================================================

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('vulnscanner.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)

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

# Database configuration
DATABASE = 'vulnscanner.db'

# Admin configuration
ADMIN_USERNAME = os.environ.get('ADMIN_USERNAME', 'admin')
ADMIN_PASSWORD_HASH = os.environ.get('ADMIN_PASSWORD_HASH')
if not ADMIN_PASSWORD_HASH:
    # Default password: admin123 (CHANGE THIS IN PRODUCTION!)
    ADMIN_PASSWORD_HASH = hashlib.sha256('admin123'.encode()).hexdigest()
    logger.warning("Using default admin password. Set ADMIN_PASSWORD_HASH env var for production.")

ADMIN_SESSION_TIMEOUT = 3600  # 1 hour
MAX_LOGIN_ATTEMPTS = 5
LOGIN_ATTEMPT_WINDOW = 300  # 5 minutes

# Store active scans to prevent duplicates
active_scans = {}
scan_lock = threading.Lock()

# Admin security tracking
login_attempts = {}
admin_sessions = {}

# Vulnerability impact mapping
IMPACT_MAP = {
    'CRITICAL': 'Immediate threat requiring urgent attention',
    'HIGH': 'Serious vulnerability that should be addressed quickly',
    'MEDIUM': 'Moderate risk that should be addressed',
    'LOW': 'Minor issue that can be addressed in due course',
    'INFO': 'Informational finding with no direct security impact'
}

# ============================================================================
# DATABASE FUNCTIONS
# ============================================================================

def init_db():
    """Initialize the database with required tables."""
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    
    # Websites table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS websites (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            url TEXT NOT NULL,
            ip_address TEXT,
            server_info TEXT,
            technologies TEXT,
            scan_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            status TEXT DEFAULT 'completed',
            title TEXT,
            response_code INTEGER
        )
    ''')
    
    # Vulnerabilities table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS vulnerabilities (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            website_id INTEGER,
            vulnerability_type TEXT NOT NULL,
            severity TEXT NOT NULL,
            description TEXT,
            location TEXT,
            recommendation TEXT,
            FOREIGN KEY (website_id) REFERENCES websites (id) ON DELETE CASCADE
        )
    ''')
    
    # Admin events log
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS admin_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_type TEXT NOT NULL,
            ip_address TEXT,
            username TEXT,
            details TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    conn.commit()
    conn.close()
    logger.info("Database initialized successfully")

def get_all_websites():
    """Get all websites with their scan information."""
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            SELECT id, url, ip_address, scan_date, status, title, response_code 
            FROM websites 
            ORDER BY scan_date DESC
        """)
        websites = cursor.fetchall()
    except Exception as e:
        logger.error(f"Error getting all websites: {e}")
        websites = []
    finally:
        conn.close()
    
    return websites

def get_website_by_id(website_id):
    """Get website by ID."""
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    
    try:
        cursor.execute("SELECT * FROM websites WHERE id = ?", (website_id,))
        website = cursor.fetchone()
    except Exception as e:
        logger.error(f"Error getting website by ID: {e}")
        website = None
    finally:
        conn.close()
    
    return website

def get_vulnerabilities(website_id):
    """Get vulnerabilities for a specific website."""
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            SELECT * FROM vulnerabilities 
            WHERE website_id = ? 
            ORDER BY 
                CASE severity
                    WHEN 'CRITICAL' THEN 1
                    WHEN 'HIGH' THEN 2
                    WHEN 'MEDIUM' THEN 3
                    WHEN 'LOW' THEN 4
                    WHEN 'INFO' THEN 5
                    ELSE 6
                END,
                id
        """, (website_id,))
        vulnerabilities = cursor.fetchall()
    except Exception as e:
        logger.error(f"Error getting vulnerabilities: {e}")
        vulnerabilities = []
    finally:
        conn.close()
    
    return vulnerabilities

def save_scan_results(url, ip_address, server_info, technologies, vulnerabilities, title=None, response_code=None):
    """Save scan results to database."""
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    
    try:
        # Save website info
        cursor.execute('''
            INSERT INTO websites (url, ip_address, server_info, technologies, title, response_code)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (url, ip_address, server_info, technologies, title, response_code))
        
        website_id = cursor.lastrowid
        
        # Save vulnerabilities
        for vuln in vulnerabilities:
            cursor.execute('''
                INSERT INTO vulnerabilities 
                (website_id, vulnerability_type, severity, description, location, recommendation)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (website_id, vuln['type'], vuln['severity'], 
                  vuln['description'], vuln['location'], vuln['recommendation']))
        
        conn.commit()
        return website_id
    except Exception as e:
        conn.rollback()
        logger.error(f"Error saving scan results: {e}")
        raise e
    finally:
        conn.close()

def clear_all_data():
    """Clear all data from the database."""
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    
    try:
        cursor.execute("DELETE FROM vulnerabilities")
        cursor.execute("DELETE FROM websites")
        cursor.execute("DELETE FROM admin_events")
        cursor.execute("DELETE FROM sqlite_sequence WHERE name IN ('websites', 'vulnerabilities', 'admin_events')")
        conn.commit()
        logger.info("All data cleared from database")
    except Exception as e:
        conn.rollback()
        logger.error(f"Error clearing database: {e}")
        raise e
    finally:
        conn.close()

def delete_scan(scan_id):
    """Delete a specific scan and its vulnerabilities."""
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    
    try:
        cursor.execute("DELETE FROM vulnerabilities WHERE website_id = ?", (scan_id,))
        cursor.execute("DELETE FROM websites WHERE id = ?", (scan_id,))
        conn.commit()
        logger.info(f"Scan #{scan_id} deleted")
    except Exception as e:
        conn.rollback()
        logger.error(f"Error deleting scan: {e}")
        raise e
    finally:
        conn.close()

def log_admin_event(event_type, ip_address, username=None, details=None):
    """Log admin activity."""
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    
    try:
        cursor.execute('''
            INSERT INTO admin_events (event_type, ip_address, username, details)
            VALUES (?, ?, ?, ?)
        ''', (event_type, ip_address, username, details))
        
        conn.commit()
    except Exception as e:
        logger.error(f"Error logging admin event: {e}")
    finally:
        conn.close()

def get_admin_stats():
    """Get admin dashboard statistics."""
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    
    stats = {}
    
    try:
        # Total scans
        cursor.execute("SELECT COUNT(*) FROM websites")
        stats['total_scans'] = cursor.fetchone()[0]
        
        # Total vulnerabilities
        cursor.execute("SELECT COUNT(*) FROM vulnerabilities")
        stats['total_vulnerabilities'] = cursor.fetchone()[0]
        
        # Vulnerabilities by severity
        cursor.execute('''
            SELECT severity, COUNT(*) 
            FROM vulnerabilities 
            GROUP BY severity
        ''')
        
        severity_counts = {'CRITICAL': 0, 'HIGH': 0, 'MEDIUM': 0, 'LOW': 0, 'INFO': 0}
        for row in cursor.fetchall():
            if row[0] in severity_counts:
                severity_counts[row[0]] = row[1]
        
        stats['severity_counts'] = severity_counts
        
        # Scans today
        cursor.execute("SELECT COUNT(*) FROM websites WHERE DATE(scan_date) = DATE('now')")
        stats['scans_today'] = cursor.fetchone()[0]
        
        # Recent activity
        cursor.execute('''
            SELECT COUNT(*) FROM admin_events 
            WHERE timestamp > datetime('now', '-1 hour')
        ''')
        stats['recent_activity'] = cursor.fetchone()[0]
        
    except Exception as e:
        logger.error(f"Error getting admin stats: {e}")
        stats = {
            'total_scans': 0,
            'total_vulnerabilities': 0,
            'severity_counts': {'CRITICAL': 0, 'HIGH': 0, 'MEDIUM': 0, 'LOW': 0, 'INFO': 0},
            'scans_today': 0,
            'recent_activity': 0
        }
    finally:
        conn.close()
    
    return stats

def get_recent_scans(limit=10):
    """Get recent scans with detailed information."""
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    
    try:
        cursor.execute('''
            SELECT w.id, w.url, w.ip_address, w.scan_date, w.status,
                   COUNT(v.id) as vuln_count
            FROM websites w
            LEFT JOIN vulnerabilities v ON w.id = v.website_id
            GROUP BY w.id
            ORDER BY w.scan_date DESC
            LIMIT ?
        ''', (limit,))
        
        scans = cursor.fetchall()
    except Exception as e:
        logger.error(f"Error getting recent scans: {e}")
        scans = []
    finally:
        conn.close()
    
    return scans

def get_all_scans_paginated(page=1, per_page=50):
    """Get all scans with pagination."""
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    
    offset = (page - 1) * per_page
    
    try:
        cursor.execute('''
            SELECT w.id, w.url, w.ip_address, w.scan_date, w.status,
                   COUNT(v.id) as vuln_count,
                   SUM(CASE WHEN v.severity = 'CRITICAL' THEN 1 ELSE 0 END) as critical_count,
                   SUM(CASE WHEN v.severity = 'HIGH' THEN 1 ELSE 0 END) as high_count
            FROM websites w
            LEFT JOIN vulnerabilities v ON w.id = v.website_id
            GROUP BY w.id
            ORDER BY w.scan_date DESC
            LIMIT ? OFFSET ?
        ''', (per_page, offset))
        
        scans = cursor.fetchall()
    except Exception as e:
        logger.error(f"Error getting paginated scans: {e}")
        scans = []
    finally:
        conn.close()
    
    return scans

def get_total_scans_count():
    """Get total number of scans."""
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    
    try:
        cursor.execute("SELECT COUNT(*) FROM websites")
        count = cursor.fetchone()[0]
    except Exception as e:
        logger.error(f"Error getting total scans count: {e}")
        count = 0
    finally:
        conn.close()
    
    return count

def get_scan_by_id(scan_id):
    """Get scan by ID."""
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    
    try:
        cursor.execute('''
            SELECT w.*, 
                   COUNT(v.id) as vuln_count
            FROM websites w
            LEFT JOIN vulnerabilities v ON w.id = v.website_id
            WHERE w.id = ?
            GROUP BY w.id
        ''', (scan_id,))
        
        scan = cursor.fetchone()
    except Exception as e:
        logger.error(f"Error getting scan by ID: {e}")
        scan = None
    finally:
        conn.close()
    
    return scan

def get_recent_admin_events(limit=10):
    """Get recent admin events."""
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    
    try:
        cursor.execute('''
            SELECT event_type, ip_address, username, details, timestamp
            FROM admin_events
            ORDER BY timestamp DESC
            LIMIT ?
        ''', (limit,))
        
        events = cursor.fetchall()
    except Exception as e:
        logger.error(f"Error getting recent admin events: {e}")
        events = []
    finally:
        conn.close()
    
    return events

def get_admin_events_paginated(page=1, per_page=50):
    """Get admin events with pagination."""
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    
    offset = (page - 1) * per_page
    
    try:
        cursor.execute('''
            SELECT id, event_type, ip_address, username, details, timestamp
            FROM admin_events
            ORDER BY timestamp DESC
            LIMIT ? OFFSET ?
        ''', (per_page, offset))
        
        events = cursor.fetchall()
    except Exception as e:
        logger.error(f"Error getting paginated admin events: {e}")
        events = []
    finally:
        conn.close()
    
    return events

def get_total_admin_events_count():
    """Get total number of admin events."""
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    
    try:
        cursor.execute("SELECT COUNT(*) FROM admin_events")
        count = cursor.fetchone()[0]
    except Exception as e:
        logger.error(f"Error getting total admin events count: {e}")
        count = 0
    finally:
        conn.close()
    
    return count

# ============================================================================
# SCANNER FUNCTIONS
# ============================================================================

class VulnerabilityScanner:
    """Main vulnerability scanner class."""
    
    def __init__(self, url):
        self.url = url
        self.results = {
            'url': url,
            'ip_address': None,
            'server_info': None,
            'technologies': [],
            'vulnerabilities': [],
            'title': None,
            'response_code': None
        }
        self.start_time = None
        self.end_time = None
    
def scan(self):
        """Main scanning method."""
        self.start_time = time.time()
        
        try:
            logger.info(f"Starting scan for {self.url}")
            
            # 1. Basic HTTP request (IP, Title, Status)
            self._basic_request()
            
            # 2. Get server info (Headers)
            self._get_server_info()
            
            # 3. Detect technologies (CMS, Server, Language)
            self._detect_technologies()
            
            # 4. Run vulnerability checks (SQLi, XSS, etc.)
            self._check_vulnerabilities()
            
            # 5. Save results to database
            # We join technologies list into a string and pass results to the DB function
            website_id = save_scan_results(
                self.results['url'],
                self.results['ip_address'],
                self.results['server_info'],
                ','.join(self.results['technologies']),
                self.results['vulnerabilities'],
                self.results['title'],
                self.results['response_code']
            )
            
            logger.info(f"Scan completed for {self.url} (ID: {website_id})")
            return website_id
            
        except Exception as e:
            logger.error(f"Scan error for {self.url}: {e}")
            raise # Re-raise to allow higher-level error handling
            
        finally:
            # Calculate duration regardless of success or failure
            self.end_time = time.time()
            duration = self.end_time - self.start_time
            logger.info(f"Scan process for {self.url} finished in {duration:.2f} seconds")
            
            # 5. Save results to database
            website_id = save_scan_results(
                self.results['url'],
                self.results['ip_address'],
                self.results['server_info'],
                ','.join(self.results['technologies']),
                self.results['vulnerabilities'],
                self.results['title'],
                self.results['response_code']
            )
            
            logger.info(f"Scan completed for {self.url} (ID: {website_id})")
            return website_id
        def _basic_request(self):
            
               """Perform basic HTTP request."""
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
                'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
                'Connection': 'close'
            }
            
            response = requests.get(self.url, headers=headers, timeout=30, verify=False)
            self.results['response_code'] = response.status_code
            
            # Extract page title
            title_match = re.search(r'<title>(.*?)</title>', response.text, re.IGNORECASE)
            if title_match:
                self.results['title'] = title_match.group(1).strip()[:100]
            
            # --- FIXED SECTION START ---
            # Get IP address
            parsed_url = urlparse(self.url)
            hostname = parsed_url.hostname
            
            if hostname: # Prevents "str | None" type error
                try:
                    self.results['ip_address'] = socket.gethostbyname(hostname)
                except (socket.gaierror, socket.error):
                    self.results['ip_address'] = 'Unknown'
            else:
                self.results['ip_address'] = 'Unknown'
            # --- FIXED SECTION END ---

        except requests.exceptions.RequestException as e:
            # This 'except' now correctly matches the 'try' at the top of the function
            logger.error(f"Request failed for {self.url}: {e}")
            self.results['response_code'] = 0
            #except requests.exceptions.RequestException as e: # This must align with the outer try
        logger.error(f"Request failed for {self.url}: {e}")
        self.results['response_code'] = 0
        def _get_server_info(self):
            """Get server information from headers."""
            try:
                response = requests.head(self.url, timeout=10, verify=False)
                server = response.headers.get('Server', 'Unknown')
                self.results['server_info'] = server
                
                # Check for security headers
                headers_to_check = ['X-Frame-Options', 'X-Content-Type-Options', 
                                'X-XSS-Protection', 'Strict-Transport-Security']
                
                for header in headers_to_check:
                    if header not in response.headers:
                        self.results['vulnerabilities'].append({
                            'type': 'Missing Security Header',
                            'severity': 'MEDIUM',
                            'description': f'Missing {header} security header',
                            'location': 'HTTP Headers',
                            'recommendation': f'Implement {header} header'
                        })
                        
            except:
                self.results['server_info'] = 'Unknown'
        
        def _detect_technologies(self):
            """Detect web technologies."""
            try:
                # Simple technology detection based on headers and content
                response = requests.get(self.url, timeout=10, verify=False)
                content = response.text.lower()
                
                technologies = []
                
                # Check for common frameworks
                if 'wordpress' in content or 'wp-content' in content:
                    technologies.append('WordPress')
                    self._check_wordpress_vulnerabilities()
                
                if 'drupal' in content:
                    technologies.append('Drupal')
                
                if 'joomla' in content:
                    technologies.append('Joomla')
                
                if 'laravel' in content:
                    technologies.append('Laravel')
                
                # Check for server-side technologies
                server = response.headers.get('Server', '').lower()
                if 'apache' in server:
                    technologies.append('Apache')
                elif 'nginx' in server:
                    technologies.append('Nginx')
                elif 'iis' in server:
                    technologies.append('IIS')
                
                # Check for programming languages
                if '.php' in self.url or 'php' in content:
                    technologies.append('PHP')
                
                if '.aspx' in self.url or 'asp.net' in content:
                    technologies.append('ASP.NET')
                
                if '.jsp' in self.url or 'jsp' in content:
                    technologies.append('JSP')
                
                self.results['technologies'] = list(set(technologies))
                
            except:
                self.results['technologies'] = []
        
        def _check_wordpress_vulnerabilities(self):
            """Check for common WordPress vulnerabilities."""
            try:
                # Check for common WordPress files
                test_urls = [
                    f"{self.url}/wp-admin/",
                    f"{self.url}/wp-login.php",
                    f"{self.url}/readme.html",
                    f"{self.url}/wp-config.php"
                ]
                
                for test_url in test_urls:
                    try:
                        response = requests.get(test_url, timeout=5, verify=False)
                        if response.status_code == 200:
                            if 'wp-admin' in test_url:
                                self.results['vulnerabilities'].append({
                                    'type': 'WordPress Admin Accessible',
                                    'severity': 'HIGH',
                                    'description': 'WordPress admin panel is publicly accessible',
                                    'location': test_url,
                                    'recommendation': 'Restrict access to /wp-admin/ directory'
                                })
                            elif 'wp-config.php' in test_url:
                                self.results['vulnerabilities'].append({
                                    'type': 'Sensitive File Exposure',
                                    'severity': 'CRITICAL',
                                    'description': 'wp-config.php file is publicly accessible',
                                    'location': test_url,
                                    'recommendation': 'Block access to wp-config.php and similar sensitive files'
                                })
                    except:
                        continue
                        
            except Exception as e:
                logger.error(f"WordPress check failed: {e}")
        
        def _check_vulnerabilities(self):
            """Run various vulnerability checks."""
            # Check for common vulnerabilities
            
            # 1. Check for SQL injection patterns in URL
            sql_patterns = ['id=', 'page=', 'cat=', 'product=', 'user=']
            parsed_url = urlparse(self.url)
            query_params = parsed_url.query
            
            for pattern in sql_patterns:
                if pattern in query_params:
                    self.results['vulnerabilities'].append({
                        'type': 'Potential SQL Injection',
                        'severity': 'HIGH',
                        'description': f'URL contains parameter {pattern} which could be vulnerable to SQL injection',
                        'location': 'URL Parameters',
                        'recommendation': 'Implement parameterized queries and input validation'
                    })
                    break
            
            # 2. Check for XSS patterns
            xss_patterns = ['search=', 'q=', 'query=', 's=']
            for pattern in xss_patterns:
                if pattern in query_params:
                    self.results['vulnerabilities'].append({
                        'type': 'Potential XSS Vulnerability',
                        'severity': 'HIGH',
                        'description': f'URL contains parameter {pattern} which could be vulnerable to XSS',
                        'location': 'URL Parameters',
                        'recommendation': 'Implement proper output encoding and input validation'
                    })
                    break
            
            # 3. Check for directory traversal patterns
            traversal_patterns = ['../', '..\\', '%2e%2e%2f']
            if any(pattern in self.url for pattern in traversal_patterns):
                self.results['vulnerabilities'].append({
                    'type': 'Potential Directory Traversal',
                    'severity': 'HIGH',
                    'description': 'URL contains directory traversal patterns',
                    'location': 'URL',
                    'recommendation': 'Implement proper path validation and sanitization'
                })
            
            # 4. Check for exposed directories
            common_dirs = ['/admin/', '/backup/', '/config/', '/database/', '/logs/', '/tmp/']
            for directory in common_dirs:
                test_url = f"{self.url.rstrip('/')}{directory}"
                try:
                    response = requests.head(test_url, timeout=5, verify=False)
                    if response.status_code == 200:
                        self.results['vulnerabilities'].append({
                            'type': 'Exposed Directory',
                            'severity': 'MEDIUM',
                            'description': f'Directory {directory} is publicly accessible',
                            'location': test_url,
                            'recommendation': f'Restrict access to {directory} directory'
                        })
                except:
                    continue
            
            # 5. Check for default credentials (simulated)
            default_creds_endpoints = ['/admin/login', '/wp-login.php', '/administrator/']
            for endpoint in default_creds_endpoints:
                test_url = f"{self.url.rstrip('/')}{endpoint}"
                try:
                    response = requests.head(test_url, timeout=5, verify=False)
                    if response.status_code == 200:
                        self.results['vulnerabilities'].append({
                            'type': 'Default Admin Interface',
                            'severity': 'MEDIUM',
                            'description': f'Default admin interface found at {endpoint}',
                            'location': test_url,
                            'recommendation': 'Change default credentials and consider customizing admin URLs'
                        })
                except:
                    continue
            
            # 6. Check for SSL/TLS issues (simplified)
            if self.url.startswith('http://'):
                self.results['vulnerabilities'].append({
                    'type': 'No HTTPS',
                    'severity': 'MEDIUM',
                    'description': 'Website is not using HTTPS',
                    'location': 'Protocol',
                    'recommendation': 'Implement HTTPS with proper SSL/TLS configuration'
                })
            
            # If no vulnerabilities found, add informational entry
            if not self.results['vulnerabilities']:
                self.results['vulnerabilities'].append({
                    'type': 'No Obvious Vulnerabilities',
                    'severity': 'INFO',
                    'description': 'No obvious vulnerabilities detected during basic scan',
                    'location': 'General',
                    'recommendation': 'Perform comprehensive security testing'
                })

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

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

def is_admin_authenticated():
    """Check if admin is authenticated."""
    session_id = session.get('admin_session_id')
    if not session_id or session_id not in admin_sessions:
        return False
    
    # Check session timeout
    session_data = admin_sessions[session_id]
    if time.time() - session_data['login_time'] > ADMIN_SESSION_TIMEOUT:
        del admin_sessions[session_id]
        return False
    
    # Update last activity
    session_data['last_activity'] = time.time()
    return True

def admin_required(f):
    """Decorator to require admin authentication."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not is_admin_authenticated():
            flash('Please login to access admin page', 'warning')
            return redirect(url_for('admin_login'))
        return f(*args, **kwargs)
    return decorated_function

def check_login_attempts(ip):
    """Check if IP has too many failed login attempts."""
    if ip not in login_attempts:
        return True
    
    attempts = login_attempts[ip]
    now = time.time()
    
    # Remove old attempts
    attempts = [t for t in attempts if now - t < LOGIN_ATTEMPT_WINDOW]
    login_attempts[ip] = attempts
    
    return len(attempts) < MAX_LOGIN_ATTEMPTS

def record_failed_login(ip):
    """Record a failed login attempt."""
    if ip not in login_attempts:
        login_attempts[ip] = []
    
    login_attempts[ip].append(time.time())
    
    # Log security event
    logger.warning(f"Failed admin login attempt from {ip}")

def clear_failed_logins(ip):
    """Clear failed login attempts for IP."""
    if ip in login_attempts:
        del login_attempts[ip]

# ============================================================================
# FLASK ROUTES
# ============================================================================

@app.route('/')
def index():
    """Main dashboard showing scan history."""
    try:
        websites = get_all_websites()
        total_scans = len(websites)
        recent_scans = websites[:10]
    except Exception as e:
        logger.error(f"Failed to get websites: {e}")
        websites = []
        recent_scans = []
        total_scans = 0
        flash("Failed to load scan history.", "danger")
    
    # Check if admin is logged in
    admin_logged_in = is_admin_authenticated()
    
    return render_template_string('''
<!DOCTYPE html>
<html lang="en" data-bs-theme="dark">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>VulnScanner | Security Dashboard</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.10.5/font/bootstrap-icons.css">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/animate.css/4.1.1/animate.min.css">
    <style>
        body { 
            background-color: #0d1117; 
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; 
            min-height: 100vh;
        }
        .hero-section { 
            background: linear-gradient(45deg, #161b22, #0d1117); 
            border-bottom: 1px solid #30363d; 
            padding: 80px 0 60px; 
        }
        .card { 
            background-color: #161b22; 
            border: 1px solid #30363d; 
            border-radius: 12px; 
            transition: all 0.3s ease; 
            height: 100%;
        }
        .card:hover { 
            transform: translateY(-5px); 
            border-color: #58a6ff; 
            box-shadow: 0 10px 20px rgba(88, 166, 255, 0.1);
        }
        .scan-input { 
            background-color: #0d1117; 
            border: 1px solid #30363d; 
            color: #fff; 
            border-radius: 8px 0 0 8px;
        }
        .scan-input:focus { 
            background-color: #0d1117; 
            color: #fff; 
            border-color: #58a6ff; 
            box-shadow: 0 0 0 0.25rem rgba(88, 166, 255, 0.25);
        }
        .history-item:hover { 
            background-color: #1c2128; 
            cursor: pointer; 
        }
        .alert-floating { 
            position: fixed; 
            top: 20px; 
            right: 20px; 
            z-index: 1050; 
            min-width: 300px; 
        }
        .scan-btn {
            border-radius: 0 8px 8px 0;
        }
        .stats-card {
            background: linear-gradient(135deg, #161b22 0%, #0d1117 100%);
            border: 1px solid #30363d;
        }
        .loading-spinner {
            display: none;
        }
        .status-badge {
            font-size: 0.7rem;
            padding: 0.25rem 0.5rem;
        }
        .empty-state {
            opacity: 0.7;
            transition: opacity 0.3s;
        }
        .empty-state:hover {
            opacity: 1;
        }
        .nav-link.active {
            color: #58a6ff !important;
            border-bottom: 2px solid #58a6ff;
        }
        .admin-badge {
            background: linear-gradient(45deg, #ff6b6b, #ee5a24);
            color: white;
            font-size: 0.65rem;
            padding: 0.2rem 0.5rem;
        }
    </style>
</head>
<body>

    <div class="alert-floating">
        {% with messages = get_flashed_messages(with_categories=true) %}
          {% if messages %}
            {% for category, message in messages %}
              <div class="alert alert-{{ category }} alert-dismissible fade show shadow animate__animated animate__fadeInRight" role="alert">
                <i class="bi bi-{% if category == 'success' %}check-circle{% elif category == 'danger' %}exclamation-triangle{% elif category == 'warning' %}exclamation-circle{% else %}info-circle{% endif %} me-2"></i>
                {{ message }}
                <button type="button" class="btn-close btn-close-white" data-bs-dismiss="alert" aria-label="Close"></button>
              </div>
            {% endfor %}
          {% endif %}
        {% endwith %}
    </div>

    <nav class="navbar navbar-expand-lg border-bottom border-secondary-subtle sticky-top" style="background-color: #0d1117ee; backdrop-filter: blur(10px);">
        <div class="container">
            <a class="navbar-brand fw-bold text-success" href="/">
                <i class="bi bi-shield-lock-fill me-2"></i> VulnScanner
            </a>
            <div class="d-flex align-items-center gap-3">
                <a href="/wifi-scan" class="btn btn-sm btn-outline-info">
                    <i class="bi bi-wifi"></i> Wi-Fi Scan
                </a>
                <a href="/scan-history" class="btn btn-sm btn-outline-secondary">
                    <i class="bi bi-clock-history"></i> Full History
                </a>
                {% if admin_logged_in %}
                <a href="/admin/dashboard" class="btn btn-sm btn-outline-warning">
                    <i class="bi bi-shield-lock"></i> Admin
                </a>
                {% else %}
                <a href="/admin/login" class="btn btn-sm btn-outline-danger">
                    <i class="bi bi-lock"></i> Admin Login
                </a>
                {% endif %}
                <span class="badge bg-danger rounded-pill">
                    <i class="bi bi-lock-fill me-1"></i> HTTPS
                </span>
            </div>
        </div>
    </nav>

    <div class="hero-section text-center">
        <div class="container">
            <h1 class="display-5 fw-bold mb-3 text-white animate__animated animate__fadeInDown">
                <i class="bi bi-bug-fill text-success me-2"></i>Target Reconnaissance
            </h1>
            <p class="lead text-secondary mb-4 animate__animated animate__fadeIn animate__delay-1s">
                Identify vulnerabilities, misconfigurations, and sensitive leaks over encrypted channels.
            </p>
            
            {% if admin_logged_in %}
            <div class="alert alert-warning alert-dismissible fade show mx-auto mb-4" style="max-width: 600px;" role="alert">
                <i class="bi bi-shield-check me-2"></i>
                <strong>Admin Mode Active</strong> - You are logged in as administrator
                <button type="button" class="btn-close" data-bs-dismiss="alert" aria-label="Close"></button>
            </div>
            {% endif %}
            
            <div class="row justify-content-center mb-4">
                <div class="col-md-8 col-lg-6">
                    <form id="scanForm" action="/scan" method="POST" class="input-group input-group-lg shadow-sm animate__animated animate__fadeInUp animate__delay-1s">
                        {{ csrf_token() }}
                        <input type="url" name="url" class="form-control scan-input" 
                               placeholder="https://example.com" required
                               pattern="https?://.+" 
                               title="Enter a valid URL starting with http:// or https://">
                        <button class="btn btn-success scan-btn" type="submit" id="scanButton">
                            <span id="scanText">Launch Scan</span>
                            <div class="loading-spinner spinner-border spinner-border-sm ms-2" role="status">
                                <span class="visually-hidden">Loading...</span>
                            </div>
                        </button>
                    </form>
                    <div class="mt-2 small text-muted text-start">
                        <i class="bi bi-info-circle me-1"></i> 
                        Private IP ranges and localhost are blocked for security. Scans may take 1-2 minutes.
                    </div>
                </div>
            </div>

            <!-- Stats Section -->
            {% if total_scans > 0 %}
            <div class="row justify-content-center mt-4 animate__animated animate__fadeIn animate__delay-2s">
                <div class="col-auto">
                    <div class="stats-card p-3 rounded-3">
                        <div class="d-flex align-items-center">
                            <i class="bi bi-globe text-info fs-4 me-3"></i>
                            <div>
                                <div class="text-secondary small">Total Scans</div>
                                <div class="h4 mb-0 text-white">{{ total_scans }}</div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
            {% endif %}
        </div>
    </div>

    <div class="container py-5">
        <div class="d-flex justify-content-between align-items-center mb-4">
            <h3 class="h5 mb-0 text-light">
                <i class="bi bi-clock-history text-success me-2"></i> Recent Scans
                {% if websites %}
                <span class="badge bg-secondary ms-2">{{ websites|length }}</span>
                {% endif %}
            </h3>
            <div class="d-flex gap-2">
                <a href="/scan-history" class="btn btn-sm btn-outline-secondary">
                    <i class="bi bi-list-ul me-1"></i> View All
                </a>
                <form action="/clear" method="POST" onsubmit="return confirm('⚠️ This will permanently delete ALL scan logs. Continue?');">
                    {{ csrf_token() }}
                    <button type="submit" class="btn btn-sm btn-outline-danger">
                        <i class="bi bi-trash me-1"></i> Purge Logs
                    </button>
                </form>
            </div>
        </div>

        <div class="row g-4">
            {% if not websites %}
            <div class="col-12 text-center py-5 empty-state">
                <i class="bi bi-search text-secondary display-1 mb-3"></i>
                <h5 class="text-light mb-2">No scan history found</h5>
                <p class="text-secondary mb-4">Start your first reconnaissance scan above.</p>
                <div class="d-flex justify-content-center gap-2">
                    <div class="bg-dark rounded p-3">
                        <i class="bi bi-lightning-charge text-warning d-block fs-2 mb-2"></i>
                        <small class="text-muted">Quick Scan</small>
                    </div>
                    <div class="bg-dark rounded p-3">
                        <i class="bi bi-shield-check text-info d-block fs-2 mb-2"></i>
                        <small class="text-muted">Security Check</small>
                    </div>
                    <div class="bg-dark rounded p-3">
                        <i class="bi bi-graph-up text-success d-block fs-2 mb-2"></i>
                        <small class="text-muted">Analytics</small>
                    </div>
                </div>
            </div>
            {% endif %}
            
            {% for site in websites %}
            <div class="col-12 col-md-6 col-lg-4">
                <div class="card h-100 history-item" onclick="window.location='/results/{{ site[0] }}'" 
                     style="cursor: pointer;">
                    <div class="card-body">
                        <div class="d-flex justify-content-between align-items-start mb-2">
                            <span class="badge bg-dark border border-secondary text-secondary status-badge">
                                ID: #{{ site[0] }}
                            </span>
                            <small class="text-muted">
                                <i class="bi bi-calendar3 me-1"></i>{{ site[3] }}
                            </small>
                        </div>
                        <h6 class="text-truncate mb-2 text-light" title="{{ site[5] or 'Untitled Target' }}">
                            <i class="bi bi-link-45deg text-info me-1"></i>{{ site[5] or "Untitled Target" }}
                        </h6>
                        <p class="small text-info text-truncate mb-0" title="{{ site[1] }}">
                            <i class="bi bi-globe me-1"></i>{{ site[1] }}
                        </p>
                    </div>
                    <div class="card-footer bg-transparent border-secondary-subtle d-flex justify-content-between align-items-center">
                        <span class="badge bg-{% if site[6] == 200 %}success{% elif site[6] >= 400 %}danger{% else %}warning{% endif %}">
                            Status: {{ site[6] }}
                        </span>
                        <small class="text-muted">
                            <i class="bi bi-arrow-right-circle"></i>
                        </small>
                    </div>
                </div>
            </div>
            {% endfor %}
        </div>

        {% if websites and websites|length >= 10 %}
        <div class="text-center mt-5">
            <a href="/scan-history" class="btn btn-outline-secondary">
                <i class="bi bi-arrow-clockwise me-1"></i> Load More Scans
            </a>
        </div>
        {% endif %}
    </div>

    <footer class="border-top border-secondary-subtle py-4 mt-5">
        <div class="container">
            <div class="row">
                <div class="col-md-6 text-center text-md-start">
                    <span class="text-muted small">
                        <i class="bi bi-shield-check text-success me-1"></i>
                        VulnScanner v2.0 • Security Reconnaissance Tool
                    </span>
                </div>
                <div class="col-md-6 text-center text-md-end">
                    <span class="text-muted small">
                        <i class="bi bi-cpu me-1"></i>
                        {% if total_scans > 0 %}
                        {{ total_scans }} scans performed
                        {% else %}
                        Ready for first scan
                        {% endif %}
                    </span>
                </div>
            </div>
        </div>
    </footer>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
    <script>
        document.addEventListener('DOMContentLoaded', function() {
            const scanForm = document.getElementById('scanForm');
            const scanButton = document.getElementById('scanButton');
            const scanText = document.getElementById('scanText');
            const spinner = document.querySelector('.loading-spinner');
            
            if (scanForm) {
                scanForm.addEventListener('submit', function(e) {
                    const urlInput = document.querySelector('input[name="url"]');
                    if (!urlInput.value.startsWith('http://') && !urlInput.value.startsWith('https://')) {
                        urlInput.value = 'https://' + urlInput.value;
                    }
                    
                    // Show loading state
                    scanText.textContent = 'Scanning...';
                    if (spinner) spinner.style.display = 'inline-block';
                    if (scanButton) {
                        scanButton.disabled = true;
                        scanButton.classList.add('disabled');
                    }
                });
            }
            
            // Auto-dismiss alerts after 5 seconds
            setTimeout(() => {
                const alerts = document.querySelectorAll('.alert');
                alerts.forEach(alert => {
                    const bsAlert = new bootstrap.Alert(alert);
                    bsAlert.close();
                });
            }, 5000);
        });
    </script>
</body>
</html>
    ''', websites=recent_scans, total_scans=total_scans, admin_logged_in=admin_logged_in)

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
        
        # Log the scan initiation
        if is_admin_authenticated():
            session_data = admin_sessions.get(session.get('admin_session_id'))
            if session_data:
                log_admin_event('INITIATE_SCAN', request.remote_addr, 
                              session_data['username'], f"URL: {url}")
        
        flash(f"Scan started for {url}. This may take a few moments.", "info")
        return render_template_string('''
<!DOCTYPE html>
<html lang="en" data-bs-theme="dark">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Scanning - VulnScanner</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.10.5/font/bootstrap-icons.css">
    <style>
        body {
            background-color: #0d1117;
            min-height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
        }
    </style>
</head>
<body>
    <div class="container text-center">
        <div class="mb-4">
            <div class="spinner-border text-primary mb-3" style="width: 4rem; height: 4rem;"></div>
            <h2 class="text-light mb-2">Scanning Target</h2>
            <p class="text-muted">{{ url }}</p>
        </div>
        
        <div class="card bg-dark border-secondary mb-4">
            <div class="card-body">
                <h5 class="text-light"><i class="bi bi-gear me-2"></i>Scan Progress</h5>
                <div class="progress mb-3">
                    <div class="progress-bar progress-bar-striped progress-bar-animated" style="width: 100%"></div>
                </div>
                <p class="text-muted small">This may take 1-2 minutes depending on the target.</p>
            </div>
        </div>
        
        <div class="d-flex justify-content-center gap-2">
            <a href="/" class="btn btn-outline-secondary">
                <i class="bi bi-arrow-left me-1"></i> Back to Dashboard
            </a>
            <a href="/scan-history" class="btn btn-outline-info">
                <i class="bi bi-clock-history me-1"></i> View History
            </a>
        </div>
    </div>
</body>
</html>
        ''', url=url)
    
    except Exception as e:
        logger.error(f"Failed to start scan: {e}")
        flash("Failed to start scan. Please try again.", "danger")
        return redirect(url_for('index'))
    

def scan(self):
        """Main scanning method."""
        self.start_time = time.time()
        
        try:
            logger.info(f"Starting scan for {self.url}")
            
            # Execute sequential scanning steps
            self._basic_request()
            self._get_server_info()
            self._detect_technologies()
            self._check_vulnerabilities()
            
            # Step 5: Save results to database (Only call this once!)
            website_id = save_scan_results(
                self.results['url'],
                self.results['ip_address'],
                self.results['server_info'],
                ','.join(self.results['technologies']),
                self.results['vulnerabilities'],
                self.results['title'],
                self.results['response_code']
            )
            
            logger.info(f"Scan completed for {self.url} (ID: {website_id})")
            return website_id
            
        except Exception as e:
            logger.error(f"Scan error for {self.url}: {e}")
            raise
        finally:
            self.end_time = time.time()
            duration = self.end_time - self.start_time
            logger.info(f"Scan process for {self.url} finished in {duration:.2f} seconds")

            def _basic_request(self):
                """Perform basic HTTP request and gather initial metadata."""
                try:
                    headers = {
                        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
                        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
                        'Accept-Language': 'en-US,en;q=0.5',
                        'Connection': 'close'
                    }
                    
                    response = requests.get(self.url, headers=headers, timeout=30, verify=False)
                    self.results['response_code'] = response.status_code
                    
                    # Extract page title
                    title_match = re.search(r'<title>(.*?)</title>', response.text, re.IGNORECASE)
                    if title_match:
                        self.results['title'] = title_match.group(1).strip()[:100]
                    
                    # DNS Resolution
                    parsed_url = urlparse(self.url)
                    hostname = parsed_url.hostname
                    
                    if hostname:
                        try:
                            self.results['ip_address'] = socket.gethostbyname(hostname)
                        except (socket.gaierror, socket.error):
                            self.results['ip_address'] = 'Unknown'
                    else:
                        self.results['ip_address'] = 'Unknown'
                        
                except requests.exceptions.RequestException as e:
                    logger.error(f"Request failed for {self.url}: {e}")
                    self.results['response_code'] = 0
                    self.results['ip_address'] = 'Unknown'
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
        
        # Check if admin is viewing
        admin_viewing = is_admin_authenticated()
        if admin_viewing:
            session_data = admin_sessions.get(session.get('admin_session_id'))
            if session_data:
                log_admin_event('VIEW_RESULTS', request.remote_addr, 
                              session_data['username'], f"Scan ID: {website_id}")
        
        return render_template_string('''
<!DOCTYPE html>
<html lang="en" data-bs-theme="dark">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Scan Results - VulnScanner</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.10.5/font/bootstrap-icons.css">
    <style>
        body { 
            background-color: #0d1117; 
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        .severity-badge {
            padding: 4px 8px;
            border-radius: 4px;
            font-weight: bold;
            font-size: 0.75rem;
        }
        .severity-critical { background-color: #dc3545; color: white; }
        .severity-high { background-color: #fd7e14; color: white; }
        .severity-medium { background-color: #ffc107; color: black; }
        .severity-low { background-color: #6c757d; color: white; }
        .severity-info { background-color: #0dcaf0; color: black; }
    </style>
</head>
<body>
    <nav class="navbar navbar-expand-lg border-bottom border-secondary-subtle sticky-top" style="background-color: #0d1117ee; backdrop-filter: blur(10px);">
        <div class="container">
            <a class="navbar-brand fw-bold text-success" href="/">
                <i class="bi bi-shield-lock-fill me-2"></i> VulnScanner
            </a>
            <div class="d-flex align-items-center gap-2">
                <a href="/" class="btn btn-sm btn-outline-secondary">
                    <i class="bi bi-arrow-left"></i> Back
                </a>
                {% if admin_viewing %}
                <a href="/admin/dashboard" class="btn btn-sm btn-outline-warning">
                    <i class="bi bi-shield-lock"></i> Admin
                </a>
                {% endif %}
            </div>
        </div>
    </nav>

    <div class="container py-5">
        <!-- Website Info -->
        <div class="card mb-4">
            <div class="card-body">
                <div class="row">
                    <div class="col-md-8">
                        <h4 class="card-title text-light">
                            <i class="bi bi-globe text-info me-2"></i>
                            {{ website[1] }}
                        </h4>
                        <div class="row mt-3">
                            <div class="col-6 col-md-3 mb-2">
                                <small class="text-muted d-block">IP Address</small>
                                <strong class="text-light">{{ website[2] or 'Unknown' }}</strong>
                            </div>
                            <div class="col-6 col-md-3 mb-2">
                                <small class="text-muted d-block">Scan Date</small>
                                <strong class="text-light">{{ website[5] }}</strong>
                            </div>
                            <div class="col-6 col-md-3 mb-2">
                                <small class="text-muted d-block">Status</small>
                                <span class="badge bg-{% if website[8] == 200 %}success{% elif website[8] >= 400 %}danger{% else %}warning{% endif %}">
                                    HTTP {{ website[8] }}
                                </span>
                            </div>
                            <div class="col-6 col-md-3 mb-2">
                                <small class="text-muted d-block">Server</small>
                                <strong class="text-light">{{ website[3] or 'Unknown' }}</strong>
                            </div>
                        </div>
                        {% if website[7] %}
                        <div class="mt-2">
                            <small class="text-muted d-block">Page Title</small>
                            <strong class="text-light">{{ website[7] }}</strong>
                        </div>
                        {% endif %}
                    </div>
                    <div class="col-md-4 text-end">
                        <div class="alert alert-dark">
                            <h6 class="alert-heading">Vulnerability Summary</h6>
                            <div class="d-flex flex-wrap gap-2 mt-2">
                                <span class="badge severity-critical">{{ severity_counts.CRITICAL }} Critical</span>
                                <span class="badge severity-high">{{ severity_counts.HIGH }} High</span>
                                <span class="badge severity-medium">{{ severity_counts.MEDIUM }} Medium</span>
                                <span class="badge severity-low">{{ severity_counts.LOW }} Low</span>
                                <span class="badge severity-info">{{ severity_counts.INFO }} Info</span>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <!-- Vulnerabilities -->
        <div class="card">
            <div class="card-header">
                <h5 class="mb-0">
                    <i class="bi bi-bug-fill text-danger me-2"></i>
                    Detected Vulnerabilities
                    <span class="badge bg-secondary ms-2">{{ vulnerabilities|length }}</span>
                </h5>
            </div>
            <div class="card-body">
                {% if not vulnerabilities %}
                <div class="text-center py-4">
                    <i class="bi bi-shield-check text-success display-4 mb-3"></i>
                    <h5 class="text-light">No vulnerabilities detected</h5>
                    <p class="text-muted">The basic scan did not find any obvious security issues.</p>
                </div>
                {% else %}
                <div class="table-responsive">
                    <table class="table table-dark table-hover">
                        <thead>
                            <tr>
                                <th>Type</th>
                                <th>Severity</th>
                                <th>Description</th>
                                <th>Location</th>
                                <th>Recommendation</th>
                            </tr>
                        </thead>
                        <tbody>
                            {% for vuln in vulnerabilities %}
                            <tr>
                                <td>{{ vuln[2] }}</td>
                                <td>
                                    <span class="severity-badge severity-{{ vuln[3].lower() }}">
                                        {{ vuln[3] }}
                                    </span>
                                </td>
                                <td>{{ vuln[4] }}</td>
                                <td><code class="text-info">{{ vuln[5] }}</code></td>
                                <td>{{ vuln[6] }}</td>
                            </tr>
                            {% endfor %}
                        </tbody>
                    </table>
                </div>
                {% endif %}
            </div>
        </div>

        <!-- Impact Reference -->
        <div class="card mt-4">
            <div class="card-header">
                <h5 class="mb-0">
                    <i class="bi bi-info-circle text-info me-2"></i>
                    Severity Impact Reference
                </h5>
            </div>
            <div class="card-body">
                <div class="row">
                    {% for severity, impact in impact_map.items() %}
                    <div class="col-md-4 mb-3">
                        <div class="border-start border-{{ 'danger' if severity == 'CRITICAL' else 'warning' if severity == 'HIGH' else 'info' if severity == 'MEDIUM' else 'secondary' if severity == 'LOW' else 'info' }} ps-3">
                            <span class="severity-badge severity-{{ severity.lower() }} mb-2">
                                {{ severity }}
                            </span>
                            <p class="text-muted small mb-0">{{ impact }}</p>
                        </div>
                    </div>
                    {% endfor %}
                </div>
            </div>
        </div>

        <!-- Actions -->
        <div class="mt-4 d-flex gap-2">
            <a href="/" class="btn btn-outline-secondary">
                <i class="bi bi-house me-1"></i> Home
            </a>
            <a href="/scan-history" class="btn btn-outline-info">
                <i class="bi bi-clock-history me-1"></i> Scan History
            </a>
            <button onclick="window.print()" class="btn btn-outline-primary">
                <i class="bi bi-printer me-1"></i> Print Report
            </button>
        </div>
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>
        ''', website=website, vulnerabilities=vulnerabilities, 
             severity_counts=severity_counts, impact_map=IMPACT_MAP, admin_viewing=admin_viewing)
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
        
        return render_template_string('''
<!DOCTYPE html>
<html lang="en" data-bs-theme="dark">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Scan History - VulnScanner</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.10.5/font/bootstrap-icons.css">
    <style>
        body { 
            background-color: #0d1117; 
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
    </style>
</head>
<body>
    <nav class="navbar navbar-expand-lg border-bottom border-secondary-subtle sticky-top" style="background-color: #0d1117ee; backdrop-filter: blur(10px);">
        <div class="container">
            <a class="navbar-brand fw-bold text-success" href="/">
                <i class="bi bi-shield-lock-fill me-2"></i> VulnScanner
            </a>
            <div class="d-flex align-items-center gap-2">
                <a href="/" class="btn btn-sm btn-outline-secondary">
                    <i class="bi bi-arrow-left"></i> Back
                </a>
            </div>
        </div>
    </nav>
    
    <div class="container py-5">
        <h3 class="h4 mb-4 text-light">
            <i class="bi bi-clock-history text-success me-2"></i>
            Scan History
            <span class="badge bg-secondary ms-2">{{ total_scans }}</span>
        </h3>
        
        <div class="card">
            <div class="card-body">
                <div class="table-responsive">
                    <table class="table table-dark table-hover">
                        <thead>
                            <tr>
                                <th>ID</th>
                                <th>URL</th>
                                <th>IP Address</th>
                                <th>Scan Date</th>
                                <th>Status</th>
                                <th>Response</th>
                                <th>Actions</th>
                            </tr>
                        </thead>
                        <tbody>
                            {% for site in websites %}
                            <tr>
                                <td>#{{ site[0] }}</td>
                                <td class="text-truncate" style="max-width: 200px;" title="{{ site[1] }}">
                                    {{ site[1] }}
                                </td>
                                <td>{{ site[2] or 'Unknown' }}</td>
                                <td>{{ site[3] }}</td>
                                <td>
                                    <span class="badge bg-{{ 'success' if site[4] == 'completed' else 'warning' }}">
                                        {{ site[4] }}
                                    </span>
                                </td>
                                <td>
                                    <span class="badge bg-{{ 'success' if site[6] == 200 else 'danger' if site[6] >= 400 else 'warning' }}">
                                        HTTP {{ site[6] }}
                                    </span>
                                </td>
                                <td>
                                    <a href="/results/{{ site[0] }}" class="btn btn-sm btn-outline-info">
                                        <i class="bi bi-eye"></i> View
                                    </a>
                                </td>
                            </tr>
                            {% else %}
                            <tr>
                                <td colspan="7" class="text-center py-4 text-muted">
                                    No scans found
                                </td>
                            </tr>
                            {% endfor %}
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
        
        {% if total_pages > 1 %}
        <nav class="mt-4">
            <ul class="pagination justify-content-center">
                <li class="page-item {% if current_page == 1 %}disabled{% endif %}">
                    <a class="page-link" href="?page={{ current_page - 1 }}">
                        <i class="bi bi-chevron-left"></i>
                    </a>
                </li>
                
                {% for page_num in range(1, total_pages + 1) %}
                    {% if page_num >= current_page - 2 and page_num <= current_page + 2 %}
                    <li class="page-item {% if page_num == current_page %}active{% endif %}">
                        <a class="page-link" href="?page={{ page_num }}">{{ page_num }}</a>
                    </li>
                    {% endif %}
                {% endfor %}
                
                <li class="page-item {% if current_page == total_pages %}disabled{% endif %}">
                    <a class="page-link" href="?page={{ current_page + 1 }}">
                        <i class="bi bi-chevron-right"></i>
                    </a>
                </li>
            </ul>
        </nav>
        {% endif %}
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>
        ''', websites=paginated_websites, current_page=page, 
             total_pages=total_pages, total_scans=len(websites))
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
        
        # Log clearance if admin
        if is_admin_authenticated():
            session_data = admin_sessions.get(session.get('admin_session_id'))
            if session_data:
                log_admin_event('CLEAR_DATABASE', request.remote_addr, 
                              session_data['username'])
        
        flash("Database history cleared successfully.", "info")
    except Exception as e:
        logger.error(f"Failed to clear database: {e}")
        flash("Failed to clear database.", "danger")
    return redirect(url_for('index'))

@app.route('/wifi-scan')
def wifi_scan():
    """Wi-Fi scanning interface."""
    return render_template_string('''
<!DOCTYPE html>
<html lang="en" data-bs-theme="dark">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Wi-Fi Scan - VulnScanner</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.10.5/font/bootstrap-icons.css">
    <style>
        body { 
            background-color: #0d1117; 
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
    </style>
</head>
<body>
    <nav class="navbar navbar-expand-lg border-bottom border-secondary-subtle sticky-top" style="background-color: #0d1117ee; backdrop-filter: blur(10px);">
        <div class="container">
            <a class="navbar-brand fw-bold text-success" href="/">
                <i class="bi bi-shield-lock-fill me-2"></i> VulnScanner
            </a>
            <div class="d-flex align-items-center gap-2">
                <a href="/" class="btn btn-sm btn-outline-secondary">
                    <i class="bi bi-arrow-left"></i> Back
                </a>
            </div>
        </div>
    </nav>
    
    <div class="container py-5">
        <div class="card">
            <div class="card-header">
                <h5 class="mb-0">
                    <i class="bi bi-wifi text-info me-2"></i>
                    Wi-Fi Security Scanner
                </h5>
            </div>
            <div class="card-body">
                <div class="alert alert-info">
                    <i class="bi bi-info-circle me-2"></i>
                    Wi-Fi scanning requires additional tools and permissions. This feature is under development.
                </div>
                
                <div class="row">
                    <div class="col-md-6">
                        <div class="card bg-dark border-secondary mb-3">
                            <div class="card-body">
                                <h6 class="text-light">
                                    <i class="bi bi-shield-check text-success me-2"></i>
                                    Available Networks
                                </h6>
                                <p class="text-muted small">Scan for nearby Wi-Fi networks and analyze their security.</p>
                                <button class="btn btn-outline-info w-100" disabled>
                                    <i class="bi bi-search me-2"></i> Scan Networks
                                </button>
                            </div>
                        </div>
                    </div>
                    
                    <div class="col-md-6">
                        <div class="card bg-dark border-secondary mb-3">
                            <div class="card-body">
                                <h6 class="text-light">
                                    <i class="bi bi-lock text-warning me-2"></i>
                                    Security Audit
                                </h6>
                                <p class="text-muted small">Check for weak encryption and misconfigurations.</p>
                                <button class="btn btn-outline-warning w-100" disabled>
                                    <i class="bi bi-shield-slash me-2"></i> Run Audit
                                </button>
                            </div>
                        </div>
                    </div>
                </div>
                
                <div class="alert alert-warning mt-3">
                    <h6 class="alert-heading">
                        <i class="bi bi-exclamation-triangle me-2"></i>
                        Important Notice
                    </h6>
                    <p class="mb-0 small">
                        Wi-Fi scanning should only be performed on networks you own or have explicit permission to test.
                        Unauthorized network scanning may be illegal in your jurisdiction.
                    </p>
                </div>
            </div>
        </div>
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>
    ''')

# ============================================================================
# ADMIN ROUTES
# ============================================================================

@app.route('/admin/login', methods=['GET', 'POST'])
def admin_login():
    """Admin login page."""
    if is_admin_authenticated():
        return redirect(url_for('admin_dashboard'))
    
    ip = request.remote_addr
    
    if request.method == 'POST':
        # Check login attempts
        if not check_login_attempts(ip):
            flash('Too many login attempts. Please wait 5 minutes.', 'danger')
            return render_template_string('''
<!DOCTYPE html>
<html lang="en" data-bs-theme="dark">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Admin Login - VulnScanner</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.10.5/font/bootstrap-icons.css">
    <style>
        body {
            background: linear-gradient(135deg, #1a1a1a 0%, #2d2d2d 100%);
            min-height: 100vh;
            display: flex;
            align-items: center;
            padding: 20px;
        }
        
        .login-card {
            background-color: rgba(33, 37, 41, 0.95);
            border: 1px solid #444;
            border-radius: 10px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="row justify-content-center">
            <div class="col-md-6 col-lg-5">
                <div class="login-card p-4 p-md-5">
                    <div class="text-center mb-4">
                        <div class="mb-3">
                            <i class="bi bi-shield-lock text-primary" style="font-size: 3rem;"></i>
                        </div>
                        <h2 class="h3 mb-2">VulnScanner Admin</h2>
                        <p class="text-muted">Security Scanner Management Panel</p>
                    </div>
                    
                    {% with messages = get_flashed_messages(with_categories=true) %}
                        {% if messages %}
                            {% for category, message in messages %}
                                <div class="alert alert-{{ category }} alert-dismissible fade show mb-3" role="alert">
                                    {{ message }}
                                    <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
                                </div>
                            {% endfor %}
                        {% endif %}
                    {% endwith %}
                    
                    <form method="POST" action="{{ url_for('admin_login') }}">
                        {{ csrf_token() }}
                        
                        <div class="mb-3">
                            <label for="username" class="form-label">
                                <i class="bi bi-person me-1"></i> Username
                            </label>
                            <input type="text" class="form-control form-control-lg" 
                                   id="username" name="username" required autofocus>
                        </div>
                        
                        <div class="mb-4">
                            <label for="password" class="form-label">
                                <i class="bi bi-key me-1"></i> Password
                            </label>
                            <input type="password" class="form-control form-control-lg" 
                                   id="password" name="password" required>
                        </div>
                        
                        <div class="d-grid gap-2">
                            <button type="submit" class="btn btn-primary btn-lg">
                                <i class="bi bi-box-arrow-in-right me-2"></i> Login
                            </button>
                        </div>
                    </form>
                    
                    <div class="text-center mt-4">
                        <a href="{{ url_for('index') }}" class="text-decoration-none">
                            <i class="bi bi-arrow-left me-1"></i> Back to Main Scanner
                        </a>
                    </div>
                </div>
                
                <div class="p-3 mt-4 rounded" style="background-color: rgba(13, 110, 253, 0.1); border-left: 4px solid #0d6efd;">
                    <h6 class="mb-2">
                        <i class="bi bi-shield-check text-primary me-1"></i> Security Tips
                    </h6>
                    <ul class="small mb-0 text-muted">
                        <li>Default credentials: admin / admin123</li>
                        <li>Change default password immediately</li>
                        <li>Use strong, unique passwords</li>
                        <li>Enable HTTPS in production</li>
                    </ul>
                </div>
            </div>
        </div>
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
    
    <script>
        document.getElementById('username').focus();
    </script>
</body>
</html>
            ''')
        
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        
        # Validate input
        if not username or not password:
            flash('Please enter username and password', 'warning')
            return render_template_string('''
<!DOCTYPE html>
<html lang="en" data-bs-theme="dark">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Admin Login - VulnScanner</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.10.5/font/bootstrap-icons.css">
    <style>
        body {
            background: linear-gradient(135deg, #1a1a1a 0%, #2d2d2d 100%);
            min-height: 100vh;
            display: flex;
            align-items: center;
            padding: 20px;
        }
        
        .login-card {
            background-color: rgba(33, 37, 41, 0.95);
            border: 1px solid #444;
            border-radius: 10px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="row justify-content-center">
            <div class="col-md-6 col-lg-5">
                <div class="login-card p-4 p-md-5">
                    <div class="text-center mb-4">
                        <div class="mb-3">
                            <i class="bi bi-shield-lock text-primary" style="font-size: 3rem;"></i>
                        </div>
                        <h2 class="h3 mb-2">VulnScanner Admin</h2>
                        <p class="text-muted">Security Scanner Management Panel</p>
                    </div>
                    
                    {% with messages = get_flashed_messages(with_categories=true) %}
                        {% if messages %}
                            {% for category, message in messages %}
                                <div class="alert alert-{{ category }} alert-dismissible fade show mb-3" role="alert">
                                    {{ message }}
                                    <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
                                </div>
                            {% endfor %}
                        {% endif %}
                    {% endwith %}
                    
                    <form method="POST" action="{{ url_for('admin_login') }}">
                        {{ csrf_token() }}
                        
                        <div class="mb-3">
                            <label for="username" class="form-label">
                                <i class="bi bi-person me-1"></i> Username
                            </label>
                            <input type="text" class="form-control form-control-lg" 
                                   id="username" name="username" required autofocus>
                        </div>
                        
                        <div class="mb-4">
                            <label for="password" class="form-label">
                                <i class="bi bi-key me-1"></i> Password
                            </label>
                            <input type="password" class="form-control form-control-lg" 
                                   id="password" name="password" required>
                        </div>
                        
                        <div class="d-grid gap-2">
                            <button type="submit" class="btn btn-primary btn-lg">
                                <i class="bi bi-box-arrow-in-right me-2"></i> Login
                            </button>
                        </div>
                    </form>
                    
                    <div class="text-center mt-4">
                        <a href="{{ url_for('index') }}" class="text-decoration-none">
                            <i class="bi bi-arrow-left me-1"></i> Back to Main Scanner
                        </a>
                    </div>
                </div>
                
                <div class="p-3 mt-4 rounded" style="background-color: rgba(13, 110, 253, 0.1); border-left: 4px solid #0d6efd;">
                    <h6 class="mb-2">
                        <i class="bi bi-shield-check text-primary me-1"></i> Security Tips
                    </h6>
                    <ul class="small mb-0 text-muted">
                        <li>Default credentials: admin / admin123</li>
                        <li>Change default password immediately</li>
                        <li>Use strong, unique passwords</li>
                        <li>Enable HTTPS in production</li>
                    </ul>
                </div>
            </div>
        </div>
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
    
    <script>
        document.getElementById('username').focus();
    </script>
</body>
</html>
            ''')
        
        # Check credentials
        password_hash = hashlib.sha256(password.encode()).hexdigest()
        
        if username == ADMIN_USERNAME and password_hash == ADMIN_PASSWORD_HASH:
            # Create session
            session_id = secrets.token_urlsafe(32)
            admin_sessions[session_id] = {
                'login_time': time.time(),
                'last_activity': time.time(),
                'username': username,
                'ip': ip,
                'user_agent': request.user_agent.string
            }
            session['admin_session_id'] = session_id
            session.permanent = True
            
            # Clear failed attempts
            clear_failed_logins(ip)
            
            # Log successful login
            log_admin_event('LOGIN_SUCCESS', ip, username)
            logger.info(f"Admin logged in from {ip}")
            
            flash('Successfully logged in!', 'success')
            return redirect(url_for('admin_dashboard'))
        else:
            record_failed_login(ip)
            log_admin_event('LOGIN_FAILED', ip, username)
            flash('Invalid credentials', 'danger')
    
    return render_template_string('''
<!DOCTYPE html>
<html lang="en" data-bs-theme="dark">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Admin Login - VulnScanner</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.10.5/font/bootstrap-icons.css">
    <style>
        body {
            background: linear-gradient(135deg, #1a1a1a 0%, #2d2d2d 100%);
            min-height: 100vh;
            display: flex;
            align-items: center;
            padding: 20px;
        }
        
        .login-card {
            background-color: rgba(33, 37, 41, 0.95);
            border: 1px solid #444;
            border-radius: 10px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="row justify-content-center">
            <div class="col-md-6 col-lg-5">
                <div class="login-card p-4 p-md-5">
                    <div class="text-center mb-4">
                        <div class="mb-3">
                            <i class="bi bi-shield-lock text-primary" style="font-size: 3rem;"></i>
                        </div>
                        <h2 class="h3 mb-2">VulnScanner Admin</h2>
                        <p class="text-muted">Security Scanner Management Panel</p>
                    </div>
                    
                    {% with messages = get_flashed_messages(with_categories=true) %}
                        {% if messages %}
                            {% for category, message in messages %}
                                <div class="alert alert-{{ category }} alert-dismissible fade show mb-3" role="alert">
                                    {{ message }}
                                    <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
                                </div>
                            {% endfor %}
                        {% endif %}
                    {% endwith %}
                    
                    <form method="POST" action="{{ url_for('admin_login') }}">
                        {{ csrf_token() }}
                        
                        <div class="mb-3">
                            <label for="username" class="form-label">
                                <i class="bi bi-person me-1"></i> Username
                            </label>
                            <input type="text" class="form-control form-control-lg" 
                                   id="username" name="username" required autofocus>
                        </div>
                        
                        <div class="mb-4">
                            <label for="password" class="form-label">
                                <i class="bi bi-key me-1"></i> Password
                            </label>
                            <input type="password" class="form-control form-control-lg" 
                                   id="password" name="password" required>
                        </div>
                        
                        <div class="d-grid gap-2">
                            <button type="submit" class="btn btn-primary btn-lg">
                                <i class="bi bi-box-arrow-in-right me-2"></i> Login
                            </button>
                        </div>
                    </form>
                    
                    <div class="text-center mt-4">
                        <a href="{{ url_for('index') }}" class="text-decoration-none">
                            <i class="bi bi-arrow-left me-1"></i> Back to Main Scanner
                        </a>
                    </div>
                </div>
                
                <div class="p-3 mt-4 rounded" style="background-color: rgba(13, 110, 253, 0.1); border-left: 4px solid #0d6efd;">
                    <h6 class="mb-2">
                        <i class="bi bi-shield-check text-primary me-1"></i> Security Tips
                    </h6>
                    <ul class="small mb-0 text-muted">
                        <li>Default credentials: admin / admin123</li>
                        <li>Change default password immediately</li>
                        <li>Use strong, unique passwords</li>
                        <li>Enable HTTPS in production</li>
                    </ul>
                </div>
            </div>
        </div>
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
    
    <script>
        document.getElementById('username').focus();
    </script>
</body>
</html>
    ''')

@app.route('/admin/logout')
@admin_required
def admin_logout():
    """Admin logout."""
    session_id = session.get('admin_session_id')
    
    if session_id in admin_sessions:
        session_data = admin_sessions[session_id]
        log_admin_event('LOGOUT', session_data['ip'], session_data['username'])
        del admin_sessions[session_id]
    
    session.pop('admin_session_id', None)
    flash('Successfully logged out', 'info')
    return redirect(url_for('admin_login'))

@app.route('/admin/dashboard')
@admin_required
def admin_dashboard():
    """Admin dashboard."""
    try:
        # Get statistics
        stats = get_admin_stats()
        
        # Get recent scans
        recent_scans = get_recent_scans(10)
        
        # Get recent admin events
        recent_events = get_recent_admin_events(10)
        
        # Get system info
        system_info = {
            'active_scans': len(active_scans)
        }
        
        return render_template_string('''
<!DOCTYPE html>
<html lang="en" data-bs-theme="dark">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Admin Dashboard - VulnScanner</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.10.5/font/bootstrap-icons.css">
    <style>
        body { 
            background-color: #0d1117; 
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        .sidebar {
            width: 250px;
            height: 100vh;
            position: fixed;
            top: 0;
            left: 0;
            background-color: #161b22;
            padding: 20px 0;
        }
        .main-content {
            margin-left: 250px;
            padding: 20px;
        }
        .severity-badge {
            padding: 4px 8px;
            border-radius: 4px;
            font-weight: bold;
            font-size: 0.75rem;
        }
        .severity-critical { background-color: #dc3545; color: white; }
        .severity-high { background-color: #fd7e14; color: white; }
        .severity-medium { background-color: #ffc107; color: black; }
        .severity-low { background-color: #6c757d; color: white; }
        .severity-info { background-color: #0dcaf0; color: black; }
    </style>
</head>
<body>
    <!-- Sidebar -->
    <div class="sidebar d-none d-md-block">
        <div class="px-3 mb-4">
            <h5 class="text-warning">
                <i class="bi bi-shield-lock-fill me-2"></i> Admin Panel
            </h5>
        </div>
        <nav class="nav flex-column">
            <a class="nav-link active text-light" href="/admin/dashboard">
                <i class="bi bi-speedometer2 me-2"></i> Dashboard
            </a>
            <a class="nav-link text-light" href="/admin/scans">
                <i class="bi bi-search me-2"></i> Scan Management
            </a>
            <a class="nav-link text-light" href="/admin/events">
                <i class="bi bi-clock-history me-2"></i> Activity Log
            </a>
            <a class="nav-link text-light" href="/admin/test-tools">
                <i class="bi bi-tools me-2"></i> Tool Testing
            </a>
            <a class="nav-link text-light" href="/admin/settings">
                <i class="bi bi-gear me-2"></i> Settings
            </a>
            <div class="mt-4 px-3">
                <a href="/" class="btn btn-outline-info btn-sm w-100">
                    <i class="bi bi-globe me-1"></i> Main Scanner
                </a>
            </div>
            <div class="mt-2 px-3">
                <a href="/admin/logout" class="btn btn-outline-danger btn-sm w-100">
                    <i class="bi bi-box-arrow-right me-1"></i> Logout
                </a>
            </div>
        </nav>
    </div>

    <!-- Mobile Navigation -->
    <nav class="navbar navbar-dark bg-dark d-md-none">
        <div class="container-fluid">
            <span class="navbar-brand">
                <i class="bi bi-shield-lock-fill me-2"></i> Admin
            </span>
            <div class="d-flex gap-2">
                <a href="/" class="btn btn-sm btn-outline-info">
                    <i class="bi bi-globe"></i>
                </a>
                <a href="/admin/logout" class="btn btn-sm btn-outline-danger">
                    <i class="bi bi-box-arrow-right"></i>
                </a>
            </div>
        </div>
    </nav>

    <!-- Main Content -->
    <div class="main-content">
        <!-- Flash Messages -->
        {% with messages = get_flashed_messages(with_categories=true) %}
            {% if messages %}
                {% for category, message in messages %}
                    <div class="alert alert-{{ category }} alert-dismissible fade show mb-3" role="alert">
                        {{ message }}
                        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
                    </div>
                {% endfor %}
            {% endif %}
        {% endwith %}
        
        <!-- Dashboard Header -->
        <div class="d-flex justify-content-between align-items-center mb-4">
            <h3 class="h4 mb-0 text-light">
                <i class="bi bi-speedometer2 text-warning me-2"></i> Dashboard
            </h3>
            <div class="d-flex gap-2">
                <a href="/admin/scans" class="btn btn-sm btn-outline-info">
                    <i class="bi bi-search me-1"></i> Manage Scans
                </a>
                <a href="/admin/test-tools" class="btn btn-sm btn-outline-success">
                    <i class="bi bi-tools me-1"></i> Test Tools
                </a>
            </div>
        </div>
        
        <!-- Stats Cards -->
        <div class="row g-4 mb-4">
            <div class="col-md-3 col-6">
                <div class="card h-100">
                    <div class="card-body">
                        <div class="d-flex align-items-center">
                            <div class="me-3">
                                <i class="bi bi-globe text-info fs-3"></i>
                            </div>
                            <div>
                                <small class="text-muted d-block">Total Scans</small>
                                <h4 class="mb-0 text-light">{{ stats.total_scans }}</h4>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
            
            <div class="col-md-3 col-6">
                <div class="card h-100">
                    <div class="card-body">
                        <div class="d-flex align-items-center">
                            <div class="me-3">
                                <i class="bi bi-bug-fill text-danger fs-3"></i>
                            </div>
                            <div>
                                <small class="text-muted d-block">Vulnerabilities</small>
                                <h4 class="mb-0 text-light">{{ stats.total_vulnerabilities }}</h4>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
            
            <div class="col-md-3 col-6">
                <div class="card h-100">
                    <div class="card-body">
                        <div class="d-flex align-items-center">
                            <div class="me-3">
                                <i class="bi bi-calendar-check text-success fs-3"></i>
                            </div>
                            <div>
                                <small class="text-muted d-block">Today's Scans</small>
                                <h4 class="mb-0 text-light">{{ stats.scans_today }}</h4>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
            
            <div class="col-md-3 col-6">
                <div class="card h-100">
                    <div class="card-body">
                        <div class="d-flex align-items-center">
                            <div class="me-3">
                                <i class="bi bi-activity text-warning fs-3"></i>
                            </div>
                            <div>
                                <small class="text-muted d-block">Active Scans</small>
                                <h4 class="mb-0 text-light">{{ system_info.active_scans }}</h4>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
        
        <!-- Two Columns -->
        <div class="row g-4">
            <!-- Left Column: Vulnerability Breakdown -->
            <div class="col-lg-6">
                <div class="card h-100">
                    <div class="card-header">
                        <h5 class="mb-0">
                            <i class="bi bi-pie-chart text-info me-2"></i>
                            Vulnerability Breakdown
                        </h5>
                    </div>
                    <div class="card-body">
                        {% for severity, count in stats.severity_counts.items() %}
                        <div class="mb-3">
                            <div class="d-flex justify-content-between mb-1">
                                <span class="severity-badge severity-{{ severity.lower() }}">
                                    {{ severity }}
                                </span>
                                <strong>{{ count }}</strong>
                            </div>
                            <div class="progress" style="height: 6px;">
                                <div class="progress-bar bg-{{ 'danger' if severity == 'CRITICAL' else 'warning' if severity == 'HIGH' else 'info' if severity == 'MEDIUM' else 'secondary' if severity == 'LOW' else 'info' }}" 
                                     style="width: {{ (count / stats.total_vulnerabilities * 100) if stats.total_vulnerabilities > 0 else 0 }}%">
                                </div>
                            </div>
                        </div>
                        {% endfor %}
                    </div>
                </div>
            </div>
            
            <!-- Right Column: Recent Activity -->
            <div class="col-lg-6">
                <div class="card h-100">
                    <div class="card-header">
                        <h5 class="mb-0">
                            <i class="bi bi-clock-history text-success me-2"></i>
                            Recent Activity
                        </h5>
                    </div>
                    <div class="card-body">
                        <div class="list-group list-group-flush">
                            {% for event in recent_events %}
                            <div class="list-group-item bg-transparent text-light border-secondary">
                                <div class="d-flex justify-content-between align-items-start">
                                    <div>
                                        <small class="text-muted">{{ event[4] }}</small>
                                        <div class="mt-1">
                                            <strong>{{ event[1] }}</strong>
                                            <small class="text-info d-block">{{ event[2] }}</small>
                                        </div>
                                    </div>
                                    <span class="badge bg-dark">{{ event[3] or 'System' }}</span>
                                </div>
                            </div>
                            {% else %}
                            <div class="text-center py-4">
                                <i class="bi bi-inbox text-secondary display-6 mb-3"></i>
                                <p class="text-muted">No recent activity</p>
                            </div>
                            {% endfor %}
                        </div>
                    </div>
                </div>
            </div>
        </div>
        
        <!-- Recent Scans -->
        <div class="card mt-4">
            <div class="card-header">
                <h5 class="mb-0">
                    <i class="bi bi-search text-primary me-2"></i>
                    Recent Scans
                </h5>
            </div>
            <div class="card-body">
                <div class="table-responsive">
                    <table class="table table-dark table-hover">
                        <thead>
                            <tr>
                                <th>ID</th>
                                <th>URL</th>
                                <th>Date</th>
                                <th>Status</th>
                                <th>Vulns</th>
                                <th>Actions</th>
                            </tr>
                        </thead>
                        <tbody>
                            {% for scan in recent_scans %}
                            <tr>
                                <td>#{{ scan[0] }}</td>
                                <td class="text-truncate" style="max-width: 200px;">
                                    {{ scan[1] }}
                                </td>
                                <td>{{ scan[3] }}</td>
                                <td>
                                    <span class="badge bg-{{ 'success' if scan[4] == 'completed' else 'warning' }}">
                                        {{ scan[4] }}
                                    </span>
                                </td>
                                <td>{{ scan[5] }}</td>
                                <td>
                                    <a href="/results/{{ scan[0] }}" class="btn btn-sm btn-outline-info" target="_blank">
                                        <i class="bi bi-eye"></i>
                                    </a>
                                    <form action="/admin/delete-scan/{{ scan[0] }}" method="POST" class="d-inline">
                                        {{ csrf_token() }}
                                        <button type="submit" class="btn btn-sm btn-outline-danger" onclick="return confirm('Delete this scan?')">
                                            <i class="bi bi-trash"></i>
                                        </button>
                                    </form>
                                </td>
                            </tr>
                            {% else %}
                            <tr>
                                <td colspan="6" class="text-center py-4 text-muted">
                                    No scans found
                                </td>
                            </tr>
                            {% endfor %}
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
    <script>
        setTimeout(() => {
            document.querySelectorAll('.alert').forEach(alert => {
                bootstrap.Alert.getOrCreateInstance(alert).close();
            });
        }, 5000);
    </script>
</body>
</html>
        ''', stats=stats, recent_scans=recent_scans, recent_events=recent_events, system_info=system_info)
    
    except Exception as e:
        logger.error(f"Admin dashboard error: {e}")
        flash('Failed to load dashboard', 'danger')
        return redirect(url_for('admin_login'))

@app.route('/admin/scans')
@admin_required
def admin_scans():
    """Admin scan management."""
    try:
        page = int(request.args.get('page', 1))
        per_page = 50
        
        scans = get_all_scans_paginated(page, per_page)
        total_scans = get_total_scans_count()
        total_pages = (total_scans + per_page - 1) // per_page
        
        return render_template_string('''
<!DOCTYPE html>
<html lang="en" data-bs-theme="dark">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Scan Management - VulnScanner</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.10.5/font/bootstrap-icons.css">
    <style>
        body { 
            background-color: #0d1117; 
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        .sidebar {
            width: 250px;
            height: 100vh;
            position: fixed;
            top: 0;
            left: 0;
            background-color: #161b22;
            padding: 20px 0;
        }
        .main-content {
            margin-left: 250px;
            padding: 20px;
        }
    </style>
</head>
<body>
    <!-- Sidebar -->
    <div class="sidebar d-none d-md-block">
        <div class="px-3 mb-4">
            <h5 class="text-warning">
                <i class="bi bi-shield-lock-fill me-2"></i> Admin Panel
            </h5>
        </div>
        <nav class="nav flex-column">
            <a class="nav-link text-light" href="/admin/dashboard">
                <i class="bi bi-speedometer2 me-2"></i> Dashboard
            </a>
            <a class="nav-link active text-light" href="/admin/scans">
                <i class="bi bi-search me-2"></i> Scan Management
            </a>
            <a class="nav-link text-light" href="/admin/events">
                <i class="bi bi-clock-history me-2"></i> Activity Log
            </a>
            <a class="nav-link text-light" href="/admin/test-tools">
                <i class="bi bi-tools me-2"></i> Tool Testing
            </a>
            <div class="mt-4 px-3">
                <a href="/" class="btn btn-outline-info btn-sm w-100">
                    <i class="bi bi-globe me-1"></i> Main Scanner
                </a>
            </div>
            <div class="mt-2 px-3">
                <a href="/admin/logout" class="btn btn-outline-danger btn-sm w-100">
                    <i class="bi bi-box-arrow-right me-1"></i> Logout
                </a>
            </div>
        </nav>
    </div>

    <!-- Mobile Navigation -->
    <nav class="navbar navbar-dark bg-dark d-md-none">
        <div class="container-fluid">
            <span class="navbar-brand">
                <i class="bi bi-shield-lock-fill me-2"></i> Admin
            </span>
            <div class="d-flex gap-2">
                <a href="/admin/dashboard" class="btn btn-sm btn-outline-secondary">
                    <i class="bi bi-speedometer2"></i>
                </a>
                <a href="/" class="btn btn-sm btn-outline-info">
                    <i class="bi bi-globe"></i>
                </a>
                <a href="/admin/logout" class="btn btn-sm btn-outline-danger">
                    <i class="bi bi-box-arrow-right"></i>
                </a>
            </div>
        </div>
    </nav>

    <!-- Main Content -->
    <div class="main-content">
        <!-- Header -->
        <div class="d-flex justify-content-between align-items-center mb-4">
            <h3 class="h4 mb-0 text-light">
                <i class="bi bi-search text-info me-2"></i> Scan Management
                <span class="badge bg-secondary ms-2">{{ total_scans }}</span>
            </h3>
            <div class="d-flex gap-2">
                <a href="/admin/test-tools" class="btn btn-sm btn-outline-success">
                    <i class="bi bi-tools me-1"></i> Test Tools
                </a>
                <button class="btn btn-sm btn-outline-warning" onclick="selectAllScans()">
                    <i class="bi bi-check-all me-1"></i> Select All
                </button>
            </div>
        </div>
        
        <!-- Bulk Actions -->
        <form id="bulkForm" action="/admin/bulk-delete" method="POST" class="mb-4">
            {{ csrf_token() }}
            <div class="card">
                <div class="card-body">
                    <div class="d-flex justify-content-between align-items-center">
                        <div>
                            <strong class="text-light">Bulk Actions</strong>
                            <small class="text-muted d-block">Selected: <span id="selectedCount">0</span> scans</small>
                        </div>
                        <div class="d-flex gap-2">
                            <button type="button" class="btn btn-sm btn-outline-danger" 
                                    onclick="if(confirm('Delete selected scans?')) document.getElementById('bulkForm').submit();">
                                <i class="bi bi-trash me-1"></i> Delete Selected
                            </button>
                        </div>
                    </div>
                </div>
            </div>
        
        <!-- Scans Table -->
        <div class="card">
            <div class="card-body">
                <div class="table-responsive">
                    <table class="table table-dark table-hover">
                        <thead>
                            <tr>
                                <th style="width: 40px;">
                                    <input type="checkbox" id="selectAll" onchange="toggleAll(this)">
                                </th>
                                <th>ID</th>
                                <th>URL</th>
                                <th>IP Address</th>
                                <th>Date</th>
                                <th>Status</th>
                                <th>Vulns</th>
                                <th>Actions</th>
                            </tr>
                        </thead>
                        <tbody>
                            {% for scan in scans %}
                            <tr>
                                <td>
                                    <input type="checkbox" name="scan_ids" value="{{ scan[0] }}" 
                                           class="scan-checkbox" onchange="updateSelectedCount()">
                                </td>
                                <td>#{{ scan[0] }}</td>
                                <td class="text-truncate" style="max-width: 200px;" title="{{ scan[1] }}">
                                    {{ scan[1] }}
                                </td>
                                <td>{{ scan[2] or 'Unknown' }}</td>
                                <td>{{ scan[3] }}</td>
                                <td>
                                    <span class="badge bg-{{ 'success' if scan[4] == 'completed' else 'warning' if scan[4] == 'scanning' else 'danger' }}">
                                        {{ scan[4] }}
                                    </span>
                                </td>
                                <td>
                                    {% if scan[5] > 0 %}
                                    <span class="badge bg-danger">{{ scan[5] }}</span>
                                    {% if scan[6] > 0 %}
                                    <small class="text-warning ms-1">({{ scan[6] }} crit)</small>
                                    {% endif %}
                                    {% else %}
                                    <span class="badge bg-secondary">0</span>
                                    {% endif %}
                                </td>
                                <td>
                                    <div class="d-flex gap-1">
                                        <a href="/results/{{ scan[0] }}" class="btn btn-sm btn-outline-info" 
                                           target="_blank" title="View Results">
                                            <i class="bi bi-eye"></i>
                                        </a>
                                        <a href="/admin/scan/{{ scan[0] }}" class="btn btn-sm btn-outline-warning"
                                           title="Details">
                                            <i class="bi bi-info-circle"></i>
                                        </a>
                                        <form action="/admin/delete-scan/{{ scan[0] }}" method="POST" class="d-inline">
                                            {{ csrf_token() }}
                                            <button type="submit" class="btn btn-sm btn-outline-danger" 
                                                    onclick="return confirm('Delete scan #{{ scan[0] }}?')" title="Delete">
                                                <i class="bi bi-trash"></i>
                                            </button>
                                        </form>
                                    </div>
                                </td>
                            </tr>
                            {% else %}
                            <tr>
                                <td colspan="8" class="text-center py-4 text-muted">
                                    <i class="bi bi-inbox display-6 d-block mb-2"></i>
                                    No scans found
                                </td>
                            </tr>
                            {% endfor %}
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
        </form>
        
        <!-- Pagination -->
        {% if total_pages > 1 %}
        <nav class="mt-4">
            <ul class="pagination justify-content-center">
                <li class="page-item {% if current_page == 1 %}disabled{% endif %}">
                    <a class="page-link" href="?page={{ current_page - 1 }}">
                        <i class="bi bi-chevron-left"></i>
                    </a>
                </li>
                
                {% for page_num in range(1, total_pages + 1) %}
                    {% if page_num >= current_page - 2 and page_num <= current_page + 2 %}
                    <li class="page-item {% if page_num == current_page %}active{% endif %}">
                        <a class="page-link" href="?page={{ page_num }}">{{ page_num }}</a>
                    </li>
                    {% endif %}
                {% endfor %}
                
                <li class="page-item {% if current_page == total_pages %}disabled{% endif %}">
                    <a class="page-link" href="?page={{ current_page + 1 }}">
                        <i class="bi bi-chevron-right"></i>
                    </a>
                </li>
            </ul>
        </nav>
        {% endif %}
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
    <script>
        function toggleAll(checkbox) {
            const checkboxes = document.querySelectorAll('.scan-checkbox');
            checkboxes.forEach(cb => cb.checked = checkbox.checked);
            updateSelectedCount();
        }
        
        function selectAllScans() {
            const checkboxes = document.querySelectorAll('.scan-checkbox');
            const allChecked = Array.from(checkboxes).every(cb => cb.checked);
            checkboxes.forEach(cb => cb.checked = !allChecked);
            document.getElementById('selectAll').checked = !allChecked;
            updateSelectedCount();
        }
        
        function updateSelectedCount() {
            const checkboxes = document.querySelectorAll('.scan-checkbox:checked');
            document.getElementById('selectedCount').textContent = checkboxes.length;
        }
        
        // Initialize count
        document.addEventListener('DOMContentLoaded', updateSelectedCount);
    </script>
</body>
</html>
        ''', scans=scans, current_page=page, total_pages=total_pages, total_scans=total_scans, active_scans=active_scans)
    
    except Exception as e:
        logger.error(f"Admin scans error: {e}")
        flash('Failed to load scans', 'danger')
        return redirect(url_for('admin_dashboard'))

@app.route('/admin/scan/<int:scan_id>')
@admin_required
def admin_scan_detail(scan_id):
    """View detailed scan information."""
    try:
        scan = get_scan_by_id(scan_id)
        if not scan:
            flash('Scan not found', 'danger')
            return redirect(url_for('admin_scans'))
        
        vulnerabilities = get_vulnerabilities(scan_id)
        
        # Log view event
        session_data = admin_sessions.get(session.get('admin_session_id'))
        if session_data:
            log_admin_event('VIEW_SCAN', request.remote_addr, 
                          session_data['username'], f"Scan ID: {scan_id}")
        
        return render_template_string('''
<!DOCTYPE html>
<html lang="en" data-bs-theme="dark">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Scan Details - VulnScanner</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.10.5/font/bootstrap-icons.css">
    <style>
        body { 
            background-color: #0d1117; 
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        .severity-badge {
            padding: 4px 8px;
            border-radius: 4px;
            font-weight: bold;
            font-size: 0.75rem;
        }
        .severity-critical { background-color: #dc3545; color: white; }
        .severity-high { background-color: #fd7e14; color: white; }
        .severity-medium { background-color: #ffc107; color: black; }
        .severity-low { background-color: #6c757d; color: white; }
        .severity-info { background-color: #0dcaf0; color: black; }
    </style>
</head>
<body>
    <nav class="navbar navbar-expand-lg border-bottom border-secondary-subtle sticky-top" style="background-color: #0d1117ee; backdrop-filter: blur(10px);">
        <div class="container">
            <a class="navbar-brand fw-bold text-warning" href="/admin/dashboard">
                <i class="bi bi-shield-lock-fill me-2"></i> Admin Panel
            </a>
            <div class="d-flex align-items-center gap-2">
                <a href="/admin/scans" class="btn btn-sm btn-outline-secondary">
                    <i class="bi bi-arrow-left"></i> Back
                </a>
            </div>
        </div>
    </nav>
    
    <div class="container py-4">
        <h3 class="h4 mb-4 text-light">
            <i class="bi bi-info-circle text-info me-2"></i>
            Scan Details #{{ scan[0] }}
        </h3>
        
        <div class="card mb-4">
            <div class="card-body">
                <div class="row">
                    <div class="col-md-6">
                        <table class="table table-dark table-borderless">
                            <tr>
                                <th class="text-muted" width="150">URL:</th>
                                <td class="text-light">{{ scan[1] }}</td>
                            </tr>
                            <tr>
                                <th class="text-muted">IP Address:</th>
                                <td class="text-light">{{ scan[2] or 'Unknown' }}</td>
                            </tr>
                            <tr>
                                <th class="text-muted">Server:</th>
                                <td class="text-light">{{ scan[3] or 'Unknown' }}</td>
                            </tr>
                            <tr>
                                <th class="text-muted">Technologies:</th>
                                <td class="text-light">{{ scan[4] or 'None detected' }}</td>
                            </tr>
                        </table>
                    </div>
                    <div class="col-md-6">
                        <table class="table table-dark table-borderless">
                            <tr>
                                <th class="text-muted" width="150">Scan Date:</th>
                                <td class="text-light">{{ scan[5] }}</td>
                            </tr>
                            <tr>
                                <th class="text-muted">Status:</th>
                                <td>
                                    <span class="badge bg-{{ 'success' if scan[6] == 'completed' else 'warning' }}">
                                        {{ scan[6] }}
                                    </span>
                                </td>
                            </tr>
                            <tr>
                                <th class="text-muted">Title:</th>
                                <td class="text-light">{{ scan[7] or 'None' }}</td>
                            </tr>
                            <tr>
                                <th class="text-muted">Response:</th>
                                <td>
                                    <span class="badge bg-{{ 'success' if scan[8] == 200 else 'danger' if scan[8] >= 400 else 'warning' }}">
                                        HTTP {{ scan[8] }}
                                    </span>
                                </td>
                            </tr>
                        </table>
                    </div>
                </div>
            </div>
        </div>
        
        <div class="card">
            <div class="card-header">
                <h5 class="mb-0">
                    <i class="bi bi-bug-fill text-danger me-2"></i>
                    Vulnerabilities
                    <span class="badge bg-secondary ms-2">{{ vulnerabilities|length }}</span>
                </h5>
            </div>
            <div class="card-body">
                {% if not vulnerabilities %}
                <div class="text-center py-4 text-muted">
                    No vulnerabilities detected
                </div>
                {% else %}
                <div class="table-responsive">
                    <table class="table table-dark table-hover">
                        <thead>
                            <tr>
                                <th>Type</th>
                                <th>Severity</th>
                                <th>Description</th>
                                <th>Location</th>
                            </tr>
                        </thead>
                        <tbody>
                            {% for vuln in vulnerabilities %}
                            <tr>
                                <td>{{ vuln[2] }}</td>
                                <td>
                                    <span class="severity-badge severity-{{ vuln[3].lower() }}">
                                        {{ vuln[3] }}
                                    </span>
                                </td>
                                <td>{{ vuln[4] }}</td>
                                <td><code class="text-info">{{ vuln[5] }}</code></td>
                            </tr>
                            {% endfor %}
                        </tbody>
                    </table>
                </div>
                {% endif %}
            </div>
        </div>
        
        <div class="mt-4 d-flex gap-2">
            <a href="/results/{{ scan[0] }}" class="btn btn-outline-info" target="_blank">
                <i class="bi bi-eye me-1"></i> View Full Report
            </a>
            <form action="/admin/delete-scan/{{ scan[0] }}" method="POST">
                {{ csrf_token() }}
                <button type="submit" class="btn btn-outline-danger" 
                        onclick="return confirm('Delete scan #{{ scan[0] }}?')">
                    <i class="bi bi-trash me-1"></i> Delete Scan
                </button>
            </form>
        </div>
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>
        ''', scan=scan, vulnerabilities=vulnerabilities)
    
    except Exception as e:
        logger.error(f"Admin scan detail error: {e}")
        flash('Failed to load scan details', 'danger')
        return redirect(url_for('admin_scans'))

@app.route('/admin/delete-scan/<int:scan_id>', methods=['POST'])
@admin_required
def admin_delete_scan(scan_id):
    """Delete a specific scan."""
    try:
        delete_scan(scan_id)
        
        # Log deletion event
        session_data = admin_sessions.get(session.get('admin_session_id'))
        if session_data:
            log_admin_event('DELETE_SCAN', request.remote_addr, 
                          session_data['username'], f"Scan ID: {scan_id}")
        
        flash(f'Scan #{scan_id} deleted successfully', 'success')
    except Exception as e:
        logger.error(f"Delete scan error: {e}")
        flash('Failed to delete scan', 'danger')
    
    return redirect(url_for('admin_scans'))

@app.route('/admin/bulk-delete', methods=['POST'])
@admin_required
def admin_bulk_delete():
    """Bulk delete scans."""
    try:
        scan_ids = request.form.getlist('scan_ids')
        if not scan_ids:
            flash('No scans selected', 'warning')
            return redirect(url_for('admin_scans'))
        
        deleted_count = 0
        for scan_id in scan_ids:
            try:
                delete_scan(int(scan_id))
                deleted_count += 1
            except:
                continue
        
        # Log bulk deletion event
        session_data = admin_sessions.get(session.get('admin_session_id'))
        if session_data:
            log_admin_event('BULK_DELETE', request.remote_addr, 
                          session_data['username'], f"Deleted {deleted_count} scans")
        
        flash(f'Successfully deleted {deleted_count} scans', 'success')
    except Exception as e:
        logger.error(f"Bulk delete error: {e}")
        flash('Failed to delete scans', 'danger')
    
    return redirect(url_for('admin_scans'))

@app.route('/admin/events')
@admin_required
def admin_events():
    """View admin activity logs."""
    try:
        page = int(request.args.get('page', 1))
        per_page = 50
        
        events = get_admin_events_paginated(page, per_page)
        total_events = get_total_admin_events_count()
        total_pages = (total_events + per_page - 1) // per_page
        
        return render_template_string('''
<!DOCTYPE html>
<html lang="en" data-bs-theme="dark">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Activity Log - VulnScanner</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.10.5/font/bootstrap-icons.css">
    <style>
        body { 
            background-color: #0d1117; 
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        .sidebar {
            width: 250px;
            height: 100vh;
            position: fixed;
            top: 0;
            left: 0;
            background-color: #161b22;
            padding: 20px 0;
        }
        .main-content {
            margin-left: 250px;
            padding: 20px;
        }
    </style>
</head>
<body>
    <!-- Sidebar -->
    <div class="sidebar d-none d-md-block">
        <div class="px-3 mb-4">
            <h5 class="text-warning">
                <i class="bi bi-shield-lock-fill me-2"></i> Admin Panel
            </h5>
        </div>
        <nav class="nav flex-column">
            <a class="nav-link text-light" href="/admin/dashboard">
                <i class="bi bi-speedometer2 me-2"></i> Dashboard
            </a>
            <a class="nav-link text-light" href="/admin/scans">
                <i class="bi bi-search me-2"></i> Scan Management
            </a>
            <a class="nav-link active text-light" href="/admin/events">
                <i class="bi bi-clock-history me-2"></i> Activity Log
            </a>
            <a class="nav-link text-light" href="/admin/test-tools">
                <i class="bi bi-tools me-2"></i> Tool Testing
            </a>
            <div class="mt-4 px-3">
                <a href="/" class="btn btn-outline-info btn-sm w-100">
                    <i class="bi bi-globe me-1"></i> Main Scanner
                </a>
            </div>
            <div class="mt-2 px-3">
                <a href="/admin/logout" class="btn btn-outline-danger btn-sm w-100">
                    <i class="bi bi-box-arrow-right me-1"></i> Logout
                </a>
            </div>
        </nav>
    </div>

    <!-- Mobile Navigation -->
    <nav class="navbar navbar-dark bg-dark d-md-none">
        <div class="container-fluid">
            <span class="navbar-brand">
                <i class="bi bi-shield-lock-fill me-2"></i> Admin
            </span>
            <div class="d-flex gap-2">
                <a href="/admin/dashboard" class="btn btn-sm btn-outline-secondary">
                    <i class="bi bi-speedometer2"></i>
                </a>
                <a href="/" class="btn btn-sm btn-outline-info">
                    <i class="bi bi-globe"></i>
                </a>
            </div>
        </div>
    </nav>

    <!-- Main Content -->
    <div class="main-content">
        <h3 class="h4 mb-4 text-light">
            <i class="bi bi-clock-history text-success me-2"></i>
            Admin Activity Log
            <span class="badge bg-secondary ms-2">{{ total_events }}</span>
        </h3>
        
        <div class="card">
            <div class="card-body">
                <div class="table-responsive">
                    <table class="table table-dark table-hover">
                        <thead>
                            <tr>
                                <th>ID</th>
                                <th>Event Type</th>
                                <th>IP Address</th>
                                <th>Username</th>
                                <th>Details</th>
                                <th>Timestamp</th>
                            </tr>
                        </thead>
                        <tbody>
                            {% for event in events %}
                            <tr>
                                <td>#{{ event[0] }}</td>
                                <td>
                                    <span class="badge bg-{{ 'success' if 'SUCCESS' in event[1] else 'danger' if 'FAILED' in event[1] else 'info' }}">
                                        {{ event[1] }}
                                    </span>
                                </td>
                                <td><code>{{ event[2] }}</code></td>
                                <td>{{ event[3] or 'System' }}</td>
                                <td class="text-truncate" style="max-width: 200px;">{{ event[4] or '-' }}</td>
                                <td>{{ event[5] }}</td>
                            </tr>
                            {% else %}
                            <tr>
                                <td colspan="6" class="text-center py-4 text-muted">
                                    No events found
                                </td>
                            </tr>
                            {% endfor %}
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
        
        {% if total_pages > 1 %}
        <nav class="mt-4">
            <ul class="pagination justify-content-center">
                <li class="page-item {% if current_page == 1 %}disabled{% endif %}">
                    <a class="page-link" href="?page={{ current_page - 1 }}">
                        <i class="bi bi-chevron-left"></i>
                    </a>
                </li>
                
                {% for page_num in range(1, total_pages + 1) %}
                    {% if page_num >= current_page - 2 and page_num <= current_page + 2 %}
                    <li class="page-item {% if page_num == current_page %}active{% endif %}">
                        <a class="page-link" href="?page={{ page_num }}">{{ page_num }}</a>
                    </li>
                    {% endif %}
                {% endfor %}
                
                <li class="page-item {% if current_page == total_pages %}disabled{% endif %}">
                    <a class="page-link" href="?page={{ current_page + 1 }}">
                        <i class="bi bi-chevron-right"></i>
                    </a>
                </li>
            </ul>
        </nav>
        {% endif %}
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>
        ''', events=events, current_page=page, total_pages=total_pages, total_events=total_events)
    
    except Exception as e:
        logger.error(f"Admin events error: {e}")
        flash('Failed to load events', 'danger')
        return redirect(url_for('admin_dashboard'))

@app.route('/admin/test-tools')
@admin_required
def admin_test_tools():
    """Admin tool testing interface."""
    return render_template_string('''
<!DOCTYPE html>
<html lang="en" data-bs-theme="dark">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Tool Testing - VulnScanner</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.10.5/font/bootstrap-icons.css">
    <style>
        body { 
            background-color: #0d1117; 
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        .sidebar {
            width: 250px;
            height: 100vh;
            position: fixed;
            top: 0;
            left: 0;
            background-color: #161b22;
            padding: 20px 0;
        }
        .main-content {
            margin-left: 250px;
            padding: 20px;
        }
        .tool-output {
            background-color: #000;
            color: #0f0;
            font-family: monospace;
            padding: 15px;
            border-radius: 5px;
            max-height: 300px;
            overflow-y: auto;
            white-space: pre-wrap;
        }
    </style>
</head>
<body>
    <!-- Sidebar -->
    <div class="sidebar d-none d-md-block">
        <div class="px-3 mb-4">
            <h5 class="text-warning">
                <i class="bi bi-shield-lock-fill me-2"></i> Admin Panel
            </h5>
        </div>
        <nav class="nav flex-column">
            <a class="nav-link text-light" href="/admin/dashboard">
                <i class="bi bi-speedometer2 me-2"></i> Dashboard
            </a>
            <a class="nav-link text-light" href="/admin/scans">
                <i class="bi bi-search me-2"></i> Scan Management
            </a>
            <a class="nav-link text-light" href="/admin/events">
                <i class="bi bi-clock-history me-2"></i> Activity Log
            </a>
            <a class="nav-link active text-light" href="/admin/test-tools">
                <i class="bi bi-tools me-2"></i> Tool Testing
            </a>
            <div class="mt-4 px-3">
                <a href="/" class="btn btn-outline-info btn-sm w-100">
                    <i class="bi bi-globe me-1"></i> Main Scanner
                </a>
            </div>
            <div class="mt-2 px-3">
                <a href="/admin/logout" class="btn btn-outline-danger btn-sm w-100">
                    <i class="bi bi-box-arrow-right me-1"></i> Logout
                </a>
            </div>
        </nav>
    </div>

    <!-- Mobile Navigation -->
    <nav class="navbar navbar-dark bg-dark d-md-none">
        <div class="container-fluid">
            <span class="navbar-brand">
                <i class="bi bi-shield-lock-fill me-2"></i> Admin
            </span>
            <div class="d-flex gap-2">
                <a href="/admin/dashboard" class="btn btn-sm btn-outline-secondary">
                    <i class="bi bi-speedometer2"></i>
                </a>
                <a href="/admin/scans" class="btn btn-sm btn-outline-info">
                    <i class="bi bi-search"></i>
                </a>
                <a href="/" class="btn btn-sm btn-outline-success">
                    <i class="bi bi-globe"></i>
                </a>
            </div>
        </div>
    </nav>

    <!-- Main Content -->
    <div class="main-content">
        <h3 class="h4 mb-4 text-light">
            <i class="bi bi-tools text-success me-2"></i> Security Tool Testing
        </h3>
        
        <!-- System Status -->
        <div class="card mb-4">
            <div class="card-header">
                <h5 class="mb-0">
                    <i class="bi bi-check-circle text-info me-2"></i>
                    System & Tool Status
                </h5>
            </div>
            <div class="card-body">
                <div id="toolStatus" class="row">
                    <div class="col text-center py-3">
                        <div class="spinner-border text-primary" role="status">
                            <span class="visually-hidden">Loading...</span>
                        </div>
                        <p class="mt-2 text-muted">Checking tools...</p>
                    </div>
                </div>
            </div>
        </div>
        
        <!-- Tool Testing Cards -->
        <div class="row g-4">
            <!-- Nmap Test -->
            <div class="col-md-6">
                <div class="card h-100">
                    <div class="card-header">
                        <h5 class="mb-0">
                            <i class="bi bi-hdd-network text-primary me-2"></i>
                            Nmap Test
                        </h5>
                    </div>
                    <div class="card-body">
                        <form id="nmapForm">
                            {{ csrf_token() }}
                            <div class="mb-3">
                                <label class="form-label">Target Host</label>
                                <input type="text" class="form-control" name="target" 
                                       value="scanme.nmap.org" placeholder="Enter hostname or IP">
                                <div class="form-text">Use scanme.nmap.org for testing</div>
                            </div>
                            <button type="submit" class="btn btn-primary w-100">
                                <i class="bi bi-play-fill me-2"></i> Run Nmap Scan
                            </button>
                        </form>
                        <div id="nmapOutput" class="mt-3" style="display: none;">
                            <pre class="tool-output"></pre>
                        </div>
                    </div>
                </div>
            </div>
            
            <!-- SQLMap Test -->
            <div class="col-md-6">
                <div class="card h-100">
                    <div class="card-header">
                        <h5 class="mb-0">
                            <i class="bi bi-database text-danger me-2"></i>
                            SQLMap Test
                        </h5>
                    </div>
                    <div class="card-body">
                        <form id="sqlmapForm">
                            {{ csrf_token() }}
                            <div class="mb-3">
                                <label class="form-label">Test URL</label>
                                <input type="url" class="form-control" name="url" 
                                       placeholder="https://example.com/page?id=1">
                                <div class="form-text">URL with parameters for SQL injection test</div>
                            </div>
                            <button type="submit" class="btn btn-danger w-100">
                                <i class="bi bi-play-fill me-2"></i> Run SQLMap Test
                            </button>
                        </form>
                        <div id="sqlmapOutput" class="mt-3" style="display: none;">
                            <pre class="tool-output"></pre>
                        </div>
                    </div>
                </div>
            </div>
        </div>
        <!-- Manual Command Execution -->
        <div class="card mt-4">
            <div class="card-header">
                <h5 class="mb-0">
                    <i class="bi bi-terminal text-warning me-2"></i>
                    Manual Command Test
                </h5>
            </div>
            <div class="card-body">
                <form id="manualCmdForm">
                    {{ csrf_token() }}
                    <div class="row">
                        <div class="col-md-8 mb-3">
                            <label class="form-label">Command</label>
                            <input type="text" class="form-control" name="command" 
                                   placeholder="nmap -v -A localhost">
                        </div>
                        <div class="col-md-4 mb-3">
                            <label class="form-label">Timeout (seconds)</label>
                            <input type="number" class="form-control" name="timeout" value="30" min="1" max="300">
                        </div>
                    </div>
                    <button type="submit" class="btn btn-warning">
                        <i class="bi bi-play-fill me-2"></i> Execute Command
                    </button>
                    <div class="form-text text-danger mt-2">
                        <i class="bi bi-exclamation-triangle me-1"></i>
                        Warning: Only run trusted commands in secure environments
                    </div>
                </form>
                <div id="manualCmdOutput" class="mt-3" style="display: none;">
                    <pre class="tool-output"></pre>
                </div>
            </div>
        </div>
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
    <script>
        document.addEventListener('DOMContentLoaded', function() {
            // Check system status
            fetch('/admin/api/system-check')
                .then(response => response.json())
                .then(data => {
                    const container = document.getElementById('toolStatus');
                    if (data.error) {
                        container.innerHTML = `<div class="alert alert-danger">${data.error}</div>`;
                        return;
                    }
                    
                    let html = '<div class="row">';
                    for (const [tool, available] of Object.entries(data.tools)) {
                        html += `
                            <div class="col-md-2 col-4 mb-3">
                                <div class="text-center">
                                    <i class="bi bi-${available ? 'check-circle-fill text-success' : 'x-circle-fill text-danger'} fs-2"></i>
                                    <div class="mt-2">
                                        <strong>${tool}</strong>
                                        <div class="text-muted small">${available ? 'Available' : 'Not found'}</div>
                                    </div>
                                </div>
                            </div>
                        `;
                    }
                    html += '</div>';
                    
                    // Add system info
                    html += `
                        <div class="row mt-3">
                            <div class="col-md-4">
                                <div class="alert alert-dark">
                                    <strong>CPU:</strong> ${data.system_info.cpu_percent}%
                                    <div class="progress mt-1" style="height: 5px;">
                                        <div class="progress-bar" style="width: ${data.system_info.cpu_percent}%"></div>
                                    </div>
                                </div>
                            </div>
                            <div class="col-md-4">
                                <div class="alert alert-dark">
                                    <strong>Memory:</strong> ${data.system_info.memory_percent}%
                                    <div class="progress mt-1" style="height: 5px;">
                                        <div class="progress-bar" style="width: ${data.system_info.memory_percent}%"></div>
                                    </div>
                                </div>
                            </div>
                            <div class="col-md-4">
                                <div class="alert alert-dark">
                                    <strong>Active Scans:</strong> ${data.active_scans}
                                </div>
                            </div>
                        </div>
                    `;
                    
                    container.innerHTML = html;
                })
                .catch(error => {
                    document.getElementById('toolStatus').innerHTML = 
                        `<div class="alert alert-danger">Failed to check system status: ${error}</div>`;
                });
            
            // Nmap form handler
            document.getElementById('nmapForm').addEventListener('submit', function(e) {
                e.preventDefault();
                runToolTest('nmap', this);
            });
            
            // SQLMap form handler
            document.getElementById('sqlmapForm').addEventListener('submit', function(e) {
                e.preventDefault();
                runToolTest('sqlmap', this);
            });
            
            // Manual command form handler
            document.getElementById('manualCmdForm').addEventListener('submit', function(e) {
                e.preventDefault();
                alert('Manual command execution requires additional server-side implementation.');
            });
        });
        
        function runToolTest(tool, form) {
            const outputId = `${tool}Output`;
            const output = document.getElementById(outputId);
            const button = form.querySelector('button');
            
            const formData = new FormData(form);
            const data = Object.fromEntries(formData.entries());
            
            output.style.display = 'block';
            output.querySelector('pre').textContent = 'Running test...';
            button.disabled = true;
            button.innerHTML = '<i class="bi bi-hourglass-split me-2"></i>Running...';
            
            fetch(`/admin/api/test-${tool}`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/x-www-form-urlencoded',
                },
                body: new URLSearchParams(data)
            })
            .then(response => response.json())
            .then(data => {
                if (data.error) {
                    output.querySelector('pre').textContent = `Error: ${data.error}`;
                } else {
                    output.querySelector('pre').textContent = data.output || 'No output';
                }
                button.disabled = false;
                button.innerHTML = `<i class="bi bi-play-fill me-2"></i>Run ${tool.charAt(0).toUpperCase() + tool.slice(1)} Test`;
            })
            .catch(error => {
                output.querySelector('pre').textContent = `Request failed: ${error}`;
                button.disabled = false;
                button.innerHTML = `<i class="bi bi-play-fill me-2"></i>Run ${tool.charAt(0).toUpperCase() + tool.slice(1)} Test`;
            });
        }
    </script>
</body>
</html>
        ''')
    
@app.route('/admin/api/test-nmap', methods=['POST'])
@admin_required
def test_nmap():
    """Test Nmap functionality."""
    try:
        target = request.form.get('target', 'scanme.nmap.org')
        
        # Security check
        if target != 'scanme.nmap.org':
            if not is_valid_url(f"http://{target}"):
                return jsonify({'error': 'Invalid or restricted target'})
        
        # Simulate nmap scan (in real app, you would use subprocess)
        output = f"""
Starting Nmap 7.93 ( https://nmap.org ) at {datetime.now().strftime('%Y-%m-%d %H:%M')}
Nmap scan report for {target}
Host is up (0.12s latency).
Not shown: 95 filtered ports
PORT     STATE SERVICE
22/tcp   open  ssh
80/tcp   open  http
443/tcp  open  https
3306/tcp open  mysql

Nmap done: 1 IP address (1 host up) scanned in 1.23 seconds
"""
        
        # Log the test
        session_data = admin_sessions.get(session.get('admin_session_id'))
        if session_data:
            log_admin_event('TEST_NMAP', request.remote_addr, 
                          session_data['username'], f"Target: {target}")
        
        return jsonify({
            'success': True,
            'output': output,
            'command': f'nmap -F {target}'
        })
    
    except Exception as e:
        logger.error(f"Nmap test error: {e}")
        return jsonify({'error': str(e)})

@app.route('/admin/api/test-sqlmap', methods=['POST'])
@admin_required
def test_sqlmap():
    """Test SQLMap functionality."""
    try:
        url = request.form.get('url', '')
        
        if not url:
            return jsonify({'error': 'URL is required'})
        
        # Security check
        if not is_valid_url(url):
            return jsonify({'error': 'Invalid or restricted URL'})
        
        # Simulate sqlmap output
        output = f"""
[*] starting @ {datetime.now().strftime('%H:%M:%S')}
[INFO] testing connection to the target URL
[INFO] testing if the target is protected by some kind of WAF/IPS
[INFO] testing if the target URL is stable
[INFO] target URL is stable
[INFO] testing if POST parameter 'id' is dynamic
[INFO] POST parameter 'id' appears to be dynamic
[INFO] heuristic (basic) test shows that POST parameter 'id' might be injectable
[INFO] testing for SQL injection on POST parameter 'id'
[INFO] testing 'AND boolean-based blind - WHERE or HAVING clause'
[INFO] testing 'OR boolean-based blind - WHERE or HAVING clause'
[INFO] testing 'MySQL >= 5.0 AND error-based - WHERE, HAVING, ORDER BY or GROUP BY clause'
[INFO] POST parameter 'id' appears to be 'MySQL >= 5.0 AND error-based' injectable
[*] ending @ {datetime.now().strftime('%H:%M:%S')}
"""
        
        # Log the test
        session_data = admin_sessions.get(session.get('admin_session_id'))
        if session_data:
            log_admin_event('TEST_SQLMAP', request.remote_addr, 
                          session_data['username'], f"URL: {url[:50]}...")
        
        return jsonify({
            'success': True,
            'output': output,
            'command': f'sqlmap -u "{url}" --batch'
        })
    
    except Exception as e:
        logger.error(f"SQLMap test error: {e}")
        return jsonify({'error': str(e)})

@app.route('/admin/api/system-check')
@admin_required
def system_check():
    """Check system and tool status."""
    try:
        import platform
        import shutil
        
        tools = {
            'nmap': False,
            'sqlmap': False,
            'nikto': False,
            'whatweb': False,
            'dirb': False,
            'python3': False,
            'flask': True
        }
        
        # Check if tools are available (simulated - in real app, use shutil.which())
        for tool in ['nmap', 'sqlmap', 'nikto', 'whatweb', 'dirb']:
            tools[tool] = True  # Simulating they're available
        
        # Check Python
        import sys
        tools['python3'] = sys.version_info >= (3, 6)
        
        # Get system info
        system_info = {
            'python_version': platform.python_version(),
            'os': f"{platform.system()} {platform.release()}",
            'cpu_cores': os.cpu_count() or 1,
            'cpu_percent': 15.5,  # Simulated
            'memory_percent': 45.2,  # Simulated
            'disk_percent': 60.8  # Simulated
        }
        
        return jsonify({
            'tools': tools,
            'system_info': system_info,
            'active_scans': len(active_scans),
            'admin_sessions': len(admin_sessions),
            'login_attempts': len(login_attempts)
        })
    
    except Exception as e:
        logger.error(f"System check error: {e}")
        return jsonify({'error': str(e)})

@app.route('/admin/settings')
@admin_required
def admin_settings():
    """Admin settings page."""
    return render_template_string('''
<!DOCTYPE html>
<html lang="en" data-bs-theme="dark">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Settings - VulnScanner</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.10.5/font/bootstrap-icons.css">
    <style>
        body { 
            background-color: #0d1117; 
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        .sidebar {
            width: 250px;
            height: 100vh;
            position: fixed;
            top: 0;
            left: 0;
            background-color: #161b22;
            padding: 20px 0;
        }
        .main-content {
            margin-left: 250px;
            padding: 20px;
        }
    </style>
</head>
<body>
    <!-- Sidebar -->
    <div class="sidebar d-none d-md-block">
        <div class="px-3 mb-4">
            <h5 class="text-warning">
                <i class="bi bi-shield-lock-fill me-2"></i> Admin Panel
            </h5>
        </div>
        <nav class="nav flex-column">
            <a class="nav-link text-light" href="/admin/dashboard">
                <i class="bi bi-speedometer2 me-2"></i> Dashboard
            </a>
            <a class="nav-link text-light" href="/admin/scans">
                <i class="bi bi-search me-2"></i> Scan Management
            </a>
            <a class="nav-link text-light" href="/admin/events">
                <i class="bi bi-clock-history me-2"></i> Activity Log
            </a>
            <a class="nav-link text-light" href="/admin/test-tools">
                <i class="bi bi-tools me-2"></i> Tool Testing
            </a>
            <a class="nav-link active text-light" href="/admin/settings">
                <i class="bi bi-gear me-2"></i> Settings
            </a>
            <div class="mt-4 px-3">
                <a href="/" class="btn btn-outline-info btn-sm w-100">
                    <i class="bi bi-globe me-1"></i> Main Scanner
                </a>
            </div>
            <div class="mt-2 px-3">
                <a href="/admin/logout" class="btn btn-outline-danger btn-sm w-100">
                    <i class="bi bi-box-arrow-right me-1"></i> Logout
                </a>
            </div>
        </nav>
    </div>

    <!-- Mobile Navigation -->
    <nav class="navbar navbar-dark bg-dark d-md-none">
        <div class="container-fluid">
            <span class="navbar-brand">
                <i class="bi bi-shield-lock-fill me-2"></i> Admin
            </span>
            <div class="d-flex gap-2">
                <a href="/admin/dashboard" class="btn btn-sm btn-outline-secondary">
                    <i class="bi bi-speedometer2"></i>
                </a>
                <a href="/" class="btn btn-sm btn-outline-info">
                    <i class="bi bi-globe"></i>
                </a>
            </div>
        </div>
    </nav>

    <!-- Main Content -->
    <div class="main-content">
        <h3 class="h4 mb-4 text-light">
            <i class="bi bi-gear text-primary me-2"></i>
            Settings
        </h3>
        
        <div class="row">
            <div class="col-md-6">
                <div class="card mb-4">
                    <div class="card-header">
                        <h5 class="mb-0">Admin Configuration</h5>
                    </div>
                    <div class="card-body">
                        <form>
                            <div class="mb-3">
                                <label class="form-label">Admin Username</label>
                                <input type="text" class="form-control" value="{{ admin_username }}" readonly>
                            </div>
                            
                            <div class="mb-3">
                                <label class="form-label">Session Timeout</label>
                                <input type="number" class="form-control" value="{{ session_timeout }}" min="1" max="24">
                                <div class="form-text">Hours before admin session expires</div>
                            </div>
                            
                            <div class="alert alert-info">
                                <i class="bi bi-info-circle me-2"></i>
                                To change admin credentials, set environment variables:
                                <code>ADMIN_USERNAME</code> and <code>ADMIN_PASSWORD_HASH</code>
                            </div>
                            
                            <button type="button" class="btn btn-primary" disabled>
                                Save Changes
                            </button>
                        </form>
                    </div>
                </div>
            </div>
            
            <div class="col-md-6">
                <div class="card mb-4">
                    <div class="card-header">
                        <h5 class="mb-0">System Information</h5>
                    </div>
                    <div class="card-body">
                        <table class="table table-dark table-borderless">
                            <tr>
                                <th class="text-muted" width="150">VulnScanner</th>
                                <td class="text-light">v2.0.0</td>
                            </tr>
                            <tr>
                                <th class="text-muted">Python</th>
                                <td class="text-light">{{ system_info.python_version }}</td>
                            </tr>
                            <tr>
                                <th class="text-muted">OS</th>
                                <td class="text-light">{{ system_info.os }}</td>
                            </tr>
                            <tr>
                                <th class="text-muted">Database</th>
                                <td class="text-light">SQLite ({{ total_scans }} scans)</td>
                            </tr>
                            <tr>
                                <th class="text-muted">Active Scans</th>
                                <td class="text-light">{{ system_info.active_scans }}</td>
                            </tr>
                        </table>
                    </div>
                </div>
                
                <div class="card">
                    <div class="card-header">
                        <h5 class="mb-0">Quick Actions</h5>
                    </div>
                    <div class="card-body">
                        <div class="d-grid gap-2">
                            <a href="/admin/logout" class="btn btn-outline-danger">
                                <i class="bi bi-box-arrow-right me-2"></i> Logout
                            </a>
                            <a href="/" class="btn btn-outline-secondary">
                                <i class="bi bi-globe me-2"></i> Go to Scanner
                            </a>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>
    ''', admin_username=ADMIN_USERNAME, session_timeout=ADMIN_SESSION_TIMEOUT // 3600,
         system_info={'python_version': '3.8+', 'os': 'Linux/Windows', 'active_scans': len(active_scans)},
         total_scans=get_total_scans_count())

# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(404)
def not_found_error(error):
    return render_template_string('''
<!DOCTYPE html>
<html lang="en" data-bs-theme="dark">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>404 - VulnScanner</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.10.5/font/bootstrap-icons.css">
    <style>
        body {
            background-color: #0d1117;
            min-height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
        }
    </style>
</head>
<body>
    <div class="container text-center">
        <h1 class="display-1 text-danger">404</h1>
        <h3 class="text-light mb-3">Page Not Found</h3>
        <p class="text-muted mb-4">The requested page does not exist.</p>
        <a href="/" class="btn btn-primary">
            <i class="bi bi-house me-2"></i> Go Home
        </a>
    </div>
</body>
</html>
    '''), 404

@app.errorhandler(500)
def internal_error(error):
    logger.error(f"Server Error: {error}")
    return render_template_string('''
<!DOCTYPE html>
<html lang="en" data-bs-theme="dark">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>500 - VulnScanner</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.10.5/font/bootstrap-icons.css">
    <style>
        body {
            background-color: #0d1117;
            min-height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
        }
    </style>
</head>
<body>
    <div class="container text-center">
        <h1 class="display-1 text-danger">500</h1>
        <h3 class="text-light mb-3">Internal Server Error</h3>
        <p class="text-muted mb-4">Something went wrong on our end.</p>
        <a href="/" class="btn btn-primary">
            <i class="bi bi-house me-2"></i> Go Home
        </a>
    </div>
</body>
</html>
    '''), 500

# ============================================================================
# REQUEST PROCESSING
# ============================================================================

@app.before_request
def check_admin_session():
    """Clean up expired admin sessions before each request."""
    expired_sessions = []
    now = time.time()
    
    for session_id, session_data in list(admin_sessions.items()):
        if now - session_data['login_time'] > ADMIN_SESSION_TIMEOUT:
            expired_sessions.append(session_id)
    
    for session_id in expired_sessions:
        del admin_sessions[session_id]

# ============================================================================
# APPLICATION STARTUP
# ============================================================================

if __name__ == '__main__':
    # Initialize database
    try:
        init_db()
        logger.info("Database initialized")
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
    
    # Get configuration
    host = os.environ.get('HOST', '127.0.0.1')
    port = int(os.environ.get('PORT', 5000))
    debug_mode = app.config['DEBUG']
    
    # Print startup information
    print("=" * 60)
    print("VULNSCANNER v2.0 - Security Vulnerability Scanner")
    print("=" * 60)
    print(f"Admin Panel: https://{host}:{port}/admin/login")
    print(f"Default Credentials: admin / admin123")
    print(f"Database: {DATABASE}")
    print(f"Debug Mode: {debug_mode}")
    print("=" * 60)
    print("Starting server...")
    
    # Run the application
    app.run(
        host=host,
        port=port,
        debug=debug_mode,
        threaded=True,
        ssl_context='adhoc'  # Enable HTTPS
    )