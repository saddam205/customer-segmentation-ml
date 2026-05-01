import requests
from bs4 import BeautifulSoup
import database
import re
import socket
from urllib.parse import urljoin
from bs4 import BeautifulSoup


IMPACT_MAP = {
    "Missing CSP": "High - Allows Cross-Site Scripting (XSS) and data injection.",
    "Sensitive Info Exposure": "Critical - Direct leakage of credentials or API keys.",
    "SQL Injection Pattern": "Critical - Could allow full database access.",
    "Clickjacking Risk": "Medium - Allows attackers to overlay malicious frames."
}

class VulnerabilityScanner:
    def __init__(self, target_url):
        self.target_url = target_url
        self.session = requests.Session()
        # Custom User-Agent to avoid simple bot blockers
        self.session.headers.update({'User-Agent': 'Mozilla/5.0 (Security-Scanner-v2)'})

    def scan(self):
        try:
            res = self.session.get(self.target_url, timeout=10)
            soup = BeautifulSoup(res.text, 'html.parser')
            title = soup.title.string if soup.title else "No Title"
            wid = database.add_website(self.target_url, res.status_code, title)

            # 1. Advanced Header Checks
            headers_to_check = {
                'Content-Security-Policy': ('Missing CSP', 'High'),
                'X-Frame-Options': ('Clickjacking Risk', 'Medium'),
                'X-Content-Type-Options': ('MIME Sniffing Risk', 'Low'),
                'Strict-Transport-Security': ('No HSTS', 'Medium')
            }
            for h, (name, sev) in headers_to_check.items():
                if h not in res.headers:
                    database.add_vulnerability(wid, name, sev, f"Missing {h} header", "Headers")

            # 2. SQL Injection Pattern Check in URL/Forms
            sql_patterns = [r"SQL syntax", r"mysql_fetch", r"sqlite3.Error", r"PostgreSQL query"]
            for p in sql_patterns:
                if re.search(p, res.text, re.I):
                    database.add_vulnerability(wid, "Potential SQLi", "Critical", f"Database error leak: {p}", "Body")

            # 3. Sensitive Data Exposure (Enhanced Regex)
            patterns = {
                'API Key': r'(?:api_key|secret|token|auth)\s*[:=]\s*["\'][a-zA-Z0-9\-_]{20,}["\']',
                'Password Field': r'type=["\']password["\']',
                'Email Leak': r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
            }
            for name, pattern in patterns.items():
                if re.search(pattern, res.text, re.I):
                    database.add_vulnerability(wid, "Sensitive Info", "High", f"Found: {name}", "Body/Source")
                    
        except Exception as e:
            print(f"Scan Error: {e}")