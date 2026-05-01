import sqlite3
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

def clear_all_data():
    """Wipes all scan history. Fixed the 'AttributeError'."""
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
        print(f"Database reset error: {e}")
    finally:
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
    return res