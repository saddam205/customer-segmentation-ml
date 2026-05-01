from flask import Flask, render_template, request, redirect, url_for, flash
import scanner
import database
import threading
import os

app = Flask(__name__)
# Security Tip: Using an environment variable is safer than a hardcoded string
app.secret_key = os.environ.get('SECRET_KEY', 'dev_key_12345') 

# Initialize the SQLite database on startup
database.init_db()

@app.route('/')
def index():
    """Main dashboard showing scan history."""
    websites = database.get_all_websites()
    return render_template('index.html', websites=websites)

@app.route('/scan', methods=['POST'])
def scan_page():
    """Initiates the background scan thread."""
    url = request.form.get('url')
    if url:
        # Normalize URL
        if not url.startswith(('http://', 'https://')):
            url = 'http://' + url
        
        # Start scanning in a separate thread to keep the UI responsive
        thread = threading.Thread(target=run_scan, args=(url,))
        thread.daemon = True
        thread.start()
        
        return render_template('scan.html', url=url)
    
    flash("Please enter a valid URL to scan.", "warning")
    return redirect(url_for('index'))

def run_scan(url):
    """Worker function for the scanner."""
    try:
        scanner_obj = scanner.VulnerabilityScanner(url)
        scanner_obj.scan()
    except Exception as e:
        print(f"Background Scan Error: {e}")

@app.route('/results/<int:website_id>')
def show_results(website_id):
    """Displays detailed vulnerability report for a specific site."""
    website = database.get_website_by_id(website_id)
    if not website:
        flash("Website record not found.", "danger")
        return redirect(url_for('index'))
        
    vulnerabilities = database.get_vulnerabilities(website_id)
    
    # Pass IMPACT_MAP to the template to explain risks to the user
    return render_template('results.html', 
                           website=website, 
                           vulnerabilities=vulnerabilities,
                           impact_map=scanner.IMPACT_MAP)

@app.route('/clear')
def clear_database():
    """Wipes scan history."""
    database.clear_all_data() 
    flash("Database history cleared successfully.", "info")
    return redirect(url_for('index'))

if __name__ == '__main__':
    # Debug mode is great for development but disable in production
    app.run(host='0.0.0.0', port=5000, debug=True)