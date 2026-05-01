from flask import Flask, render_template, request, redirect, url_for, flash
import scanner
import database
import threading

app = Flask(__name__)
app.secret_key = "security_is_key" # Added for flash messages
database.init_db()

@app.route('/')
def index():
    websites = database.get_all_websites()
    return render_template('index.html', websites=websites)

@app.route('/scan', methods=['POST'])
def scan_page():
    url = request.form.get('url')
    if url:
        # Basic URL normalization
        if not url.startswith(('http://', 'https://')):
            url = 'http://' + url
        
        # Start scanning in a separate thread
        thread = threading.Thread(target=run_scan, args=(url,))
        thread.daemon = True
        thread.start()
        
        return render_template('scan.html', url=url)
    return redirect(url_for('index'))

def run_scan(url):
    # The scanner now handles its own database connections internally
    scanner_obj = scanner.VulnerabilityScanner(url)
    scanner_obj.scan()

@app.route('/results/<int:website_id>')
def show_results(website_id):
    website = database.get_website_by_id(website_id)
    vulnerabilities = database.get_vulnerabilities(website_id)
    # Map the impact description from our scanner's IMPACT_MAP
    return render_template('results.html', 
                           website=website, 
                           vulnerabilities=vulnerabilities,
                           impact_map=scanner.IMPACT_MAP)

@app.route('/clear')
def clear_database():
    # It's better to use a function in database.py than raw SQL here
    database.clear_all_data() 
    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)