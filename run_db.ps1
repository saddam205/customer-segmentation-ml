# PowerShell script to create sample database
Write-Host "Creating sample database with 1550 customer records..." -ForegroundColor Green
Write-Host ""

# Try to find and run Python
$pythonCommands = @("python", "py", "python3")

$pythonFound = $false
foreach ($cmd in $pythonCommands) {
    try {
        $pythonPath = Get-Command $cmd -ErrorAction Stop
        Write-Host "Found Python: $($pythonPath.Source)" -ForegroundColor Yellow
        & $pythonPath.Source db.py
        $pythonFound = $true
        break
    } catch {
        Write-Host "Trying $cmd... not found" -ForegroundColor Gray
    }
}

if (-not $pythonFound) {
    Write-Host "Error: Python not found in PATH" -ForegroundColor Red
    Write-Host "Please install Python from https://python.org" -ForegroundColor Yellow
    Write-Host "Or run the script manually: python db.py" -ForegroundColor Yellow
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host ""
Write-Host "Database created successfully!" -ForegroundColor Green
Write-Host "File: sample_database.db" -ForegroundColor Cyan
Write-Host ""
Read-Host "Press Enter to exit"