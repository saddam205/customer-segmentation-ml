#!/bin/bash

# Kali Linux WSL Setup Script for VulnScanner
echo "[*] Setting up Kali Linux environment for VulnScanner..."

# Update repositories
echo "[*] Updating package lists..."
sudo apt update

# Install essential security tools
echo "[*] Installing security tools..."
sudo apt install -y \
    nmap \
    nikto \
    dirb \
    gobuster \
    wfuzz \
    sqlmap \
    hydra \
    john \
    hashcat \
    wireshark \
    aircrack-ng \
    metasploit-framework \
    burpsuite \
    zaproxy \
    wpscan \
    whatweb \
    dnsrecon \
    enum4linux \
    smbclient \
    nbtscan \
    onesixtyone \
    snmpcheck \
    sslscan \
    testssl.sh \
    python3-pip \
    git

# Install Python packages
echo "[*] Installing Python packages..."
pip3 install --user flask flask-wtf requests beautifulsoup4 python-nmap paramiko

# Configure SSH for integration
echo "[*] Configuring SSH..."
sudo systemctl enable ssh
sudo systemctl start ssh

# Create workspace directory
echo "[*] Creating workspace..."
mkdir -p ~/vulnscanner/wordlists
mkdir -p ~/vulnscanner/reports
mkdir -p ~/vulnscanner/tools

# Download wordlists
echo "[*] Downloading wordlists..."
cd ~/vulnscanner/wordlists
wget -q https://raw.githubusercontent.com/danielmiessler/SecLists/master/Discovery/Web-Content/common.txt
wget -q https://raw.githubusercontent.com/danielmiessler/SecLists/master/Discovery/Web-Content/directory-list-2.3-medium.txt
wget -q https://raw.githubusercontent.com/danielmiessler/SecLists/master/Passwords/Common-Credentials/10-million-password-list-top-10000.txt

# Display setup completion
echo "[+] Kali Linux setup complete!"
echo "[*] Your Kali IP address:"
ip addr show eth0 | grep inet
echo ""
echo "[*] Next steps:"
echo "1. Update KALI_CONFIG in app4.py with your Kali IP"
echo "2. Start the Flask app: python app4.py"
echo "3. Access the dashboard at https://localhost:5000"