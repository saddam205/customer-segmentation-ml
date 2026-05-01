You need to save that code into a file inside your current directory. Let's call it setup_kali.sh.
Bash

nano setup_kali.sh

Paste the code in, then press Ctrl+O, Enter, and Ctrl+X to save and exit.
2. Make it Executable

Before Linux allows you to run a script, you have to give it "execute" permissions:
Bash

chmod +x setup_kali.sh

3. Run it

Now, fire it off. Note: Since it uses sudo apt install, it will ask for your Kali password.
Bash

./setup_kali.sh

Important Considerations for WSL

Because you are running this in WSL (Windows Subsystem for Linux), keep these two things in mind:

    Systemd/Services: The script tries to run sudo systemctl enable ssh. In many WSL versions, systemctl isn't enabled by default. If you get an error there, don't panic; it just means the SSH service won't start automatically.

    Performance: This script installs a lot of tools (like Metasploit and Wireshark). Depending on your internet speed and SSD, it might take 10–20 minutes to finish.

A Quick Warning on your Virtual Env

Since you are currently inside (venv_hackinhg_test), the line in your script pip3 install --user ... might behave a bit strangely. It's usually better to install those Python packages directly into your active virtual environment without the --user flag:
Bash

# While venv is active:
pip install flask flask-wtf requests beautifulsoup4 python-nmap paramiko

Once the tools are finished installing, would you like me to help you check if the Kali IP