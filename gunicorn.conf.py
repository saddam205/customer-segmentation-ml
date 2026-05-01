# Gunicorn configuration file
# Save this as gunicorn_config.py

# Server socket
bind = "0.0.0.0:5000"  # Bind to all interfaces on port 5000
# Or for production: bind = "127.0.0.1:5000"

# Worker processes
workers = 4  # Number of worker processes (typically 2-4 x number of CPU cores)
worker_class = "sync"  # Use sync workers for CPU-bound applications
# For I/O bound apps: worker_class = "gevent"
# For WebSocket: worker_class = "eventlet"

# Worker settings
worker_connections = 1000  # Maximum number of simultaneous clients
timeout = 30  # Workers silent for more than this many seconds are killed
keepalive = 2  # Seconds to wait for requests on keep-alive connections

# Process naming
proc_name = "customer_segmentation_app"

# Logging
accesslog = "./logs/gunicorn_access.log"  # Access log file
errorlog = "./logs/gunicorn_error.log"    # Error log file
loglevel = "info"  # Log level: debug, info, warning, error, critical

# Process control
daemon = False  # Don't run as daemon (use systemd for production)
pidfile = "./gunicorn.pid"  # PID file location

# SSL/TLS (for HTTPS in production)
# keyfile = "/path/to/ssl.key"
# certfile = "/path/to/ssl.crt"

# Security
limit_request_line = 4094  # Maximum size of HTTP request line
limit_request_fields = 100  # Maximum number of request headers
limit_request_field_size = 8190  # Maximum size of request headers

# Performance
max_requests = 1000  # Restart workers after this many requests
max_requests_jitter = 50  # Random jitter to avoid all workers restarting simultaneously
preload_app = True  # Load application code before forking workers

# Server mechanics
graceful_timeout = 30  # Timeout for graceful workers restart
spew = False  # Install a trace function that spews every line executed