from app import app

# For Gunicorn / Render
application = app

if __name__ == "__main__":
    app.run()

