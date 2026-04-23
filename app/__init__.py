from flask import Flask
import os

def create_app():
    app = Flask(__name__)
    app.config['SECRET_KEY'] = 'key here'  # Generate and add a strong secret key when deploying
    app.config['SECRET KEY'] = 'key here'  #Generate and add a Secret key here when deploying
    app.config['UPLOAD_FOLDER'] = os.path.join('app', 'static', 'uploads')

    # Ensure uploads folder exists
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


    from app import routes
    app.register_blueprint(routes.main)

    return app