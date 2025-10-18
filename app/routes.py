from flask import Blueprint, render_template, request, redirect, url_for, current_app
from .model import predict_image
import os

main = Blueprint('main', __name__)

@main.route('/')
def index():
    return render_template('index.html')

@main.route('/learn')
def learn():
    return render_template('learn.html')

@main.route('/upload', methods=['POST'])
def upload():
    if 'image' not in request.files:
        return redirect(url_for('main.index'))

    image = request.files['image']
    if image.filename == '':
        return redirect(url_for('main.index'))

    # Save uploaded image
    upload_folder = current_app.config['UPLOAD_FOLDER']
    os.makedirs(upload_folder, exist_ok=True)

    # Save the image
    save_path = os.path.join(upload_folder, image.filename)
    image.save(save_path)

    # Create the static-relative path for the browser
    image_url = url_for('static', filename=f'uploads/{image.filename}')

    # Placeholder result (to be replaced with model output)
    result = predict_image(save_path)

    return render_template('result.html', image_path=image_url, result=result)