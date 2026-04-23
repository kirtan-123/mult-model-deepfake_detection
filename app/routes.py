from flask import Blueprint, render_template, request, redirect, url_for, current_app, session, send_from_directory
from .model import predict_image as predict_model_1
from .model_3 import predict_image as predict_model_3
import os
import requests
import re
import random
from PIL import Image
import io

# Sightengine API credentials
SIGHTENGINE_USER = "192492570"
SIGHTENGINE_SECRET = "Q7p2YpApBoafb7L24PkDyRXC3DWGAuBt"
SIGHTENGINE_ENDPOINT = "https://api.sightengine.com/1.0/check.json"

main = Blueprint('main', __name__)


def call_sightengine_api(image_path):
    """
    Call Sightengine API for deepfake detection.
    Returns: (label, deepfake_score) where label is 'Real' or 'Fake'
    """
    try:
        with open(image_path, 'rb') as f:
            files = {'media': f}
            params = {
                'models': 'deepfake',
                'api_user': SIGHTENGINE_USER,
                'api_secret': SIGHTENGINE_SECRET
            }
            response = requests.post(SIGHTENGINE_ENDPOINT, files=files, data=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            if data.get('status') == 'success':
                deepfake_score = float(data.get('type', {}).get('deepfake', 0.0))
                label = 'Fake' if deepfake_score >= 0.5 else 'Real'
                return label, deepfake_score
            else:
                error_msg = data.get('error', {}).get('message', 'Unknown API error')
                print(f"⚠️  API Warning: {error_msg}")
                return None, None
    except Exception as e:
        print(f"❌ Sightengine API Error: {str(e)}")
        return None, None


def verify_prediction_with_api(label_1, conf_1, label_3, conf_3, api_label, api_score):
    if conf_1 >= conf_3:
        higher_confidence = conf_1
        higher_model = "Model 1 (BeIT)"
    else:
        higher_confidence = conf_3
        higher_model = "Model 3 (DFD-v2)"

    if api_label is None:
        print("⚠️  API unavailable, using higher confidence model label")
        return (label_1 if conf_1 >= conf_3 else label_3), higher_confidence, higher_model, "API_UNAVAILABLE"

    model_1_matches_api = (label_1 == api_label)
    model_3_matches_api = (label_3 == api_label)

    if model_1_matches_api and model_3_matches_api:
        status = "BOTH_MODELS_MATCH_API"
    elif model_1_matches_api:
        status = "MODEL_1_MATCHES_API"
    elif model_3_matches_api:
        status = "MODEL_3_MATCHES_API"
    else:
        status = "BOTH_MODELS_AGAINST_API_USING_API"

    return api_label, higher_confidence, higher_model, status


def get_game_folder():
    return os.path.abspath(os.path.join(current_app.root_path, '..', 'game'))


def build_game_questions():
    game_folder = get_game_folder()
    real_dir = os.path.join(game_folder, 'real')
    fake_dir = os.path.join(game_folder, 'fake')

    if not os.path.isdir(real_dir) or not os.path.isdir(fake_dir):
        return []

    real_files = [name for name in os.listdir(real_dir) if os.path.isfile(os.path.join(real_dir, name))]
    fake_files = [name for name in os.listdir(fake_dir) if os.path.isfile(os.path.join(fake_dir, name))]

    if len(real_files) < 2 or len(fake_files) < 2:
        return []

    selected_real = random.sample(real_files, 2)
    selected_fake = random.sample(fake_files, 2)

    remaining_pool = [{'label': 'real', 'filename': name} for name in real_files if name not in selected_real]
    remaining_pool += [{'label': 'fake', 'filename': name} for name in fake_files if name not in selected_fake]

    if not remaining_pool:
        return []

    extra_pick = random.choice(remaining_pool)

    questions = [{'label': 'real', 'filename': name} for name in selected_real]
    questions += [{'label': 'fake', 'filename': name} for name in selected_fake]
    questions.append(extra_pick)

    random.shuffle(questions)
    return questions

@main.route('/')
def index():
    return render_template('index.html')

@main.route('/learn')
def learn():
    return render_template('learn.html')

@main.route('/news')
def news():
    try:
        # API Configuration for fetching deepfake news
        API_KEY = "468e26d0800ba87bebc46c248e2ed6ce"
        API_URL = f"https://gnews.io/api/v4/search?q=deepfake&lang=en&max=10&apikey={API_KEY}"
        
        response = requests.get(API_URL)
        data = response.json()
        
        # Extract articles from API response
        articles = data.get('articles', [])

        def normalize_text(value):
            text = (value or '').lower()
            text = re.sub(r'[^a-z0-9\s]', ' ', text)
            text = re.sub(r'\s+', ' ', text).strip()
            return text
        
        # Process and deduplicate articles, then keep first 6 unique
        news_articles = []
        seen_keys = set()

        for article in articles:
            title = article.get('title', 'Untitled')
            description = article.get('description', 'No description available')

            # Deduplicate by normalized title + leading description segment
            dedupe_key = (
                normalize_text(title),
                normalize_text(description)[:120]
            )

            if dedupe_key in seen_keys:
                continue

            seen_keys.add(dedupe_key)
            news_articles.append({
                'title': title,
                'description': description,
                'image': article.get('image', ''),
                'url': article.get('url', ''),
                'publishedAt': article.get('publishedAt', ''),
                'source': article.get('source', {}).get('name', 'Unknown Source')
            })

            if len(news_articles) == 6:
                break
        
        return render_template('news.html', articles=news_articles)
    
    except Exception as e:
        print(f"Error fetching news: {str(e)}")
        return render_template('news.html', articles=[], error="Failed to load news articles")


@main.route('/game')
def game():
    questions = build_game_questions()

    if not questions:
        return render_template('game.html', questions=[], game_error='Game images are missing or insufficient.')

    session['game_items'] = questions

    view_questions = []
    for index, item in enumerate(questions):
        view_questions.append({
            'index': index,
            'image_url': url_for('main.game_image', label=item['label'], filename=item['filename'])
        })

    return render_template('game.html', questions=view_questions)


@main.route('/game/submit', methods=['POST'])
def game_submit():
    game_items = session.get('game_items', [])

    if len(game_items) != 5:
        return redirect(url_for('main.game'))

    correct = 0
    feedback = []

    for index, item in enumerate(game_items):
        expected = item.get('label', '')
        guessed = request.form.get(f'guess_{index}', '').strip().lower()
        is_correct = guessed == expected
        if is_correct:
            correct += 1

        feedback.append({
            'index': index + 1,
            'image_url': url_for('main.game_image', label=item.get('label', ''), filename=item.get('filename', '')),
            'guessed': guessed if guessed in {'real', 'fake'} else 'not answered',
            'actual': expected,
            'is_correct': is_correct
        })

    session.pop('game_items', None)

    return render_template('game.html', questions=[], score=correct, total=5, feedback=feedback)


@main.route('/game/image/<label>/<path:filename>')
def game_image(label, filename):
    if label not in {'real', 'fake'}:
        return redirect(url_for('main.game'))

    directory = os.path.join(get_game_folder(), label)
    return send_from_directory(directory, filename)

@main.route('/upload', methods=['POST'])
def upload():
    try:
        if 'image' not in request.files:
            print("No image file in request")
            return redirect(url_for('main.index'))

        image = request.files['image']
        if image.filename == '':
            print("No file selected")
            return redirect(url_for('main.index'))

        print(f"Analyzing: {image.filename}")

        # Save uploaded image
        upload_folder = current_app.config['UPLOAD_FOLDER']
        os.makedirs(upload_folder, exist_ok=True)

        # Save the image
        save_path = os.path.join(upload_folder, image.filename)
        image.save(save_path)
        print(f"Saved: {save_path}")

        # Create the static-relative path for the browser
        image_url = url_for('static', filename=f'uploads/{image.filename}')

        # Run all three detection systems
        result_1 = predict_model_1(save_path)
        
        
        result_3 = predict_model_3(save_path)
        
        api_label, api_score = call_sightengine_api(save_path)
        
        # Parse confidence scores and labels
        def parse_result(result_str):
            label = "Fake" if "Fake" in result_str or "FAKE" in result_str else "Real"
            try:
                match = re.search(r'(\d+\.?\d*)%', result_str)
                confidence = float(match.group(1)) if match else 50.0
            except:
                confidence = 50.0
            return label, confidence
        
        label_1, conf_1 = parse_result(result_1)
        label_3, conf_3 = parse_result(result_3)

        print(f"Model 1: {label_1} ({conf_1:.2f}%)")
        print(f"Model 3: {label_3} ({conf_3:.2f}%)")
        if api_label is not None and api_score is not None:
            print(f"API: {api_label} ({api_score * 100:.2f}%)")
        else:
            print("API: unavailable")
        
        # Verify and select final prediction
        final_label, final_confidence, selected_model, verification_status = verify_prediction_with_api(
            label_1, conf_1, label_3, conf_3, api_label, api_score
        )
        
        print(f"Final: {final_label} ({final_confidence:.2f}%)")
        
        # WEB PAGE: Use API label as main answer and higher local model confidence
        final_result = f"{final_confidence:.0f}% confident ({final_label})"

        return render_template('result.html', 
                             image_path=image_url, 
                             final_result=final_result,
                             final_confidence=final_confidence)
    
    except Exception as e:
        print(f"❌ Error during upload: {str(e)}")
        import traceback
        traceback.print_exc()
        return redirect(url_for('main.index'))
