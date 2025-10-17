from flask import Blueprint,render_template

bp = Blueprint('routes', __name__)

@bp.route('/')
@bp.route('/home')
def home():
    print("Server Started") 
    return render_template('index.html')