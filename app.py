from flask import Flask, request, jsonify, render_template, redirect, url_for, flash, send_from_directory
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from flask_bcrypt import Bcrypt
import os
import cv2
import numpy as np
from werkzeug.utils import secure_filename
from ultralytics import YOLO
import pandas as pd  # Asegúrate de tener pandas instalado

# Configuración de Flask para SQL Server
app = Flask(__name__)

# Cambia estos valores según tu configuración
app.config['SECRET_KEY'] = 'mysecretkey'
app.config['SQLALCHEMY_DATABASE_URI'] = (
    'mssql+pyodbc:///?odbc_connect='
    'Driver={ODBC Driver 17 for SQL Server};'
    'Server=LAPTOP-HKAMDC53;'
    'Database=myapp_db;'
    'Trusted_Connection=yes;'
)
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # Limitar tamaño a 16 MB
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

# Inicializar extensiones
db = SQLAlchemy(app)
bcrypt = Bcrypt(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

# Definir el user_loader para Flask-Login
@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Modelo de base de datos para usuarios
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)

# Modelo de base de datos para los resultados de plaquetas
class PlateletResult(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    image_filename = db.Column(db.String(150), nullable=False)
    platelet_count = db.Column(db.Integer, nullable=False)
    dengue_status = db.Column(db.String(50), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    user = db.relationship('User', backref=db.backref('results', lazy=True))

# Función para verificar si el archivo tiene una extensión permitida
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Cargar el modelo YOLOv8
model = YOLO('model/best.pt')

# Crear la base de datos
@app.before_first_request
def create_tables():
    db.create_all()

@app.route('/')
def index():
    return redirect(url_for('login'))

@app.route('/register', methods=['GET', 'POST'])
@login_required
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        hashed_password = bcrypt.generate_password_hash(password).decode('utf-8')

        if User.query.filter_by(username=username).first() or User.query.filter_by(email=email).first():
            flash('El usuario o correo ya existe', 'danger')
            return redirect(url_for('register'))

        new_user = User(username=username, email=email, password=hashed_password)
        db.session.add(new_user)
        db.session.commit()

        flash('Usuario registrado exitosamente', 'success')
        return redirect(url_for('register'))

    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        user = User.query.filter_by(username=username).first()

        if user and bcrypt.check_password_hash(user.password, password):
            login_user(user)
            flash('Inicio de sesión exitoso', 'success')
            return redirect(url_for('dashboard'))

        flash('Credenciales incorrectas, intente nuevamente', 'danger')
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('Sesión cerrada exitosamente', 'danger')
    return redirect(url_for('login'))

@app.route('/dashboard')
@login_required
def dashboard():
    user_results = PlateletResult.query.filter_by(user_id=current_user.id).all()
    return render_template('dashboard.html', results=user_results)

app.config['UPLOAD_FOLDER'] = os.path.join('static', 'uploads')


@app.route('/count-platelets', methods=['POST'])
@login_required
def count_platelets():
    # Crear la carpeta si no existe
    if not os.path.exists(app.config['UPLOAD_FOLDER']):
        os.makedirs(app.config['UPLOAD_FOLDER'])

    if 'image' not in request.files:
        flash('No hay archivo en la solicitud', 'danger')
        return redirect(request.url)

    file = request.files['image']
    if file.filename == '':
        flash('No seleccionaste un archivo', 'danger')
        return redirect(request.url)

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        # Procesar la imagen y realizar la detección
        image = cv2.imread(file_path)
        results = model(image)

        platelet_count = sum(1 for box in results[0].boxes if int(box.cls[0]) == 1)
        dengue_status = 'Positivo' if platelet_count < 7 else 'Negativo'

        # Almacenar el resultado en la base de datos
        new_result = PlateletResult(image_filename=filename, platelet_count=platelet_count, dengue_status=dengue_status, user_id=current_user.id)
        db.session.add(new_result)
        db.session.commit()

        #flash(f'Conteo de plaquetas: {platelet_count} - Dengue: {dengue_status}', 'success')
        #return redirect(url_for('dashboard'))
        return jsonify({'platelet_count': platelet_count})
        #jsonify({'platelet_count':platelet_count}, {'dengue_status':dengue_status})

    flash('Archivo no permitido. Debe ser una imagen.', 'danger')
    return redirect(request.url)

@app.route('/export-csv')
@login_required
def export_csv():
    results = PlateletResult.query.filter_by(user_id=current_user.id).all()
    data = [{
        'Image Filename': result.image_filename,
        'Platelet Count': result.platelet_count,
        'Dengue Status': result.dengue_status
    } for result in results]

    df = pd.DataFrame(data)
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{current_user.username}_results.csv")
    df.to_csv(file_path, index=False)

    return send_from_directory(app.config['UPLOAD_FOLDER'], f"{current_user.username}_results.csv", as_attachment=True)

@app.route('/results')
@login_required
def results():
    # Obtén los resultados de la base de datos para el usuario actual
    user_results = PlateletResult.query.filter_by(user_id=current_user.id).all()
    return render_template('results.html', results=user_results)


if __name__ == '__main__':
    app.run(debug=True)


#Ejecutar
#python app.py