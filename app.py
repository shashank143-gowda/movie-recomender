from flask import Flask, render_template, request, redirect, url_for, flash
from recommender import MovieRecommender
import os

# Initialize Flask
app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET_KEY', 'dev-secret-key')

# Initialize recommender (load once)
DATA_PATH = os.path.join(os.path.dirname(__file__), 'movies.csv')
recommender = MovieRecommender(DATA_PATH)

@app.route('/', methods=['GET'])
def home():
    n_movies, n_genres = recommender.summary()
    return render_template('index.html', n_movies=n_movies, n_genres=n_genres)

@app.route('/recommend', methods=['POST'])
def recommend():
    title = request.form.get('title', '').strip()
    if not title:
        flash('Please enter a movie title.')
        return redirect(url_for('home'))
    try:
        results = recommender.recommend(title, top_n=5)
        return render_template('results.html', query=title, results=results)
    except ValueError as e:
        flash(str(e))
        return redirect(url_for('home'))

@app.route('/titles', methods=['GET'])
def titles():
    # Simple endpoint to power basic autocomplete (client can filter)
    return {'titles': recommender.titles()}

if __name__ == '__main__':
    # Run the app
    app.run(host='0.0.0.0', port=5000, debug=True)