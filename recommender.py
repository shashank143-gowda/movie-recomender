import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Tuple

class MovieRecommender:
    """
    Simple content-based recommender using genres (and optionally overview if present).
    Precomputes vector space and cosine similarity for fast recommendations.
    """

    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self.df = self._load_dataset()
        self._prepare_features()
        self._compute_similarity()

    def _load_dataset(self) -> pd.DataFrame:
        df = pd.read_csv(self.csv_path)
        # Normalize column names
        cols = {c.lower(): c for c in df.columns}
        # Ensure required columns exist
        if 'title' not in [c.lower() for c in df.columns]:
            raise ValueError("Dataset must contain a 'title' column")
        # Create a safe genres column
        if 'genres' not in [c.lower() for c in df.columns]:
            # if genres missing, create empty
            df['genres'] = ''
        else:
            # unify to 'genres' exact case
            if 'genres' not in df.columns:
                # find original case-insensitive key
                for c in df.columns:
                    if c.lower() == 'genres':
                        df.rename(columns={c: 'genres'}, inplace=True)
                        break
        # Ensure 'overview' exists optionally
        has_overview = False
        for c in df.columns:
            if c.lower() == 'overview':
                if c != 'overview':
                    df.rename(columns={c: 'overview'}, inplace=True)
                has_overview = True
                break
        if not has_overview:
            df['overview'] = ''

        # Clean NaNs
        df['genres'] = df['genres'].fillna('')
        df['overview'] = df['overview'].fillna('')
        df['title'] = df['title'].fillna('').astype(str)

        # For ML-100k style genres separated by '|', replace with space
        df['genres_clean'] = df['genres'].astype(str).str.replace('|', ' ', regex=False)

        # Build a combined text feature (genres + overview)
        df['text'] = (df['genres_clean'] + ' ' + df['overview']).str.strip()
        return df

    def _prepare_features(self) -> None:
        # If overview is empty for all, CountVectorizer on genres works fine
        # Use TF-IDF to handle text magnitude and stopwords for overview tokens
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.matrix = self.vectorizer.fit_transform(self.df['text'])

    def _compute_similarity(self) -> None:
        self.similarity = cosine_similarity(self.matrix)
        # Map title -> index (handle duplicates by keeping first occurrence)
        self.title_to_idx = {}
        for idx, title in enumerate(self.df['title'].astype(str)):
            self.title_to_idx.setdefault(title.strip(), idx)

    def titles(self) -> List[str]:
        return sorted(self.title_to_idx.keys())

    def summary(self) -> Tuple[int, int]:
        # number of movies, unique genres count
        n_movies = len(self.df)
        # compute unique genre tokens
        genres_tokens = set()
        for g in self.df['genres_clean']:
            for tok in str(g).split():
                if tok:
                    genres_tokens.add(tok)
        return n_movies, len(genres_tokens)

    def recommend(self, title: str, top_n: int = 5) -> List[Tuple[str, float]]:
        title = (title or '').strip()
        if title not in self.title_to_idx:
            raise ValueError(f"Title '{title}' not found in dataset")
        idx = self.title_to_idx[title]
        sims = list(enumerate(self.similarity[idx]))
        # Exclude the same movie (index itself), sort by similarity desc
        sims = sorted((i, s) for i, s in sims if i != idx)
        sims.sort(key=lambda x: x[1], reverse=True)
        top = sims[:top_n]
        return [(self.df.iloc[i]['title'], float(score)) for i, score in top]