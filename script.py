import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')


try:
    df = pd.read_csv('imdb_top_1000.csv', encoding='utf-8')
except FileNotFoundError:
    print("File not found. Trying alternative names...")
    try:
        df = pd.read_csv('IMDB Top 1000.csv', encoding='utf-8')
    except:
        try:
            df = pd.read_csv('imdb_1000.csv', encoding='utf-8')
        except:
            print("\nERROR: Could not find the CSV file!")
            exit()

# Display dataset info
print(f"\nDataset loaded successfully!")
print(f"Dataset shape: {df.shape}")
print(f"\nColumns: {df.columns.tolist()}")
print(f"\nFirst few rows:")
print(df.head(3))

# Data preprocessing
print("\n" + "="*50)
print("PREPROCESSING DATA")
print("="*50)

# IMDb Top 1000 typical columns:
# Series_Title, Released_Year, Certificate, Runtime, Genre, IMDB_Rating, 
# Overview, Meta_score, Director, Star1, Star2, Star3, Star4, No_of_Votes, Gross

# Identify actual column names (handling variations)
title_col = None
for col in ['Series_Title', 'Title', 'Movie_Title', 'movie_title', 'title']:
    if col in df.columns:
        title_col = col
        break

overview_col = None
for col in ['Overview', 'Description', 'Plot', 'overview']:
    if col in df.columns:
        overview_col = col
        break

genre_col = None
for col in ['Genre', 'Genres', 'genre', 'genres']:
    if col in df.columns:
        genre_col = col
        break

print(f"\nDetected columns:")
print(f"  Title: {title_col}")
print(f"  Overview: {overview_col}")
print(f"  Genre: {genre_col}")

if not title_col:
    print("\nERROR: Could not find title column!")
    print("Available columns:", df.columns.tolist())
    exit()

# Clean data
df = df.dropna(subset=[title_col])

# Fill missing values
if overview_col and overview_col in df.columns:
    df[overview_col] = df[overview_col].fillna('')
if genre_col and genre_col in df.columns:
    df[genre_col] = df[genre_col].fillna('')

# Handle other useful columns
if 'Director' in df.columns:
    df['Director'] = df['Director'].fillna('')
if 'Star1' in df.columns:
    df['Star1'] = df['Star1'].fillna('')
if 'Star2' in df.columns:
    df['Star2'] = df['Star2'].fillna('')
if 'Star3' in df.columns:
    df['Star3'] = df['Star3'].fillna('')
if 'Star4' in df.columns:
    df['Star4'] = df['Star4'].fillna('')
if 'Certificate' in df.columns:
    df['Certificate'] = df['Certificate'].fillna('')

# Create combined features for similarity
print("\nCreating combined features...")

feature_parts = []

# Add genre (weighted heavily - 3x)
if genre_col and genre_col in df.columns:
    feature_parts.extend([
        df[genre_col].astype(str),
        df[genre_col].astype(str),
        df[genre_col].astype(str)
    ])

# Add overview/plot
if overview_col and overview_col in df.columns:
    feature_parts.append(df[overview_col].astype(str))

# Add director (weighted 2x)
if 'Director' in df.columns:
    feature_parts.extend([
        df['Director'].astype(str),
        df['Director'].astype(str)
    ])

# Add cast
for star_col in ['Star1', 'Star2', 'Star3', 'Star4']:
    if star_col in df.columns:
        feature_parts.append(df[star_col].astype(str))

# Add certificate/rating
if 'Certificate' in df.columns:
    feature_parts.append(df['Certificate'].astype(str))

# Combine all features
if feature_parts:
    df['combined_features'] = feature_parts[0]
    for part in feature_parts[1:]:
        df['combined_features'] = df['combined_features'] + ' ' + part
else:
    print("ERROR: No text features found!")
    exit()

print(f"\nProcessed {len(df)} movies")
print(f"\nSample combined features:")
print(df['combined_features'].iloc[0][:300] + "...")

# Create TF-IDF matrix
print("\nCreating TF-IDF vectors...")
tfidf = TfidfVectorizer(stop_words='english', max_features=5000, max_df=0.8, min_df=1)
tfidf_matrix = tfidf.fit_transform(df['combined_features'])

print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")

# Calculate cosine similarity matrix
print("\nCalculating cosine similarity matrix...")
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

print(f"Similarity matrix shape: {cosine_sim.shape}")

# Function to get movie recommendations
def get_recommendations(movie_title, top_n=10):
    """
    Get top N most similar movies to the query movie
    """
    # Find the index of the movie (case-insensitive search)
    try:
        idx = df[df[title_col].str.lower() == movie_title.lower()].index[0]
        actual_title = df.iloc[idx][title_col]
    except (IndexError, AttributeError):
        # Try partial match
        matches = df[df[title_col].astype(str).str.contains(movie_title, case=False, na=False)]
        if matches.empty:
            print(f"Movie '{movie_title}' not found in dataset")
            return None, None
        else:
            print(f"Found close match: {matches.iloc[0][title_col]}")
            idx = matches.index[0]
            actual_title = matches.iloc[0][title_col]
    
    # Get similarity scores
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:top_n+1]  # Exclude the movie itself
    
    # Get movie indices and scores
    movie_indices = [i[0] for i in sim_scores]
    similarity_scores = [i[1] for i in sim_scores]
    
    # Build results dataframe
    result_cols = [title_col]
    
    # Add available columns
    for col in ['Released_Year', 'Year', 'year']:
        if col in df.columns:
            result_cols.append(col)
            break
    
    if genre_col:
        result_cols.append(genre_col)
    
    for col in ['IMDB_Rating', 'Rating', 'rating']:
        if col in df.columns:
            result_cols.append(col)
            break
    
    if 'Director' in df.columns:
        result_cols.append('Director')
    
    for col in ['Runtime', 'runtime']:
        if col in df.columns:
            result_cols.append(col)
            break
    
    results = df.iloc[movie_indices][result_cols].copy()
    results['similarity_score'] = similarity_scores
    
    return results, actual_title

# Select 3 query movies
print("\n" + "="*50)
print("SELECTING QUERY MOVIES")
print("="*50)

# Find rating column
rating_col = None
for col in ['IMDB_Rating', 'Rating', 'rating']:
    if col in df.columns:
        rating_col = col
        break

# Get top rated movies
if rating_col:
    top_movies = df.nlargest(30, rating_col)
else:
    top_movies = df.head(30)

print("\nTop rated movies in dataset:")
for i, movie in enumerate(top_movies[title_col].head(20), 1):
    print(f"  {i}. {movie}")

# Try to find specific popular movies
query_candidates = [
    "The Shawshank Redemption",
    "The Dark Knight",
    "Inception",
    "The Godfather",
    "Pulp Fiction",
    "The Matrix",
    "Forrest Gump",
    "Fight Club",
    "Interstellar",
    "The Lord of the Rings"
]

query_movies = []
for movie in query_candidates:
    matches = df[df[title_col].astype(str).str.contains(movie, case=False, na=False)]
    if not matches.empty:
        query_movies.append(matches.iloc[0][title_col])
        if len(query_movies) == 3:
            break

# If we don't have 3, pick from top rated
if len(query_movies) < 3:
    remaining = 3 - len(query_movies)
    additional = top_movies[title_col].head(remaining + 5).tolist()
    for movie in additional:
        if movie not in query_movies:
            query_movies.append(movie)
            if len(query_movies) == 3:
                break

print(f"\n{'='*50}")
print("SELECTED QUERY MOVIES:")
print('='*50)
for i, movie in enumerate(query_movies, 1):
    print(f"  {i}. {movie}")
print()

# Get recommendations for each query
all_results = {}

for query_movie in query_movies:
    print(f"\n{'='*70}")
    print(f"QUERY MOVIE: {query_movie}")
    print('='*70)
    
    # Get movie details
    try:
        movie_info = df[df[title_col] == query_movie].iloc[0]
        
        print(f"\nMovie Details:")
        print(f"  Title: {movie_info[title_col]}")
        
        if 'Released_Year' in df.columns:
            print(f"  Year: {movie_info['Released_Year']}")
        
        if genre_col:
            print(f"  Genre: {movie_info[genre_col]}")
        
        if 'IMDB_Rating' in df.columns:
            print(f"  IMDb Rating: {movie_info['IMDB_Rating']}")
        
        if 'Director' in df.columns:
            print(f"  Director: {movie_info['Director']}")
        
        if 'Runtime' in df.columns:
            print(f"  Runtime: {movie_info['Runtime']}")
        
        if overview_col and overview_col in df.columns:
            overview_text = str(movie_info[overview_col])[:200]
            print(f"  Overview: {overview_text}...")
    except:
        print("Could not display all movie details")
    
    # Get recommendations
    recommendations, actual_title = get_recommendations(query_movie, top_n=10)
    
    if recommendations is not None:
        all_results[actual_title] = recommendations
        
        print(f"\n{'─'*70}")
        print(f"TOP 10 SIMILAR MOVIES:")
        print('─'*70)
        
        for idx, (i, row) in enumerate(recommendations.iterrows(), 1):
            print(f"\n{idx}. {row[title_col]}")
            
            for col in recommendations.columns:
                if col not in [title_col, 'similarity_score']:
                    print(f"   {col}: {row[col]}")
            
            print(f"   Similarity Score: {row['similarity_score']:.4f}")

# Summary statistics
print("\n" + "="*70)
print("SUMMARY STATISTICS")
print("="*70)

for query_movie, recs in all_results.items():
    print(f"\n{query_movie}:")
    print(f"  Average similarity score: {recs['similarity_score'].mean():.4f}")
    print(f"  Min similarity: {recs['similarity_score'].min():.4f}")
    print(f"  Max similarity: {recs['similarity_score'].max():.4f}")
    
    # Rating statistics if available
    for col in ['IMDB_Rating', 'Rating', 'rating']:
        if col in recs.columns:
            print(f"  Average {col} of recommendations: {recs[col].mean():.2f}")
            break
    
    # Genre info if available
    if genre_col and genre_col in recs.columns:
        genres = recs[genre_col].str.split(',').explode().str.strip()
        top_genre = genres.mode()[0] if len(genres) > 0 else 'N/A'
        print(f"  Most common genre: {top_genre}")

# Save results to CSV
print("\n" + "="*70)
print("SAVING RESULTS")
print("="*70)

for query_movie, recs in all_results.items():
    # Create safe filename
    safe_name = "".join(c for c in query_movie if c.isalnum() or c in (' ', '-', '_')).strip()
    filename = f"recommendations_{safe_name.replace(' ', '_')}.csv"
    recs.to_csv(filename, index=False)
    print(f" Saved: {filename}")

print("\nGenerated files:")
for query_movie in all_results.keys():
    safe_name = "".join(c for c in query_movie if c.isalnum() or c in (' ', '-', '_')).strip()
    print(f"  - recommendations_{safe_name.replace(' ', '_')}.csv")

