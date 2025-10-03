import pandas as pd
from surprise import Dataset, Reader, SVD
from surprise.model_selection import cross_validate

# Load sample dataset (MovieLens small)
def load_data():
    # Using built-in surprise dataset for demo
    data = Dataset.load_builtin('ml-100k')
    return data

def train_model():
    data = load_data()
    algo = SVD()
    cross_validate(algo, data, measures=['RMSE', 'MAE'], cv=3, verbose=True)

if __name__ == '__main__':
    train_model()
