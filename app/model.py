import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

SELECTED_FEATURES = [
    'days_inactive', 
    'total_social_connections', 
    'repos_per_year', 
    'avg_social_per_repo', 
    'follower_ratio'
]

def train_and_save_model():
    df = pd.read_csv("data/raw/github_features.csv")
    X = df[SELECTED_FEATURES]
    y = df['churned']
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    joblib.dump(model, "app/model.pkl")

if __name__ == "__main__":
    train_and_save_model()
