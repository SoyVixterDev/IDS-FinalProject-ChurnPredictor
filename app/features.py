import pandas as pd
from datetime import datetime, timezone
import numpy as np

def generate_features(df_raw):
    df = df_raw.copy()
    
    df['updated_at'] = pd.to_datetime(df['updated_at'], utc=True)
    df['created_at'] = pd.to_datetime(df['created_at'], utc=True)
    today = datetime.now(timezone.utc)
    
    df['account_age_days'] = (today - df['created_at']).dt.days
    df['days_inactive'] = (today - df['updated_at']).dt.days
    
    df['follower_ratio'] = df['followers'] / (df['following'] + 1)
    df['repos_per_year'] = df['public_repos'] / ((df['account_age_days'] / 365.25) + 0.001)
    df['avg_social_per_repo'] = (df['followers'] + df['following']) / (df['public_repos'] + 1)
    
    df['total_social_connections'] = df['followers'] + df['following']
    
    df['has_no_repos'] = (df['public_repos'] == 0).astype(int)
    df['is_org'] = (df['type'] == 'Organization').astype(int)
    
    feature_cols = [
        'account_age_days', 'days_inactive', 'follower_ratio', 
        'repos_per_year', 'avg_social_per_repo', 'total_social_connections', 
        'has_no_repos', 'is_org'
    ]
    
    X = df[feature_cols].replace([np.inf, -np.inf], 0).fillna(0)
    y = df['churned'] if 'churned' in df.columns else None
    
    return X, y

if __name__ == "__main__":
    df_raw = pd.read_csv("data/raw/github_users_raw.csv")
    X, y = generate_features(df_raw)
    
    dataset = X.copy()
    if y is not None:
        dataset['churned'] = y
    dataset.to_csv("data/raw/github_features.csv", index=False)
