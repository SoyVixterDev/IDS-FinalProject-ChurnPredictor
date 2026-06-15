import argparse
import requests
import pandas as pd
import time
from datetime import datetime, timezone
import os

def fetch_github_users(token, target_count=250):
    headers = {"Authorization": f"token {token}"}
    base_url = "https://api.github.com/users"
    detailed_users = []
    last_user_id = 4230
    
    while len(detailed_users) < target_count:
        try:
            print(f"GET {base_url}?since={last_user_id}&per_page=50")
            users_response = requests.get(base_url, params={"since": last_user_id, "per_page": 50}, headers=headers)
            users_response.raise_for_status()
            user_list = users_response.json()
            
            if not user_list:
                break
                
            for user in user_list:
                if len(detailed_users) >= target_count:
                    break
                    
                username = user['login']
                last_user_id = user['id']
                detail_url = f"https://api.github.com/users/{username}"
                
                try:
                    print(f"GET {detail_url}")
                    detail_response = requests.get(detail_url, headers=headers)
                    if detail_response.status_code == 200:
                        data = detail_response.json()
                        detailed_users.append({
                            "username": data.get("login"),
                            "created_at": data.get("created_at"),
                            "updated_at": data.get("updated_at"),
                            "public_repos": data.get("public_repos", 0),
                            "followers": data.get("followers", 0),
                            "following": data.get("following", 0),
                            "type": data.get("type")
                        })
                    time.sleep(0.25) 
                except Exception:
                    continue
                    
        except requests.exceptions.RequestException:
            time.sleep(60)
            
    return pd.DataFrame(detailed_users)

def apply_churn_label(df, threshold_days=180):
    df = df.dropna(subset=['updated_at', 'created_at']).copy()
    
    df['updated_at'] = pd.to_datetime(df['updated_at'])
    df['created_at'] = pd.to_datetime(df['created_at'])
    
    today = datetime.now(timezone.utc)
    df['days_inactive'] = (today - df['updated_at']).dt.days
    df['churned'] = (df['days_inactive'] > threshold_days).astype(int)
    
    return df

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("token", help="GitHub Personal Access Token")
    args = parser.parse_args()

    df_raw = fetch_github_users(token=args.token, target_count=200)
    df_labeled = apply_churn_label(df_raw, threshold_days=180)
    
    os.makedirs("data/raw", exist_ok=True)
    df_labeled.to_csv("data/raw/github_users_raw.csv", index=False)
