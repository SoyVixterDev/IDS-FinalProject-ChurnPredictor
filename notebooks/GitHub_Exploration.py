# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3.11 (Local)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # GitHub API Exploration & Churn Definition

# %%
import requests
import pandas as pd
import time
from datetime import datetime, timezone

# %% [markdown]
# ## Fetching User Data

# %%
def fetch_github_users(num_users=10):
    base_url = "https://api.github.com/users"
    
    try:
        users_response = requests.get(base_url, params={"per_page": num_users})
        users_response.raise_for_status()
        user_list = users_response.json()
    except requests.exceptions.RequestException:
        return pd.DataFrame()

    detailed_users = []
    
    for user in user_list:
        username = user['login']
        detail_url = f"https://api.github.com/users/{username}"
        
        try:
            detail_response = requests.get(detail_url)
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
            time.sleep(1.5) 
        except Exception:
            continue
            
    return pd.DataFrame(detailed_users)

# %%
df_users = fetch_github_users(num_users=5)
df_users.head()

# %% [markdown]
# ## Defining the Churn Label

# %%
df_users['updated_at'] = pd.to_datetime(df_users['updated_at'])
df_users['created_at'] = pd.to_datetime(df_users['created_at'])

today = datetime.now(timezone.utc)
df_users['days_inactive'] = (today - df_users['updated_at']).dt.days

CHURN_THRESHOLD_DAYS = 180
df_users['churned'] = df_users['days_inactive'] > CHURN_THRESHOLD_DAYS

df_users[['username', 'updated_at', 'days_inactive', 'churned']]
