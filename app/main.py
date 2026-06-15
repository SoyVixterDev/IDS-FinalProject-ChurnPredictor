from fastapi import FastAPI, HTTPException, Form
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import joblib
import pandas as pd
import requests
from datetime import datetime, timezone
import os

app = FastAPI()

MODEL_PATH = "app/model.pkl"
model = None

if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)

class UserFeatures(BaseModel):
    days_inactive: float
    total_social_connections: float
    repos_per_year: float
    avg_social_per_repo: float
    follower_ratio: float

@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict")
def predict_churn(user: UserFeatures):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
        
    input_data = pd.DataFrame([user.model_dump()])
    
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]
    
    return {
        "churned": bool(prediction),
        "churn_probability": round(float(probability), 4)
    }

def fetch_and_extract_user(username: str):
    token = os.getenv("GITHUB_TOKEN") 
    headers = {"Authorization": f"token {token}"} if token else {}
    
    user_url = f"https://api.github.com/users/{username}"
    resp = requests.get(user_url, headers=headers)
    
    if resp.status_code != 200:
        return None
        
    data = resp.json()
    
    df = pd.DataFrame([{
        "created_at": data.get("created_at"),
        "updated_at": data.get("updated_at"),
        "public_repos": data.get("public_repos", 0),
        "followers": data.get("followers", 0),
        "following": data.get("following", 0)
    }])
    
    df['updated_at'] = pd.to_datetime(df['updated_at'], utc=True)
    df['created_at'] = pd.to_datetime(df['created_at'], utc=True)
    today = datetime.now(timezone.utc)
    
    account_age_days = (today - df['created_at']).dt.days.iloc[0]
    
    features = {
        "days_inactive": (today - df['updated_at']).dt.days.iloc[0],
        "total_social_connections": data.get("followers", 0) + data.get("following", 0),
        "repos_per_year": data.get("public_repos", 0) / ((account_age_days / 365.25) + 0.001),
        "avg_social_per_repo": (data.get("followers", 0) + data.get("following", 0)) / (data.get("public_repos", 0) + 1),
        "follower_ratio": data.get("followers", 0) / (data.get("following", 0) + 1)
    }
    
    return pd.DataFrame([features])

@app.get("/", response_class=HTMLResponse)
def serve_ui():
    return """
    <!DOCTYPE html>
    <html>
        <head>
            <title>GitHub Churn Predictor</title>
            <style>
                body { font-family: monospace; background: #1e1e1e; color: #d4d4d4; padding: 40px; }
                .container { max-width: 500px; margin: 0 auto; background: #252526; padding: 20px; border-radius: 8px; border: 1px solid #333;}
                input[type="text"] { width: 100%; padding: 10px; margin: 10px 0; box-sizing: border-box; background: #3c3c3c; color: white; border: 1px solid #555; }
                button { background: #0e639c; color: white; padding: 10px 20px; border: none; cursor: pointer; width: 100%; font-family: monospace; font-size: 16px;}
                button:hover { background: #1177bb; }
            </style>
        </head>
        <body>
            <div class="container">
                <h2>❯ GitHub Churn Predictor</h2>
                <form action="/predict_ui" method="post">
                    <label for="username">GitHub Username:</label>
                    <input type="text" id="username" name="username" required placeholder="e.g., torvalds">
                    <button type="submit">Analyze Profile</button>
                </form>
            </div>
        </body>
    </html>
    """

@app.post("/predict_ui", response_class=HTMLResponse)
def predict_from_ui(username: str = Form(...)):
    if model is None:
        return "<h3>Error: Model not loaded. Ensure app/model.pkl exists.</h3>"
        
    features_df = fetch_and_extract_user(username)
    
    if features_df is None:
        return f"""
        <div style="font-family: monospace; color: #d16969; background: #1e1e1e; padding: 40px;">
            <h3>Error: Could not fetch user '{username}'. Check rate limits or spelling.</h3>
            <a href="/" style="color: #4ec9b0;">[ Return ]</a>
        </div>
        """
        
    prediction = model.predict(features_df)[0]
    probability = model.predict_proba(features_df)[0][1] * 100
    
    status_class = "churned" if prediction else "active"
    status_text = "LIKELY TO CHURN (Inactive)" if prediction else "ACTIVE (Retained)"
    
    return f"""
    <!DOCTYPE html>
    <html>
        <head>
            <title>Result: {username}</title>
            <style>
                body {{ font-family: monospace; background: #1e1e1e; color: #d4d4d4; padding: 40px; }}
                .container {{ max-width: 500px; margin: 0 auto; background: #252526; padding: 20px; border-radius: 8px; border: 1px solid #333;}}
                .result {{ margin-top: 20px; padding: 15px; background: #1e1e1e; border-left: 4px solid #0e639c; }}
                .churned {{ border-left-color: #d16969; color: #d16969; }}
                .active {{ border-left-color: #4ec9b0; color: #4ec9b0; }}
                .stats {{ color: #9cdcfe; margin-top: 15px; font-size: 0.9em; }}
                a {{ color: #4ec9b0; text-decoration: none; }}
                a:hover {{ text-decoration: underline; }}
            </style>
        </head>
        <body>
            <div class="container">
                <h2>❯ Profile Analysis: {username}</h2>
                <div class="result {status_class}">
                    <h3>Status: {status_text}</h3>
                    <p>Churn Probability: <strong>{probability:.1f}%</strong></p>
                </div>
                <div class="stats">
                    <h4>Extracted Features:</h4>
                    <ul>
                        <li>Days Inactive: {int(features_df['days_inactive'].iloc[0])}</li>
                        <li>Total Social Connections: {int(features_df['total_social_connections'].iloc[0])}</li>
                        <li>Repos per Year: {features_df['repos_per_year'].iloc[0]:.2f}</li>
                        <li>Avg Social per Repo: {features_df['avg_social_per_repo'].iloc[0]:.2f}</li>
                        <li>Follower Ratio: {features_df['follower_ratio'].iloc[0]:.2f}</li>
                    </ul>
                </div>
                <br>
                <a href="/">❮ Analyze Another Profile</a>
            </div>
        </body>
    </html>
    """
