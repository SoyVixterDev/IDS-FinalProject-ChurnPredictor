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
# # Feature Selection Comparison

# %%
import pandas as pd
import numpy as np
from sklearn.feature_selection import VarianceThreshold, RFE
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# %% [markdown]
# ## 1. Load Data

# %%
df = pd.read_csv("../data/raw/github_features.csv")
X = df.drop(columns=['churned'])
y = df['churned']
feature_names = X.columns

# %% [markdown]
# ## 2. Filter Methods

# %%
# Variance Threshold
var_selector = VarianceThreshold(threshold=0.01)
var_selector.fit(X)
var_support = var_selector.get_support()

# Correlation (Identifying highly correlated features > 0.9)
corr_matrix = X.corr().abs()
upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
high_corr = [column for column in upper_tri.columns if any(upper_tri[column] > 0.9)]
corr_support = [col not in high_corr for col in feature_names]

# %% [markdown]
# ## 3. Wrapper Method (RFE)

# %%
rfe_selector = RFE(estimator=LogisticRegression(max_iter=1000), n_features_to_select=5, step=1)
rfe_selector.fit(X, y)
rfe_support = rfe_selector.support_
rfe_ranking = rfe_selector.ranking_

# %% [markdown]
# ## 4. Decision Tree Importance

# %%
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X, y)
dt_importances = dt.feature_importances_
dt_support = dt_importances > np.median(dt_importances)

# %% [markdown]
# ## 5. Random Forest Importance

# %%
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X, y)
rf_importances = rf.feature_importances_
rf_support = rf_importances > np.median(rf_importances)

# %% [markdown]
# ## 6. Final Comparison Table

# %%
comparison_df = pd.DataFrame({
    'Feature': feature_names,
    'Passes_Variance': var_support,
    'Passes_Correlation': corr_support,
    'RFE_Selected': rfe_support,
    'RFE_Rank': rfe_ranking,
    'DT_Importance': dt_importances,
    'RF_Importance': rf_importances
})

comparison_df = comparison_df.sort_values(by='RF_Importance', ascending=False).reset_index(drop=True)
comparison_df
