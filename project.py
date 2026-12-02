"""Spotify genre classification - trimmed version. Run: python project.py
Creates data/, figs/, results.txt. Takes about 2-4 minutes."""
import urllib.request, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.inspection import permutation_importance
warnings.filterwarnings("ignore")
SEED = 42
Path("data").mkdir(exist_ok=True); Path("figs").mkdir(exist_ok=True)
CSV = Path("data/spotify_songs.csv")
if not CSV.exists():
    urllib.request.urlretrieve("https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-01-21/spotify_songs.csv", CSV)
out = open("results.txt", "w")
def log(*a):
    print(*a); print(*a, file=out); out.flush()

# 1. Load + clean
raw = pd.read_csv(CSV)
log("raw shape:", raw.shape); log("missing values:\n", raw.isna().sum()[raw.isna().sum() > 0])
log("duplicate track_id rows:", raw.track_id.duplicated().sum())
log("tracks in >1 genre:", (raw.groupby("track_id").playlist_genre.nunique() > 1).sum())
df = raw.dropna(subset=["track_name"]).drop_duplicates("track_id").reset_index(drop=True)
log("clean shape:", df.shape)
FEATS = ["danceability","energy","key","loudness","mode","speechiness","acousticness","instrumentalness","liveness","valence","tempo","duration_ms"]
GEN = sorted(df.playlist_genre.unique())
log("class counts:\n", df.playlist_genre.value_counts())
log("skew:\n", df[FEATS].skew().round(2))

# 2. EDA figures
df.playlist_genre.value_counts().plot.bar(color="#257de0"); plt.title("Tracks per genre"); plt.ylabel("tracks"); plt.tight_layout(); plt.savefig("figs/class_counts.png", dpi=150); plt.close()
fig, axs = plt.subplots(2, 3, figsize=(10, 6))
for a, f in zip(axs.ravel(), ["energy","danceability","acousticness","speechiness","valence","tempo"]):
    a.boxplot([df.loc[df.playlist_genre == g, f] for g in GEN], showfliers=False); a.set_xticks(range(1, len(GEN) + 1)); a.set_xticklabels(GEN); a.set_title(f)
plt.tight_layout(); plt.savefig("figs/boxplots.png", dpi=150); plt.close()
c = df[FEATS + ["track_popularity"]].corr()
plt.figure(figsize=(7, 6)); plt.imshow(c, cmap="coolwarm", vmin=-1, vmax=1); plt.colorbar()
plt.xticks(range(len(c)), c.columns, rotation=60, ha="right"); plt.yticks(range(len(c)), c.columns); plt.title("Correlation"); plt.tight_layout(); plt.savefig("figs/correlation.png", dpi=150); plt.close()
z = (df[FEATS] - df[FEATS].mean()) / df[FEATS].std()
prof = z.groupby(df.playlist_genre).mean()
plt.figure(figsize=(8, 3.5)); plt.imshow(prof, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto"); plt.colorbar()
plt.xticks(range(len(FEATS)), FEATS, rotation=45, ha="right"); plt.yticks(range(len(GEN)), GEN); plt.title("Mean z-score by genre"); plt.tight_layout(); plt.savefig("figs/genre_profile.png", dpi=150); plt.close()

# 3. Split
X, y = df[FEATS], df.playlist_genre
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
log("train/test:", len(Xtr), len(Xte))

# 4. Models (scaling only where needed)
models = {
 "Majority baseline": DummyClassifier(strategy="most_frequent"),
 "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
 "Random Forest": RandomForestClassifier(300, max_depth=20, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=SEED),
 "Gradient Boosting": HistGradientBoostingClassifier(random_state=SEED),
}
rows = []
for n, m in models.items():
    cv = cross_val_score(m, Xtr, ytr, cv=5, scoring="accuracy", n_jobs=-1)
    m.fit(Xtr, ytr); p = m.predict(Xte)
    rows.append((n, cv.mean(), cv.std(), accuracy_score(yte, p), f1_score(yte, p, average="macro")))
res = pd.DataFrame(rows, columns=["model", "cv_acc", "cv_std", "test_acc", "test_macro_f1"]).round(3)
log("\nRESULTS\n", res.to_string(index=False))

# 5. Light tuning of gradient boosting
rs = RandomizedSearchCV(HistGradientBoostingClassifier(random_state=SEED),
    {"learning_rate": [.03, .05, .1], "max_iter": [200, 400], "max_leaf_nodes": [15, 31, 63], "min_samples_leaf": [20, 40, 80], "l2_regularization": [0, 1, 5]},
    n_iter=8, cv=3, scoring="accuracy", random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
best = rs.best_estimator_; bp = best.predict(Xte)
log("\nTuned GB best params:", rs.best_params_); log("Tuned GB test acc/macroF1:", round(accuracy_score(yte, bp), 3), round(f1_score(yte, bp, average="macro"), 3))
rf = models["Random Forest"]; rp = rf.predict(Xte)

# 6. Error analysis on the better of the two tree models
final, fp, fname = (best, bp, "Tuned Gradient Boosting") if accuracy_score(yte, bp) >= accuracy_score(yte, rp) else (rf, rp, "Random Forest")
log("\nFinal model:", fname); log(classification_report(yte, fp))
cm = confusion_matrix(yte, fp, labels=GEN); cmn = cm / cm.sum(1, keepdims=True)
plt.figure(figsize=(5, 4.3)); plt.imshow(cmn, cmap="Blues", vmin=0, vmax=.8)
for i in range(len(GEN)):
    for j in range(len(GEN)): plt.text(j, i, f"{cmn[i,j]:.2f}", ha="center", va="center", fontsize=8)
plt.xticks(range(len(GEN)), GEN); plt.yticks(range(len(GEN)), GEN); plt.xlabel("predicted"); plt.ylabel("true"); plt.title(f"Confusion matrix - {fname}"); plt.tight_layout(); plt.savefig("figs/confusion.png", dpi=150); plt.close()
top = sorted([(GEN[i], GEN[j], round(cmn[i, j], 3)) for i in range(len(GEN)) for j in range(len(GEN)) if i != j], key=lambda t: -t[2])[:5]
log("Top confusions (true, predicted, rate):", top)
pi = permutation_importance(final, Xte, yte, n_repeats=5, random_state=SEED, n_jobs=-1)
imp = pd.Series(pi.importances_mean, index=FEATS).sort_values()
log("\nPermutation importance:\n", imp.round(4).to_string())
imp.plot.barh(color="#257de0"); plt.title("Permutation importance"); plt.tight_layout(); plt.savefig("figs/importance.png", dpi=150); plt.close()

# 7. Robustness: split by artist so no artist is in both train and test
gi, gt = next(GroupShuffleSplit(1, test_size=.2, random_state=SEED).split(X, y, groups=df.track_artist.fillna("?")))
g = HistGradientBoostingClassifier(random_state=SEED, **rs.best_params_).fit(X.iloc[gi], y.iloc[gi])
log("\nArtist-grouped split accuracy:", round(accuracy_score(y.iloc[gt], g.predict(X.iloc[gt])), 3))
log("DONE - see results.txt and figs/")
