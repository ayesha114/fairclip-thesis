"""Linear and MLP probes that predict the group from the embedding (thesis Section 6.11).
Input: the .npz written by dump_viz.py. Five-fold cross validation on 2,000 FairFace validation images."""
import sys, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

z = np.load(sys.argv[1])
print(f"{'attr':8s}{'probe':8s}{'CLIP':>8s}{'FairCLIP-U':>12s}{'majority':>10s}")
for a in ("gender", "age", "race"):
    X, g = z[a + "_pca50"], z[a + "_group"]; n = len(g); maj = np.bincount(g).max() / n
    lin = [cross_val_score(LogisticRegression(max_iter=2000), x, g, cv=5).mean() for x in (X[:n], X[n:])]
    mlp = lambda: make_pipeline(StandardScaler(), MLPClassifier((256,), max_iter=500, early_stopping=True, random_state=0))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    non = [cross_val_score(mlp(), x, g, cv=cv).mean() for x in (X[:n], X[n:])]
    for name, r in (("linear", lin), ("MLP", non)): print(f"{a:8s}{name:8s}{r[0]:8.3f}{r[1]:12.3f}{maj:10.3f}")
