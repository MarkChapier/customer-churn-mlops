"""Analyse exploratoire du dataset Telco Customer Churn."""
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

from preprocessing import NUM_COLS, load_data

FIG_DIR = Path(__file__).parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

df = load_data()

# 1. Répartition de la cible
sns.countplot(data=df, x="Churn")
plt.title("Répartition de Churn (0 = reste, 1 = part)")
plt.savefig(FIG_DIR / "churn_repartition.png", bbox_inches="tight")
plt.close()

# 2. Variables numériques selon Churn
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, NUM_COLS):
    sns.histplot(data=df, x=col, hue="Churn", ax=ax)
    ax.set_title(col)
fig.tight_layout()
fig.savefig(FIG_DIR / "numeriques.png")
plt.close(fig)

# 3. Taux de départ selon quelques variables catégorielles
cols = ["Contract", "InternetService", "PaymentMethod"]
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, col in zip(axes, cols):
    taux = df.groupby(col)["Churn"].mean()
    taux.plot.bar(ax=ax)
    ax.set_title(f"Taux de churn selon {col}")
    print("\n", taux.round(3))
fig.tight_layout()
fig.savefig(FIG_DIR / "categorielles.png")
plt.close(fig)

# 4. Corrélations entre variables numériques et cible
sns.heatmap(df[NUM_COLS + ["Churn"]].corr(), annot=True, cmap="coolwarm")
plt.title("Corrélations")
plt.savefig(FIG_DIR / "correlations.png", bbox_inches="tight")
plt.close()

print("\nGraphiques enregistrés dans", FIG_DIR)
