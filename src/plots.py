import matplotlib.pyplot as plt
import pandas as pd

def plot_corr_heatmap(corr: pd.DataFrame, title: str = "Correlation Matrix Heatmap"):
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr.values, aspect="auto")

    tickers = corr.columns.tolist()
    ax.set_xticks(range(len(tickers)))
    ax.set_yticks(range(len(tickers)))
    ax.set_xticklabels(tickers, rotation=90)
    ax.set_yticklabels(tickers)
    ax.set_title(title)

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return fig
