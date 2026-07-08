import os
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

def setup_logging(level=logging.INFO):
    """
    Sets up a clean console logging format.
    """
    logging.basicConfig(
        level=level,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

def ensure_output_dir(dir_name="outputs"):
    """
    Ensures that the output directory exists.
    """
    if not os.path.exists(dir_name):
        os.makedirs(dir_name)
        logger.info(f"Created output directory: {dir_name}")
    return dir_name

def plot_histograms(df: pd.DataFrame, filename: str = "feature_distributions.png"):
    """
    Plots and saves histograms for all features in the dataframe.
    """
    logger.info(f"Saving feature histograms to {filename}")
    dir_name = ensure_output_dir()
    
    # Exclude non-numeric columns if any
    cols = df.select_dtypes(include=[np.number]).columns
    n_cols = len(cols)
    
    # Determine grid dimensions
    rows = (n_cols + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(16, 4 * rows))
    axes = axes.flatten()
    
    for i, col in enumerate(cols):
        axes[i].hist(df[col].dropna().values, bins=20, color='skyblue', edgecolor='black')
        axes[i].set_title(col)
        axes[i].grid(axis='y', alpha=0.75)
        
    # Hide unused subplots
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
        
    plt.tight_layout()
    plt.savefig(os.path.join(dir_name, filename))
    plt.close()

def plot_correlation_matrix(df: pd.DataFrame, filename: str = "correlation_matrix.png"):
    """
    Plots and saves a correlation matrix heatmap.
    """
    logger.info(f"Saving correlation matrix to {filename}")
    dir_name = ensure_output_dir()
    
    # Get only numerical columns
    df_num = df.select_dtypes(include=[np.number])
    correlations = df_num.corr()
    
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111)
    cax = ax.matshow(correlations, vmin=-1, vmax=1, cmap=plt.cm.rainbow)
    fig.colorbar(cax)
    
    ticks = np.arange(0, len(correlations.columns), 1)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(correlations.columns, rotation=90)
    ax.set_yticklabels(correlations.columns)
    
    plt.tight_layout()
    plt.savefig(os.path.join(dir_name, filename))
    plt.close()

def plot_boxplot(series: pd.Series, title: str, filename: str):
    """
    Plots and saves a boxplot for outlier detection.
    """
    logger.info(f"Saving boxplot for {title} to {filename}")
    dir_name = ensure_output_dir()
    
    plt.figure(figsize=(6, 8))
    plt.boxplot(series.dropna().values)
    plt.title(title)
    plt.ylabel("Value")
    
    plt.tight_layout()
    plt.savefig(os.path.join(dir_name, filename))
    plt.close()

def plot_single_distribution(series: pd.Series, title: str, filename: str):
    """
    Plots and saves a histogram for a single series.
    """
    logger.info(f"Saving distribution for {title} to {filename}")
    dir_name = ensure_output_dir()
    
    plt.figure(figsize=(7, 5))
    plt.hist(series.values, bins=20, color='skyblue', edgecolor='black')
    plt.title(title)
    plt.xlabel("Value")
    plt.ylabel("Frequency")
    
    plt.tight_layout()
    plt.savefig(os.path.join(dir_name, filename))
    plt.close()

def print_results_table(results: dict):
    """
    Prints a formatted ASCII table comparing model performance metrics.
    """
    header = f"{'Model':<25} | {'Train Acc %':<12} | {'Val Acc %':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}"
    separator = "-" * len(header)
    print("\n" + separator)
    print(header)
    print(separator)
    for name, metrics in results.items():
        print(
            f"{name:<25} | "
            f"{metrics['train_acc'] * 100:>11.2f}% | "
            f"{metrics['val_acc'] * 100:>9.2f}% | "
            f"{metrics['precision']:>10.4f} | "
            f"{metrics['recall']:>10.4f} | "
            f"{metrics['f1_score']:>10.4f}"
        )
    print(separator + "\n")
