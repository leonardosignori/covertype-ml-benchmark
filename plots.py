import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.ticker as ticker

classes_colors = sns.color_palette('pastel')[0:7]

def classes_distribution(classes):
    plt.pie(classes["count"], colors=sns.color_palette('pastel')[0:7], labels=classes["index"], autopct='%1.1f%%')
    plt.show()

def scatter_with_labels_3d(p_data, y_train):
    colors = [classes_colors[i-1] for i in y_train]
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(p_data[:, 0], p_data[:, 1], p_data[:, 2], c=colors)
    ax.set_xlabel('Principal Component 1')
    ax.set_ylabel('Principal Component 2')
    ax.set_zlabel('Principal Component 3')
    unique_labels = np.unique(y_train)
    print(unique_labels)
    for label, color in zip(unique_labels, classes_colors):
        ax.scatter([], [], [], c=color, label=f'Class {label}')
    ax.legend()
    plt.show()

def scatter_with_labels_2d(p_data, y_train):
    colors = [classes_colors[i-1] for i in y_train]
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111)
    scatter = ax.scatter(p_data[:, 0], p_data[:, 1], c=colors)
    
    ax.set_xlabel('Principal Component 1')
    ax.set_ylabel('Principal Component 2')
    
    unique_labels = np.unique(y_train)
    for label, color in zip(unique_labels, classes_colors):
        ax.scatter([], [], c=color, label=f'Class {label}')
    
    ax.legend()
    plt.show()

def plot_variance_cumulative(explained_variance_ratio_cumulative):
    fig = plt.figure(figsize=(8, 6))
    axs = fig.add_subplot(111)   
    axs.plot(explained_variance_ratio_cumulative, marker='o', linestyle='-')
    axs.set_xlabel('n° of principal components')
    axs.set_ylabel('Cumulative explained variance')
    axs.grid(True)
    plt.show()


def plot_history(history):
    plt.plot(history.history['accuracy'], label='accuracy')
    plt.plot(history.history['loss'], label = 'loss')
    plt.xlabel('epoch')
    plt.ylabel('value')
    plt.legend(['accuracy', 'loss'])
    plt.show()

def confusion_matrix(matrix):
    sns.heatmap(matrix, annot=True, fmt='d', cmap='Blues')
    plt.show()


def bar_classifiers_benckmarks(classifiers, metric_value_1, metric_value_2, metric_name, is_time=False):
    x = range(len(classifiers))
    width = 0.35  # Larghezza delle barre
    fig, ax = plt.subplots()
    bar1 = ax.bar(x, metric_value_1, width, label='Balanced')
    bar2 = ax.bar([i + width for i in x], metric_value_2, width, label='Original')
    ax.set_ylabel('Scores')
    if is_time:
        ax.set_ylabel('Time (seconds)')
    ax.set_title(f'{metric_name}')
    ax.set_xticks([i + width/2 for i in x])
    ax.set_xticklabels(classifiers)
    ax.legend()

    plt.show()

def plot_histograms_feautures(data):  
    num_features = 10
    fig, axes = plt.subplots(2, 5, figsize=(20, 10))
    axes = axes.flatten()
    
    #plot per le prime 10 
    for i in range(num_features):
        ax = axes[i]
        ax.hist(data[:, i], bins=30, color='blue', alpha=0.7)
        ax.set_title(f'Feature {i+1}')
        ax.yaxis.set_major_formatter(ticker.ScalarFormatter(useMathText=True))
        ax.ticklabel_format(axis='y', style='sci', scilimits=(0,0))
    
    #plot 10 random da 11 a 54 
    # selected_features = np.random.choice(np.arange(11, 54), num_features, replace=False)
    # for i, feature_idx in enumerate(selected_features):
    #     ax = axes[i]
    #     ax.hist(data[:, feature_idx], bins=30, color='blue', alpha=0.7)
    #     ax.set_title(f'Feature {feature_idx+1}')
    #     ax.yaxis.set_major_formatter(ticker.ScalarFormatter(useMathText=True))
    #     ax.ticklabel_format(axis='y', style='sci', scilimits=(0,0))

    plt.tight_layout()
    plt.show()

