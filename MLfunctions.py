import time
import numpy as np  
import matplotlib.pyplot as plt
from sklearn.ensemble import BaggingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score, recall_score
import plots
from sklearn.model_selection import cross_val_score, KFold
import tracemalloc

# (per fare analisi parametrica bisogna mettere come return 'accuracy_train' nella funzione che fa il train del modello) #
def parametric_analysis(X_train, X_test, y_train, y_test, n_estimators_range, classifier_type):
    training_times = []
    accuracies = []
    accuracies_train=[]

    for n_estimators in n_estimators_range:
        if classifier_type == 'bagging':
            classifier = BaggingClassifier(n_estimators=n_estimators)
        elif classifier_type == 'knn':
            classifier = KNeighborsClassifier(n_neighbors=n_estimators)
        elif classifier_type == 'decision_tree':
            classifier = DecisionTreeClassifier(max_depth=n_estimators)
        else:
            raise ValueError("Invalid classifier type")

        accuracy, accuracy_train, f1, recall, training_time, memory = train_and_evaluate_classifier(classifier, X_train, y_train, X_test, y_test)
        accuracies.append(accuracy)
        accuracies_train.append(accuracy_train)
        training_times.append(training_time)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(n_estimators_range, accuracies, marker='o', label='Test Accuracy')
    plt.plot(n_estimators_range, accuracies_train, marker='o', label='Train Accuracy')
    plt.title(f'Accuracy vs. N° Estimators({classifier_type})')
    plt.xlabel('N° Estimators')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(n_estimators_range, training_times, marker='o', color='r')
    plt.title(f'Training Time vs. N° Estimators ({classifier_type})')
    plt.xlabel('N° Estimators')
    plt.ylabel('Computational Time (seconds)')

    plt.tight_layout()
    plt.show()




def pca_transform(X_train, X_test, n_components_pca=5, pca_option='no'):
    if pca_option == 'yes':
        # Esegue PCA
        pca = PCA(n_components=n_components_pca)
        pca.fit(X_train)
        X_train_pca = pca.transform(X_train)
        X_test_pca = pca.transform(X_test)
        
        # Varianza oer vedere dove tagliare il numero di features
        explained_variance_ratio_cumulative = np.cumsum(pca.explained_variance_ratio_)
        plots.plot_variance_cumulative(explained_variance_ratio_cumulative)
        
        return X_train_pca, X_test_pca
    
    else:
        # Nessuna trasformazione
        return X_train, X_test
    


def train_and_evaluate_classifier(classifier, X_train, y_train, X_test, y_test, save_model=False, model_name='model'):
    tracemalloc.start()
    start_time_training = time.time()

    classifier.fit(X_train, y_train)
    y_pred = classifier.predict(X_test)

    accuracy = classifier.score(X_test, y_test)
    accuracy_train = classifier.score(X_train, y_train)
    f1 = f1_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')

    end_time_training = time.time()
    computational_time = end_time_training - start_time_training
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    current_memory = current / 1024 / 1024 
    peak_memory = peak / 1024 / 1024 
    memory = [current_memory, peak_memory]

    if save_model:
        classifier.save(f"MLmodels/model_{model_name}.h5")

    return accuracy, f1, recall, computational_time, memory


def evaluate_overfitting(classifier, X_train, y_train, n_splits=4):
    kf = KFold(n_splits=n_splits, shuffle=True)
    scores = cross_val_score(classifier, X_train, y_train, cv=kf, scoring='accuracy')

    media_score = scores.mean()
    std_dev = scores.std()

    print("Punteggi Cross-Validation (Accuratezza):", scores)
    print("Media dell'accuratezza:", media_score)
    print("Deviazione Standard dell'accuratezza:", std_dev)

    return media_score, std_dev, scores




    # ---- FUNCTIONS ---- #
def save_results_to_file(accuracy, f1, recall, comp_time, memory, name, dataset):

    results = f"""
    {name} {dataset}
    Accuracy: {accuracy}
    F1 Score: {f1}
    Recall: {recall}
    Computation Time: {comp_time} seconds
    Current memory usage : {memory[0]:.2f} MB
    Peak memory usage: {memory[1]:.2f} MB
    """

    with open('results.txt', 'a') as file:
        file.write(results)

    print(f"Risultati salvati con successo in {'results.txt'}")