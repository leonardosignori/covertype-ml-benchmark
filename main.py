import numpy as np
import pandas as pd
from sklearn.datasets import fetch_covtype
import NNfunctions, plots, MLfunctions
from collections import Counter
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix


# ------------------ DATASET LOADING ------------------------------------------------------------------------------------------------------------- #
covtype_data, covtype_target = fetch_covtype(return_X_y=True)

#take just 1% of the data randomly every time
sampleNumber = len(covtype_data)
shuffle_indicies = np.arange(sampleNumber)
np.random.shuffle(shuffle_indicies)
covtype_data = covtype_data[shuffle_indicies[:int(sampleNumber*0.01)]]
covtype_target = covtype_target[shuffle_indicies[:int(sampleNumber*0.01)]]

import tensorflow as tf
model = tf.keras.models.load_model('NNmodels/autoencoder.h5')
model.summary()

#plots.plot_histograms_feautures(covtype_data)



# ------------------ DATASET PRE-PROCESSING ------------------------------------------------------------------------------------------------------------- #
from sklearn.model_selection import train_test_split

    # --- PRE-PROCESSING sul dataset ---#
#divide the dataset in training and test set
X_train, X_test, y_train, y_test = train_test_split(covtype_data, covtype_target, test_size=0.2)


# Distribuzione delle classi nel training set
classes = pd.Series(y_train).value_counts()
classes_dict = {
    "index": classes.index,  #contiene l'indice dalla classe nel dataset
    "count": classes.values  #contiene il numero di occorrenze di ciascuna classe
}
plots.classes_distribution(classes_dict)


    # --- Rescaling --- #
X_train_rescaled, X_test_rescaled = NNfunctions.normalize_features(X_train, X_test)

    # -- Bilanciamento del training set usando SMOTE -- #
smote = SMOTE(sampling_strategy='auto')
X_train_balanced, y_train_balanced = smote.fit_resample(X_train_rescaled, y_train)


# Distribuzione delle classi nel training set bilanciato
classes = pd.Series(y_train_balanced).value_counts()
classes_dict = {
    "index": classes.index,  #contiene l'indice dalla classe nel dataset
    "count": classes.values  #contiene il numero di occorrenze di ciascuna classe
}
plots.classes_distribution(classes_dict)

    # --- PCA and LDA --- # (mettere 'yes' o 'no' per attivare o disattivare)
# X_train_balanced, X_test_rescaled = MLfunctions.pca_transform(X_train_balanced, X_test_rescaled, n_components_pca=32, pca_option='no')
# X_train, X_test = MLfunctions.pca_transform(X_train, X_test, n_components_pca=5, pca_option='no')

#     # --- Plotting the dataset first 3 components (suggested only on 1% for seek of visualization) --- #
# plots.scatter_with_labels_3d(X_train, y_train)
# plots.scatter_with_labels_3d(X_train_balanced, y_train_balanced)





# # ------------------ SUPERVISED ML ------------------------------------------------------------------------------------------------------------- #


#     # ---- Bagging Classifier ---- #
# from sklearn.ensemble import BaggingClassifier
#     # (parametric analysis) #
# #MLfunctions.parametric_analysis(X_train, X_test, y_train, y_test, [10, 20, 30, 40, 50, 60], 'bagging')

#     # (Original dataset) #
# bagging_classifier = BaggingClassifier(n_estimators=30)
# accuracy_bagging_raw ,f1_bagging_raw, recall_bagging_raw, bagging_compTime_raw, memory_bagging_raw= MLfunctions.train_and_evaluate_classifier(bagging_classifier, X_train, y_train, X_test, y_test, save_model=True, model_name='Bagging_raw')
# MLfunctions.save_results_to_file(accuracy_bagging_raw, f1_bagging_raw, recall_bagging_raw, bagging_compTime_raw, memory_bagging_raw, "Bagging", "Raw")
#     # (plot confusion matrix) #
# plots.confusion_matrix(confusion_matrix(y_test, bagging_classifier.predict(X_test)))

#     # (Preprocessed dataset) #
# accuracy_bagging,f1_bagging, recall_bagging, bagging_compTime, memory_bagging = MLfunctions.train_and_evaluate_classifier(bagging_classifier, X_train_balanced, y_train_balanced, X_test_rescaled, y_test, save_model=True, model_name='Bagging_balanced')
# MLfunctions.save_results_to_file(accuracy_bagging, f1_bagging, recall_bagging, bagging_compTime, memory_bagging, "Bagging", "Balanced")
# plots.confusion_matrix(confusion_matrix(y_test, bagging_classifier.predict(X_test_rescaled)))

# #     # ---- Decision Tree Classifier ---- #
# from sklearn.tree import DecisionTreeClassifier
# #MLfunctions.parametric_analysis(X_train, X_test, y_train, y_test, [10, 15, 20, 25, 30, 35, 40], 'decision_tree')

#     # (Original dataset) #
# Tree_classifier = DecisionTreeClassifier(max_depth=35)
# accuracy_tree_raw, f1_tree_raw, recall_tree_raw, tree_compTime_raw, memory_tree_raw = MLfunctions.train_and_evaluate_classifier(Tree_classifier, X_train, y_train, X_test, y_test, save_model=True, model_name='Decision_Tree_raw')
# MLfunctions.save_results_to_file(accuracy_tree_raw, f1_tree_raw, recall_tree_raw, tree_compTime_raw, memory_tree_raw, "Decision Tree", "Raw")
# plots.confusion_matrix(confusion_matrix(y_test, Tree_classifier.predict(X_test)))

#     # (Preprocessed dataset) #
# accuracy_tree, f1_tree, recall_tree ,tree_compTime, memory_tree = MLfunctions.train_and_evaluate_classifier(Tree_classifier, X_train_balanced, y_train_balanced, X_test_rescaled, y_test, save_model=True, model_name='Decision_Tree_balanced')
# MLfunctions.save_results_to_file(accuracy_tree, f1_tree, recall_tree, tree_compTime, memory_tree, "Decision Tree", "Balanced")
# plots.confusion_matrix(confusion_matrix(y_test, Tree_classifier.predict(X_test_rescaled)))


#      # ---- KNN Classifier ---- #
# from sklearn.neighbors import KNeighborsClassifier
# #MLfunctions.parametric_analysis(X_train_balanced, X_test_rescaled, y_train_balanced, y_test, [1, 3, 5], 'knn')

#     # (Original dataset) #
# knn_classifier = KNeighborsClassifier(n_neighbors=3)
# accuracy_KNN_raw, f1_KNN_raw, recall_KNN_raw, knn_compTime_raw, memory_KNN_raw = MLfunctions.train_and_evaluate_classifier(knn_classifier, X_train, y_train, X_test, y_test, save_model=True, model_name='KNN_raw')
# MLfunctions.save_results_to_file(accuracy_KNN_raw, f1_KNN_raw, recall_KNN_raw, knn_compTime_raw, memory_KNN_raw, "KNN", "Raw")
# plots.confusion_matrix(confusion_matrix(y_test, knn_classifier.predict(X_test)))

#     # (Preprocessed dataset) #
# accuracy_KNN, f1_KNN, recall_KNN, knn_compTime, memory_KNN = MLfunctions.train_and_evaluate_classifier(knn_classifier, X_train_balanced, y_train_balanced, X_test_rescaled, y_test, save_model=True, model_name='KNN_balanced')
# MLfunctions.save_results_to_file(accuracy_KNN, f1_KNN, recall_KNN, knn_compTime, memory_KNN, "KNN", "Balanced")
# plots.confusion_matrix(confusion_matrix(y_test, knn_classifier.predict(X_test_rescaled)))

#     # ---- cross validation per OVERFITTING ---- # (change the classifier and the dataset according to the one you want to test)
# #MLfunctions.evaluate_overfitting(knn_classifier_balanced, X_train_balanced, y_train_balanced)


# plots.bar_classifiers_benckmarks(["KNN", "Decision Tree","Bagging"], [accuracy_KNN, accuracy_tree, accuracy_bagging], [accuracy_KNN_raw, accuracy_tree_raw, accuracy_bagging_raw], "Accuracy")
# plots.bar_classifiers_benckmarks(["KNN", "Decision Tree","Bagging"], [f1_KNN, f1_tree, f1_bagging], [f1_KNN_raw, f1_tree_raw, f1_bagging_raw], "F1 score")
# plots.bar_classifiers_benckmarks(["KNN", "Decision Tree","Bagging"], [recall_KNN, recall_tree, recall_bagging], [recall_KNN_raw, recall_tree_raw, recall_bagging_raw], "Recall")
# plots.bar_classifiers_benckmarks(["KNN", "Decision Tree","Bagging"], [knn_compTime, tree_compTime, bagging_compTime], [knn_compTime_raw, tree_compTime_raw, bagging_compTime_raw], "Computationa time" ,is_time=True)




# ----------------  NEURAL NETWORK -------------------------------------------------------------------------------------------------- #


    # ---- ONE-HOT encoding --- # (sklearn perchè le etichette partono da 1 e non 0)
from sklearn.preprocessing import OneHotEncoder
encoder = OneHotEncoder(sparse=False)
y_train_balanced = encoder.fit_transform(y_train_balanced.reshape(-1, 1))
y_train = encoder.fit_transform(y_train.reshape(-1, 1))

y_test = encoder.fit_transform(y_test.reshape(-1, 1))

    # ---- Dense NN ---- #

    # (model definition) #
# dnn_balanced = NNfunctions.dnn_model((X_train_balanced.shape[1],), 7)
# dnn_raw = NNfunctions.dnn_model((X_train.shape[1],), 7)

# dnn_balanced, dnn_tt_balanced, accuracy_dnn_balanced, f1_dnn_balanced, recall_dnn_balanced, memory_dnn_balanced, history_dnn_balanced = NNfunctions.train_and_evaluate_nn(dnn_balanced, X_train_balanced, y_train_balanced, X_test_rescaled, y_test, save_model=True, model_name='DNN_balanced_pruning')
# MLfunctions.save_results_to_file(accuracy_dnn_balanced, f1_dnn_balanced, recall_dnn_balanced, dnn_tt_balanced, memory_dnn_balanced, "DNN", "Balanced_pruning")
#     # (plot epochs vs accuracy/loss) #
# plots.plot_history(history_dnn_balanced)


# dnn_raw, dnn_tt_raw, accuracy_dnn_raw, f1_dnn_raw, recall_dnn_raw, memory_dnn_raw, history_dnn_raw = NNfunctions.train_and_evaluate_nn(dnn_raw, X_train, y_train, X_test, y_test, dataset='original', save_model=True, model_name='DNN_raw')
# MLfunctions.save_results_to_file(accuracy_dnn_raw, f1_dnn_raw, recall_dnn_raw, dnn_tt_raw, memory_dnn_raw, "DNN", "Raw")

#     #---- Convolutional NN ---- # (only with balanced dataset)
# cnn_balanced = NNfunctions.cnn_model((X_train_balanced.shape[1],), 7)
# cnn_balanced, cnn_tt_balanced, accuracy_cnn_balanced, f1_cnn_balanced, recall_cnn_balanced, memory_cnn_balanced = NNfunctions.train_and_evaluate_nn(cnn_balanced, X_train_balanced, y_train_balanced, X_test_rescaled, y_test, save_model=True, model_name='CNN_balanced')
# MLfunctions.save_results_to_file(accuracy_cnn_balanced, f1_cnn_balanced, recall_cnn_balanced, cnn_tt_balanced, memory_cnn_balanced, "CNN", "Balanced")

   # ---- reducing the dimensionality using AUTOENCODER---- # (only with balanced dataset)
encoding_dim = 64
autoencoder, encoder = NNfunctions.autoencoder_model(X_train_balanced.shape[1], encoding_dim)
adnn = NNfunctions.dnn_model((encoding_dim,), 7)
autoencoder, encoder, adnn, adnn_tt, accuracy_adnn, f1_adnn, recall_adnn, memory_adnn, history_asnn = NNfunctions.train_and_evaluate_nn_with_autoencoder(autoencoder, encoder, adnn, X_train_balanced, y_train_balanced, X_test_rescaled, y_test)
MLfunctions.save_results_to_file(accuracy_adnn, f1_adnn, recall_adnn, adnn_tt, memory_adnn, "Autoencoder", "Balanced")













