from tensorflow.keras.models import Sequential, Model # type: ignore
from tensorflow.keras.layers import Dense, Dropout, Input, BatchNormalization, Conv2D, Flatten, Reshape, MaxPooling2D # type: ignore
from sklearn.preprocessing import StandardScaler
import numpy as np
import time
from sklearn.metrics import f1_score, recall_score
import tracemalloc




def dnn_model(input_shape, classes):
    model = Sequential([
        Input(shape=input_shape),
        Dense(512, activation='relu'),
        Dropout(0.2),
        BatchNormalization(),
        Dense(256, activation='relu'),
        Dropout(0.2),
        BatchNormalization(),
        Dense(64, activation='relu'),
        Dropout(0.2),
        BatchNormalization(),
        Dense(32, activation='relu'),
        Dropout(0.2),
        BatchNormalization(),
        Dense(classes, activation='softmax')
    ])
    return model


def cnn_model(input_shape, classes):
    model = Sequential([
        Input(shape=input_shape),
        Dense(512, activation='relu'),
        Dropout(0.2),
        BatchNormalization(),
        Dense(256, activation='relu'),
        Dropout(0.2),
        BatchNormalization(),
        #convolutional layers 
        Reshape((16, 16, 1)), # --> layer di reshape delle features in un tensore 2D o 3D 
        Conv2D(32, (3, 3), activation='relu', padding='same'), # --> layer convoluzionale che applica 32 filtri 3x3 (kernel), il padding same serve per aver un outpu con la stessa shape dell'input
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)), # --> layer di pooling che riduce la dimensione del tensore di input
        Flatten(), # --> appiattisce il tensore in un array 1D da dare ai layer densi
        Dense(64, activation='relu'),
        Dropout(0.2),
        BatchNormalization(),
        Dense(32, activation='relu'),
        Dropout(0.2),
        BatchNormalization(),
        Dense(classes, activation='softmax')
    ])
    return model


def autoencoder_model(input_shape, encoding_dim):
    input_layer = Input(shape=(input_shape,))
    encoded = Dense(encoding_dim, activation='relu')(input_layer)
    decoded = Dense(input_shape, activation='sigmoid')(encoded)
    autoencoder = Model(input_layer, decoded)
    encoder = Model(input_layer, encoded)
    return autoencoder, encoder



def normalize_features(X_train, X_test):
    continuous_features_train = X_train[:, :10]
    continuous_features_test = X_test[:, :10]
    binary_features_train = X_train[:, 10:]
    binary_features_test = X_test[:, 10:]

    scaler = StandardScaler()
    #fitto lo sclaer sul train set e poi trasformo sia il train che il test set
    continuous_features_train = scaler.fit_transform(continuous_features_train)
    continuous_features_test = scaler.transform(continuous_features_test)

    X_train_normalized = np.hstack((continuous_features_train, binary_features_train))
    X_test_normalized = np.hstack((continuous_features_test, binary_features_test))

    return X_train_normalized, X_test_normalized



def train_and_evaluate_nn(model, X_train, y_train, X_test, y_test, epochs=15, batch_size=256, dataset='balanced', save_model=False, model_name='model'):
    if dataset == 'original':
        batch_size = 512
        epochs = 80

    tracemalloc.start()
    start_time_training = time.time()

    # compilo e faccio training del modello che gli ho passato
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size)

    # Valutazione sul set di test
    loss, accuracy = model.evaluate(X_test, y_test)

    # Calcolo delle metriche
    y_pred_one_hot = model.predict(X_test)
    y_pred = np.argmax(y_pred_one_hot, axis=1)
    y_true = np.argmax(y_test, axis=1)
    
    f1 = f1_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')

    end_time_training = time.time()
    computational_time = end_time_training - start_time_training
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    current_memory = current / 1024 / 1024 #per mettere in MB
    peak_memory = peak / 1024 / 1024 

    memory = [current_memory, peak_memory]

    if save_model:
        model.save(f"NNmodels/model_{model_name}.h5")
    
    return model, computational_time, accuracy, f1, recall, memory, history



def train_and_evaluate_nn_with_autoencoder(autoencoder, encoder, classifier_model, X_train, y_train, X_test, y_test, epochs=6, batch_size=64):

    start_time_training = time.time()
    # compilo e faccio training dell'autoencoder
    autoencoder.compile(optimizer='adam', loss='mse')
    autoencoder.fit(X_train, X_train, epochs=epochs, batch_size=batch_size)
    autoencoder.save(f"NNmodels/autoencoder.h5")
    print("Autoencoder trained and saved")

    # stacco l'encoder e lo uso
    X_train_encoded = encoder.predict(X_train)
    X_test_encoded = encoder.predict(X_test)
    
    classifier_model, training_time_classifier, test_accuracy, f1, recall, memory = train_and_evaluate_nn(classifier_model, X_train_encoded, y_train, X_test_encoded, y_test, epochs=15, batch_size=256, dataset='balanced', save_model=True, model_name='DNN_autoencoder')
    
    end_time_training = time.time()
    autoencoder_and_nn_tt = end_time_training - start_time_training
    
    return autoencoder, encoder, classifier_model, autoencoder_and_nn_tt, test_accuracy, f1, recall, memory