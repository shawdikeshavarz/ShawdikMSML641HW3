import preprocess

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, LSTM, Bidirectional, Dropout, Dense
from tensorflow.keras.optimizers import Adam, SGD, RMSprop

# Fixed Hyperparameters
MAX_SEQUENCE_LENGTH = 100 
VOCAB_SIZE = 5000         
EMBEDDING_DIM = 100
HIDDEN_UNITS = 64
DROPOUT_RATE = 0.3

def build_model(arch, activation, optimizer_name, clip_norm=None):
    """
    Dynamically builds and compiles the RNN model based on parameters.
    
    Args:
        arch (str): 'RNN', 'LSTM', or 'Bi-LSTM'.
        activation (str): 'sigmoid', 'relu', or 'tanh'.
        optimizer_name (str): 'Adam', 'SGD', or 'RMSProp'.
        clip_norm (float, optional): Gradient clipping value. Defaults to None.
        
    Returns:
        tf.keras.Model: The compiled Keras model.
    """
    # 1. Clear session for a fresh start and memory management
    tf.keras.backend.clear_session()
    
    # 2. Configure Optimizer (with gradient clipping if specified)
    optimizer_args = {'clipnorm': clip_norm} if clip_norm is not None else {}
    
    if optimizer_name == 'Adam':
        optimizer = Adam(**optimizer_args)
    elif optimizer_name == 'SGD':
        optimizer = SGD(learning_rate=0.01, **optimizer_args) 
    elif optimizer_name == 'RMSProp':
        optimizer = RMSprop(**optimizer_args)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    # 3. Define the Model Structure
    model = Sequential()
    
    # Embedding Layer (Fixed)
    model.add(Embedding(input_dim=VOCAB_SIZE, 
                        output_dim=EMBEDDING_DIM, 
                        input_length=MAX_SEQUENCE_LENGTH))
    
    # --- Layer 1 ---
    # return_sequences=True to pass output to the second recurrent layer
    if arch == 'RNN':
        rnn_layer_1 = SimpleRNN(HIDDEN_UNITS, activation=activation, return_sequences=True)
    elif arch == 'LSTM':
        rnn_layer_1 = LSTM(HIDDEN_UNITS, activation=activation, return_sequences=True)
    elif arch == 'Bi-LSTM':
        rnn_layer_1 = Bidirectional(LSTM(HIDDEN_UNITS, activation=activation, return_sequences=True))
    
    model.add(rnn_layer_1)
    model.add(Dropout(DROPOUT_RATE))

    # --- Layer 2 ---
    # return_sequences=False as we only need the final output for the Dense layer
    if arch == 'RNN':
        rnn_layer_2 = SimpleRNN(HIDDEN_UNITS, activation=activation, return_sequences=False)
    elif arch == 'LSTM':
        rnn_layer_2 = LSTM(HIDDEN_UNITS, activation=activation, return_sequences=False)
    elif arch == 'Bi-LSTM':
        rnn_layer_2 = Bidirectional(LSTM(HIDDEN_UNITS, activation=activation, return_sequences=False))

    model.add(rnn_layer_2)
    model.add(Dropout(DROPOUT_RATE))

    # Fully Connected Output Layer (Fixed)
    model.add(Dense(1, activation='sigmoid'))

    # 4. Compile Model
    model.compile(optimizer=optimizer,
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
                  
    return model