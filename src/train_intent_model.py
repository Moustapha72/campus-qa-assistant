"""
Training Pipeline for the Campus Q&A Assistant Intent Classification Model.

This script executes the entire data ingestion, preprocessing, vectorization,
model definition, training, evaluation, and serialization steps. 
Designed with clear explanatory comments for oral defense preparation.
"""

import os
import string
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Robust import handling for package vs direct script executions
try:
    from src.model import IntentClassificationModel
except ModuleNotFoundError:
    from model import IntentClassificationModel

def preprocess_text(text):
    """
    Step 2.1: Preprocess raw question strings.
    - Converts text to lowercase to ensure case-insensitivity.
    - Removes punctuation using string.punctuation to reduce noise.
    - Splits text into whitespace-delimited tokens.
    
    Args:
        text (str): Raw question.
    Returns:
        list of str: List of tokenized words.
    """
    if not isinstance(text, str):
        return []
    # 1. Lowercase
    text = text.lower()
    # 2. Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))
    # 3. Tokenize by splitting on whitespace
    tokens = text.strip().split()
    return tokens

def build_vocab(tokenized_texts):
    """
    Step 2.2: Build a dictionary (vocabulary) mapping each unique token to a unique index.
    Crucial: Built ONLY on the training data to prevent any data leakage.
    
    Args:
        tokenized_texts (iterable of lists of str): Tokenized corpus.
    Returns:
        dict: Vocabulary mapping word -> index.
    """
    vocab = {}
    for tokens in tokenized_texts:
        for token in tokens:
            if token not in vocab:
                vocab[token] = len(vocab)
    return vocab

def text_to_bow(tokens, vocab):
    """
    Step 2.3: Convert a list of tokens into a Bag-of-Words (BoW) vector.
    Creates a fixed-length vector where each index corresponds to a word in our vocab.
    Values represent the occurrences of those words in the query.
    
    Args:
        tokens (list of str): List of tokens.
        vocab (dict): Vocabulary dictionary mapping word -> index.
    Returns:
        np.ndarray: A float32 array of shape (vocab_size,).
    """
    bow = np.zeros(len(vocab), dtype=np.float32)
    for token in tokens:
        if token in vocab:
            bow[vocab[token]] += 1.0
    return bow

class CampusQADataset(Dataset):
    """
    Step 3.1: Custom PyTorch Dataset representing our vectorized QA training pairs.
    Allows PyTorch's DataLoader to efficiently batch and shuffle our data.
    """
    def __init__(self, x_data, y_data):
        self.x = torch.tensor(x_data, dtype=torch.float32)
        self.y = torch.tensor(y_data, dtype=torch.long)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

def train_intent_model():
    # Filepaths
    dataset_path = os.path.join("data", "intent_dataset.csv")
    models_dir = "models"
    
    # -------------------------------------------------------------
    # Step 1: Ingestion & Robust Error Handling
    # -------------------------------------------------------------
    print("--- Step 1: Loading Dataset & Error Handling ---")
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset file not found at '{dataset_path}'!")
        return

    try:
        df = pd.read_csv(dataset_path)
    except Exception as e:
        print(f"Error reading dataset file: {e}")
        return

    # Check for empty dataset
    if df.empty:
        print("Error: The dataset is empty!")
        return

    # Validate columns
    if 'question' not in df.columns or 'label' not in df.columns:
        print("Error: Dataset must contain 'question' and 'label' columns!")
        return

    # Filter out invalid / missing / empty rows (nulls, whitespace-only rows)
    initial_row_count = len(df)
    df = df.dropna(subset=['question', 'label'])
    df = df[df['question'].str.strip() != ""]
    df = df[df['label'].str.strip() != ""]
    
    removed_rows = initial_row_count - len(df)
    if removed_rows > 0:
        print(f"Filtered out {removed_rows} invalid / empty rows.")
    
    if len(df) == 0:
        print("Error: No valid rows remaining in the dataset after filtering!")
        return

    # -------------------------------------------------------------
    # Step 2: Data Split & Preprocessing (No Leakage)
    # -------------------------------------------------------------
    print("\n--- Step 2: Split and Feature Engineering ---")
    # Encode labels numerically using sorted unique classes
    unique_labels = sorted(df['label'].unique())
    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}
    print(f"Detected {len(unique_labels)} target classes: {unique_labels}")

    # Perform stratified split to maintain class distribution proportions across train/test sets
    train_df, test_df = train_test_split(
        df, 
        test_size=0.2, 
        random_state=42, 
        stratify=df['label']
    )
    print(f"Dataset split completed: {len(train_df)} training samples, {len(test_df)} testing samples.")

    # Preprocess questions
    train_df['tokens'] = train_df['question'].apply(preprocess_text)
    test_df['tokens'] = test_df['question'].apply(preprocess_text)

    # Build vocabulary strictly using the training data only
    vocab = build_vocab(train_df['tokens'])
    print(f"Vocabulary size built from training set: {len(vocab)} unique words.")

    # Convert text to BoW representation
    x_train = np.array([text_to_bow(tokens, vocab) for tokens in train_df['tokens']])
    y_train = np.array([label_to_idx[lbl] for lbl in train_df['label']])

    x_test = np.array([text_to_bow(tokens, vocab) for tokens in test_df['tokens']])
    y_test = np.array([label_to_idx[lbl] for lbl in test_df['label']])

    # -------------------------------------------------------------
    # Step 3: Dataset, Loader, and Neural Network Instantiation
    # -------------------------------------------------------------
    print("\n--- Step 3: Model Setup & Neural Network Initialization ---")
    train_dataset = CampusQADataset(x_train, y_train)
    test_dataset = CampusQADataset(x_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

    # Model Hyperparameters
    input_size = len(vocab)
    hidden_size = 16
    num_classes = len(unique_labels)

    model = IntentClassificationModel(input_size, hidden_size, num_classes)
    
    # Loss Function: CrossEntropyLoss (applies Softmax internally)
    criterion = nn.CrossEntropyLoss()
    # Optimizer: Adam optimizer with learning rate 0.005 and L2 regularization to prevent overfitting
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=0.01)

    print(f"Model initialized successfully:")
    print(f" - Input Size (Vocab): {input_size}")
    print(f" - Hidden Layer Neurons: {hidden_size}")
    print(f" - Output Layer Classes: {num_classes}")

    # -------------------------------------------------------------
    # Step 4: Model Training
    # -------------------------------------------------------------
    print("\n--- Step 4: Model Training ---")
    epochs = 50
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            # 1. Zero parameter gradients
            optimizer.zero_grad()
            # 2. Forward pass through NN
            outputs = model(inputs)
            # 3. Calculate Loss
            loss = criterion(outputs, labels)
            # 4. Backward pass (Backpropagation)
            loss.backward()
            # 5. Gradient updates
            optimizer.step()
            
            running_loss += loss.item()

        # Display progress every 5 epochs
        if (epoch + 1) % 5 == 0 or epoch == 0:
            avg_loss = running_loss / len(train_loader)
            print(f"Epoch [{epoch+1:02d}/{epochs}], Average Training Loss: {avg_loss:.4f}")

    # -------------------------------------------------------------
    # Step 5: Test Set Evaluation & Metrics Reporting
    # -------------------------------------------------------------
    print("\n--- Step 5: Model Evaluation on Independent Test Set ---")
    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.numpy())
            all_targets.extend(labels.numpy())

    # Calculate metrics
    accuracy = accuracy_score(all_targets, all_preds)
    target_names = [idx_to_label[i] for i in range(len(idx_to_label))]
    report = classification_report(all_targets, all_preds, target_names=target_names, zero_division=0)
    matrix = confusion_matrix(all_targets, all_preds)

    print(f"Test Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report (Precision, Recall, F1-Score):")
    print(report)
    print("Confusion Matrix:")
    print(matrix)

    # -------------------------------------------------------------
    # Step 6: Asset Serialization & Saving
    # -------------------------------------------------------------
    print("\n--- Step 6: Serialization & Saving Assets ---")
    os.makedirs(models_dir, exist_ok=True)
    
    # Save the PyTorch model state dictionary
    model_path = os.path.join(models_dir, "intent_model.pt")
    torch.save(model.state_dict(), model_path)
    print(f"Saved PyTorch model weights to: '{model_path}'")

    # Save the vocabulary mapping (pickle)
    vocab_path = os.path.join(models_dir, "vocab.pkl")
    with open(vocab_path, "wb") as f:
        pickle.dump(vocab, f)
    print(f"Saved Vocabulary dictionary to: '{vocab_path}'")

    # Save the label encoder mapping (pickle)
    encoder_path = os.path.join(models_dir, "label_encoder.pkl")
    with open(encoder_path, "wb") as f:
        pickle.dump(label_to_idx, f)
    print(f"Saved Label Encoder index mapping to: '{encoder_path}'")

    print("\nPipeline successfully completed! Ready for agent integration.")

if __name__ == "__main__":
    train_intent_model()
