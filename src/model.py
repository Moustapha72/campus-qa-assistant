import torch
import torch.nn as nn

class IntentClassificationModel(nn.Module):
    """
    A Feedforward Neural Network (Multi-Layer Perceptron) for Campus Q&A Intent Classification.
    
    This model serves as the core classifier to map questions into 6 distinct intents.
    Designed for the Campus Q&A Assistant Project oral defense explanation.
    
    Architecture:
    1. Input layer: Size equals the vocabulary size (Bag-of-Words features).
    2. Hidden layer: Linear layer with ReLU activation to learn non-linear decision boundaries.
    3. Output layer: Linear layer projecting to the number of intent classes (logits).
    """
    def __init__(self, input_size: int, hidden_size: int, num_classes: int):
        super(IntentClassificationModel, self).__init__()
        # First fully connected layer: maps vocabulary features to hidden features
        self.fc1 = nn.Linear(input_size, hidden_size)
        # Activation function: introduces non-linearity to learn complex patterns
        self.relu = nn.ReLU()
        # Second fully connected layer: maps hidden features to class logits
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        """
        Forward pass of the neural network.
        
        Args:
            x (torch.Tensor): A float tensor of shape (batch_size, input_size) containing Bag-of-Words.
            
        Returns:
            torch.Tensor: Logits of shape (batch_size, num_classes).
        """
        # Apply Linear layer -> ReLU activation -> Output Linear layer
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        return out
