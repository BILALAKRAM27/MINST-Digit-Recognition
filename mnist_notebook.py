# MNIST Digit Recognition - Complete Training Pipeline
# This notebook demonstrates a professional approach to handwritten digit classification

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
import keras
from keras import layers
import os
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print("TensorFlow version:", tf.__version__)
print("GPU Available:", tf.config.list_physical_devices('GPU'))

# Create directories for results
os.makedirs('results', exist_ok=True)
os.makedirs('models', exist_ok=True)

# ============================
# 1. DATA LOADING AND EXPLORATION
# ============================

print("\n" + "="*50)
print("STEP 1: Loading and Exploring MNIST Dataset")
print("="*50)

# Load MNIST dataset from Keras
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

print(f"Training data shape: {x_train.shape}")
print(f"Training labels shape: {y_train.shape}")
print(f"Test data shape: {x_test.shape}")
print(f"Test labels shape: {y_test.shape}")
print(f"Number of classes: {len(np.unique(y_train))}")
print(f"Pixel value range: {x_train.min()} to {x_train.max()}")

# Combined figure: class distribution + sample images
from matplotlib.gridspec import GridSpec
unique, counts = np.unique(y_train, return_counts=True)
fig = plt.figure(figsize=(14, 6))
gs = fig.add_gridspec(1, 2, width_ratios=[1, 2])

# Left: bar chart
ax_bar = fig.add_subplot(gs[0])
ax_bar.bar(unique, counts, color='skyblue', edgecolor='black')
ax_bar.set_xlabel('Digit Class')
ax_bar.set_ylabel('Number of Samples')
ax_bar.set_title('Training Data Distribution')
ax_bar.grid(axis='y', alpha=0.3)

# Right: 2x5 sample images grid
subgs = gs[1].subgridspec(2, 5)
axes = np.array([[fig.add_subplot(subgs[i, j]) for j in range(5)] for i in range(2)])
fig.suptitle('Sample Training Images', fontsize=14)
for i, ax in enumerate(axes.flat):
    ax.imshow(x_train[i], cmap='gray')
    ax.set_title(f'Label: {y_train[i]}')
    ax.axis('off')

plt.tight_layout()
os.makedirs('results', exist_ok=True)
plt.savefig('results/data_exploration.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================
# 2. DATA PREPROCESSING
# ============================

print("\n" + "="*50)
print("STEP 2: Data Preprocessing")
print("="*50)

# Store original data for visualization
x_train_original = x_train.copy()
x_test_original = x_test.copy()

# Normalize pixel values to [0, 1]
x_train_normalized = x_train.astype('float32') / 255.0
x_test_normalized = x_test.astype('float32') / 255.0

print(f"After normalization - Min: {x_train_normalized.min()}, Max: {x_train_normalized.max()}")

# Prepare data for different models
# For Logistic Regression: Flatten to 1D
x_train_flat = x_train_normalized.reshape(x_train_normalized.shape[0], -1)
x_test_flat = x_test_normalized.reshape(x_test_normalized.shape[0], -1)

# For CNN: Add channel dimension (28, 28, 1)
x_train_cnn = x_train_normalized.reshape(x_train_normalized.shape[0], 28, 28, 1)
x_test_cnn = x_test_normalized.reshape(x_test_normalized.shape[0], 28, 28, 1)

# Convert labels to categorical for CNN
y_train_categorical = keras.utils.to_categorical(y_train, 10)
y_test_categorical = keras.utils.to_categorical(y_test, 10)

print(f"Flattened data shape for Logistic Regression: {x_train_flat.shape}")
print(f"CNN data shape: {x_train_cnn.shape}")
print(f"Categorical labels shape: {y_train_categorical.shape}")

# Visualize preprocessing effect
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
fig.suptitle('Before and After Preprocessing', fontsize=14)

for i in range(5):
    # Original images
    axes[0, i].imshow(x_train_original[i], cmap='gray')
    axes[0, i].set_title(f'Original\nLabel: {y_train[i]}')
    axes[0, i].axis('off')
    
    # Normalized images
    axes[1, i].imshow(x_train_normalized[i], cmap='gray')
    axes[1, i].set_title(f'Normalized\nRange: [0,1]')
    axes[1, i].axis('off')

plt.tight_layout()
os.makedirs('results', exist_ok=True)
plt.savefig('results/preprocessing_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================
# 3. DATA AUGMENTATION (Optional)
# ============================

print("\n" + "="*50)
print("STEP 3: Data Augmentation Setup")
print("="*50)

data_augmentation = keras.Sequential([
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomTranslation(0.1, 0.1),
], name='data_augmentation')

sample_img = x_train_cnn[0]
sample_label = y_train[0]

plt.figure(figsize=(12, 3))
plt.suptitle(f'Data Augmentation Examples (Original Label: {sample_label})', fontsize=14)

# Original image
plt.subplot(1, 6, 1)
plt.imshow(sample_img.reshape(28, 28), cmap='gray')
plt.title('Original')
plt.axis('off')

# Generate 5 augmented versions using layers
for i in range(5):
    aug_img = data_augmentation(tf.expand_dims(sample_img, 0), training=True)[0].numpy()
    plt.subplot(1, 6, i+2)
    plt.imshow(aug_img.reshape(28, 28), cmap='gray')
    plt.title(f'Augmented {i+1}')
    plt.axis('off')

plt.tight_layout()
os.makedirs('results', exist_ok=True)
plt.savefig('results/data_augmentation_examples.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================
# 4. LOGISTIC REGRESSION MODEL
# ============================

print("\n" + "="*50)
print("STEP 4: Training Logistic Regression (Baseline)")
print("="*50)

# Standardize features for better logistic regression performance
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train_flat)
x_test_scaled = scaler.transform(x_test_flat)

print("Training Logistic Regression model...")
# Train logistic regression with increased max_iter for convergence
lr_model = LogisticRegression(max_iter=1000, random_state=42, solver='lbfgs')
lr_model.fit(x_train_scaled, y_train)

# Make predictions
lr_train_pred = lr_model.predict(x_train_scaled)
lr_test_pred = lr_model.predict(x_test_scaled)

# Calculate accuracies
lr_train_acc = accuracy_score(y_train, lr_train_pred)
lr_test_acc = accuracy_score(y_test, lr_test_pred)

print(f"Logistic Regression Training Accuracy: {lr_train_acc:.4f}")
print(f"Logistic Regression Test Accuracy: {lr_test_acc:.4f}")

# ============================
# 5. CNN MODEL ARCHITECTURE
# ============================

print("\n" + "="*50)
print("STEP 5: Building CNN Architecture")
print("="*50)

def create_cnn_model():
    """
    Creates a CNN model with the following architecture:
    - 2 Convolutional blocks (Conv2D + MaxPooling + Dropout)
    - Flatten layer
    - 2 Dense layers with ReLU activation
    - Output layer with softmax for 10 classes
    """
    model = keras.Sequential([
        # First Convolutional Block
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Second Convolutional Block
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Third Convolutional Block
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.Dropout(0.25),
        
        # Flatten and Dense Layers
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(10, activation='softmax')  # 10 classes for digits 0-9
    ])
    
    return model

# Create and compile the model
cnn_model = create_cnn_model()

# Compile with appropriate optimizer, loss function, and metrics
cnn_model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Display model architecture
print("CNN Model Architecture:")
cnn_model.summary()

# ============================
# 6. CNN MODEL TRAINING
# ============================

print("\n" + "="*50)
print("STEP 6: Training CNN Model")
print("="*50)

# Define callbacks for better training
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=3,
        restore_best_weights=True
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=2,
        min_lr=0.0001
    )
]

print("Training CNN model with data augmentation...")

# Build a dataset pipeline with on-the-fly augmentation
batch_size = 128
train_ds = tf.data.Dataset.from_tensor_slices((x_train_cnn, y_train_categorical))
train_ds = train_ds.shuffle(10000).batch(batch_size).map(
    lambda x, y: (data_augmentation(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE
).prefetch(tf.data.AUTOTUNE)

val_ds = tf.data.Dataset.from_tensor_slices((x_test_cnn, y_test_categorical)).batch(batch_size).prefetch(tf.data.AUTOTUNE)

history = cnn_model.fit(
    train_ds,
    epochs=10,
    validation_data=val_ds,
    callbacks=callbacks,
    verbose=1
)

# ============================
# 7. MODEL EVALUATION
# ============================

print("\n" + "="*50)
print("STEP 7: Model Evaluation and Comparison")
print("="*50)

# CNN predictions
cnn_train_pred = np.argmax(cnn_model.predict(x_train_cnn, verbose=0), axis=1)
cnn_test_pred = np.argmax(cnn_model.predict(x_test_cnn, verbose=0), axis=1)

# Calculate CNN accuracies
cnn_train_acc = accuracy_score(y_train, cnn_train_pred)
cnn_test_acc = accuracy_score(y_test, cnn_test_pred)

print(f"CNN Training Accuracy: {cnn_train_acc:.4f}")
print(f"CNN Test Accuracy: {cnn_test_acc:.4f}")

# Create results comparison table
results_data = {
    'Model': ['Logistic Regression', 'CNN'],
    'Training Accuracy': [f"{lr_train_acc:.4f}", f"{cnn_train_acc:.4f}"],
    'Test Accuracy': [f"{lr_test_acc:.4f}", f"{cnn_test_acc:.4f}"],
    'Parameters': [f"{lr_model.coef_.size}", f"{cnn_model.count_params()}"]
}

print("\nModel Comparison:")
print("-" * 60)
for i, model in enumerate(results_data['Model']):
    print(f"{model:20} | Train: {results_data['Training Accuracy'][i]} | Test: {results_data['Test Accuracy'][i]} | Params: {results_data['Parameters'][i]}")

# ============================
# 8. VISUALIZATIONS
# ============================

print("\n" + "="*50)
print("STEP 8: Creating Visualizations")
print("="*50)

# Plot training history
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

# Accuracy plot
ax1.plot(history.history['accuracy'], label='Training Accuracy', marker='o')
ax1.plot(history.history['val_accuracy'], label='Validation Accuracy', marker='s')
ax1.set_title('Model Accuracy Over Epochs')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Loss plot
ax2.plot(history.history['loss'], label='Training Loss', marker='o')
ax2.plot(history.history['val_loss'], label='Validation Loss', marker='s')
ax2.set_title('Model Loss Over Epochs')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
os.makedirs('results', exist_ok=True)
plt.savefig('results/training_curves.png', dpi=300, bbox_inches='tight')
plt.show()

# Confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Logistic Regression Confusion Matrix
lr_cm = confusion_matrix(y_test, lr_test_pred)
sns.heatmap(lr_cm, annot=True, fmt='d', cmap='Blues', ax=axes[0])
axes[0].set_title(f'Logistic Regression\nTest Accuracy: {lr_test_acc:.4f}')
axes[0].set_xlabel('Predicted Label')
axes[0].set_ylabel('True Label')

# CNN Confusion Matrix
cnn_cm = confusion_matrix(y_test, cnn_test_pred)
sns.heatmap(cnn_cm, annot=True, fmt='d', cmap='Greens', ax=axes[1])
axes[1].set_title(f'CNN Model\nTest Accuracy: {cnn_test_acc:.4f}')
axes[1].set_xlabel('Predicted Label')
axes[1].set_ylabel('True Label')

plt.tight_layout()
os.makedirs('results', exist_ok=True)
plt.savefig('results/confusion_matrices.png', dpi=300, bbox_inches='tight')
plt.show()

# Sample predictions visualization
def plot_sample_predictions(model, x_data, y_true, model_name, n_samples=10):
    """Plot sample predictions with actual vs predicted labels"""
    # Get random sample indices
    sample_indices = np.random.choice(len(x_data), n_samples, replace=False)
    
    if model_name == 'CNN':
        predictions = np.argmax(model.predict(x_data[sample_indices], verbose=0), axis=1)
        images = x_data[sample_indices].reshape(-1, 28, 28)
    else:  # Logistic Regression
        if model_name == 'Logistic Regression':
            # Transform the data for logistic regression
            x_sample_scaled = scaler.transform(x_data[sample_indices].reshape(len(sample_indices), -1))
            predictions = model.predict(x_sample_scaled)
        images = x_data[sample_indices]
    
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    fig.suptitle(f'{model_name} - Sample Predictions', fontsize=16)
    
    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i], cmap='gray')
        true_label = y_true[sample_indices[i]]
        pred_label = predictions[i]
        
        # Color coding: green for correct, red for incorrect
        color = 'green' if true_label == pred_label else 'red'
        ax.set_title(f'True: {true_label}, Pred: {pred_label}', color=color, fontweight='bold')
        ax.axis('off')
    
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig(f'results/{model_name.lower().replace(" ", "_")}_predictions.png', 
                dpi=300, bbox_inches='tight')
    plt.show()

# Plot sample predictions for both models
plot_sample_predictions(cnn_model, x_test_cnn, y_test, 'CNN')
plot_sample_predictions(lr_model, x_test_normalized, y_test, 'Logistic Regression')

# ============================
# 9. MODEL SAVING AND LOADING
# ============================

print("\n" + "="*50)
print("STEP 9: Saving and Loading Models")
print("="*50)

# Save the CNN model (best performing)
os.makedirs('models', exist_ok=True)
cnn_model.save('models/mnist_cnn_model.h5')
print("CNN model saved as 'mnist_cnn_model.h5'")

# Save the scaler for logistic regression
import joblib
os.makedirs('models', exist_ok=True)
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(lr_model, 'models/logistic_regression_model.pkl')
print("Logistic regression model and scaler saved")

# Demonstrate loading the model
print("\nDemonstrating model loading and inference...")

# Load the CNN model
loaded_cnn = keras.models.load_model('models/mnist_cnn_model.h5')
print("CNN model loaded successfully")

# Test with a few samples
test_samples = x_test_cnn[:5]
original_predictions = cnn_model.predict(test_samples, verbose=0)
loaded_predictions = loaded_cnn.predict(test_samples, verbose=0)

print("Verifying loaded model predictions match original:")
print(f"Original predictions: {np.argmax(original_predictions, axis=1)}")
print(f"Loaded model predictions: {np.argmax(loaded_predictions, axis=1)}")
print(f"Predictions match: {np.array_equal(np.argmax(original_predictions, axis=1), np.argmax(loaded_predictions, axis=1))}")

# ============================
# 10. FINAL SUMMARY
# ============================

print("\n" + "="*60)
print("PROJECT SUMMARY - MNIST DIGIT RECOGNITION")
print("="*60)

print(f"""
Dataset Information:
- Training samples: {len(x_train):,}
- Test samples: {len(x_test):,}
- Image dimensions: 28x28 pixels
- Classes: 10 (digits 0-9)

Preprocessing Steps:
✓ Pixel normalization to [0, 1] range
✓ Data reshaping for different model types
✓ Data augmentation (rotation, zoom, shifts)
✓ Feature standardization for logistic regression

Model Results:
┌─────────────────────┬─────────────┬─────────────┬─────────────┐
│ Model               │ Train Acc   │ Test Acc    │ Parameters  │
├─────────────────────┼─────────────┼─────────────┼─────────────┤
│ Logistic Regression │ {lr_train_acc:.4f}      │ {lr_test_acc:.4f}     │ {lr_model.coef_.size:,}     │
│ CNN                 │ {cnn_train_acc:.4f}      │ {cnn_test_acc:.4f}     │ {cnn_model.count_params():,}     │
└─────────────────────┴─────────────┴─────────────┴─────────────┘

Key Achievements:
✓ CNN achieved {cnn_test_acc:.2%} test accuracy
✓ Successfully implemented data augmentation
✓ Generated comprehensive visualizations
✓ Models saved and loading verified
✓ Professional code structure with documentation

Files Generated:
- ../models/mnist_cnn_model.h5 (Best performing model)
- ../models/logistic_regression_model.pkl
- ../models/scaler.pkl
- ../results/ (All visualization outputs)
""")

print("Training completed successfully! 🎉")