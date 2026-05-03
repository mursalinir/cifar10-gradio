import gradio as gr
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image

# CIFAR-10 class names
CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
           'dog', 'frog', 'horse', 'ship', 'truck']

# Load the trained model
MODEL_PATH = "improved_cifar10_cnn.keras"
model = None
try:
    model = keras.models.load_model(MODEL_PATH)
except (FileNotFoundError, ValueError) as e:
    print(f"Warning: Model file not found ({MODEL_PATH}). App will start but predictions won't be available.")

def predict_image(image):
    """
    Predict the class of an uploaded image
    
    Args:
        image: PIL Image object
    
    Returns:
        Dictionary with predictions and confidence scores
    """
    try:
        if model is None:
            return {"⚠️ Model Unavailable": 1.0}
        
        # Resize image to 32x32 (CIFAR-10 input size)
        image = image.resize((32, 32))
        
        # Convert to numpy array
        img_array = np.array(image)
        
        # Ensure it's RGB (3 channels)
        if len(img_array.shape) == 2:  # Grayscale
            img_array = np.stack([img_array]*3, axis=2)
        elif img_array.shape[2] == 4:  # RGBA
            img_array = img_array[:, :, :3]
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        
        # Make prediction
        predictions = model.predict(img_array, verbose=0)
        
        # Get confidence scores
        confidence_scores = tf.nn.softmax(predictions[0]).numpy()
        
        # Create result dictionary
        result = {CLASSES[i]: float(confidence_scores[i]) for i in range(len(CLASSES))}
        
        return result
    
    except Exception as e:
        return {"⚠️ Error": 1.0}


# Create Gradio interface
demo = gr.Interface(
    fn=predict_image,
    inputs=gr.Image(type="pil", label="Upload CIFAR-10 Image"),
    outputs=gr.Label(num_top_classes=10, label="Predictions"),
    title="CIFAR-10 Image Classifier",
    description="Upload an image to classify it using the improved CNN model trained on CIFAR-10 dataset.",
    examples=None,
    theme=gr.themes.Soft()
)

if __name__ == "__main__":
    demo.launch(share=True)
