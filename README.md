# CIFAR-10 Image Classifier with Gradio

A simple Gradio web app to classify images using a CNN model trained on the CIFAR-10 dataset.

## Prerequisites

- Python 3.8+
- Two requirements files are provided:
  - `notebook-requirements.txt` - For running the training notebook
  - `requirements.txt` - For running the Gradio inference app

## Project Structure

```
cifar10-gradio/
├── cifar10_improve_aml13.ipynb    # Training notebook (generates the model)
├── app.py                          # Gradio web app
├── notebook-requirements.txt        # Dependencies for the notebook
├── requirements.txt                 # Dependencies for the Gradio app
└── README.md                        # This file
```

## Installation

### Step 1: Create a Python Virtual Environment

A virtual environment isolates project dependencies and prevents conflicts with other Python projects.

**On Windows (PowerShell):**

```bash
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**On Windows (Command Prompt):**

```bash
python -m venv venv
venv\Scripts\activate.bat
```

**On macOS/Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

You should see `(venv)` at the beginning of your terminal prompt, indicating the virtual environment is active.

### Step 2: Install Dependencies

With the virtual environment activated, install the required packages:

```bash
pip install -r requirements.txt
```

This will install:
- Gradio (web interface)
- TensorFlow (model inference)
- NumPy (numerical operations)
- Pillow (image processing)

### Alternative: For Running the Notebook

If you want to train the model yourself instead of using a pre-trained one, install the notebook dependencies:

```bash
pip install -r notebook-requirements.txt
```

This will install:
- TensorFlow & Keras (model training)
- NumPy (numerical operations)
- Pandas (data manipulation)
- Matplotlib (visualization)
- Scikit-learn (metrics and evaluation)
- Seaborn (advanced visualization)
- KaggleHub (dataset download)

## Running the Notebook (Training)

**Prerequisite:** Install dependencies from `notebook-requirements.txt`

1. Open Jupyter Notebook or VS Code with Jupyter extension
2. Open `cifar10_improve_aml13.ipynb`
3. Run all cells sequentially to:
   - Download CIFAR-10 dataset from Kaggle (requires Kaggle API)
   - Train the improved CNN model
   - Evaluate the model
   - Save the model as `improved_cifar10_cnn.keras`

**Notes:**
- First run downloads the dataset (~170MB) - may take a few minutes
- Training takes 5-15 minutes depending on hardware (GPU recommended)
- Model is automatically saved at the end

## Running the App

**Important:** Make sure your virtual environment is activated (you should see `(venv)` in your terminal).

If not, activate it:

**Windows (PowerShell):**
```bash
.\venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```bash
venv\Scripts\activate.bat
```

**macOS/Linux:**
```bash
source venv/bin/activate
```

Then run the Gradio app:

1. Make sure you have trained the model and saved it as `improved_cifar10_cnn.keras`
2. Run the app:

```bash
python app.py
```

3. A local web server will launch (default: `http://localhost:7860`)
4. Open the link in your browser

## Usage

1. **Upload an Image**
   - Click "Upload Image" or drag-and-drop an image
   - Supports: PNG, JPG, GIF, etc.
   - Image will be automatically resized to 32×32 (CIFAR-10 input size)

2. **View Predictions**
   - The model displays confidence scores for all 10 CIFAR-10 classes:
     - airplane
     - automobile
     - bird
     - cat
     - deer
     - dog
     - frog
     - horse
     - ship
     - truck

3. **Interpret Results**
   - Higher score = higher confidence
   - Scores sum to 1.0 (probability distribution)

## Model Details

- **Architecture**: Improved CNN with normalization, data augmentation, batch normalization, and dropout
- **Input**: 32×32 RGB images
- **Output**: Confidence scores for 10 CIFAR-10 classes
- **Training**: See `cifar10_improve_aml13.ipynb` for details

## Features

✅ Simple drag-and-drop image upload  
✅ Real-time predictions  
✅ Displays confidence scores for all classes  
✅ Automatic image preprocessing  
✅ Handles grayscale and RGBA images  
✅ Clean web interface (Gradio)

## Troubleshooting

**Model not found error:**
- Make sure `improved_cifar10_cnn.keras` is in the same directory as `app.py`
- Run the notebook to generate the model file

**Port already in use:**
- The app will automatically use another port if 7860 is busy

**Slow predictions:**
- First prediction may be slower (model loading overhead)
- Subsequent predictions are faster
- GPU acceleration will significantly speed up predictions if available

**To deactivate the virtual environment when done:**
```bash
deactivate
```

The `(venv)` prompt indicator will disappear, and you'll return to your normal terminal environment.

## Example Workflow

1. Train the model: Run all cells in `cifar10_improve_aml13.ipynb`
2. Start Gradio app: `python app.py`
3. Upload an image of a frog, cat, airplane, etc.
4. View the prediction results

## Next Steps

- Modify `app.py` to add more features:
  - Display top-3 predictions
  - Show model uncertainty
  - Add webcam support
  - Save predictions to file
- Deploy to cloud platforms (HuggingFace Spaces, Gradio Cloud, etc.)
