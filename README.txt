================================================
  AI-Based Handwritten Digit Recognition System
  Developed by: Sivakumar K S
  Date: May 2026
================================================

PROJECT FILES
-------------
  train.py              - CNN model training script
  app.py                - Streamlit web application
  digit_model.keras     - Pre-trained model (ready to use)
  requirements.txt      - Python dependencies
  README.txt            - This file

HOW TO RUN
----------
Step 1: Install dependencies
    pip install -r requirements.txt

Step 2: (Optional) Retrain the model
    python train.py
    Note: digit_model.keras is already included,
          so you can skip this step.

Step 3: Launch the web app
    streamlit run app.py

DATASET NOTE
------------
  The MNIST dataset (60,000 training + 10,000 test images)
  is automatically downloaded by Keras when train.py is run.
  No manual download is required.
  Source: tf.keras.datasets.mnist

MODEL DETAILS
-------------
  Architecture : 3-Block CNN with BatchNormalization
  Framework    : TensorFlow / Keras
  Test Accuracy: ~99.4% on MNIST test set
  Input Size   : 28 x 28 grayscale images
  Output       : Digit class (0-9) + confidence score

================================================
