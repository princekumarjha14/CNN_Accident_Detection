# Accident Detection from CCTV Frames

Streamlit app for the VGG16 transfer learning model trained on the Accident Detection from CCTV Footage dataset.
Upload a frame and the app predicts Accident or Non Accident.

This is a demo. The model scored 61% accuracy on the 100-image test set.

## Files

| File | Purpose |
|---|---|
| `app.py` | The Streamlit app |
| `inference.py` | Image preprocessing and prediction (same steps as the training generators) |
| `requirements.txt` | Packages installed on Streamlit Community Cloud |
| `accident_model.keras` | Trained model, about 60 MB (you create this, see below) |# CNN_Accident_Detection
