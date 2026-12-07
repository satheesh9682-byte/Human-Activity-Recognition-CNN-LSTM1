# Human Activity Recognition using CNN-LSTM

College mini-project starter package for video-based human activity recognition.

**Student:** M. Satheesh  
**College:** Mount Zion College of Engineering and Technology

## Activities included
- handclapping
- running
- walking

## 1. Create and activate a virtual environment (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If Python 3.12 is not installed, use a Python version supported by your TensorFlow release.

## 2. Add your own videos

Put several labeled videos into the matching folders:

```text
dataset/
  handclapping/
  running/
  walking/
```

Use the same activity name as the folder name. Try to collect at least 20-50 varied videos per class. Record different people, camera angles, backgrounds, and speeds. Do not use only one clip per class.

## 3. Train

```powershell
python train.py
```

Training creates:
- `models/cnn_lstm_model.keras`
- `models/class_names.json`

The ZIP intentionally does not include a trained model or sample dataset videos. You must train with your own labeled videos first.

## 4. Run the video-upload application

```powershell
streamlit run app.py
```

Open the local URL shown in the terminal, upload a video, and click **Predict Activity**.

## Important notes
- A prediction confidence score is not the same as model accuracy.
- A model trained on a tiny dataset may give incorrect predictions.
- Keep separate test videos that were not used for training to measure performance honestly.
- The feature extractor uses ImageNet-pretrained MobileNetV2; an internet connection may be needed the first time it downloads its weights.
