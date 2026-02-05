## Setup (Ubuntu)

### System deps
sudo apt update
sudo apt install -y ffmpeg portaudio19-dev libsndfile1 libgl1

### Python env
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

### Run
streamlit run app.py
