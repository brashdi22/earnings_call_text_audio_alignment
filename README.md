# Audio Transcript Alignment

- I used Python 3.12 in Linux to run my code, but it should work in other environments.
- The older whisperx versions don't support the `turbo` model.

---

## Prerequisites

### Install FFmpeg

```bash
sudo apt update
sudo apt install ffmpeg
```
---

## Setup & Usage

### 1. Prepare the environment
```bash
# Create a virtual environment to avoid conflicts dependencies
python3.12 -m venv venv
source venv/bin/activate

# Install required packages
pip install -r requirements.txt
```

---

### 2. Run the main script

```bash
python main.py <audio_dir> <transcripts_dir>   
# Example: python main.py audio_files transcripts
```

**Or to set the optional WhisperX parameters:**

```bash
python main.py <audio_dir> <transcripts_dir> --whisperx_model <whisperx_model> --whisperx_batch_size <whisperx_batch_size>
# Example: python main.py audio_files transcripts --whisperx_model turbo --whisperx_batch_size 16
```

**Defaults:**
- `whisperx_model = 'turbo'`
- `whisperx_batch_size = 16`

