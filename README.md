# YouTube Audio Transcriber for Hindi LLM Fine-tuning

A Python-based application that downloads YouTube audio and transcribes it with speaker identification. Designed for creating Hindi language training datasets for AI/LLM fine-tuning.

## Features

- **YouTube Audio Download**: Uses pytubefix for reliable audio extraction
- **Speaker Diarization**: Identifies who is speaking (Speaker A, Speaker B, etc.)
- **Hindi Language Support**: Optimized for Hindi transcription
- **Fallback Mode**: Google Speech Recognition when API unavailable
- **Training Data Export**: JSONL format ready for LLM fine-tuning
- **Web Interface**: Easy-to-use Streamlit UI

## Requirements

```
streamlit>=1.52.0
pytubefix>=10.0.0
assemblyai>=0.48.0
SpeechRecognition>=3.14.0
pydub>=0.25.0
```

**System Dependencies:**
- Python 3.11+
- FFmpeg (for audio processing)

## Installation (Local)

1. **Clone the repository**
```bash
git clone <your-repo-url>
cd youtube-audio-transcriber
```

2. **Install Python dependencies**
```bash
pip install streamlit pytubefix assemblyai SpeechRecognition pydub
```

3. **Install FFmpeg**
- **Ubuntu/Debian:** `sudo apt install ffmpeg`
- **macOS:** `brew install ffmpeg`
- **Windows:** Download from https://ffmpeg.org/download.html

4. **Set up API key (optional but recommended)**
```bash
export ASSEMBLYAI_API_KEY="your-api-key-here"
```
Get free API key at: https://www.assemblyai.com/ ($50 free credits)

5. **Run the application**
```bash
streamlit run app.py --server.port 5000
```

6. **Open in browser**
```
http://localhost:5000
```

## Usage

1. Open the web interface
2. Paste YouTube URLs for episodes (1-5 slots available)
3. Click "Start Processing"
4. Wait for download and transcription
5. Download transcript files and training data

## Output Files

### Transcripts Directory (`transcripts/`)
- `episode_X_script.txt` - Script with speaker labels
- `episode_X_full.txt` - Plain text transcript

### Training Data Directory (`training_data/`)
- `episode_X_api_training.jsonl` - With speaker data
- `episode_X_fallback_training.jsonl` - Without speakers
- `combined_training.jsonl` - All episodes combined

## Training Data Format

### With Speaker Diarization (API Mode)

```json
{
  "instruction": "Continue the Hindi dialogue appropriately based on the context.",
  "input": "Speaker A ka dialogue",
  "output": "Speaker B ka response",
  "speaker": "Speaker A",
  "episode": 1,
  "source": "Episode Title"
}
```

**Conversation Format:**
```json
{
  "instruction": "You are a Hindi conversation assistant.",
  "conversations": [
    {"role": "user", "content": "Dialogue 1"},
    {"role": "assistant", "content": "Response 1"},
    {"role": "user", "content": "Dialogue 2"}
  ]
}
```

**Full Script Format:**
```json
{
  "instruction": "Generate a natural Hindi TV show dialogue script.",
  "input": "Episode 1 of Show Name",
  "output": "Speaker A: Dialogue...\nSpeaker B: Response...",
  "type": "full_script"
}
```

### Without Speaker Diarization (Fallback Mode)

**Text Completion:**
```json
{
  "instruction": "Complete the Hindi text naturally.",
  "input": "First sentence",
  "output": "Next sentence",
  "type": "text_completion"
}
```

**Text Generation:**
```json
{
  "instruction": "You are a Hindi language model.",
  "input": "Continue writing Hindi content",
  "output": "Full text chunk...",
  "type": "text_generation"
}
```

**Full Transcript:**
```json
{
  "instruction": "Generate a complete Hindi transcript.",
  "input": "Transcribe episode X",
  "output": "Complete transcript text...",
  "type": "full_transcript"
}
```

## Fine-tuning Your Model

### Using the Training Data

1. **Download the JSONL file** from the app
2. **Load in your training script:**

```python
import json

training_data = []
with open("hindi_finetuning_data.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        training_data.append(json.loads(line))

print(f"Total samples: {len(training_data)}")
```

### For Different Fine-tuning Frameworks

**Hugging Face Transformers:**
```python
from datasets import Dataset

dataset = Dataset.from_json("hindi_finetuning_data.jsonl")
```

**OpenAI Fine-tuning:**
```python
# Convert to OpenAI format
openai_format = []
for sample in training_data:
    if "conversations" in sample:
        openai_format.append({
            "messages": [
                {"role": "system", "content": sample["instruction"]},
                *sample["conversations"]
            ]
        })
```

**LLaMA/Alpaca Format:**
```python
# Already compatible with instruction/input/output format
# Use directly for Alpaca-style fine-tuning
```

## API Modes

| Mode | API Required | Speaker Labels | Cost |
|------|--------------|----------------|------|
| AssemblyAI | Yes | Yes | $50 free credits |
| Fallback (Google) | No | No | Free |

## Troubleshooting

**"Video unavailable" error:**
- Check if video is public and accessible
- Try a different video URL

**"Transcription failed" error:**
- API key may be invalid or expired
- Check your AssemblyAI credit balance
- App will automatically try fallback mode

**Audio conversion issues:**
- Make sure FFmpeg is installed
- Check audio file permissions

## File Structure

```
/
├── app.py                 # Main Streamlit application
├── audio_files/           # Downloaded audio (auto-created)
├── transcripts/           # Transcript files (auto-created)
├── training_data/         # JSONL training files (auto-created)
├── .streamlit/
│   └── config.toml        # Streamlit configuration
├── README.md              # This file
└── replit.md              # Replit-specific docs
```

## License

MIT License - Feel free to use for your AI training projects!

## Credits

- **AssemblyAI** - Speech-to-text with speaker diarization
- **pytubefix** - YouTube audio download
- **Streamlit** - Web interface
- **Google Speech Recognition** - Fallback transcription
