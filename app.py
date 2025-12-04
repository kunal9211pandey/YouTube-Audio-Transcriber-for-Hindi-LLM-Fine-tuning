import streamlit as st
import os
import json
import assemblyai as aai
import speech_recognition as sr
from pytubefix import YouTube
from pytubefix.exceptions import VideoUnavailable
from pydub import AudioSegment

st.set_page_config(
    page_title="YouTube Audio Transcriber",
    page_icon="🎬",
    layout="wide"
)

ASSEMBLYAI_API_KEY = os.environ.get("ASSEMBLYAI_API_KEY")
if ASSEMBLYAI_API_KEY:
    aai.settings.api_key = ASSEMBLYAI_API_KEY

AUDIO_DIR = "audio_files"
TRANSCRIPTS_DIR = "transcripts"
TRAINING_DATA_DIR = "training_data"

os.makedirs(AUDIO_DIR, exist_ok=True)
os.makedirs(TRANSCRIPTS_DIR, exist_ok=True)
os.makedirs(TRAINING_DATA_DIR, exist_ok=True)

def download_audio(url, episode_num):
    """Download audio from YouTube video using pytubefix"""
    try:
        yt = YouTube(url)
        audio_stream = yt.streams.get_audio_only()
        
        if not audio_stream:
            return None, "No audio stream available for this video"
        
        safe_title = f"episode_{episode_num}"
        output_path = audio_stream.download(
            output_path=AUDIO_DIR,
            filename=f"{safe_title}.mp4"
        )
        
        return output_path, yt.title
    except VideoUnavailable:
        return None, "Video is unavailable or private"
    except Exception as e:
        return None, str(e)

def convert_to_wav(audio_path):
    """Convert audio file to WAV format for speech recognition"""
    try:
        wav_path = audio_path.replace(".mp4", ".wav")
        audio = AudioSegment.from_file(audio_path)
        audio = audio.set_channels(1)
        audio = audio.set_frame_rate(16000)
        audio.export(wav_path, format="wav")
        return wav_path, None
    except Exception as e:
        return None, str(e)

def transcribe_with_google(audio_path, progress_callback=None):
    """
    Fallback: Transcribe audio using Google Speech Recognition (free, no API key).
    Returns full transcript without speaker labels.
    """
    try:
        wav_path, error = convert_to_wav(audio_path)
        if error or wav_path is None:
            return None, f"Audio conversion failed: {error}"
        
        recognizer = sr.Recognizer()
        audio = AudioSegment.from_wav(wav_path)
        
        chunk_length_ms = 30000
        chunks = [audio[i:i+chunk_length_ms] for i in range(0, len(audio), chunk_length_ms)]
        
        full_transcript = []
        total_chunks = len(chunks)
        
        for i, chunk in enumerate(chunks):
            chunk_path = wav_path.replace(".wav", f"_chunk_{i}.wav")
            chunk.export(chunk_path, format="wav")
            
            try:
                with sr.AudioFile(chunk_path) as source:
                    audio_data = recognizer.record(source)
                    text = recognizer.recognize_google(audio_data, language="hi-IN")
                    if text:
                        full_transcript.append(text)
            except sr.UnknownValueError:
                pass
            except sr.RequestError as e:
                full_transcript.append(f"[Recognition error]")
            finally:
                if os.path.exists(chunk_path):
                    os.remove(chunk_path)
            
            if progress_callback:
                progress_callback((i + 1) / total_chunks)
        
        if os.path.exists(wav_path):
            os.remove(wav_path)
        
        return " ".join(full_transcript), None
    except Exception as e:
        return None, str(e)

def transcribe_with_speakers(audio_path, language="hi"):
    """
    Primary: Transcribe audio using AssemblyAI with speaker diarization.
    Returns full script with speaker labels.
    """
    try:
        config = aai.TranscriptionConfig(
            speaker_labels=True,
            language_code=language
        )
        
        transcriber = aai.Transcriber()
        transcript = transcriber.transcribe(audio_path, config=config)
        
        if transcript.status == aai.TranscriptStatus.error:
            return None, None, None, f"Transcription failed: {transcript.error}"
        
        full_text = transcript.text
        
        script_lines = []
        utterances_data = []
        
        if transcript.utterances:
            for utterance in transcript.utterances:
                speaker = f"Speaker {utterance.speaker}"
                text = utterance.text
                script_lines.append(f"{speaker}: {text}")
                utterances_data.append({
                    "speaker": speaker,
                    "text": text,
                    "start": utterance.start,
                    "end": utterance.end
                })
        
        script_format = "\n\n".join(script_lines) if script_lines else full_text
        
        return full_text, script_format, utterances_data, None
    except Exception as e:
        return None, None, None, str(e)

def create_finetuning_data_with_speakers(utterances_data, episode_num, title):
    """
    Create fine-tuning dataset from speaker-labeled transcription.
    Format: JSONL with conversation pairs for Hindi LLM training.
    """
    training_samples = []
    
    for i, utterance in enumerate(utterances_data):
        sample = {
            "instruction": "Continue the Hindi dialogue appropriately based on the context.",
            "input": utterance["text"],
            "output": utterances_data[i + 1]["text"] if i + 1 < len(utterances_data) else "",
            "speaker": utterance["speaker"],
            "episode": episode_num,
            "source": title
        }
        if sample["output"]:
            training_samples.append(sample)
    
    conversation_sample = {
        "instruction": "You are a Hindi conversation assistant. Generate natural Hindi dialogue.",
        "conversations": []
    }
    for utterance in utterances_data:
        role = "user" if utterance["speaker"] in ["Speaker A", "Speaker C"] else "assistant"
        conversation_sample["conversations"].append({
            "role": role,
            "content": utterance["text"]
        })
    training_samples.append(conversation_sample)
    
    full_text_sample = {
        "instruction": "Generate a natural Hindi TV show dialogue script.",
        "input": f"Episode {episode_num} of {title}",
        "output": "\n".join([f"{u['speaker']}: {u['text']}" for u in utterances_data]),
        "episode": episode_num,
        "type": "full_script"
    }
    training_samples.append(full_text_sample)
    
    return training_samples

def create_finetuning_data_without_speakers(transcript, episode_num, title):
    """
    Create fine-tuning dataset from plain transcription (fallback mode).
    Format: JSONL for Hindi text generation training.
    """
    training_samples = []
    
    sentences = [s.strip() for s in transcript.replace("।", "।\n").split("\n") if s.strip()]
    
    for i in range(0, len(sentences) - 1, 2):
        sample = {
            "instruction": "Complete the Hindi text naturally.",
            "input": sentences[i],
            "output": sentences[i + 1] if i + 1 < len(sentences) else "",
            "episode": episode_num,
            "source": title,
            "type": "text_completion"
        }
        if sample["output"]:
            training_samples.append(sample)
    
    chunk_size = 500
    words = transcript.split()
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i+chunk_size])
        sample = {
            "instruction": "You are a Hindi language model. Generate natural Hindi text.",
            "input": f"Continue writing Hindi content about {title}",
            "output": chunk,
            "episode": episode_num,
            "type": "text_generation"
        }
        training_samples.append(sample)
    
    full_sample = {
        "instruction": "Generate a complete Hindi transcript.",
        "input": f"Transcribe episode {episode_num} of {title}",
        "output": transcript,
        "episode": episode_num,
        "type": "full_transcript"
    }
    training_samples.append(full_sample)
    
    return training_samples

def save_training_data(training_samples, episode_num, data_type="api"):
    """Save training data in JSONL format"""
    filename = f"episode_{episode_num}_{data_type}_training.jsonl"
    filepath = os.path.join(TRAINING_DATA_DIR, filename)
    
    with open(filepath, "w", encoding="utf-8") as f:
        for sample in training_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    
    return filepath

def save_transcript(transcript, script_format, episode_num, title, has_speakers=True):
    """Save both full transcript and script format to files"""
    base_filename = f"episode_{episode_num}"
    
    if has_speakers and script_format:
        script_filepath = os.path.join(TRANSCRIPTS_DIR, f"{base_filename}_script.txt")
        with open(script_filepath, "w", encoding="utf-8") as f:
            f.write(f"Episode {episode_num}: {title}\n")
            f.write("Full Script with Speaker Labels\n")
            f.write("=" * 60 + "\n\n")
            f.write(script_format)
    else:
        script_filepath = None
    
    full_filepath = os.path.join(TRANSCRIPTS_DIR, f"{base_filename}_full.txt")
    with open(full_filepath, "w", encoding="utf-8") as f:
        f.write(f"Episode {episode_num}: {title}\n")
        f.write("Full Transcript (Plain Text)\n")
        f.write("=" * 60 + "\n\n")
        f.write(transcript)
    
    return script_filepath, full_filepath

def process_episode(url, episode_num, progress_container, use_fallback=False):
    """Process a single episode: download and transcribe"""
    result = {
        "episode": episode_num,
        "url": url,
        "title": None,
        "transcript": None,
        "script_format": None,
        "script_file": None,
        "full_file": None,
        "training_file": None,
        "audio_file": None,
        "error": None,
        "method": None
    }
    
    with progress_container:
        st.write(f"**Episode {episode_num}:** Downloading audio from YouTube...")
        audio_path, title_or_error = download_audio(url, episode_num)
        
        if audio_path is None:
            result["error"] = f"Download failed: {title_or_error}"
            st.error(result["error"])
            return result
        
        result["title"] = title_or_error
        result["audio_file"] = audio_path
        st.success(f"Downloaded: {title_or_error}")
        
        if not use_fallback and ASSEMBLYAI_API_KEY:
            st.write(f"**Episode {episode_num}:** Transcribing with speaker identification...")
            st.write("(Using AssemblyAI - Hindi with speaker diarization)")
            st.info("This may take several minutes for long episodes...")
            
            transcript, script_format, utterances_data, error = transcribe_with_speakers(audio_path, language="hi")
            
            if transcript is not None:
                result["transcript"] = transcript
                result["script_format"] = script_format
                result["method"] = "api_with_speakers"
                
                script_file, full_file = save_transcript(
                    transcript, script_format, episode_num, result["title"], has_speakers=True
                )
                result["script_file"] = script_file
                result["full_file"] = full_file
                
                if utterances_data:
                    training_samples = create_finetuning_data_with_speakers(
                        utterances_data, episode_num, result["title"]
                    )
                    result["training_file"] = save_training_data(training_samples, episode_num, "api")
                
                st.success("Transcription complete with speaker identification!")
                return result
            else:
                st.warning(f"AssemblyAI failed: {error}. Trying fallback method...")
        
        st.write(f"**Episode {episode_num}:** Using fallback transcription...")
        st.write("(Google Speech Recognition - Hindi, without speaker labels)")
        
        transcription_progress = st.progress(0)
        
        def update_progress(value):
            transcription_progress.progress(value)
        
        transcript, error = transcribe_with_google(audio_path, update_progress)
        
        if transcript is None or transcript.strip() == "":
            result["error"] = f"Transcription failed: {error or 'No speech detected'}"
            st.error(result["error"])
            return result
        
        result["transcript"] = transcript
        result["script_format"] = None
        result["method"] = "fallback_no_speakers"
        
        script_file, full_file = save_transcript(
            transcript, None, episode_num, result["title"], has_speakers=False
        )
        result["full_file"] = full_file
        
        training_samples = create_finetuning_data_without_speakers(
            transcript, episode_num, result["title"]
        )
        result["training_file"] = save_training_data(training_samples, episode_num, "fallback")
        
        st.success("Transcription complete (fallback mode - no speaker labels)")
    
    return result

st.title("YouTube Audio Transcriber")
st.markdown("### Taarak Mehta Ka Ooltah Chashmah - Episodes 1-5")
st.markdown("#### Full Script with Speaker Identification (For AI Fine-tuning)")
st.markdown("---")

api_available = bool(ASSEMBLYAI_API_KEY)

if api_available:
    st.success("AssemblyAI connected! Speaker diarization available.")
else:
    st.warning("AssemblyAI API key not found. Using fallback mode (no speaker labels).")
    st.markdown("""
    **For speaker identification, add AssemblyAI API key:**
    1. Go to [AssemblyAI](https://www.assemblyai.com/) and sign up (free)
    2. You'll get **$50 free credits** (~33 hours)
    3. Add to Secrets tab as `ASSEMBLYAI_API_KEY`
    """)

st.info("""
**Output Formats:**
- **With API:** Speaker A: Dialogue... | Speaker B: Response...
- **Fallback:** Full end-to-end transcript (no speakers)
- **Training Data:** JSONL format ready for LLM fine-tuning
""")

st.markdown("#### Enter YouTube URLs for Episodes 1-5")

episode_urls = {}

for i in range(1, 6):
    episode_urls[i] = st.text_input(
        f"Episode {i} URL",
        key=f"ep_{i}",
        placeholder="https://www.youtube.com/watch?v=..."
    )

st.markdown("---")

valid_urls = {k: v for k, v in episode_urls.items() if v.strip()}

if valid_urls:
    st.info(f"Ready to process {len(valid_urls)} episode(s)")

col1, col2, col3 = st.columns([1, 1, 3])

with col1:
    process_btn = st.button("Start Processing", type="primary", disabled=len(valid_urls) == 0)

with col2:
    force_fallback = st.checkbox("Force Fallback Mode", help="Use Google Speech Recognition even if API is available")

if process_btn and valid_urls:
    st.markdown("---")
    st.markdown("### Processing Progress")
    
    results = []
    overall_progress = st.progress(0)
    
    for idx, (episode_num, url) in enumerate(valid_urls.items()):
        progress_container = st.container()
        result = process_episode(url, episode_num, progress_container, use_fallback=force_fallback)
        results.append(result)
        overall_progress.progress((idx + 1) / len(valid_urls))
        st.markdown("---")
    
    st.markdown("### Results")
    
    successful = [r for r in results if r["transcript"] is not None]
    failed = [r for r in results if r["error"] is not None]
    
    if successful:
        st.success(f"Successfully transcribed {len(successful)} episode(s)!")
    if failed:
        st.error(f"Failed to process {len(failed)} episode(s)")
    
    for result in results:
        with st.expander(
            f"Episode {result['episode']}: {result['title'] or 'Processing Failed'}", 
            expanded=result["transcript"] is not None
        ):
            if result["transcript"]:
                method_label = "With Speakers (API)" if result["method"] == "api_with_speakers" else "Fallback (No Speakers)"
                st.markdown(f"**Method:** {method_label}")
                
                if result["script_format"]:
                    st.markdown("### Full Script with Speakers")
                    st.text_area(
                        "Complete dialogue script",
                        result["script_format"],
                        height=400,
                        key=f"script_{result['episode']}"
                    )
                
                st.markdown("### Full Transcript")
                st.text_area(
                    "Plain text transcript",
                    result["transcript"],
                    height=300,
                    key=f"transcript_{result['episode']}"
                )
                
                st.markdown("### Download Files")
                cols = st.columns(3)
                
                with cols[0]:
                    if result["script_file"]:
                        with open(result["script_file"], "r", encoding="utf-8") as f:
                            st.download_button(
                                label="Script (Speakers)",
                                data=f.read(),
                                file_name=f"episode_{result['episode']}_script.txt",
                                mime="text/plain",
                                key=f"download_script_{result['episode']}"
                            )
                
                with cols[1]:
                    if result["full_file"]:
                        with open(result["full_file"], "r", encoding="utf-8") as f:
                            st.download_button(
                                label="Full Transcript",
                                data=f.read(),
                                file_name=f"episode_{result['episode']}_full.txt",
                                mime="text/plain",
                                key=f"download_full_{result['episode']}"
                            )
                
                with cols[2]:
                    if result["training_file"]:
                        with open(result["training_file"], "r", encoding="utf-8") as f:
                            st.download_button(
                                label="Training Data (JSONL)",
                                data=f.read(),
                                file_name=f"episode_{result['episode']}_training.jsonl",
                                mime="application/jsonl",
                                key=f"download_training_{result['episode']}"
                            )
            else:
                st.error(f"Error: {result['error']}")
    
    all_training_files = [r["training_file"] for r in results if r["training_file"]]
    if all_training_files:
        st.markdown("### Combined Training Dataset")
        combined_data = []
        for tf in all_training_files:
            with open(tf, "r", encoding="utf-8") as f:
                for line in f:
                    combined_data.append(line)
        
        combined_filepath = os.path.join(TRAINING_DATA_DIR, "combined_training.jsonl")
        with open(combined_filepath, "w", encoding="utf-8") as f:
            f.writelines(combined_data)
        
        with open(combined_filepath, "r", encoding="utf-8") as f:
            st.download_button(
                label="Download All Training Data (Combined JSONL)",
                data=f.read(),
                file_name="hindi_finetuning_data.jsonl",
                mime="application/jsonl",
                key="download_combined"
            )

if st.sidebar.checkbox("Show Existing Files"):
    st.sidebar.markdown("### Transcripts")
    if os.path.exists(TRANSCRIPTS_DIR):
        files = sorted([f for f in os.listdir(TRANSCRIPTS_DIR) if f.endswith(".txt")])
        for tf in files:
            filepath = os.path.join(TRANSCRIPTS_DIR, tf)
            with open(filepath, "r", encoding="utf-8") as f:
                st.sidebar.download_button(
                    label=tf, data=f.read(), file_name=tf, 
                    mime="text/plain", key=f"sidebar_{tf}"
                )
    
    st.sidebar.markdown("### Training Data")
    if os.path.exists(TRAINING_DATA_DIR):
        files = sorted([f for f in os.listdir(TRAINING_DATA_DIR) if f.endswith(".jsonl")])
        for tf in files:
            filepath = os.path.join(TRAINING_DATA_DIR, tf)
            with open(filepath, "r", encoding="utf-8") as f:
                st.sidebar.download_button(
                    label=tf, data=f.read(), file_name=tf,
                    mime="application/jsonl", key=f"sidebar_training_{tf}"
                )

st.sidebar.markdown("---")
st.sidebar.markdown("### About")
st.sidebar.markdown("""
**YouTube Audio Transcriber**
For Hindi LLM Fine-tuning

**Features:**
- Speaker diarization (API mode)
- Fallback transcription (free)
- JSONL training data export
- Hindi language support

**Training Data Formats:**
- With Speakers: Conversation pairs
- Without Speakers: Text completion
""")
