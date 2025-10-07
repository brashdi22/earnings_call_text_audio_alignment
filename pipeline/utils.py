import torchaudio
import torch
import numpy as np
import re
import json
import os

def parse_filename(filename):
    """Parse the filename to extract company, date, and language.
    
    The filename format is expected to be:
    <company>_Audio Transcript_<date>_<language>.mp3
    """
    match = re.match(r'^(.*?)_Audio Transcript_(.*?)_(\w+)\.mp3$', filename)
    if match:
        return match.groups()
    else:
        return None, None, None


def load_and_process_mp3(mp3_path, target_sample_rate=16000):
    waveform, sample_rate = torchaudio.load(mp3_path)

    # Convert to mono
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)

    # Resample
    if sample_rate != target_sample_rate:
        resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=target_sample_rate)
        waveform = resampler(waveform)

    return waveform.squeeze().numpy().astype(np.float32)


def save_json(data, file_path):
    """Save data to a JSON file, converting non-serializable types."""
    data = convert_to_serializable(data)
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def convert_to_serializable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(v) for v in obj]
    elif isinstance(obj, (np.float32, np.float64, np.int32, np.int64)):
        return obj.item()
    else:
        return obj


def construct_transcript_filepath(audio_file_path, transcripts_dir):
    company, date, language = parse_filename(os.path.basename(audio_file_path))
    if not company or not date or not language:
        return None

    return os.path.join(transcripts_dir, f'{company.lower()}_earnings call_{date}_{language.lower()}.pdf')


def load_done_files(txt_file_path='processed_audio_files.txt'):
    """Load the list of already processed audio files from a text file."""
    if not os.path.exists(txt_file_path):
        return set()

    with open(txt_file_path, 'r', encoding='utf-8') as f:
        done_files = {line.strip() for line in f if line.strip()}

    return done_files


def append_name_to_txt_file(audio_file_path, txt_file_path='processed_audio_files.txt'):
    with open(txt_file_path, 'a', encoding='utf-8') as f:
        f.write(f'{os.path.basename(audio_file_path)}\n')


def extract_audio_segment(start, end, waveform, sample_rate=16000):
    start_sample = int(start * sample_rate)
    end_sample = int(end * sample_rate)
    return waveform[start_sample:end_sample]


def process_cc(audio_file_path, transcript_file_path, models_manager, min_segment_length=0.5):
    """Process the audio waveform and transcript file to extract speaker segments."""
    try:
        transcript_data = load_json(transcript_file_path)
        if not transcript_data:
            print(f'No transcript data found in {transcript_file_path}. Skipping.')
            return
        
        audio_wav = load_and_process_mp3(audio_file_path)
        if audio_wav is None:
            print(f'Failed to load audio file {audio_file_path}. Skipping.')
            return

        
        # For each block in the transcript, for each 'sentence' in 'sentences' in the block
        for block in transcript_data:
            if block.get('speaker_type') == 'operator':
                continue
            for sentence in block.get('sentences', []):
                if sentence.get('start') is None or sentence.get('end') is None \
                    or (sentence.get('end') - sentence.get('start')) < min_segment_length:
                    continue

                audio_segment = extract_audio_segment(sentence.get('start'), sentence.get('end'), audio_wav)
                results = models_manager.apply_models(audio_segment)

                sentence['ser_results'] = results

        save_json(transcript_data, transcript_file_path)

    except Exception as e:
        print(f'Error processing CC: {e}')
