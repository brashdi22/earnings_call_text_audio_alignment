from pipeline.utils import *
from pipeline.transcript_preprocesser import TranscriptProcessor
from pipeline.transcript_aligner import TranscriptAligner
import os
from pipeline.models_manager import ModelsManager
# import tqdm
from tqdm import tqdm
import argparse
import torch


def main(audio_files_dir, transcripts_dir):
    results = {}
    done_files = load_done_files()

    audio_files_to_process = [
        file for file in os.listdir(audio_files_dir) 
        if file.endswith('.mp3') and file not in done_files
    ]

    with tqdm(total=len(audio_files_to_process), desc='Processing audio files') as pbar:
        for i, audio_file_name in enumerate(audio_files_to_process):
            audio_file_path = os.path.join(audio_files_dir, audio_file_name)
            try:
                transcript_path = construct_transcript_filepath(audio_file_path, transcripts_dir)
                if not os.path.exists(transcript_path):
                    print(f'Transcript file {transcript_path} does not exist for audio file {audio_file_path}. Skipping.')
                    continue
                
                pbar.set_description(f'Processing transcript for {os.path.basename(audio_file_path)}')
                processed_transcript = transcript_processor.process(transcript_path)     # This saves the processed transcript in the 'processed_transcripts' directory
                processed_transcript_path = os.path.basename(transcript_path).replace('.pdf', '_processed.json')
                processed_transcript_path = os.path.join('processed_transcripts', processed_transcript_path)

                # # Note: before proceeding to alignment, you might want to check if the transcript was processed correctly
                # if len(transcript_processor.participants) == 1:  # Only operator detected
                #     print(f'Only operator detected in transcript {transcript_path}. Skipping.')
                #     continue

                # WhisperX alignment will be saved in 'whisperx_segments' directory, 
                # while the time-stamped transcript will be saved in the same 'processed_transcript' file
                transcript_aligner.align(audio_file_path, processed_transcript, output_path=processed_transcript_path, pbar=pbar)

                # Apply the ser models to the audio segments
                pbar.set_description(f'Applying SER to {os.path.basename(audio_file_path)}')
                process_cc(audio_file_path, processed_transcript_path, models_manager)

                # Store the name of the processed audio file in the record of processed files 
                append_name_to_txt_file(audio_file_path)

                # This is because tqdm doesn't work properly in Google Colab (even the notebook tqdm version because I ran the .py file from colab).
                # Uncomment the following line if needed
                # print(f'Finished processing file {i+1} of out {len(audio_files_to_process)} files. ({os.path.basename(audio_file_path)})')

            except Exception as e:
                print(f'Error processing {audio_file_name}: {e}')

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        'audio_files_dir',
        help='Directory containing audio files to process'
    )
    parser.add_argument(
        'transcripts_dir',
        help='Directory containing pdf transcripts'
    )
    parser.add_argument(
        '--whisperx_model',
        default='turbo',
        help='Whisper model to use (default: turbo)'
    )
    parser.add_argument(
        '--whisperx_batch_size',
        type=int,
        default=16,
        help='Batch size for WhisperX transcription (default: 16)'
    )
    args = parser.parse_args()

    if not os.path.exists(args.transcripts_dir):
        raise FileNotFoundError(f'The directory {args.transcripts_dir} does not exist.')
    if not os.path.exists(args.audio_files_dir):
        raise FileNotFoundError(f'The directory {args.audio_files_dir} does not exist.')
    

    print('CUDA available:', torch.cuda.is_available())

    print('Loading models...')
    models_manager = ModelsManager()

    print('Initialising transcript processor...')
    transcript_processor = TranscriptProcessor()

    print('Initialising transcript aligner...')
    transcript_aligner = TranscriptAligner(whisperx_model=args.whisperx_model, batch_size=args.whisperx_batch_size, save_whisperx_segments=True)

    # Main processing loop
    print('Starting processing...')
    main(args.audio_files_dir, args.transcripts_dir)