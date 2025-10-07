import whisperx
import json
import re
import torch
import Levenshtein
import os

class TranscriptAligner:
    """
    This class transcribes an audio file and produces a word-level timestamps using WhisperX. Then it
    calls the Timestamper class to align the original transcript with the WhisperX segments.

    Args:
        - whisperx_model (str): The WhisperX model to use for transcription. Default is 'turbo'.
        - batch_size (int): The batch size for WhisperX transcription. Default is 16.
        - save_whisperx_segments (bool): Whether to save the raw WhisperX segments to a JSON file. Default is False.

    """
    def __init__(self, whisperx_model='turbo', batch_size=16, save_whisperx_segments=False):
        self.batch_size = batch_size
        self.save_whisperx_segments = save_whisperx_segments
        self.timestamper = Timestamper(
            max_segment_merge=5,
            similarity_threshold=85,
            edit_distance_weight=0.7,
            token_similarity_weight=0.3,
            second_pass_threshold=50,
            word_level_threshold=65,
            min_overlap_tokens=2,
            lookahead=20
        )

        self._load_models(whisperx_model)

    def _load_models(self, whisperx_model):
        self.device, self.compute_type = ('cuda', 'float16') if torch.cuda.is_available() else ('cpu', 'float32')
        self.transcriber = whisperx.load_model(whisperx_model, self.device, compute_type=self.compute_type)
        self.aligner, self.aligner_metadata = whisperx.load_align_model(language_code='en', device=self.device)

    def align(self, audio_path, original_transcript, output_path=None, pbar=None):
        """
        Main method which aligns the original transcript with the audio file.

        Args:
            - audio_path (str): Path to the audio file to be transcribed and aligned.
            - original_transcript (list): The original transcript as a list of dictionaries. Each dictionary
                corresponds to a speaker block and it contains 'section' ('presentation'/'qa'), 'speaker_type'
                ('executive'/'analyst'/'attendee'), 'position' (job title of speaker), 'name', and 'sentences'
                (list of sentences).
            - output_path (str, optional): Path to save the aligned transcript as a JSON file. If None, the
                aligned transcript will not be saved to a file.
            - pbar (tqdm.tqdm, optional): A tqdm progress bar instance for updating progress. If None, no
                progress updates will be made.
        """
        whisperx_segments = self._transcribe(audio_path, pbar=pbar)

        if pbar:
            pbar.set_description(f'Timestamping {os.path.basename(audio_path)}')
        aligned_segments = self.timestamper.timestamp(original_transcript, whisperx_segments)

        if aligned_segments and output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(aligned_segments, f, indent=2)

        return aligned_segments

    def _transcribe(self, audio_path, pbar=None):
        if pbar:
            pbar.set_description(f'Transcribing {os.path.basename(audio_path)}')
        result = self.transcriber.transcribe(audio_path, language='en', batch_size=self.batch_size)

        if pbar:
            pbar.set_description(f'Aligning words for {os.path.basename(audio_path)}')
        aligned_result = whisperx.align(result['segments'], self.aligner, self.aligner_metadata, audio_path, self.device)

        if self.save_whisperx_segments:
            self._save_whisperx_segments(aligned_result['segments'], audio_path)

        return aligned_result['segments']
    
    def _save_whisperx_segments(self, segments, audio_path):
        os.makedirs('whisperx_segments', exist_ok=True)
        base_name = os.path.basename(audio_path).replace('.mp3', '')
        output_path = os.path.join('whisperx_segments', f'{base_name}_whisperx_segments.json')
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(segments, f, indent=2)


class Timestamper:
    """
    This class is used as part of the TranscriptAligner class. It aligns the original transcript with the WhisperX segments
    to produce word-level timestamps. It uses a combination of edit distance and token similarity to find the best matches 
    between the original transcript and the WhisperX segments.

    The class takes advantage of the fact that WhisperX segments are close to the sentence-tokenised transcript. It does
    two passes:
    1. First pass matches whole sentences to WhisperX segments (1:n) based on a combination of edit distance
       and token similarity.
    2. Second pass attempts to match any unmatched sentences using word-level boundaries and interpolation.

    Finally, it post-processes the results to split long sentences into smaller ones and merge short sentences
    to the neighbouring segments.

    Args:
        - max_segment_merge (int): Maximum number of WhisperX segments to merge when searching for matches in the (first pass). Default is 5.
        - similarity_threshold (float): Minimum combined similarity score to consider a match valid (first pass). Default is 85.
        - min_overlap_tokens (int): Minimum number of overlapping tokens to consider token similarity (first pass). Default is 2.
        - lookahead (int): Number of WhisperX segments to look ahead when searching for matches (first pass). This allows to skip sentences 
                           that appear in the audio but not in the transcript (eg. operator instructions). Default is 20.
        - edit_distance_weight (float): Weight for the edit distance score in the combined score (first pass). Default is 0.7.
        - token_similarity_weight (float): Weight for the token similarity score in the combined score (first pass). Default is 0.3.
        - second_pass_threshold (float): Minimum score threshold to attempt word-level matching (second pass). Default is 50.
        - word_level_threshold (float): Minimum token similarity score for word-level matching to be considered valid (second pass). Default is 65.
    """
    def __init__(self, max_segment_merge=5, similarity_threshold=85, 
                 min_overlap_tokens=2, lookahead=20,
                 edit_distance_weight=0.7, token_similarity_weight=0.3, 
                 second_pass_threshold=50, word_level_threshold=65):

        self.max_segment_merge = max_segment_merge
        self.similarity_threshold = similarity_threshold
        self.min_overlap_tokens = min_overlap_tokens
        self.lookahead = lookahead
        
        # Scoring parameters
        self.edit_distance_weight = edit_distance_weight
        self.token_similarity_weight = token_similarity_weight
        
        # Second pass parameters
        self.second_pass_threshold = second_pass_threshold
        self.word_level_threshold = word_level_threshold

    def timestamp(self, original_transcript, whisper_segments):
        """
        This is the main method which timestamps the original transcript using WhisperX segments
        
        Args:
            - original_transcript (list): The original transcript as a list of dictionaries. Each dictionary
                corresponds to a speaker block and it contains 'section' ('presentation'/'qa'), 'speaker_type'
                ('executive'/'analyst'/'attendee'), 'position' (job title of speaker), 'name', and 'sentences'
                (list of sentences).

            - whisper_segments (list): The WhisperX segments to align with the transcript. This is a list of
                dictionaries, each containing 'start', 'end', 'text', and 'words' (list of words with their
                timing information: 'word', 'start', 'end', 'score').
        """
        # First pass - segment-level matching
        results_flat = self._first_pass_matching(original_transcript, whisper_segments)

        # Second pass - word-level matching and interpolation
        results_flat = self._second_pass_matching(results_flat, whisper_segments)

        # Fallback if the unmatched percentage is too high (more than 5%)
        results_flat = self._reverse_matching_fallback(results_flat, whisper_segments, unmatch_threshold=0.05)

        # Convert the flat results back to original structure
        final_output = self._reconstruct_original_structure(results_flat, original_transcript)

        # Post-processing: split long sentences and merge short sentences
        final_output = self._post_process_timing(final_output, whisper_segments, max_duration=12, min_duration=1, max_gap=0.7)
        
        return final_output

    def _flatten_transcript(self, original_transcript):
        sentences = []
        for block_idx, speaker_block in enumerate(original_transcript):
            for sent_idx, sent in enumerate(speaker_block['sentences']):
                sentences.append({
                    'text': sent,
                    'block_idx': block_idx,
                    'sent_idx': sent_idx,
                    'flat_idx': len(sentences)
                })
        return sentences

    def _normalize(self, text):
        text = text.lower()
        text = re.sub(r'\[.*?\]', '', text)   # remove bracketed phrases
        text = re.sub(r'[^\w\s]', '', text)   # remove punctuation
        return text.strip()

    def _calculate_edit_distance_score(self, text1, text2):
        if not text1 or not text2:
            return 0

        edit_distance = Levenshtein.distance(text1, text2)

        # Normalise
        max_len = max(len(text1), len(text2))
        similarity_ratio = 1 - (edit_distance / max_len)
        
        return similarity_ratio * 100

    def _calculate_token_similarity_score(self, trans_tokens, whisper_tokens):
        if not trans_tokens or not whisper_tokens:
            return 0
        
        overlap = trans_tokens & whisper_tokens
        if len(overlap) < self.min_overlap_tokens:
            return 0
        
        precision = len(overlap) / len(trans_tokens)
        recall = len(overlap) / len(whisper_tokens)
        return (precision ** 1.2) * recall * 100

    def _calculate_combined_score(self, trans_text, whisper_text, trans_tokens, whisper_tokens):
        token_score = self._calculate_token_similarity_score(trans_tokens, whisper_tokens)
        edit_score = self._calculate_edit_distance_score(trans_text, whisper_text)
        
        combined_score = (self.token_similarity_weight * token_score + 
                         self.edit_distance_weight * edit_score)
        
        return combined_score, token_score, edit_score

    def _first_pass_matching(self, original_transcript, whisper_segments):
        """
        Performs the first pass (segment-level matching) to match sentences to WhisperX segments based on combined score of
        token similarity and edit distance.

        A sentence from the transcript can correspond to multiple WhisperX segments (1:n). For example, a long sentence in 
        the transcript may be split across several segments in the audio. The algorithm calculates the similarity score between
        the transcript sentence and the WhisperX segment at the current cursor position. Then it merges the current segment with
        the next segment (and up to self.max_segment_merge) and calculates the similarity scores as well. Then the cursor advances
        to the next segment and the process repeats. Finally, if the best score is above the similarity threshold, the sentence is
        aligned with the corresponding WhisperX segment(s).
        """
        results_flat = []   # To hold the alignment results (sentences with timestamps)
        whisper_cursor = 0
        num_segments = len(whisper_segments)

        transcript_sentences = self._flatten_transcript(original_transcript)

        for sentence in transcript_sentences:
            raw_text = sentence['text'].strip()
            norm_trans = self._normalize(raw_text)
            trans_tokens = set(norm_trans.split())
            block_idx = sentence['block_idx']
            sent_idx = sentence['sent_idx']
            flat_idx = sentence['flat_idx']

            # "[operator instructions]" in the transcript corresponds to multiple spoken sentences in the audio.
            # We don't align them directly, instead we mark them as placeholders then interpolate timings later.
            if raw_text.lower() == '[operator instructions]':
                results_flat.append({
                    'block_idx': block_idx,
                    'sent_idx': sent_idx,
                    'flat_idx': flat_idx,
                    'sentence': raw_text,
                    'start': None,
                    'end': None,
                    'score': 0,
                    'token_score': 0,
                    'edit_score': 0,
                    'source': 'placeholder'
                })
                continue

            best_score = 0
            best_token_score = 0
            best_edit_score = 0
            best_span = None
            start_idx = whisper_cursor
            max_start = min(whisper_cursor + self.lookahead, num_segments)

            while start_idx < max_start:
                if start_idx < num_segments:
                    single_seg = whisper_segments[start_idx]
                    norm_single = self._normalize(single_seg['text'])
                    single_tokens = set(norm_single.split())
                    
                    combined_score, token_score, edit_score = self._calculate_combined_score(
                        norm_trans, norm_single, trans_tokens, single_tokens)
                    
                    if combined_score > best_score:
                        best_score = combined_score
                        best_token_score = token_score
                        best_edit_score = edit_score
                        best_span = (start_idx, start_idx + 1)

                for merge_end in range(start_idx + 1, min(start_idx + self.max_segment_merge + 1, num_segments + 1)):
                    merged = whisper_segments[start_idx:merge_end]

                    merged_text = ' '.join(seg['text'] for seg in merged)
                    norm_merged = self._normalize(merged_text)
                    merged_tokens = set(norm_merged.split())
                    
                    combined_score, token_score, edit_score = self._calculate_combined_score(
                        norm_trans, norm_merged, trans_tokens, merged_tokens)

                    if combined_score > best_score:
                        best_score = combined_score
                        best_token_score = token_score
                        best_edit_score = edit_score
                        best_span = (start_idx, merge_end)

                start_idx += 1

            if best_score >= self.similarity_threshold and best_span:
                start_idx, end_idx = best_span
                start_time = whisper_segments[start_idx]['words'][0]['start']
                end_time = whisper_segments[end_idx - 1]['words'][-1]['end']
                whisper_cursor = end_idx

                results_flat.append({
                    'block_idx': block_idx,
                    'sent_idx': sent_idx,
                    'flat_idx': flat_idx,
                    'sentence': raw_text,
                    'start': start_time,
                    'end': end_time,
                    'score': round(best_score, 2),
                    'token_score': round(best_token_score, 2),
                    'edit_score': round(best_edit_score, 2),
                    'source': f'first_pass_{end_idx - start_idx}_segments'
                })
            else:
                results_flat.append({
                    'block_idx': block_idx,
                    'sent_idx': sent_idx,
                    'flat_idx': flat_idx,
                    'sentence': raw_text,
                    'start': None,
                    'end': None,
                    'score': round(best_score, 2),
                    'token_score': round(best_token_score, 2),
                    'edit_score': round(best_edit_score, 2),
                    'source': 'unmatched'
                })

        return results_flat

    def _second_pass_matching(self, results_flat, whisper_segments):
        """
        Perform second pass to match unmatched sentences using word-level alignment, 
        starting with longest sentences first.

        For speed and accuracy, we only consider words that are not already used in 
        matched sentences. Also, given that the sentences in the transcript are in 
        chronological order, we only consider words that lie between the timings of
        the nearest matched sentences before and after the unmatched sentence.
        """

        all_words = self._extract_all_words_with_times(whisper_segments)
        
        # Group unmatched sentences by length and Sort by word count (longest sentences first)
        unmatched_sentences = []
        for i, sentence in enumerate(results_flat):
            if sentence['start'] is None and sentence['source'] != 'placeholder':
                sentence_text = self._normalize(sentence['sentence'])
                sentence_words = sentence_text.split()
                if sentence_words:
                    unmatched_sentences.append({
                        'index': i, # keeps track of original position in results_flat before sorting
                        'result': sentence,
                        'sentence_text': sentence_text,
                        'sentence_words': sentence_words,
                        'word_count': len(sentence_words)
                    })
        unmatched_sentences.sort(key=lambda x: x['word_count'], reverse=True)
        
        # Keep track of which WhisperX words have been used
        used_word_ranges = []  # list of (start_time, end_time) tuples
        
        for item in unmatched_sentences:
            i = item['index']
            sentence = item['result']
            sentence_words = item['sentence_words']
            
            # Find time boundaries from neighbouring matched sentences
            prev_matched_end = None
            next_matched_start = None
            
            for j in range(i - 1, -1, -1):  # look backwards
                if results_flat[j]['start'] is not None:
                    prev_matched_end = results_flat[j]['end']
                    break
            
            for j in range(i + 1, len(results_flat)):  # look forwards
                if results_flat[j]['start'] is not None:
                    next_matched_start = results_flat[j]['start']
                    break

            # Fallback to absolute start/end if no matched neighbours found
            if prev_matched_end is None and all_words:
                prev_matched_end = all_words[0]['start']  # start of first word in audio
            if next_matched_start is None and all_words:
                next_matched_start = all_words[-1]['end']  # end of last word in audio
            
            # Filter available words (not in used ranges and within boundaries)
            available_words = []
            for word in all_words:
                # Check if word is within time boundaries
                if prev_matched_end is not None and word['start'] < prev_matched_end:
                    continue
                if next_matched_start is not None and word['end'] > next_matched_start:
                    continue
                
                # Check if word overlaps with any used range
                word_is_available = True
                for used_start, used_end in used_word_ranges:
                    if not (word['end'] <= used_start or word['start'] >= used_end):
                        word_is_available = False
                        break
                
                if word_is_available:
                    available_words.append(word)
            
            if not available_words:
                continue
            
            # Attempt word-level matching with available words
            start_time, end_time, score = self._find_word_boundaries_filtered(
                sentence_words, available_words)
            
            if start_time is not None and end_time is not None:
                sentence['start'] = start_time
                sentence['end'] = end_time
                sentence['score'] = round(score, 2)
                sentence['token_score'] = round(score, 2)
                sentence['edit_score'] = 0
                sentence['source'] = 'second_pass_longest_first'
                
                # Mark this time range as used
                used_word_ranges.append((start_time, end_time))
        
        # Handle remaining unmatched sentences with interpolation
        for i, sentence in enumerate(results_flat):
            if sentence['start'] is None and sentence['source'] != 'placeholder':
                start_time, end_time, score = self._interpolate_timing(i, results_flat)
                
                if start_time is not None and end_time is not None:
                    sentence['start'] = start_time
                    sentence['end'] = end_time
                    sentence['score'] = round(score, 2)
                    sentence['token_score'] = 0
                    sentence['edit_score'] = 0
                    sentence['source'] = 'second_pass_interpolated'

        return results_flat

    def _extract_all_words_with_times(self, whisper_segments):
        """Extract all words with their timing information from whisper segments"""
        all_words = []
        for seg_idx, segment in enumerate(whisper_segments):
            if 'words' in segment:
                for word in segment['words']:
                    all_words.append({
                        'word': self._normalize(word['word']),
                        'start': word['start'],
                        'end': word['end'],
                        'segment_idx': seg_idx
                    })
        return all_words

    def _find_word_boundaries_filtered(self, sentence_words, available_words):
        """
        Find word-level boundaries using available words by creating a sliding window
        of possible word sequences and scoring them against the sentence words.

        The maximum window size is len(sentence_words) + 2 to allow for minor mismatches.
        Note that "len(sentence_words) + 2" is written as "len(sentence_words) + 3" in the 
        range function to account for Python's exclusive end index.

        Args:
            - sentence_words (list): List of words in the sentence to match.
            - available_words (list): The sequence of available words with timing information.
        """
        if not sentence_words or not available_words:
            return None, None, 0
        
        best_match_score = 0
        best_start_time = None
        best_end_time = None
        
        sentence_words_set = set(sentence_words)
        
        for start_idx in range(len(available_words)):
            for end_idx in range(start_idx + 1, min(start_idx + len(sentence_words) + 3, len(available_words) + 1)):
                whisper_words = [w['word'] for w in available_words[start_idx:end_idx]]
                whisper_words_set = set(whisper_words)
                
                overlap = sentence_words_set & whisper_words_set
                if len(overlap) == 0:
                    continue
                
                precision = len(overlap) / len(sentence_words_set)
                recall = len(overlap) / len(whisper_words_set)
                score = (precision * recall) * 100
                
                if score > best_match_score:
                    best_match_score = score
                    best_start_time = available_words[start_idx]['start']
                    best_end_time = available_words[end_idx - 1]['end']
        
        if best_match_score >= self.word_level_threshold:
            return best_start_time, best_end_time, best_match_score
        
        return None, None, best_match_score

    def _interpolate_timing(self, flat_idx, results_flat):
        """Interpolate timing for unmatched sentence between matched sentences"""
        if flat_idx == 0 or flat_idx == len(results_flat) - 1:
            return None, None, 0
        
        prev_sentence = results_flat[flat_idx - 1]
        next_sentence = results_flat[flat_idx + 1]
        
        # Check if both neighbours are matched
        if prev_sentence['start'] is not None and next_sentence['start'] is not None:
            # Assign previous sentence's end time as start, next sentence's start time as end
            start_time = prev_sentence['end']
            end_time = next_sentence['start']

            if start_time <= end_time:
                return start_time, end_time, 0

        return None, None, 0

    def _reverse_matching_fallback(self, results_flat, whisper_segments, unmatch_threshold=0.15):
        """
        Fallback function that performs reverse matching if too many sentences are unmatched.
        Uses the same 2-pass logic but starts from the end and works backwards.
        """
        # Calculate percentage of unmatched sentences
        total_sentences = len([r for r in results_flat if r['source'] != 'placeholder'])
        unmatched_sentences = len([r for r in results_flat if r['start'] is None and r['source'] != 'placeholder'])
        
        if total_sentences == 0:
            return results_flat
        
        unmatch_percentage = unmatched_sentences / total_sentences
        
        # Only proceed if unmatch percentage exceeds threshold
        if unmatch_percentage <= unmatch_threshold:
            return results_flat
        
        # Create a copy for reverse matching
        reverse_results = [r.copy() for r in results_flat]
        
        # Reset unmatched sentences
        for result in reverse_results:
            if result['start'] is None and result['source'] != 'placeholder':
                result['score'] = 0
                result['token_score'] = 0
                result['edit_score'] = 0
                result['source'] = 'unmatched'
        
        # Perform reverse first pass
        reverse_results = self._reverse_first_pass(reverse_results, whisper_segments)
        
        # Perform reverse second pass
        reverse_results = self._reverse_second_pass(reverse_results, whisper_segments)
        
        # Compare results and use the better one
        original_matched = len([r for r in results_flat if r['start'] is not None])
        reverse_matched = len([r for r in reverse_results if r['start'] is not None])
        
        if reverse_matched > original_matched:
            return reverse_results
        else:
            return results_flat

    def _reverse_first_pass(self, results_flat, whisper_segments):
        """
        Perform first pass matching starting from the end of transcript and working backwards
        """
        whisper_cursor = len(whisper_segments) - 1
        
        # Process sentences in reverse order
        for item_idx in range(len(results_flat) - 1, -1, -1):
            item = results_flat[item_idx]
            
            # Skip already matched sentences and placeholders
            if item['start'] is not None or item['source'] == 'placeholder':
                continue
                
            raw_text = item['sentence'].strip()
            norm_trans = self._normalize(raw_text)
            trans_tokens = set(norm_trans.split())
            
            best_score = 0
            best_token_score = 0
            best_edit_score = 0
            best_span = None
            
            # Search backwards from current cursor position
            end_idx = whisper_cursor + 1
            min_end = max(whisper_cursor - self.lookahead, 0)
            
            while end_idx > min_end:
                if end_idx > 0:
                    # Try single segment
                    single_seg = whisper_segments[end_idx - 1]
                    norm_single = self._normalize(single_seg['text'])
                    single_tokens = set(norm_single.split())
                    
                    combined_score, token_score, edit_score = self._calculate_combined_score(
                        norm_trans, norm_single, trans_tokens, single_tokens)
                    
                    if combined_score > best_score:
                        best_score = combined_score
                        best_token_score = token_score
                        best_edit_score = edit_score
                        best_span = (end_idx - 1, end_idx)
                
                # Try merged segments (working backwards)
                for merge_start in range(end_idx - 1, max(end_idx - self.max_segment_merge - 1, -1), -1):
                    if merge_start < 0:
                        break
                        
                    merged = whisper_segments[merge_start:end_idx]
                    merged_text = ' '.join(seg['text'] for seg in merged)
                    norm_merged = self._normalize(merged_text)
                    merged_tokens = set(norm_merged.split())
                    
                    combined_score, token_score, edit_score = self._calculate_combined_score(
                        norm_trans, norm_merged, trans_tokens, merged_tokens)
                    
                    if combined_score > best_score:
                        best_score = combined_score
                        best_token_score = token_score
                        best_edit_score = edit_score
                        best_span = (merge_start, end_idx)
                
                end_idx -= 1
            
            # Apply match if above threshold
            if best_score >= self.similarity_threshold and best_span:
                start_idx, end_idx = best_span
                start_time = whisper_segments[start_idx]['words'][0]['start']
                end_time = whisper_segments[end_idx - 1]['words'][-1]['end']
                whisper_cursor = start_idx - 1  # move cursor backwards
                
                item['start'] = start_time
                item['end'] = end_time
                item['score'] = round(best_score, 2)
                item['token_score'] = round(best_token_score, 2)
                item['edit_score'] = round(best_edit_score, 2)
                item['source'] = f'reverse_first_pass_{end_idx - start_idx}_segments'
        
        return results_flat

    def _reverse_second_pass(self, results_flat, whisper_segments):
        """
        Perform second pass matching in reverse order.
        """
        all_words = self._extract_all_words_with_times(whisper_segments)
        
        # Group unmatched sentences by length (longest first) but keep their original indices
        unmatched_sentences = []
        for i in range(len(results_flat) - 1, -1, -1):  # Process in reverse order
            sentence = results_flat[i]
            if sentence['start'] is None and sentence['source'] != 'placeholder':
                sentence_text = self._normalize(sentence['sentence'])
                sentence_words = sentence_text.split()
                if sentence_words:
                    unmatched_sentences.append({
                        'index': i,
                        'result': sentence,
                        'sentence_text': sentence_text,
                        'sentence_words': sentence_words,
                        'word_count': len(sentence_words)
                    })
        
        # Sort by word count (longest sentences first)
        unmatched_sentences.sort(key=lambda x: x['word_count'], reverse=True)
        
        # Keep track of which WhisperX words have been used
        used_word_ranges = []
        
        for item in unmatched_sentences:
            i = item['index']
            sentence = item['result']
            sentence_words = item['sentence_words']
            
            # Find time boundaries from neighboring matched sentences
            prev_matched_end = None
            next_matched_start = None
            
            for j in range(i - 1, -1, -1):
                if results_flat[j]['start'] is not None:
                    prev_matched_end = results_flat[j]['end']
                    break
            
            for j in range(i + 1, len(results_flat)):
                if results_flat[j]['start'] is not None:
                    next_matched_start = results_flat[j]['start']
                    break
            
            # Default to audio file boundaries if no neighbors found
            if prev_matched_end is None and all_words:
                prev_matched_end = all_words[0]['start']
            
            if next_matched_start is None and all_words:
                next_matched_start = all_words[-1]['end']
            
            # Filter available words
            available_words = []
            for word in all_words:
                # Check if word is within time boundaries
                if prev_matched_end is not None and word['start'] < prev_matched_end:
                    continue
                if next_matched_start is not None and word['end'] > next_matched_start:
                    continue
                
                # Check if word overlaps with any used range
                word_is_available = True
                for used_start, used_end in used_word_ranges:
                    if not (word['end'] <= used_start or word['start'] >= used_end):
                        word_is_available = False
                        break
                
                if word_is_available:
                    available_words.append(word)
            
            if not available_words:
                continue
            
            # Attempt word-level matching
            start_time, end_time, score = self._find_word_boundaries_filtered(
                sentence_words, available_words)
            
            if start_time is not None and end_time is not None:
                sentence['start'] = start_time
                sentence['end'] = end_time
                sentence['score'] = round(score, 2)
                sentence['token_score'] = round(score, 2)
                sentence['edit_score'] = 0
                sentence['source'] = 'reverse_second_pass'
                
                # Mark this time range as used
                used_word_ranges.append((start_time, end_time))
        
        # Handle remaining unmatched sentences with interpolation
        for i in range(len(results_flat) - 1, -1, -1):
            sentence = results_flat[i]
            if sentence['start'] is None and sentence['source'] != 'placeholder':
                start_time, end_time, score = self._interpolate_timing(i, results_flat)
                
                if start_time is not None and end_time is not None:
                    sentence['start'] = start_time
                    sentence['end'] = end_time
                    sentence['score'] = round(score, 2)
                    sentence['token_score'] = 0
                    sentence['edit_score'] = 0
                    sentence['source'] = 'reverse_interpolated'
        
        return results_flat

    def _post_process_timing(self, timestamped_transcript, whisper_segments, max_duration=12, min_duration=1, max_gap=0.7):
        """Post-process the timestamped transcript to split long sentences and merge short ones"""
        processed_transcript = []
        
        for speaker_block in timestamped_transcript:
            processed_sentences = []
            
            # Split long sentences
            for sentence_data in speaker_block['sentences']:
                split_sentences = self._split_long_sentence(sentence_data, whisper_segments, max_duration)
                processed_sentences.extend(split_sentences)
            
            # Merge short sentences (within same speaker)
            merged_sentences = self._merge_short_sentences(processed_sentences, min_duration, max_gap)

            # Reconstruct the processed block
            processed_block = {
                'section': speaker_block['section'],
                'speaker_type': speaker_block['speaker_type'],
                'name': speaker_block['name'],
                'position': speaker_block['position'],
                'sentences': merged_sentences
            }
            processed_transcript.append(processed_block)
        
        return processed_transcript

    def _split_long_sentence(self, sentence_data, whisper_segments, max_duration=12):
        """
        Split sentences longer than max_duration seconds using word-level timings from
        WhisperX to pick split times.
        """
        if sentence_data['start'] is None or sentence_data['end'] is None:
            return [sentence_data]
        
        duration = sentence_data['end'] - sentence_data['start']
        if duration <= max_duration:    # no need to split
            return [sentence_data]
        
        # Extract words with timing from whisper segments within sentence boundaries
        sentence_words = []
        for segment in whisper_segments:
            if 'words' in segment:
                for word in segment['words']:
                    word_start = word['start']
                    word_end = word['end']
                    # Check if word overlaps with sentence timing
                    if (word_start >= sentence_data['start'] and word_start <= sentence_data['end']) or \
                    (word_end >= sentence_data['start'] and word_end <= sentence_data['end']):
                        sentence_words.append(word)
        
        if not sentence_words:
            return [sentence_data]  # no words found, can't split
        
        # Sort words by start time to ensure proper order
        sentence_words.sort(key=lambda x: x['start'])
        
        # Find split points based on timing
        split_points = []
        current_start_time = sentence_words[0]['start']     # holds the start time of the current chunk, updated only when we add a split point
        
        for i, word in enumerate(sentence_words):
            # Check if adding this word would exceed max_duration
            if word['end'] - current_start_time > max_duration:
                # Add split point at the previous word's end time
                if i > 0:
                    split_points.append(sentence_words[i-1]['end'])
                    current_start_time = word['start']
        
        # If no split points found, return original sentence
        if not split_points:
            return [sentence_data]
        
        chunks = []
        prev_time = sentence_data['start']

        for split_time in split_points:
            # Collect words that lie in the current time window
            words_in_chunk = [w for w in sentence_words if not (w['end'] <= prev_time or w['start'] >= split_time)]

            # Build chunk text from whisper words
            chunk_text = ' '.join(w['word'] for w in words_in_chunk).strip()

            if not chunk_text:
                # If no words found, skip creating an empty chunk and just advance times
                prev_time = split_time
                continue

            chunks.append({
                'sentence': chunk_text,
                'start': prev_time,
                'end': split_time,
                'score': sentence_data['score'],
                'token_score': sentence_data['token_score'],
                'edit_score': sentence_data['edit_score'],
                'source': sentence_data['source'] + '_split'
            })

            # Advance to next time window
            prev_time = split_time

        # Final chunk (from last split to sentence end)
        words_in_final = [w for w in sentence_words if not (w['end'] <= prev_time or w['start'] >= sentence_data['end'])]
        final_chunk_text = ' '.join(w['word'] for w in words_in_final).strip()

        if final_chunk_text:
            chunks.append({
                'sentence': final_chunk_text,
                'start': prev_time,
                'end': sentence_data['end'],
                'score': sentence_data['score'],
                'token_score': sentence_data['token_score'],
                'edit_score': sentence_data['edit_score'],
                'source': sentence_data['source'] + '_split'
            })
        
        return chunks if chunks else [sentence_data]

    def _merge_short_sentences(self, sentences, min_duration=1, max_gap=0.7):
        """
        Merge sentences shorter than min_duration with neighboring sentences,
        preserving the original sentence text by concatenation. If the duration
        gap between 2 sentences is larger than max_gap, they will not be merged.

        The function tries to merge forward first (ie., merge the current short
        sentence with the next sentence), then backward if forward merge is not
        possible. This accounts for cases where the short sentence is at the end
        of a speaker block and cannot be merged forward.
        """
        if not sentences:
            return sentences
        
        merged_sentences = []
        skip_next = False  # flag to skip the next sentence if it has been merged

        for i, current_sentence in enumerate(sentences):
            if skip_next:
                skip_next = False
                continue

            # Check if current sentence is too short and has valid timing
            if (current_sentence['start'] is not None and 
                current_sentence['end'] is not None and
                current_sentence['end'] - current_sentence['start'] < min_duration):
                
                merged = False
                
                # Try forward merge first
                if i + 1 < len(sentences):
                    next_sentence = sentences[i + 1]
                    
                    if (next_sentence['start'] is not None and 
                        next_sentence['end'] is not None and
                        next_sentence['start'] - current_sentence['end'] <= max_gap):
                        
                        # Merge by concatenating original sentence texts
                        merged_text = current_sentence['sentence'] + ' ' + next_sentence['sentence']
                        merged_sentence = {
                            'sentence': merged_text,
                            'start': current_sentence['start'],
                            'end': next_sentence['end'],
                            'score': max(current_sentence['score'], next_sentence['score']),
                            'token_score': max(current_sentence['token_score'], next_sentence['token_score']),
                            'edit_score': max(current_sentence['edit_score'], next_sentence['edit_score']),
                            'source': current_sentence['source'] + '_merged_forward'
                        }
                        
                        merged_sentences.append(merged_sentence)
                        merged = True
                        skip_next = True
                
                # If forward merge failed, try backward merge with the last added sentence
                if not merged and merged_sentences:
                    prev_sentence = merged_sentences[-1]
                    
                    if (prev_sentence['start'] is not None and 
                        prev_sentence['end'] is not None and
                        current_sentence['start'] - prev_sentence['end'] <= max_gap):

                        # Merge by concatenating original sentence texts
                        merged_text = prev_sentence['sentence'] + ' ' + current_sentence['sentence']
                        merged_sentence = {
                            'sentence': merged_text,
                            'start': prev_sentence['start'],
                            'end': current_sentence['end'],
                            'score': max(prev_sentence['score'], current_sentence['score']),
                            'token_score': max(prev_sentence['token_score'], current_sentence['token_score']),
                            'edit_score': max(prev_sentence['edit_score'], current_sentence['edit_score']),
                            'source': prev_sentence['source'] + '_merged_backward'
                        }
                        
                        # Replace the last sentence with merged version
                        merged_sentences[-1] = merged_sentence
                        merged = True
                
                # If no merge was possible, keep the original sentence
                if not merged:
                    merged_sentences.append(current_sentence)
            else:
                # Sentence is not short, keep as is
                merged_sentences.append(current_sentence)
        
        return merged_sentences

    def _reconstruct_original_structure(self, results_flat, transcript):
        for entry in results_flat:
            block = transcript[entry['block_idx']]
            block['sentences'][entry['sent_idx']] = {
                'sentence': entry['sentence'],
                'start': entry['start'],
                'end': entry['end'],
                'score': entry['score'],
                'token_score': entry['token_score'],
                'edit_score': entry['edit_score'],
                'source': entry['source']
            }
        return transcript
    
