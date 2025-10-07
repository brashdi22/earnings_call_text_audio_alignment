import fitz
import re
import json
import os
import nltk
nltk.download('punkt_tab', quiet=True)


class TranscriptProcessor:
    def __init__(self):
        self.paragraphs = []
        self.participants = [{'speaker_type': 'operator', 'name': 'Operator', 'position': ''}]  # Initialise participants map with the operator

    def process(self, pdf_path, include_presentation=True, save_output=True, output_path=None):
        self.paragraphs = []
        self.participants = [{'speaker_type': 'operator', 'name': 'Operator', 'position': ''}]

        sections = self._extract_sections(pdf_path)

        # Parse participants
        self._parse_participants(pdf_path, sections)
        
        # Process presentation and Q&A
        presentation_text = sections.get('presentation', '')
        qa_text = sections.get('qa', '')

        if include_presentation:
            self._process_section(presentation_text, 'presentation')
        self._process_section(qa_text, 'qa')

        if save_output:
            if output_path is None:
                new_dir_path = os.path.join(os.getcwd(), 'processed_transcripts')
                os.makedirs(new_dir_path, exist_ok=True)
                output_path = os.path.join(
                    new_dir_path,
                    os.path.basename(pdf_path).replace('.pdf', '_processed.json')
                )
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(self.paragraphs, f, indent=2, ensure_ascii=False)
        
        return self.paragraphs

    def _extract_sections(self, pdf_path):
        doc = fitz.open(pdf_path)
        pages = [page.get_text().splitlines() for page in doc]
        doc.close()

        participants_page_start = None
        presentation_page_start = None
        qa_page_start = None

        if len(pages) <= 2:
            return {'participants': '', 'presentation': '', 'qa': ''}
        
        # Remove the first and last pages (title + copyright)
        pages = pages[1:-1]

        # For the new first page, if the 1st line is 'Contents', remove it (2 ecc formats exist, one has contents in a separate page)
        if pages and pages[0] and pages[0][0].strip().lower() == 'contents':
            pages[0] = pages[0][1:]

        for i, page in enumerate(pages):
            # Remove the first 4 lines from each page (these are the header and footer lines, including the page number)
            if len(page) > 4:
                page = page[4:]

            # Note: 7 of the >3000 transcripts had 5 header lines. Removing only 4 lines will result in 1 participant 
            # in the ecc (the operator). Why? Because the subsequent lines assume the title 'call participants' is on the 
            # first line of the page, which it won't be if we remove only 4 lines. I didn't fix the bug due to time constraints.
            
            # Find the sections based on their titles
            first_line = page[0].strip().lower()
            if ('call participants' in first_line) and participants_page_start is None:
                participants_page_start = i
                page = page[1:]  # remove title line
                if page and re.compile(r'^[.\s]{3,}$').match(page[0].strip()):
                    page = page[1:]  # remove dots line if present
            if ('presentation' in first_line) and presentation_page_start is None:
                presentation_page_start = i
                page = page[1:]
                if page and re.compile(r'^[.\s]{3,}$').match(page[0].strip()):
                    page = page[1:]
            if ('question and answer' in first_line) and qa_page_start is None:
                qa_page_start = i
                page = page[1:]
                if page and re.compile(r'^[.\s]{3,}$').match(page[0].strip()):
                    page = page[1:]

            pages[i] = '\n'.join(page)


        # Fallback - ecc must have presentation
        if participants_page_start is None:
            participants_page_start = 10000
        if presentation_page_start is None:
            presentation_page_start = 0
        if qa_page_start is None:
            qa_page_start =  10000

        # A section ends when the next section starts or the end of the document is reached
        participants_page_end = presentation_page_start - 1
        presentation_page_end = min(qa_page_start - 1, len(pages) - 1)
        qa_page_end = len(pages) - 1

        participants_text = ''
        presentation_text = ''
        qa_text = ''

        # Join the lines of each section
        try:
            if participants_page_start < 10000:
                participants_text = '\n'.join(pages[participants_page_start:participants_page_end + 1])

            presentation_text = '\n'.join(pages[presentation_page_start:presentation_page_end + 1])

            if qa_page_start < 10000:
                qa_text = '\n'.join(pages[qa_page_start:qa_page_end + 1])
        
        except Exception as e:
            print(f'Error extracting sections: {e}')

        return {
                'participants': participants_text.strip(),
                'presentation': presentation_text.strip(),
                'qa': qa_text.strip(),
                'participants_page_start': participants_page_start,
                'participants_page_end': participants_page_end,
            }
    
    def _parse_participants(self, pdf_path, sections):
        """
        Parse participants using layout information from PyMuPDF to better distinguish
        names from positions based on font weight (bold).

        Three types of participants exist: Executives, Analysts, Attendees. Each participant must have
        a name and a they may have a position. Names are always in bold, positions are not. Names and
        positions may span multiple lines.
        """
        
        # Get the page range for participants section
        participants_page_start = sections.get('participants_page_start')
        participants_page_end = sections.get('participants_page_end')

        if participants_page_start == 10000:  # No participants section found
            return
        
        doc = fitz.open(pdf_path)
        
        # Adjust for the pages we removed earlier (first and last page)
        actual_start_page = participants_page_start + 1
        actual_end_page = min(participants_page_end + 1, len(doc) - 2)

        participants_text = sections.get('participants').strip()
        
        # Use regex to find the sections
        # 'EXECUTIVES' locates the start of executives section, (.*?) captures everything until 
        # 'ANALYSTS' header, the 'ATTENDEES' header, or end of string.
        exec_match = re.search(r'EXECUTIVES(.*?)(?:ANALYSTS|ATTENDEES|$)', participants_text, re.DOTALL | re.IGNORECASE)
        analyst_match = re.search(r'ANALYSTS(.*?)(?:ATTENDEES|$)', participants_text, re.DOTALL | re.IGNORECASE)
        attendees_match = re.search(r'ATTENDEES(.*)', participants_text, re.DOTALL | re.IGNORECASE)
        
        # Now get layout information for these sections
        all_text_items = []
        for page_num in range(actual_start_page, actual_end_page + 1):
            if page_num >= len(doc):
                break
                
            page = doc[page_num]
            text_dict = page.get_text('dict')

            for block in text_dict['blocks']:
                if 'lines' in block:
                    for line in block['lines']:
                        for span in line['spans']:
                            text = span['text'].strip()
                            if text:
                                all_text_items.append({
                                    'text': text,
                                    'y': span['bbox'][1],
                                    'x': span['bbox'][0],
                                    'font_flags': span['flags'],
                                    'page': page_num
                                })
        
        doc.close()
        
        # Sort by page, then by Y coordinate (top to bottom)
        all_text_items.sort(key=lambda x: (x['page'], x['y']))

        # Process executives section if found
        if exec_match:
            exec_text = exec_match.group(1).strip()
            self._process_participant_section(exec_text, all_text_items, 'executive')
        
        # Process analysts section if found
        if analyst_match:
            analyst_text = analyst_match.group(1).strip()
            self._process_participant_section(analyst_text, all_text_items, 'analyst')
        
        # Process attendees section if found
        if attendees_match:
            attendees_text = attendees_match.group(1).strip()
            self._process_participant_section(attendees_text, all_text_items, 'attendee')

    def _process_participant_section(self, section_text, all_text_items, section_type):
        """
        Parse a section of participants and append to self.participants.

        Method:
            - Group consecutive bold lines into a single participant name.
            - Group consecutive non-bold lines that are vertically close into a participant position.
            - Use a vertical gap threshold (vgap_threshold) to detect boundaries between participants.
        """
        current_participant = None
        vgap_threshold = 15

        # Split the clean section text into lines
        lines = [line.strip() for line in section_text.split('\n') if line.strip()]
        
        # Create a mapping of lines to their vertical positions and font flags
        line_info = {}
        for line in lines:
            for item in all_text_items:
                if item['text'].strip() == line:
                    line_info[line] = {
                        'y': item['y'],
                        'is_bold': bool(item['font_flags'] & 16) # 16 is the bold flag in PyMuPDF
                    }
                    break
        # TODO: Refactor all_text_items to a dict for faster lookup (give an id to each line)
        
        i = 0
        while i < len(lines):
            line = lines[i]
            
            # Skip lines we don't have layout info for
            if line not in line_info:
                i += 1
                continue
            
            current_line_info = line_info[line]
            is_bold = current_line_info['is_bold']

            if is_bold:
                # Save previous participant if exists
                if current_participant:
                    self.participants.append(current_participant)
                
                # Collect all consecutive bold lines as the name, but stop at vertical gaps
                name_parts = [line]
                j = i + 1
                
                while j < len(lines):
                    next_line = lines[j]
                    
                    if next_line not in line_info:
                        j += 1
                        continue
                    
                    next_line_info = line_info[next_line]
                    
                    # Check if next line is bold
                    if not next_line_info['is_bold']:
                        break
                    
                    # Check vertical distance between current and next line
                    current_y = line_info[name_parts[-1]]['y']
                    next_y = next_line_info['y']
                    vertical_gap = abs(next_y - current_y)

                    # If there is a large vertical gap (> vgap_threshold), it is a new participant
                    if vertical_gap > vgap_threshold:
                        break
                    
                    name_parts.append(next_line)
                    j += 1
            

                # Create new participant entry and add the name
                current_participant = {
                    'speaker_type': section_type,
                    'name': ' '.join(name_parts),
                    'position': ''
                }
                
                i = j  # Move index to after the name lines
            else:
                # This is a position line - collect all consecutive non-bold lines until vertical gap
                if current_participant:
                    position_parts = [line]
                    j = i + 1
                    
                    while j < len(lines):
                        next_line = lines[j]
                        
                        if next_line not in line_info:
                            j += 1
                            continue
                        
                        next_line_info = line_info[next_line]
                        
                        # Stop if we hit a bold line (next name)
                        if next_line_info['is_bold']:
                            break
                        
                        # Check vertical distance
                        current_y = line_info[position_parts[-1]]['y']
                        next_y = next_line_info['y']
                        vertical_gap = abs(next_y - current_y)
                        
                        # If large vertical gap, stop collecting position
                        if vertical_gap > vgap_threshold:
                            break
                        
                        position_parts.append(next_line)
                        j += 1
                    
                    # Add to current participant's position
                    combined_position = ' '.join(position_parts)
                    if current_participant['position']:
                        current_participant['position'] += ' ' + combined_position
                    else:
                        current_participant['position'] = combined_position
                    
                    i = j  # Move index to after the position lines
                else:
                    i += 1

        # Add the last participant in this section
        if current_participant:
            self.participants.append(current_participant)

    def _process_section(self, text, section_type):
        """
        The transcript follows the format:
            <speaker_name>
            <position> (optional)
            <paragraph text>

            <speaker_name>
            <position> (optional)
            <paragraph text>

        So we join the speaker name and position from self.participants (each on its own line) 
        and match it against the text. A block ends when the next speaker name is found or the 
        end of the text is found.
        
        """
        participant_blocks = []
        name_to_info = {}

        # Create regex patterns for each participant as described above
        for p in self.participants:
            name = re.escape(p['name'])
            name_to_info[p['name']] = p

            if p['position']:
                position = re.escape(p['position'])
                pattern = rf'(?:^|\n){name}\n{position}\n'
            else:
                pattern = rf'(?:^|\n){name}\n'

            participant_blocks.append(pattern)

        # Join all patterns into one alternation group
        speaker_block_pattern = '|'.join(participant_blocks)

        # Main pattern
        # "(?P<header>(?:{speaker_block_pattern}))"
        #  - Named capture group 'header' to capture the speaker block (name + optional position).
        # "(?P<text>.*?)(?=(?:{speaker_block_pattern})|\Z)"
        #  - Named capture group 'text' to capture everything until the next speaker block or the end of the text.
        full_pattern = rf'(?P<header>(?:{speaker_block_pattern}))(?P<text>.*?)(?=(?:{speaker_block_pattern})|\Z)'

        matches = re.finditer(full_pattern, text, flags=re.DOTALL)

        # Process each match and append to paragraphs
        for match in matches:
            header = match.group('header')
            content = match.group('text').strip()

            # Extract name and position from header
            header_lines = header.strip().split('\n')
            if len(header_lines) == 2:
                name = header_lines[0]
                position = header_lines[1]
            else:
                name = header_lines[0]
                position = ''

            speaker_type = name_to_info[name]['speaker_type']

            self.paragraphs.append({
                'section': section_type,
                'speaker_type': speaker_type,
                'name': name,
                'position': position,
                'sentences': self._sentence_tokenize(content)
            })

    def _sentence_tokenize(self, text):
        """
        Tokenises the text into sentences using NLTK. It ensures that "[operator instructions]"
        quotes are put in separate sentences.
        """
        sentences = []
        bracket_pattern = re.compile(r'\[operator instructions\]', re.IGNORECASE)
        for s in nltk.sent_tokenize(text, language='english'):
            s = s.replace('\n', ' ').strip()
            parts = bracket_pattern.split(s)   # split into parts around the bracketed text
            matches = bracket_pattern.findall(s) # collect all occurrences of the bracketed token found in the sentence

            idx = 0
            for part in parts:
                if part.strip():
                    sentences.append(part.strip())
                if idx < len(matches):  
                    sentences.append(matches[idx])  # this adds the bracketed text back in between parts as a separate sentence
                    idx += 1
        return sentences
    