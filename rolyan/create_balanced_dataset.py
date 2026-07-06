import sqlite3
import random
import itertools
from collections import defaultdict
import pandas as pd
import os

# =====================================================================
# 1. PRODUCTION CONFIGURATION & TARGET DEFINITIONS
# =====================================================================
DB_PATH = 'words.db'
SOURCE_TABLE = 'syllables'
OUTPUT_TABLE = 'production_wordlist_150k'
OUTPUT_CSV = 'production_wordlist_150k.csv'

# Set deterministic seed for reproducible production builds
random.seed(42)

# Active target classes with clean ARPABET phoneme representations
TARGETS = {
    'ok': {
        'phonemes': ['OW1', 'K'],
        'alt_phonemes': [['OW1', 'K', 'EY2'], ['OW1'], ['AH0', 'K', 'EY1']],
        'scount': 1
    },
    'tara': {
        'phonemes': ['T', 'AA1', 'R', 'AH0'],
        'alt_phonemes': [['T', 'EH1', 'R', 'AH0'], ['T', 'AE1', 'R', 'AH0'], ['D', 'AA1', 'R', 'AH0']],
        'scount': 2
    },
    'stop': {
        'phonemes': ['S', 'T', 'AA1', 'P'],
        'alt_phonemes': [['S', 'T', 'AO1', 'P'], ['S', 'T', 'AH1', 'P']],
        'scount': 1
    }
}

# Biologically grounded articulatory mutation map for hard pseudo-adversaries
# Maps base phonemes (without stress) to acoustically adjacent phonemes
MUTATION_MAP = {
    'T': ['D', 'P', 'K', 'S', 'CH'],
    'D': ['T', 'B', 'G', 'Z', 'JH'],
    'P': ['B', 'T', 'K', 'F', 'HH'],
    'K': ['G', 'T', 'P', 'HH'],
    'S': ['Z', 'SH', 'TH', 'F', 'CH'],
    'Z': ['S', 'ZH', 'V', 'JH'],
    'R': ['L', 'W', 'Y'],
    'L': ['R', 'W', 'Y'],
    'AA': ['AE', 'AH', 'AO', 'EH', 'AW'],
    'AH': ['AA', 'EH', 'IH', 'UH', 'ER'],
    'EH': ['AE', 'AH', 'IH', 'EY', 'AY'],
    'OW': ['AO', 'UW', 'AW', 'OY'],
    'EY': ['EH', 'AY', 'IY', 'IH'],
    'AO': ['AA', 'OW', 'UH'],
    'UW': ['UH', 'OW', 'IY']
}

# Articulatory groupings for weighted Levenshtein distance calculations
PLOSIVES = {'P', 'T', 'K', 'B', 'D', 'G'}
SIBILANTS_AFFRICATES = {'S', 'Z', 'SH', 'ZH', 'CH', 'JH', 'TH', 'DH', 'F', 'V'}
RESONANTS = {'M', 'N', 'NG', 'L', 'R', 'W', 'Y', 'HH'}
VOWELS = {'AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'EH', 'ER', 'EY', 'IH', 'IY', 'OW', 'OY', 'UH', 'UW'}

# Systematic allocation quotas across syllable lengths for general speech
# Designed to yield ~100,000 general English words (50k Markov + 50k Real)
SYLLABLE_QUOTAS = {
    1: {'markov': 10000, 'real': 10000},
    2: {'markov': 12000, 'real': 12000},
    3: {'markov': 12000, 'real': 12000},
    4: {'markov': 8000,  'real': 8000},
    5: {'markov': 5000,  'real': 5000},
    6: {'markov': 3000,  'real': 3000}
}


# =====================================================================
# 2. ARPABET TO IPA TRANSLATION ENGINE
# =====================================================================
ARPABET_TO_IPA_MAP = {
    'AA': 'ɑ',   'AE': 'æ',   'AO': 'ɔ',   'AW': 'aʊ',  'AY': 'aɪ',
    'EH': 'ɛ',   'EY': 'eɪ',  'IH': 'ɪ',   'IY': 'i',   'OW': 'oʊ',
    'OY': 'ɔɪ',  'UH': 'ʊ',   'UW': 'u',
    'B':  'b',   'CH': 'tʃ',  'D':  'd',   'DH': 'ð',   'F':  'f',
    'G':  'ɡ',   'HH': 'h',   'JH': 'dʒ',  'K':  'k',   'L':  'l',
    'M':  'm',   'N':  'n',   'NG': 'ŋ',   'P':  'p',   'R':  'ɹ',
    'S':  's',   'SH': 'ʃ',   'T':  't',   'TH': 'θ',   'V':  'v',
    'W':  'w',   'Y':  'j',   'Z':  'z',   'ZH': 'ʒ'
}


def arpabet_to_ipa(arpabet_string):
    """
    Translates a space-separated ARPABET phoneme string into Unicode IPA.
    Handles stress markers (0, 1, 2) and context-dependent schwa vowels.
    """
    if not arpabet_string:
        return ""
        
    tokens = str(arpabet_string).split()
    ipa_tokens = []
    
    for token in tokens:
        base_phoneme = token.rstrip('012')
        stress = token[len(base_phoneme):] if len(token) > len(base_phoneme) else ''
        
        if base_phoneme == 'AH':
            ipa_symbol = 'ə' if stress == '0' else 'ʌ'
        elif base_phoneme == 'ER':
            ipa_symbol = 'ɚ' if stress == '0' else 'ɝ'
        else:
            ipa_symbol = ARPABET_TO_IPA_MAP.get(base_phoneme, base_phoneme.lower())
            
        if stress == '1':
            ipa_tokens.append('ˈ' + ipa_symbol)
        elif stress == '2':
            ipa_tokens.append('ˌ' + ipa_symbol)
        else:
            ipa_tokens.append(ipa_symbol)
            
    return ' '.join(ipa_tokens)


# =====================================================================
# 3. WEIGHTED ARTICULATORY LEVENSHTEIN DISTANCE ENGINE (SQLITE UDF)
# =====================================================================
def get_phoneme_family(phoneme_clean):
    """Returns the articulatory family of a clean phoneme token."""
    if phoneme_clean in PLOSIVES:
        return 'PLOSIVE'
    if phoneme_clean in SIBILANTS_AFFRICATES:
        return 'SIBILANT'
    if phoneme_clean in RESONANTS:
        return 'RESONANT'
    if phoneme_clean in VOWELS:
        return 'VOWEL'
    return 'OTHER'


def weighted_levenshtein_distance(seq1, seq2):
    """
    Calculates articulatory-weighted edit distance between two phoneme token lists.
    Substitutions within the same articulatory family cost 0.5; cross-family cost 1.5.
    """
    size_x = len(seq1) + 1
    size_y = len(seq2) + 1
    matrix = [[0.0] * size_y for _ in range(size_x)]
    
    for x in range(size_x):
        matrix[x][0] = float(x)
    for y in range(size_y):
        matrix[0][y] = float(y)
        
    for x in range(1, size_x):
        for y in range(1, size_y):
            p1 = seq1[x - 1]
            p2 = seq2[y - 1]
            
            if p1 == p2:
                sub_cost = 0.0
            else:
                fam1 = get_phoneme_family(p1)
                fam2 = get_phoneme_family(p2)
                sub_cost = 0.5 if (fam1 == fam2 and fam1 != 'OTHER') else 1.5
                
            matrix[x][y] = min(
                matrix[x - 1][y] + 1.0,        # Deletion
                matrix[x][y - 1] + 1.0,        # Insertion
                matrix[x - 1][y - 1] + sub_cost # Weighted Substitution
            )
    return matrix[size_x - 1][size_y - 1]


def sqlite_phonetic_dist(target_str, candidate_str):
    """SQLite C-extension binding for high-speed weighted acoustic comparisons."""
    if not candidate_str:
        return 99.0
    t_tokens = [p.rstrip('012') for p in str(target_str).split()]
    c_tokens = [p.rstrip('012') for p in str(candidate_str).split()]
    return weighted_levenshtein_distance(t_tokens, c_tokens)


# =====================================================================
# 4. PROSODICALLY VALIDATED MARKOV GENERATOR
# =====================================================================
class DiphoneMarkovGenerator:
    """
    Trains a 2-gram Markov model on real dictionary phonemes to generate
    phonotactically valid pseudo-words while ensuring valid lexical stress.
    """
    def __init__(self, n=2):
        self.n = n
        self.transitions = defaultdict(list)
        self.start_states = []
        self.seen_diphones = set()
        self.vocabulary_diphones = set()

    def train(self, phoneme_sequences):
        print("  -> Ingesting phoneme lexicon into Markov transition matrix...")
        for seq in phoneme_sequences:
            if not seq:
                continue
            tokens = str(seq).split()
            if len(tokens) < self.n:
                continue
                
            self.start_states.append(tuple(tokens[:self.n]))
            for i in range(len(tokens) - self.n):
                state = tuple(tokens[i:i + self.n])
                next_token = tokens[i + self.n]
                self.transitions[state].append(next_token)
                
                clean_pair = (tokens[i].rstrip('012'), tokens[i + 1].rstrip('012'))
                self.vocabulary_diphones.add(clean_pair)
                
            if len(tokens) >= 2:
                clean_pair = (tokens[-2].rstrip('012'), tokens[-1].rstrip('012'))
                self.vocabulary_diphones.add(clean_pair)

    def validate_and_fix_prosody(self, tokens):
        """Ensures the generated sequence has exactly one primary stress marker (1)."""
        has_primary = any('1' in t for t in tokens)
        if has_primary:
            return tokens
            
        vowel_indices = [i for i, t in enumerate(tokens) if t.rstrip('012') in VOWELS]
        if not vowel_indices:
            return tokens
            
        # Promote the first vowel nucleus to primary stress (trochaic default in English)
        target_idx = vowel_indices[0]
        base_vowel = tokens[target_idx].rstrip('012')
        tokens[target_idx] = f"{base_vowel}1"
        return tokens

    def generate_for_syllable_length(self, target_syllables, count=1000):
        """Generates pseudo-words matching a specific syllable duration envelope."""
        min_len = max(2, int(target_syllables * 2.0))
        max_len = max(3, int(target_syllables * 3.2))
        generated = set()
        attempts = 0
        max_attempts = count * 20
        
        while len(generated) < count and attempts < max_attempts:
            attempts += 1
            if not self.start_states:
                break
            state = random.choice(self.start_states)
            result = list(state)
            target_len = random.randint(min_len, max_len)
            
            while len(result) < target_len:
                current_state = tuple(result[-self.n:])
                possible_next = self.transitions.get(current_state)
                if not possible_next:
                    break
                result.append(random.choice(possible_next))
                
            if min_len <= len(result) <= max_len:
                validated_tokens = self.validate_and_fix_prosody(result)
                ph_string = ' '.join(validated_tokens)
                if ph_string not in generated:
                    generated.add(ph_string)
                    for i in range(len(validated_tokens) - 1):
                        cp = (validated_tokens[i].rstrip('012'), validated_tokens[i + 1].rstrip('012'))
                        self.seen_diphones.add(cp)
                        
        return list(generated)


# =====================================================================
# 5. STRESS-PRESERVING ARTICULATORY MUTATION ENGINE
# =====================================================================
def generate_massive_mutations(base_phonemes, target_count=10000):
    """
    Systematically generates articulatory substitutions while detaching
    and re-attaching numeric stress markers to preserve rhythmic prosody.
    """
    mutations = set()
    
    # Separate base symbols from numeric stress markers
    base_symbols = []
    stress_markers = []
    for ph in base_phonemes:
        base = ph.rstrip('012')
        stress = ph[len(base):] if len(ph) > len(base) else ''
        base_symbols.append(base)
        stress_markers.append(stress)
    
    # 1. Systematic combinatorial exploration across 1, 2, and 3 mutation loci
    for num_mutations in [1, 2, 3]:
        for indices in itertools.combinations(range(len(base_symbols)), min(num_mutations, len(base_symbols))):
            options = []
            for i in range(len(base_symbols)):
                if i in indices:
                    options.append(MUTATION_MAP.get(base_symbols[i], [base_symbols[i]]))
                else:
                    options.append([base_symbols[i]])
                    
            for combo in itertools.product(*options):
                # Re-attach stress markers to the mutated base tokens
                reconstructed = [f"{sym}{stress_markers[idx]}" for idx, sym in enumerate(combo)]
                mut_str = ' '.join(reconstructed)
                if mut_str != ' '.join(base_phonemes):
                    mutations.add(mut_str)
                if len(mutations) >= target_count:
                    return list(mutations)
                    
    # 2. Stochastic guided backfill if combinatorial space is smaller than target
    attempts = 0
    while len(mutations) < target_count and attempts < target_count * 10:
        attempts += 1
        mut_base = list(base_symbols)
        idx = random.randint(0, len(mut_base) - 1)
        if mut_base[idx] in MUTATION_MAP:
            mut_base[idx] = random.choice(MUTATION_MAP[mut_base[idx]])
            
        reconstructed = [f"{sym}{stress_markers[i]}" for i, sym in enumerate(mut_base)]
        mut_str = ' '.join(reconstructed)
        if mut_str != ' '.join(base_phonemes):
            mutations.add(mut_str)
            
    return list(mutations)


# =====================================================================
# 6. MAIN PRODUCTION BUILDER PIPELINE
# =====================================================================
def build_production_wordlist():
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(f"Database '{DB_PATH}' not found. Please ensure your SQLite dictionary is present.")

    print(f"[{pd.Timestamp.now()}] Connecting to SQLite database: {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Register high-speed C-extension binding for weighted SQL execution
    conn.create_function("PHONETIC_DIST", 2, sqlite_phonetic_dist)
    
    print("[{}] Constructing indexed temporary phoneme table...".format(pd.Timestamp.now()))
    cursor.executescript(f"""
        CREATE TEMP TABLE IF NOT EXISTS temp_phonemes AS
        SELECT 
            word, 
            scount, 
            TRIM(IFNULL(s1,'') || ' ' || IFNULL(s2,'') || ' ' || IFNULL(s3,'') || ' ' || 
                 IFNULL(s4,'') || ' ' || IFNULL(s5,'') || ' ' || IFNULL(s6,'') || ' ' || IFNULL(s7,'')) AS full_phonemes
        FROM {SOURCE_TABLE}
        WHERE word IS NOT NULL AND scount IS NOT NULL;
        
        CREATE INDEX IF NOT EXISTS idx_temp_scount ON temp_phonemes(scount);
        CREATE INDEX IF NOT EXISTS idx_temp_word ON temp_phonemes(word);
    """)

    dataset_rows = []
    seen_words = set()

    # -----------------------------------------------------------------
    # STEP 1: ACTIVE TARGET CLASSES & PHONETIC VARIATIONS
    # -----------------------------------------------------------------
    print(f"[{pd.Timestamp.now()}] Step 1: Compiling active target classes and pronunciation variants...")
    for class_name, data in TARGETS.items():
        primary_str = ' '.join(data['phonemes'])
        dataset_rows.append({
            'word': class_name.upper(),
            'arpabet_phonemes': primary_str,
            'ipa_phonemes': arpabet_to_ipa(primary_str),
            'scount': data['scount'],
            'class_label': class_name,
            'subclass': 'target_primary',
            'is_imaginary': 0
        })
        seen_words.add(class_name.upper())
        
        for var_idx, alt_list in enumerate(data.get('alt_phonemes', [])):
            alt_str = ' '.join(alt_list)
            dataset_rows.append({
                'word': f"{class_name.upper()}_VAR_{var_idx+1}",
                'arpabet_phonemes': alt_str,
                'ipa_phonemes': arpabet_to_ipa(alt_str),
                'scount': data['scount'],
                'class_label': class_name,
                'subclass': 'target_variation',
                'is_imaginary': 0
            })

    # -----------------------------------------------------------------
    # STEP 2: MINE REAL HARD ADVERSARIES (WEIGHTED DISTANCE & SYLLABLE BOUNDS)
    # -----------------------------------------------------------------
    print(f"[{pd.Timestamp.now()}] Step 2: Mining real hard adversarial words using weighted articulatory distance...")
    real_adv_count = 0
    for class_name, data in TARGETS.items():
        target_str = ' '.join(data['phonemes'])
        
        # Enforce strict distance 1.0 for short words (ok, stop); allow up to 2.0 for multisyllabic (tara)
        max_dist = 1.0 if data['scount'] == 1 else 2.0
        
        # Filter within +/- 1 syllable of the target to prevent duration mismatches
        min_syl = max(1, data['scount'] - 1)
        max_syl = data['scount'] + 1
        
        query = """
            SELECT word, scount, full_phonemes, PHONETIC_DIST(?, full_phonemes) AS dist
            FROM temp_phonemes
            WHERE scount BETWEEN ? AND ?
              AND dist <= ?
              AND dist > 0.0
            ORDER BY dist ASC, RANDOM()
            LIMIT 2500;
        """
        df_adv = pd.read_sql_query(query, conn, params=(target_str, min_syl, max_syl, max_dist))
        
        for _, row in df_adv.iterrows():
            word_upper = str(row['word']).upper()
            if word_upper not in seen_words:
                seen_words.add(word_upper)
                real_adv_count += 1
                arpabet_str = row['full_phonemes']
                dataset_rows.append({
                    'word': word_upper,
                    'arpabet_phonemes': arpabet_str,
                    'ipa_phonemes': arpabet_to_ipa(arpabet_str),
                    'scount': int(row['scount']),
                    'class_label': 'unknown',
                    'subclass': f'adv_real_{class_name}',
                    'is_imaginary': 0
                })
    print(f"  -> Extracted {real_adv_count} real dictionary adversarial words.")

    # -----------------------------------------------------------------
    # STEP 3: MASSIVE STRESS-PRESERVING ARTICULATORY PSEUDO-ADVERSARIES
    # -----------------------------------------------------------------
    print(f"[{pd.Timestamp.now()}] Step 3: Synthesizing stress-preserving articulatory pseudo-adversaries...")
    pseudo_adv_count = 0
    for class_name, data in TARGETS.items():
        mutations = generate_massive_mutations(data['phonemes'], target_count=11000)
        for idx, mut_str in enumerate(mutations):
            pseudo_word = f"PSEUDO_ADV_{class_name.upper()}_{idx+1}"
            if pseudo_word not in seen_words:
                seen_words.add(pseudo_word)
                pseudo_adv_count += 1
                dataset_rows.append({
                    'word': pseudo_word,
                    'arpabet_phonemes': mut_str,
                    'ipa_phonemes': arpabet_to_ipa(mut_str),
                    'scount': data['scount'],
                    'class_label': 'unknown',
                    'subclass': f'adv_imaginary_{class_name}',
                    'is_imaginary': 1
                })
    print(f"  -> Synthesized {pseudo_adv_count} articulatory pseudo-adversaries.")

    # -----------------------------------------------------------------
    # STEP 4: SYSTEMATIC SYLLABLE SCALING & STRATIFIED GENERAL SPEECH
    # -----------------------------------------------------------------
    print(f"[{pd.Timestamp.now()}] Step 4: Training Diphone Markov Engine and executing Syllable Scaling Loop...")
    all_phonemes_df = pd.read_sql_query(
        "SELECT full_phonemes FROM temp_phonemes WHERE full_phonemes IS NOT NULL AND full_phonemes != ''", 
        conn
    )
    markov = DiphoneMarkovGenerator(n=2)
    markov.train(all_phonemes_df['full_phonemes'].tolist())
    
    total_markov_count = 0
    total_real_gen_count = 0
    
    for scount, quotas in SYLLABLE_QUOTAS.items():
        print(f"  -> Processing Syllable Length S={scount} (Target: {quotas['markov']} Markov, {quotas['real']} Real)...")
        
        # 1. Generate Prosodically Validated Markov Pseudo-Words
        pseudo_words = markov.generate_for_syllable_length(scount, count=quotas['markov'])
        for idx, ph_str in enumerate(pseudo_words):
            m_word = f"MARKOV_S{scount}_{idx+1}"
            if m_word not in seen_words:
                seen_words.add(m_word)
                total_markov_count += 1
                dataset_rows.append({
                    'word': m_word,
                    'arpabet_phonemes': ph_str,
                    'ipa_phonemes': arpabet_to_ipa(ph_str),
                    'scount': scount,
                    'class_label': 'unknown',
                    'subclass': f'general_markov_s{scount}',
                    'is_imaginary': 1
                })
                
        # 2. Sample Real Dictionary Words (In-Memory Filtered to prevent SQLite limits)
        query = """
            SELECT word, scount, full_phonemes FROM temp_phonemes 
            WHERE scount = ? 
            ORDER BY RANDOM() 
            LIMIT ?
        """
        surplus_limit = quotas['real'] * 4 
        df_real = pd.read_sql_query(query, conn, params=[scount, surplus_limit])
        
        added_real_for_s = 0
        for _, row in df_real.iterrows():
            if added_real_for_s >= quotas['real']:
                break
            word_upper = str(row['word']).upper()
            if word_upper not in seen_words:
                seen_words.add(word_upper)
                added_real_for_s += 1
                total_real_gen_count += 1
                arpabet_str = row['full_phonemes']
                dataset_rows.append({
                    'word': word_upper,
                    'arpabet_phonemes': arpabet_str,
                    'ipa_phonemes': arpabet_to_ipa(arpabet_str),
                    'scount': int(row['scount']),
                    'class_label': 'unknown',
                    'subclass': f'general_real_s{scount}',
                    'is_imaginary': 0
                })
                
        if added_real_for_s < quotas['real']:
            print(f"     [Note] Found {added_real_for_s}/{quotas['real']} unique real words for S={scount}. (Dictionary exhausted for this syllable depth).")

    # -----------------------------------------------------------------
    # STEP 5: FINAL COMPILATION, VALIDATION & EXPORT
    # -----------------------------------------------------------------
    print(f"[{pd.Timestamp.now()}] Step 5: Compiling, shuffling, and exporting final dataset...")
    final_df = pd.DataFrame(dataset_rows)
    
    # Global deterministic shuffle
    final_df = final_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    
    # Reorder columns explicitly for clean database schema and CSV layout
    column_order = [
        'word', 
        'arpabet_phonemes', 
        'ipa_phonemes', 
        'scount', 
        'class_label', 
        'subclass', 
        'is_imaginary'
    ]
    final_df = final_df[column_order]
    
    # Export to SQLite
    final_df.to_sql(OUTPUT_TABLE, conn, if_exists='replace', index=False)
    cursor.executescript(f"""
        CREATE INDEX IF NOT EXISTS idx_out_class ON {OUTPUT_TABLE}(class_label);
        CREATE INDEX IF NOT EXISTS idx_out_subclass ON {OUTPUT_TABLE}(subclass);
        CREATE INDEX IF NOT EXISTS idx_out_scount ON {OUTPUT_TABLE}(scount);
        CREATE INDEX IF NOT EXISTS idx_out_imaginary ON {OUTPUT_TABLE}(is_imaginary);
        CREATE INDEX IF NOT EXISTS idx_out_arpabet ON {OUTPUT_TABLE}(arpabet_phonemes);
        CREATE INDEX IF NOT EXISTS idx_out_ipa ON {OUTPUT_TABLE}(ipa_phonemes);
    """)
    
    # Export to flat CSV manifest for TTS engine consumption
    final_df.to_csv(OUTPUT_CSV, index=False)
    
    conn.commit()
    conn.close()
    
    # -----------------------------------------------------------------
    # PRINT PRODUCTION VERIFICATION METRICS
    # -----------------------------------------------------------------
    print("\n" + "="*70)
    print("                 PRODUCTION WORDLIST BUILD SUMMARY")
    print("="*70)
    print(f"Total Unique Lexical Entries Generated : {len(final_df):,}")
    print(f"SQLite Output Table                    : '{OUTPUT_TABLE}' (in {DB_PATH})")
    print(f"CSV Manifest Export                    : '{OUTPUT_CSV}'")
    print("="*70)
    
    print("\n--- SAMPLE OUTPUT WITH DUAL PHONEME TRANSLATIONS ---")
    sample_rows = final_df.sample(n=5, random_state=42)
    for _, r in sample_rows.iterrows():
        print(f"  Word: {r['word']:<22} | ARPABET: {r['arpabet_phonemes']:<18} | IPA: {r['ipa_phonemes']}")
    
    print("\n--- CLASS DISTRIBUTION ---")
    class_summary = final_df.groupby('class_label').size().reset_index(name='Word Count')
    class_summary['Percentage'] = (class_summary['Word Count'] / len(final_df)) * 100
    for _, r in class_summary.iterrows():
        print(f"  {r['class_label']:<12}: {r['Word Count']:>8,} words ({r['Percentage']:>5.2f}%)")
        
    print("\n--- SUBCLASS & SOURCE BREAKDOWN ---")
    sub_summary = final_df.groupby(['class_label', 'subclass', 'is_imaginary']).size().reset_index(name='Count')
    for _, r in sub_summary.iterrows():
        src_type = "Imaginary (Synthetic)" if r['is_imaginary'] == 1 else "Real (Dictionary)"
        print(f"  [{r['class_label']:<7}] {r['subclass']:<24} | {src_type:<22} : {r['Count']:>7,} words")
        
    print("\n--- SYLLABLE COUNT DISTRIBUTION (GENERAL SPEECH & ADVERSARIES) ---")
    syl_summary = final_df.groupby('scount').size().reset_index(name='Count')
    for _, r in syl_summary.iterrows():
        print(f"  {r['scount']} Syllable(s): {r['Count']:>8,} words")
        
    # Calculate Diphone Coverage Yield
    total_vocab_diphones = len(markov.vocabulary_diphones)
    captured_diphones = len(markov.seen_diphones)
    coverage_pct = (captured_diphones / total_vocab_diphones * 100) if total_vocab_diphones > 0 else 0.0
    
    print("\n--- ACOUSTIC DIPHONE COVERAGE METRICS ---")
    print(f"  Total Valid English Diphones in Lexicon : {total_vocab_diphones:,}")
    print(f"  Captured Diphones in Production Build   : {captured_diphones:,}")
    print(f"  Estimated Diphone Saturation Rate       : {coverage_pct:.2f}%")
    print("="*70)
    print(f"[{pd.Timestamp.now()}] Build completed successfully. Ready for TTS synthesis pipeline.\n")


if __name__ == '__main__':
    build_production_wordlist()