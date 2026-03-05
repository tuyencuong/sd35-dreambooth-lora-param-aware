#!/usr/bin/env python3
"""
Dataset handling for DreamBooth LoRA training
Contains DreamBoothDataset and parameter extraction utilities
"""

import itertools
import logging
import re
import random
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from PIL.ImageOps import exif_transpose
from tqdm.auto import tqdm
import numpy as np
import unicodedata

logger = logging.getLogger(__name__)

# FIXED: Dynamic categories vocabulary - will be overridden by schema configuration
# This is just a fallback for backward compatibility
CATEGORIES_VOCAB = {
    "cooling_type": ["650-1H", "AC", "FC", "Q"],
    "micro_type": [
        "Network", "Pearlite", "Pearlite and Spheroidite",
        "Pearlite and Widmanstatten", "Spheroidite", "Spheroidite and Widmanstatten"
    ],
    "A_type": ["CFB2", "1", "2", "3", "5", "8", "10", "11", "12"],  # inferred from normalize_category
    "direction": ["horizontal", "vertical"],
    "angle": ["perpendicular", "tilt"]
}

def _read_text_file_any_encoding(path: Path) -> Optional[str]:
    # Try the usual suspects first; then a permissive fallback
    encodings = ["utf-8", "utf-8-sig", "utf-16", "utf-16-le", "utf-16-be", "cp1252"]
    for enc in encodings:
        try:
            with open(path, "r", encoding=enc) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
        except Exception:
            break
    # Last resort: binary read with 'latin-1' ignoring errors
    try:
        with open(path, "rb") as f:
            raw = f.read()
        return raw.decode("latin-1", errors="ignore")
    except Exception:
        return None

def audit_txt_prompts(dataset):
    """FIXED: Schema-aware audit function that uses dataset's actual parameter keys"""
    missing_num = {key: 0 for key in dataset.param_keys}
    missing_cat = {key: 0 for key in dataset.cat_keys}

    for p in dataset.params:
        # numeric - use actual schema keys
        for k in missing_num:
            if p.get(k, None) is None:
                missing_num[k] += 1

        # categorical - use actual schema keys  
        for k in missing_cat:
            if p.get(k, None) is None or p.get(k) not in dataset.categories_vocab.get(k, []):
                missing_cat[k] += 1

    if missing_num:
        logger.warning(f"[AUDIT] Missing numeric fields: {missing_num}")
    if missing_cat:
        logger.warning(f"[AUDIT] Unknown/empty categorical fields: {missing_cat}")


class ParameterExtractor:
    """Enhanced parameter extraction from text descriptions with robust pattern matching"""
    
    def __init__(self):
        # Comprehensive pattern lists for parameter extraction
        self.pattern_lists = {
            'temperature': [
                # FIXED: Primary patterns for UHCS - handle "Annealed at 970 °C" format
                r'(?:annealed|heated|processed|treated)\s+at\s+(\d+\.?\d*)\s*[°o]?\s*[Cc]',
                r'(\d+\.?\d*)\s*[°o]\s*[Cc](?!\s*for)',  # "970 °C" but not "970 °C for"
                # Secondary patterns
                r'(?:at|with|using|under|processed|treated|heated|aged|sintered)(?:\s+a)?\s*(?:temperature(?:\s+of)?)?\s*(\d+\.?\d*)\s*(?:[°o]?\s*[Cc]|deg|degrees|celsius)',
                r'temperature(?:\s+of|:|\s+is|\s+was)?\s*(\d+\.?\d*)\s*(?:[°o]?\s*[Cc]|deg|degrees|celsius)',
                r'(\d+\.?\d*)\s*degrees?\s*[Cc](?:elsius)?',
                r'(?:thermal|heat)\s*treatment\s*(?:at|of)?\s*(\d+\.?\d*)\s*[°o]?\s*[Cc]',
                r'(?:furnace|oven)\s*(?:at|temperature)?\s*(\d+\.?\d*)\s*[°o]?\s*[Cc]',
            ],
            'time': [
                # FIXED: Primary patterns for UHCS - handle "for 90 minutes" format  
                r'for\s+(\d+\.?\d*)\s+minutes?',
                r'for\s+(\d+\.?\d*)\s+mins?',
                r'for\s+(\d+\.?\d*)\s+(?:hr|hrs|hour|hours|h)\b',
                # Secondary patterns
                r'(?:for|during|after|with|over|throughout|held\s+for)(?:\s+a)?\s*(?:time|period|duration)?\s*(\d+\.?\d*)\s*(?:min|mins|minutes|minute|hr|hrs|hour|hours|h|s|sec|secs|second|seconds)',
                r'(?:annealed|heated|processed|quenched|treated)\s*.*?for\s*(\d+\.?\d*)\s*(?:min|mins|minutes|minute|hr|hrs|hour|hours|h)',
                r'time(?:\s+of|:|\s+is|\s+was)?\s*(\d+\.?\d*)\s*(?:min|mins|minutes|minute|hr|hrs|hour|hours|h)',
                r'(\d+\.?\d*)\s*(?:min|mins|minutes|minute)(?:\s+(?:treatment|annealing|heating|processing))?',
                r'(\d+\.?\d*)\s*(?:hr|hrs|hour|hours|h)(?:\s+(?:treatment|annealing|heating|processing))?',
                r'(?:held|maintained|kept)\s*for\s*(\d+\.?\d*)\s*(?:min|mins|minutes|minute|hr|hrs|hour|hours|h)',
            ],
            'magnification': [
                # FIXED: Primary patterns for UHCS - handle "Captured at 98× magnification" format
                r'captured\s+at\s+(\d+\.?\d*)[×xX]\s*magnification',
                r'(\d+\.?\d*)[×xX]\s*magnification',
                # Secondary patterns
                r'(?:at|with|using|captured\s+at)(?:\s+a)?\s*(?:magnification(?:\s+of)?)?\s*(\d+\.?\d*)[×xX]',
                r'magnification(?:\s+of|:|\s+is|\s+was)?\s*(\d+\.?\d*)[×xX]',
                r'captured\s+at\s+(\d+\.?\d*)[×xX]',
                r'(?:SEM|TEM|microscopy|imaging|imaged|observed|viewed)\s*(?:at|with)?\s*(\d+\.?\d*)[×xX]',
                r'(?:micrograph|image)\s*(?:at|taken\s+at)\s*(\d+\.?\d*)[×xX]',
                r'(\d+\.?\d*)[×xX]\s*(?:SEM|TEM|microscopy|micrograph)',
                r'scale\s*(?:bar|marker)?\s*(?:at|of)?\s*(\d+\.?\d*)[×xX]',
            ],
            'cooling_type': [
                # FIXED: Primary patterns for UHCS - handle "then air-cooled" and "then quenched" formats
                r'then\s+(air-cooled|air\s+cooled|furnace-cooled|furnace\s+cooled|quenched)',
                r'then\s+(water-cooled|water\s+cooled|oil-cooled|oil\s+cooled)',
                r'then\s+(slow-cooled|slow\s+cooled|rapid-cooled|rapid\s+cooled|fast-cooled|fast\s+cooled)',
                # Extract direct cooling type mentions
                r'\b(air-cooled|furnace-cooled|water-cooled|oil-cooled|slow-cooled|rapid-cooled|fast-cooled)\b',
                r'\b(quenched)\b',
                # Secondary patterns 
                r'(?:cooling|cooled|quench|quenched)(?:\s+(?:method|type|with|by|in))?\s*(furnace|air|water|oil|slow|ambient|AC|FC|Q|650-1H)',
                r'(\d{3,4})\s*(?:[°o]?\s*[Cc])\s*(?:for|×)\s*(\d+\.?\d*)\s*(?:h|hr|hrs|hour|hours|min|mins|minutes)',
                r'(?:air|furnace|water|oil)[-\s]*cool(?:ed|ing)?',
                r'(?:slow|rapid|fast)[-\s]*cool(?:ed|ing)?',
                r'quench(?:ed|ing)?\s*(?:in|with)?\s*(?:water|oil|air)?',
                r'ambient\s*(?:cooling|temperature)',
            ],
            'micro_type': [
                # FIXED: Primary patterns for UHCS - handle complex microstructure descriptions
                r'^([A-Z][a-z]+(?:\s+[a-z]+)*)\s+microstructure',  # "Spheroidite microstructure"
                r'^(Mixed\s+[a-z]+\s+and\s+[A-Z][a-z]+)\s+microstructure',  # "Mixed pearlite and Widmanstatten microstructure"
                r'^(A\s+cementite\s+network)\s+microstructure',  # "A cementite network microstructure"
                # Specific combinations from examples
                r'(cementite\s+network)\s+microstructure',
                r'(pearlite\s+and\s+Widmanstatten)\s+microstructure',
                r'(spheroidite\s+and\s+Widmanstatten)\s+microstructure',
                r'(spheroidite)\s+microstructure',
                r'(pearlite)\s+microstructure',
                r'(widmanstatten)\s+microstructure',
                # Secondary patterns
                r'(?:microstructure|structure|phase|consists\s+of|showing|containing|with)\s*((?:pearlite|spheroidite|widmanstatten|network|lamellar|globular|bainite)(?:\s+and\s+(?:pearlite|spheroidite|widmanstatten|network|lamellar|globular|bainite))*)',
                r'(?:Mixed\s+)?(pearlite\s+and\s+(?:spheroidite|widmanstatten))',
                r'(?:Mixed\s+)?(spheroidite\s+and\s+(?:pearlite|widmanstatten))',
                r'(network)\s+microstructure',
                r'(pearlite\s+and\s+spheroidite)',
                r'(pearlite\s+and\s+widmanstatten)',
                r'(spheroidite\s+and\s+widmanstatten)',
                r'(spheroidite\s+and\s+pearlite)',
                r'(widmanstatten\s+and\s+pearlite)',
                r'(widmanstatten\s+and\s+spheroidite)',
                r'(?:primarily|mostly|mainly)\s*(pearlite|spheroidite|widmanstatten|network)',
                r'(network\s+structure)',
                r'((?:fine|coarse)?\s*(?:pearlite|spheroidite|widmanstatten))',
                r'cementite\s+(network)',
            ],
            # === FIXED: Aachen continuous parameters ===
            'phase_temp': [
                # Pattern 1: "Sample with phase transformation temperature 450°C"
                r'phase\s+transformation\s+temperature\s+(\d+\.?\d*)\s*[°o]?\s*[Cc]?',
                # Pattern 2: "Phase temp 400°C"  
                r'phase\s+temp(?:erature)?\s+(\d+\.?\d*)\s*[°o]?\s*[Cc]?',
                # Pattern 3: More flexible matching
                r'phase.*?(?:temp|temperature).*?(\d+\.?\d*)\s*[°o]?\s*[Cc]?',
                # Pattern 4: Direct number + °C context
                r'(?:phase|transformation).*?(\d+\.?\d*)\s*[°o]?\s*[Cc]',
            ],
            'dist_edge': [
                # Pattern 1: "distance to edge 10mm"
                r'distance\s+to\s+(?:the\s+)?edge\s+(\d+\.?\d*)\s*(?:mm)?',
                # Pattern 2: "dist_edge 5mm" 
                r'dist[_\s]?edge\s+(\d+\.?\d*)\s*(?:mm)?',
                # Pattern 3: More flexible matching
                r'distance.*?edge.*?(\d+\.?\d*)\s*mm',
                # Pattern 4: Simple "edge X mm"
                r'edge\s+(\d+\.?\d*)\s*(?:mm)?',
            ],

            # === MASSIVELY ENHANCED: Aachen categorical parameters ===
            'A_type': [
                # Pattern 1: Explicit "A_type" mentions with various separators
                r'A[_\s]?type\s*[:\-=]?\s*([A-Za-z0-9]+)',
                r'A[_\s]?type\s+([A-Za-z0-9]+)(?:\s*[,\s]|$)',
                
                # Pattern 2: "type X" variations (case insensitive)
                r'\btype\s+([1-9]|1[0-2]|CFB2)\b',
                r'\bType\s+([1-9]|1[0-2]|CFB2)\b',
                r'\bTYPE\s+([1-9]|1[0-2]|CFB2)\b',
                
                # Pattern 3: CFB2 specific (always extract CFB2 when found)
                r'\b(CFB2)\b',
                r'\b(cfb2)\b',  # lowercase variant
                
                # Pattern 4: Context-aware single/double digit extraction
                # Look for numbers NOT followed by temperature or distance indicators
                r'(?<![\d.])\b([1-9])\b(?![°\d.]*[Cc]|[°\d.]*mm|[×xX]|\d|\.)',
                r'(?<![\d.])\b(1[0-2])\b(?![°\d.]*[Cc]|[°\d.]*mm|[×xX]|\d|\.)',
                
                # Pattern 5: In comma-separated lists with direction/angle
                r'(CFB2|[1-9]|1[0-2])(?:\s*,\s*(?:horizontal|vertical|perpendicular|tilt))',
                r'(?:horizontal|vertical|perpendicular|tilt)(?:\s*,\s*)(CFB2|[1-9]|1[0-2])',
                
                # Pattern 6: A_type in various word contexts
                r'\bA[\s_-]?type[\s:=\-]*([1-9]|1[0-2]|CFB2)\b',
                r'\bA[\s_-]?Type[\s:=\-]*([1-9]|1[0-2]|CFB2)\b',
                
                # Pattern 7: Standalone numbers at word boundaries in A_type contexts
                # More permissive patterns for isolated numbers
                r'(?:^|\s|,)([1-9])(?=\s*,|\s*$|\s+(?:horizontal|vertical|perpendicular|tilt))',
                r'(?:^|\s|,)(1[0-2])(?=\s*,|\s*$|\s+(?:horizontal|vertical|perpendicular|tilt))',
                
                # Pattern 8: Very permissive - any valid A_type value at word boundaries
                # with strong negative lookbehind/ahead for temperature/distance/magnification
                r'(?<![\d.°]C\s?)(?<![\d.°]\s?)(?<![\d.]mm\s?)(?<![\d.]×)\b([1-9])\b(?!\s*[°×]|\s*mm|\s*[CcFf]|\s*\d)',
                r'(?<![\d.°]C\s?)(?<![\d.°]\s?)(?<![\d.]mm\s?)(?<![\d.]×)\b(1[0-2])\b(?!\s*[°×]|\s*mm|\s*[CcFf]|\s*\d)',
                
                # Pattern 9: Last resort - any A_type values in known positions
                # Look for patterns like "... 5 horizontal perpendicular" 
                r'\b([1-9]|1[0-2]|CFB2)\s+(?:horizontal|vertical)',
                r'\b([1-9]|1[0-2]|CFB2)\s+(?:perpendicular|tilt)',
                r'(?:horizontal|vertical)\s+([1-9]|1[0-2]|CFB2)',
                r'(?:perpendicular|tilt)\s+([1-9]|1[0-2]|CFB2)',
            ],
            'direction': [
                # Pattern 1: "horizontal direction" or "vertical direction"
                r'(horizontal|vertical)\s+direction',
                # Pattern 2: "direction horizontal" or "direction vertical"  
                r'direction\s+(horizontal|vertical)',
                # Pattern 3: Just the values alone
                r'\b(horizontal|vertical)\b',
            ],
            'angle': [
                # Pattern 1: "perpendicular angle" or "tilt angle"
                r'(perpendicular|tilt)\s+angle',
                # Pattern 2: "angle perpendicular" or "angle tilt"
                r'angle\s+(perpendicular|tilt)',
                # Pattern 3: Just the values alone
                r'\b(perpendicular|tilt)\b',
            ]
        }

        # NEW: compact/pinned-format patterns (e.g., "970 90 98.0 AC Network")
        self.compact_patterns = {
            'structured_5': r'^(\d+\.?\d*)\s+(\d+\.?\d*[smhSMH]?)\s+(\d+\.?\d*)\s+([A-Za-z0-9\-]+)\s+([A-Za-z][A-Za-z_\-\s]+)$',
            'structured_4': r'^(\d+\.?\d*)\s+(\d+\.?\d*[smhSMH]?)\s+(\d+\.?\d*)\s+([A-Za-z0-9\-]+)$',
            'structured_3': r'^(\d+\.?\d*)\s+(\d+\.?\d*[smhSMH]?)\s+(\d+\.?\d*)$',
        }


        # Enhanced unit conversions
        self.unit_conversions = {
            'time': {
                r'(\d+\.?\d*)\s*(?:hr|hrs|hour|hours|h)\b': 60.0,  # Convert hours to minutes
                r'(\d+\.?\d*)\s*(?:s|sec|secs|second|seconds)\b': 1/60.0,  # Convert seconds to minutes
                r'(\d+\.?\d*)\s*(?:d|day|days)\b': 24*60.0,  # Convert days to minutes
                r'(\d+\.?\d*)\s*(?:week|weeks|w)\b': 7*24*60.0,  # Convert weeks to minutes
                r'(\d+\.?\d*)\s*[mM]\b': 1.0  # Convert M (minutes) to minutes
            },
            'temperature': {
                r'(\d+\.?\d*)\s*(?:K|kelvin)\b': lambda x: x - 273.15,  # Convert Kelvin to Celsius
                r'(\d+\.?\d*)\s*(?:F|fahrenheit)\b': lambda x: (x - 32) * 5/9,  # Convert Fahrenheit to Celsius
            }
        }

    @staticmethod
    def _strip_diacritics(s: str) -> str:
        """Remove diacritics from string"""
        return "".join(
            c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)
        )

    @classmethod
    def _norm_text(cls, s: str) -> str:
        """Normalize text for matching"""
        s = cls._strip_diacritics(s)
        s = s.lower().strip()
        s = s.replace("&", "and")
        s = re.sub(r"\s+", " ", s)
        s = re.sub(r"[^a-z0-9\s]+", "", s)
        return s

    def _canonicalize_cooling(self, raw: str) -> Optional[str]:
        """Robust cooling type canonicalization with better pattern matching for UHCS examples"""
        if not raw or not isinstance(raw, str):
            return None

        # NEW: handle compact codes & simple synonyms first
        s_raw = raw.strip()
        s_up  = s_raw.upper()
        compact_mappings = {
            'AC': 'AC',
            'FC': 'FC', 
            'Q': 'Q',
            '650-1H': '650-1H',
            'AIR': 'AC',
            'FURNACE': 'FC',
            'WATER': 'Q',
            'OIL': 'Q',
            'QUENCH': 'Q',
            'QUENCHED': 'Q',  # Added for examples
            'AR': 'AC',  # Added for UHCS 'AR' meaning air cooled
            # FIXED: Add UHCS-specific cooling pattern mappings
            'AIR-COOLED': 'AC',
            'FURNACE-COOLED': 'FC',
            'WATER-COOLED': 'Q',
            'OIL-COOLED': 'Q',
            'SLOW-COOLED': 'FC',
            'RAPID-COOLED': 'Q',
            'FAST-COOLED': 'Q',
        }
        if s_up in compact_mappings:
            return compact_mappings[s_up]

        # Fallback to existing robust phrase/schedule parsing
        s = s_raw.lower()
        s = re.sub(r"\s+", " ", s)

        # FIXED: Enhanced pattern matching for UHCS examples
        # Handle "then air-cooled" -> AC
        if re.search(r'(?:then\s+)?air[\s-]*cool(?:ed|ing)?', s):
            return "AC"
        # Handle "then furnace-cooled" -> FC  
        if re.search(r'(?:then\s+)?furnace[\s-]*cool(?:ed|ing)?', s):
            return "FC"
        # Handle "then quenched" -> Q
        if re.search(r'(?:then\s+)?quench(?:ed|ing)?', s):
            return "Q"
        # Handle "then slow-cooled" -> FC
        if re.search(r'(?:then\s+)?slow[\s-]*cool(?:ed|ing)?', s):
            return "FC"
        # Handle "then rapid/fast-cooled" -> Q
        if re.search(r'(?:then\s+)?(?:rapid|fast)[\s-]*cool(?:ed|ing)?', s):
            return "Q"

        # NEW: Direct extraction from cooling type patterns
        cooling_patterns = [
            (r'\b(air-cooled|air\s+cooled)\b', 'AC'),
            (r'\b(furnace-cooled|furnace\s+cooled)\b', 'FC'),
            (r'\b(water-cooled|water\s+cooled)\b', 'Q'),
            (r'\b(oil-cooled|oil\s+cooled)\b', 'Q'),
            (r'\b(slow-cooled|slow\s+cooled)\b', 'FC'),
            (r'\b(rapid-cooled|rapid\s+cooled|fast-cooled|fast\s+cooled)\b', 'Q'),
            (r'\bquenched\b', 'Q'),
        ]
        
        for pattern, result in cooling_patterns:
            if re.search(pattern, s):
                return result

        # ---- 1) SCHEDULE: 650 °C ~ 1 h => 650-1H ----
        temp_pat = r'(?:^|[^0-9])(?P<t>\d{3,4})\s*(?:[°o]?\s*[c]|celsius|deg\s*c)\b'
        dur_pat  = r'(?P<d>\d+\.?\d*)\s*(?:m|min|mins|minute|minutes|h|hr|hrs|hour|hours)\b'

        for tmatch in re.finditer(temp_pat, s, flags=re.IGNORECASE):
            try:
                t_val = int(float(tmatch.group('t')))
            except Exception:
                continue
            if t_val == 650:
                start = max(0, tmatch.start() - 60)
                end   = min(len(s), tmatch.end() + 60)
                window = s[start:end]
                for dmatch in re.finditer(dur_pat, window, flags=re.IGNORECASE):
                    span_text = window[dmatch.start():dmatch.end()]
                    d_val = float(dmatch.group('d'))
                    unit_is_hour = bool(re.search(r'\b(h|hr|hrs|hour|hours)\b', span_text))
                    minutes = d_val * 60.0 if unit_is_hour else d_val
                    if 55.0 <= minutes <= 65.0:
                        return "650-1H"

        # ---- 2) EXPLICIT COOLING PHRASES (hyphen/space tolerant) ----
        # furnace[- ]*cool(ed|ing) → FC
        if re.search(r'\bfurnace[\s-]*cool(?:ed|ing)\b', s):
            return "FC"
        # air[- ]*cool(ed|ing) OR ambient → AC
        if re.search(r'\bair[\s-]*cool(?:ed|ing)\b', s) or re.search(r'\bambient\b', s):
            return "AC"
        # slow[- ]*cool(ed|ing) → FC (slow cooling is furnace-style)
        if re.search(r'\bslow[\s-]*cool(?:ed|ing)\b', s):
            return "FC"
        # rapid/fast[- ]*cool(ed|ing) → Q (treat "rapid/fast cooling" as quench)
        if re.search(r'\b(rapid|fast)[\s-]*cool(?:ed|ing)\b', s):
            return "Q"
        # water/oil quench
        if re.search(r'\bquench(?:ed|ing)?\b', s) and re.search(r'\b(water|oil|air)\b', s):
            return "Q"
        # plain "quenched"/"quenching" without medium → Q
        if re.search(r'\bquench(?:ed|ing)?\b', s):
            return "Q"

        # ---- 3) RELAXED COMPACT FORMS: 650c/60min, 650 c - 1 hr → 650-1H ----
        relaxed = re.search(
            r'(?P<t>\b650\b)\s*(?:[°o]?\s*[c]|celsius|deg\s*c)?\s*[/,;-]?\s*(?P<d>\d+\.?\d*)\s*(?P<u>m|min|mins|minute|minutes|h|hr|hrs|hour|hours)\b',
            s
        )
        if relaxed:
            d_val = float(relaxed.group('d'))
            u = relaxed.group('u')
            minutes = d_val * 60.0 if re.match(r'^(h|hr|hrs|hour|hours)$', u) else d_val
            if 55.0 <= minutes <= 65.0:
                return "650-1H"

        return None

    def _canonicalize_micro(self, raw: str) -> Optional[str]:
        """Enhanced microstructure type canonicalization for UHCS complex descriptions"""
        if not raw or not isinstance(raw, str):
            return None
            
        s = raw.lower().strip()
        s_clean = re.sub(r'[^a-z0-9\s]+', ' ', s)
        s_clean = re.sub(r'\s+', ' ', s_clean).strip()
        
        # FIXED: Enhanced handling for UHCS microstructure patterns
        # Remove common prefixes but preserve important context
        s_for_matching = s_clean.replace('mixed ', '').replace('a ', '').replace('cementite ', '').strip()

        def has_keyword(word):
            return re.search(rf'\b{word}\b', s_for_matching) is not None

        # FIXED: Direct pattern matching for UHCS examples first
        uhcs_patterns = [
            # Exact matches from your examples
            (r'(?:^|\s)(?:a\s+)?cementite\s+network\s+microstructure', 'Network'),
            (r'(?:^|\s)mixed\s+pearlite\s+and\s+widmanstatten\s+microstructure', 'Pearlite and Widmanstatten'), 
            (r'(?:^|\s)mixed\s+spheroidite\s+and\s+widmanstatten\s+microstructure', 'Spheroidite and Widmanstatten'),
            (r'(?:^|\s)spheroidite\s+microstructure', 'Spheroidite'),
            (r'(?:^|\s)pearlite\s+microstructure', 'Pearlite'),
            (r'(?:^|\s)widmanstatten\s+microstructure', 'Pearlite and Widmanstatten'),
            # Handle variations  
            (r'(?:^|\s)(?:mixed\s+)?pearlite\s+and\s+spheroidite', 'Pearlite and Spheroidite'),
            (r'(?:^|\s)(?:mixed\s+)?spheroidite\s+and\s+pearlite', 'Pearlite and Spheroidite'),
            (r'(?:^|\s)(?:mixed\s+)?pearlite\s+and\s+widmanstatten', 'Pearlite and Widmanstatten'),
            (r'(?:^|\s)(?:mixed\s+)?widmanstatten\s+and\s+pearlite', 'Pearlite and Widmanstatten'),
            (r'(?:^|\s)(?:mixed\s+)?spheroidite\s+and\s+widmanstatten', 'Spheroidite and Widmanstatten'),
            (r'(?:^|\s)(?:mixed\s+)?widmanstatten\s+and\s+spheroidite', 'Spheroidite and Widmanstatten'),
        ]
        
        # Try direct pattern matching first
        for pattern, result in uhcs_patterns:
            if re.search(pattern, s, re.IGNORECASE):
                return result

        # Special case for "cementite network microstructure"
        if 'cementite network' in s.lower():
            return 'Network'
        
        # Detect microstructure components
        has_network = has_keyword('network')
        has_pearlite = has_keyword('pearlite') or has_keyword('pearlitic') or has_keyword('lamellar')
        has_spheroidite = has_keyword('spheroidite') or has_keyword('spheroidal') or has_keyword('globular')
        has_widmanstatten = has_keyword('widmanstatten') or has_keyword('widmanst') or has_keyword('widman')

        # Prioritize exact matches for complex descriptions
        exact_matches = {
            'network': 'Network',
            'pearlite and spheroidite': 'Pearlite and Spheroidite',
            'spheroidite and pearlite': 'Pearlite and Spheroidite',
            'pearlite and widmanstatten': 'Pearlite and Widmanstatten',
            'widmanstatten and pearlite': 'Pearlite and Widmanstatten',
            'spheroidite and widmanstatten': 'Spheroidite and Widmanstatten',
            'widmanstatten and spheroidite': 'Spheroidite and Widmanstatten',
        }
        
        for pattern, result in exact_matches.items():
            if pattern in s_for_matching:
                return result

        # Apply hierarchical rules
        if has_network:
            return 'Network'
        elif has_pearlite and has_spheroidite and not has_widmanstatten:
            return 'Pearlite and Spheroidite'
        elif has_pearlite and has_widmanstatten and not has_spheroidite:
            return 'Pearlite and Widmanstatten'
        elif has_spheroidite and has_widmanstatten and not has_pearlite:
            return 'Spheroidite and Widmanstatten'
        elif has_pearlite and not (has_spheroidite or has_widmanstatten):
            return 'Pearlite'
        elif has_spheroidite and not (has_pearlite or has_widmanstatten):
            return 'Spheroidite'

        return None

    def normalize_category(self, key, raw):
        """Normalize categorical values with schema-aware handling"""
        if raw is None:
            return None
        
        # Legacy categories
        if key == "cooling_type":
            return self._canonicalize_cooling(raw)
        elif key == "micro_type":
            return self._canonicalize_micro(raw)
        
        # NEW: Aachen categories
        elif key == "direction":
            return raw.strip().lower()
        elif key == "angle":
            return raw.strip().lower()
        elif key == "A_type":
            r = raw.strip()
            # canonicalize CFB2 capitalization and plain numerics to strings
            if r.lower() == "cfb2": 
                return "CFB2"
            return r  # keep "1","2","3","5","8","10","11","12"
        
        return raw

    def _try_compact_extraction(self, prompt, num_keys, cat_keys):
        """Try to extract parameters from compact formats like:
        - "970 90 98.0 AC Network" (temp, time, mag, cooling, micro)
        - "970 90 98.0 AC"        (temp, time, mag, cooling)
        - "970 90 98.0"           (temp, time, mag)
        """
        p = prompt.strip()

        for pattern_name, pattern in self.compact_patterns.items():
            m = re.match(pattern, p)
            if m:
                return self._parse_compact_match(m, pattern_name, num_keys, cat_keys)

        return None

    def _parse_compact_match(self, match, pattern_name, num_keys, cat_keys):
        """Parse groups from a matched compact format"""
        params = {key: None for key in (list(num_keys) + list(cat_keys))}
        g = match.groups()

        # Map first three numbers to the first three numeric keys
        if len(num_keys) >= 3:
            # temperature, time, magnification by convention
            params[num_keys[0]] = float(g[0])
            
            # Parse time with possible unit
            time_str = g[1].strip()
            time_unit = time_str[-1].upper() if time_str[-1].isalpha() else None
            time_val = float(time_str[:-1] if time_unit else time_str)
            if time_unit == 'H':
                time_val *= 60.0
            elif time_unit == 'S':
                time_val /= 60.0
            # 'M' or no unit stays as minutes

            params[num_keys[1]] = time_val
            
            params[num_keys[2]] = float(g[2])

        if pattern_name == 'structured_5':
            # "... cooling, micro"
            cooling_raw = g[3].strip() if len(g) > 3 else None
            micro_raw   = g[4].strip() if len(g) > 4 else None
            params['cooling_type'] = self._canonicalize_cooling(cooling_raw)
            params['micro_type']   = self._canonicalize_micro(micro_raw)

        elif pattern_name == 'structured_4':
            # "... cooling"
            cooling_raw = g[3].strip() if len(g) > 3 else None
            params['cooling_type'] = self._canonicalize_cooling(cooling_raw)

        # structured_3 already handled by the first three numbers
        return params

    def extract_params(self, prompt, param_stats=None, *, numeric_keys=None, categorical_keys=None):
        """Extract all parameters from text descriptions - schema-aware version"""
        # Caller passes keys; otherwise fall back to legacy
        num_keys = list(numeric_keys or ['temperature','time','magnification'])
        cat_keys = list(categorical_keys or CATEGORIES_VOCAB.keys())
        all_param_keys = num_keys + cat_keys
        
        params = {key: None for key in all_param_keys}
        norm_prompt = prompt.lower().strip()

        # NEW: Try compact format first (fast exit if matched)
        compact_params = self._try_compact_extraction(prompt, num_keys, cat_keys)
        if compact_params:
            return compact_params
        
        # Extract continuous (numerical)
        for param_key in num_keys:
            if param_key not in self.pattern_lists:
                logger.warning(f"No patterns defined for parameter '{param_key}'")
                continue
                
            for pattern in self.pattern_lists.get(param_key, []):
                try:
                    match = re.search(pattern, prompt, re.IGNORECASE)
                    if match and len(match.groups()) > 0:
                        params[param_key] = float(match.group(1))
                        logger.debug(f"Extracted {param_key}: {params[param_key]} from pattern '{pattern}'")
                        break
                except (ValueError, IndexError, AttributeError) as e:
                    logger.debug(f"Pattern '{pattern}' failed for {param_key}: {e}")
                    continue
        
        # --- Always normalize TIME into minutes if we can detect a unit anywhere ---
        def _parse_time_to_minutes_text(text: str) -> Optional[float]:
            unit_patterns = [
                (r'(\d+\.?\d*)\s*(?:hr|hrs|hour|hours|h)\b', 60.0),
                (r'(\d+\.?\d*)\s*(?:min|mins|minute|minutes|m)\b', 1.0),
                (r'(\d+\.?\d*)\s*(?:s|sec|secs|second|seconds)\b', 1/60.0),
                (r'(\d+\.?\d*)\s*(?:d|day|days)\b', 24*60.0),
                (r'(\d+\.?\d*)\s*(?:week|weeks|w)\b', 7*24*60.0),
            ]
            for pat, mult in unit_patterns:
                m = re.search(pat, text, re.IGNORECASE)
                if m:
                    return float(m.group(1)) * mult
            return None

        # Normalize 'time' if it's part of this schema
        if 'time' in num_keys:
            minutes = _parse_time_to_minutes_text(prompt)
            if minutes is not None:
                params['time'] = minutes
        
        # Handle categorical parameters - schema-aware
        for cat_key in cat_keys:
            # Special handling for cooling_type with global sweep
            if cat_key == "cooling_type":
                global_cool = self._canonicalize_cooling(prompt)
                if global_cool:
                    params[cat_key] = global_cool
                    continue
            
            # Standard categorical extraction
            patterns = self.pattern_lists.get(cat_key, [])
            found = False
            for pat in patterns:
                try:
                    for match in re.finditer(pat, prompt, re.IGNORECASE):
                        if cat_key == "cooling_type":
                            if match.groups() and len(match.groups()) >= 2:
                                g1, g2 = match.group(1), match.group(2)
                                raw_val = f"{g1} °C for {g2} minutes"
                            elif match.groups():
                                raw_val = match.group(1)
                            else:
                                raw_val = match.group(0)
                            canon_val = self._canonicalize_cooling(raw_val)
                        elif cat_key == "micro_type":
                            raw_val = match.group(1) if match.groups() else match.group(0)
                            canon_val = self._canonicalize_micro(raw_val)
                        else:
                            # NEW: Use normalize_category for schema-aware handling
                            raw_val = match.group(1) if match.groups() else match.group(0)
                            canon_val = self.normalize_category(cat_key, raw_val)

                        if canon_val:
                            params[cat_key] = canon_val
                            found = True
                            break
                    if found:
                        break
                except (IndexError, AttributeError) as e:
                    logger.debug(f"Categorical extraction failed for {cat_key} with pattern '{pat}': {e}")
                    continue

        # Fill missing continuous parameters using dataset-derived ranges
        for param_key in num_keys:
            if params[param_key] is None:
                if param_stats and param_key in param_stats:
                    stats = param_stats[param_key]
                    min_val = stats.get('min', 0)
                    max_val = stats.get('max', 100)
                    if min_val < max_val:
                        params[param_key] = round(min_val + torch.rand(1).item() * (max_val - min_val), 1)
                        logger.debug(f"Filled missing {param_key} with random value: {params[param_key]}")
        
        logger.debug(f"Extracted parameters: {params}")
        return params


class PromptProcessor:
    """Handles prompt processing and token replacement"""
    
    def __init__(self, tokens_by_key=None):
        # NEW: Use dynamic tokens mapping from schema
        self.tokens_by_key = tokens_by_key or {}

    def process_parameter_tokens(self, prompt: str, params: dict, tokenizer=None) -> str:
        """Replace values in prompt with parameter tokens - schema-aware version"""
        out = prompt.strip()
        missing = []
        
        # Ensure every present param has its schema tokens
        for key, val in (params or {}).items():
            if val is None:
                continue
            token = self.tokens_by_key.get(key)
            if token and token not in out:
                missing.append(token)
        
        if missing:
            out = (out + " " + " ".join(missing)).strip()

        # Optional: truncate by tokenizer max len
        if tokenizer is not None:
            ids = tokenizer(out, truncation=False, return_tensors="pt")["input_ids"][0]
            while ids.shape[0] > 77:
                out = " ".join(out.split()[:-1])
                ids = tokenizer(out, truncation=False, return_tensors="pt")["input_ids"][0]
        
        return out

    def create_default_prompt(self, instance_prompt: str, params: dict) -> str:
        """Create a default prompt with appropriate tokens - schema-aware version"""
        toks = []
        for key, val in (params or {}).items():
            if val is None:
                continue
            token = self.tokens_by_key.get(key)
            if token:
                toks.append(token)
        
        suffix = (" " + " ".join(toks)).strip() if toks else ""
        return (instance_prompt + (" " + suffix if suffix else "")).strip()


class DreamBoothDataset(Dataset):
    """Enhanced DreamBooth dataset with robust parameter conditioning"""
    
    def __init__(
        self,
        instance_data_root,
        instance_prompt,
        class_prompt,
        class_data_root=None,
        class_num=None,
        size=512,
        repeats=1,
        center_crop=True,
        random_flip=False,
        vae=None,
        cache_latents=False,
        device=None,
        numeric_keys=None,
        categories_vocab=None,
        tokens_by_key=None,
        params_data_root=None,
    ):
        # CRITICAL FIX: Set instance_data_root FIRST before any other initialization
        self.instance_data_root = instance_data_root
        
        # Set basic attributes
        self.size = size
        self.center_crop = center_crop
        self.random_flip = random_flip
        self.cache_latents = cache_latents
        self.vae = vae
        self.device = device
        self.class_data_root = class_data_root
        self.class_num = class_num
        self.class_prompt = class_prompt
        self.instance_prompt = instance_prompt
        self.params_data_root = Path(params_data_root) if params_data_root else None
        if self.params_data_root is not None and not self.params_data_root.exists():
            raise ValueError(f"params_data_root does not exist: {self.params_data_root}")
        if self.params_data_root is not None:
            logger.info(f"Using separate parameter text source: {self.params_data_root}")

        # CRITICAL FIX: Ensure schema-specific parameters are properly set
        self.param_keys = list(numeric_keys or ['temperature','time','magnification'])
        self.categories_vocab = dict(categories_vocab or CATEGORIES_VOCAB)
        self.cat_keys = list(self.categories_vocab.keys())
        
        # Preserve these from original if needed (they are used in _update_param_statistics and elsewhere)
        self.all_param_keys = self.param_keys + self.cat_keys
        self.cat_stats = {k: {'counts': {v: 0 for v in self.categories_vocab[k]}} for k in self.cat_keys}
        
        logger.info(f"Dataset initialized with schema parameters:")
        logger.info(f" Numeric keys ({len(self.param_keys)}): {self.param_keys}")
        logger.info(f" Categorical keys ({len(self.cat_keys)}): {self.cat_keys}")
        logger.info(f" Categories vocab: {self.categories_vocab}")

        # Initialize components
        self.param_extractor = ParameterExtractor()
        self.prompt_processor = PromptProcessor(tokens_by_key)
        
        # CRITICAL FIX: Initialize param_stats dictionary BEFORE using it
        self.param_stats = {}
        
        # Initialize enhanced statistics tracking
        for key in self.param_keys:
            self.param_stats[key] = {
                'values': [],
                'min': float('inf'),
                'max': float('-inf'),
                'mean': None,
                'median': None,
                'q1': None,
                'q3': None,
                'std': None,
                'count': 0
            }
        
        # Process image files
        self._load_images()
        
        # Process prompts and parameters
        self._process_prompts()
        
        # Apply repeats
        if repeats > 1:
            self._apply_repeats(repeats)
        
        # Finalize statistics
        self._finalize_statistics()
        
        # Audit the dataset
        audit_txt_prompts(self)
        
        logger.info(f"Dataset initialized with {len(self.custom_instance_prompts)} total samples")
        logger.info(f"Parameter statistics: {self.param_stats}")

    def _load_images(self):
        """Load and validate image files"""
        allowed_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff', '.tif']
        instance_data_path = Path(self.instance_data_root)
        
        if not instance_data_path.exists():
            raise ValueError(f"Instance data directory {self.instance_data_root} does not exist")
            
        self.instance_image_paths = [
            path for path in instance_data_path.iterdir() 
            if path.suffix.lower() in allowed_extensions and path.is_file()
        ]
        
        if not self.instance_image_paths:
            raise ValueError(f"No valid images found in {self.instance_data_root}")
            
        self.num_instance_images = len(self.instance_image_paths)
        self.instance_data_root = instance_data_path
        
        logger.info(f"Found {self.num_instance_images} instance images")

        # Initialize class images handling
        if self.class_data_root:
            class_data_path = Path(self.class_data_root)
            if class_data_path.exists():
                self.class_images_path = [
                    path for path in class_data_path.iterdir() 
                    if path.suffix.lower() in allowed_extensions and path.is_file()
                ]
                self.num_class_images = len(self.class_images_path)
                logger.info(f"Found {self.num_class_images} class images")
            else:
                logger.warning(f"Class data directory {self.class_data_root} does not exist")
                self.class_images_path = []
                self.num_class_images = 0
        else:
            self.class_images_path = []
            self.num_class_images = 0

        # # Image transforms
        # self.image_transforms = transforms.Compose([
        #     transforms.Resize(self.size, interpolation=transforms.InterpolationMode.BILINEAR),
        #     transforms.CenterCrop(self.size) if self.center_crop else transforms.RandomCrop(self.size),
        #     transforms.ToTensor(),
        #     transforms.Normalize([0.5], [0.5]),
        # ]);

        # Step 1: Base geometric transforms
        base_transforms = [
            transforms.Resize(self.size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(self.size) if self.center_crop else transforms.RandomCrop(self.size),
        ]

        # Add conversion for grayscale images to RGB (replicates single channel across R/G/B)
        conversion = [transforms.Grayscale(num_output_channels=3)]

        # PIL-space augs (geometric/color) - adjusted for grayscale SEM images
        pil_augs = [
            # Lowered probability for ColorJitter to avoid over-distorting intensities in SEM
            transforms.RandomApply([transforms.ColorJitter(brightness=0.2, contrast=0.3, saturation=0, hue=0)], p=0.3),
        ]

        if self.random_flip:
            pil_augs += [transforms.RandomHorizontalFlip(p=0.5)]

        # Tensor-space augs (MUST come after ToTensor) - adjusted for SEM
        tensor_augs = [
            transforms.ToTensor(),
            # Lowered probability for GaussianBlur to preserve fine microstructures
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.5))], p=0.1),
            # Normalize for 3-channel RGB input expected by the model
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]

        self.image_transforms = transforms.Compose(base_transforms + conversion + pil_augs + tensor_augs)

        # Initialize containers for image metadata
        self.original_sizes = []
        self.crop_top_lefts = []

        # Pre-process all images to gather metadata
        logger.info("Pre-processing images and extracting metadata...")
        valid_image_paths = []
        
        for i, img_path in enumerate(tqdm(self.instance_image_paths, desc="Processing images")):
            try:
                with Image.open(img_path) as image:
                    image = exif_transpose(image.convert("RGB"))
                    self.original_sizes.append((image.height, image.width))
                    self.crop_top_lefts.append((0, 0))
                    valid_image_paths.append(img_path)
            except Exception as e:
                logger.warning(f"Skipping invalid image {img_path}: {e}")
                continue

        # Update with only valid images
        self.instance_image_paths = valid_image_paths
        self.num_instance_images = len(self.instance_image_paths)
        
        if self.num_instance_images == 0:
            raise ValueError("No valid images found after processing")

    def _process_prompts(self):
        """Extract prompts and parameters"""
        logger.info("Extracting prompts and parameters...")
        processed_prompts = []
        processed_params = []
        
        # DIAGNOSTIC: Track processing stats
        stats = {
            'total_images': 0,
            'txt_found': 0,
            'params_txt_found': 0,
            'txt_read_success': 0,
            'extraction_success': 0,
            'extraction_failure': 0,
            'default_used': 0
        }

        def _resolve_txt_path(base_dir: Path, stem: str) -> Path:
            txt_path = base_dir / f"{stem}.txt"

            # Case / suffix variations
            if not txt_path.exists():
                candidates = []
                for pat in [
                    f"{stem}.txt", f"{stem}.TXT", f"{stem}.Text", f"{stem}.Txt",
                    f"{stem}_caption.txt", f"{stem}_CAPTION.txt",
                    f"{stem}_label.txt", f"{stem}_LABEL.txt",
                    f"{stem}-caption.txt", f"{stem}-CAPTION.txt",
                ]:
                    candidates.extend(base_dir.glob(pat))
                if candidates:
                    txt_path = candidates[0]

            # Last resort: stem prefix
            if not txt_path.exists():
                wildcard = list(base_dir.glob(f"{stem}*.txt"))
                if wildcard:
                    txt_path = wildcard[0]
            return txt_path

        for i, img_path in enumerate(tqdm(self.instance_image_paths, desc="Processing prompts")):
            stats['total_images'] += 1

            # Prompt text source (always from instance folder)
            txt_path = _resolve_txt_path(img_path.parent, img_path.stem)
            # Parameter text source (optional separate folder)
            params_txt_path = txt_path
            if self.params_data_root is not None:
                alt = _resolve_txt_path(self.params_data_root, img_path.stem)
                if alt.exists():
                    params_txt_path = alt
                    stats['params_txt_found'] += 1

            if txt_path.exists():
                stats['txt_found'] += 1
                try:
                    prompt = _read_text_file_any_encoding(txt_path)
                    if prompt is not None:
                        prompt = prompt.strip()
                    else:
                        raise ValueError(f"Failed to decode caption with multiple encodings: {txt_path}")
          
                    if prompt:
                        stats['txt_read_success'] += 1
                        
                        # DIAGNOSTIC: Log first few prompts for debugging
                        if i < 5:
                            logger.info(f"[DEBUG {i}] Processing: {txt_path.name}")
                            logger.info(f"[DEBUG {i}] Prompt: {prompt[:100]}...")
                            if params_txt_path != txt_path:
                                logger.info(f"[DEBUG {i}] Params source: {params_txt_path.name}")

                        # Read parameter text (can be separate from prompt text)
                        if params_txt_path.exists():
                            param_text = _read_text_file_any_encoding(params_txt_path)
                            if param_text is None:
                                param_text = prompt
                            else:
                                param_text = param_text.strip()
                        else:
                            param_text = prompt
                        
                        # FIXED: Extract parameters without passing uninitialized param_stats
                        params = self.param_extractor.extract_params(
                            param_text,
                            param_stats=None,  # Don't pass empty param_stats
                            numeric_keys=self.param_keys,
                            categorical_keys=self.cat_keys
                        )
                        
                        # DIAGNOSTIC: Check if extraction worked
                        extracted_count = sum(1 for v in params.values() if v is not None)
                        if extracted_count > 0:
                            stats['extraction_success'] += 1
                            if i < 5:
                                logger.info(f"[DEBUG {i}] Extracted {extracted_count} params: {params}")
                        else:
                            stats['extraction_failure'] += 1
                            if i < 10:  # Show more failures for debugging
                                logger.warning(f"[DEBUG {i}] No parameters extracted from: {prompt[:100]}...")
                        
                        # Process prompt to include appropriate parameter tokens
                        processed_prompt = self._preprocess_prompt_with_parameters(prompt, params)
                        
                        processed_prompts.append(processed_prompt)
                        processed_params.append(params)
                        
                        # Update statistics for continuous parameters
                        self._update_param_statistics(params)
                        
                    else:
                        logger.warning(f"Empty prompt file {txt_path}. Using default.")
                        stats['default_used'] += 1
                        default_params = {key: None for key in self.all_param_keys}
                        default_prompt = self.prompt_processor.create_default_prompt(
                            self.instance_prompt, default_params)
                        processed_prompts.append(default_prompt)
                        processed_params.append(default_params)
                        
                except Exception as e:
                    logger.error(f"Error reading prompt file {txt_path}: {e}")
                    stats['default_used'] += 1
                    default_params = {key: None for key in self.all_param_keys}
                    default_prompt = self.prompt_processor.create_default_prompt(
                        self.instance_prompt, default_params)
                    processed_prompts.append(default_prompt)
                    processed_params.append(default_params)
            else:
                logger.warning(f"No prompt file for {img_path.name}. Using default.")
                stats['default_used'] += 1
                default_params = {key: None for key in self.all_param_keys}
                default_prompt = self.prompt_processor.create_default_prompt(
                    self.instance_prompt, default_params)
                processed_prompts.append(default_prompt)
                processed_params.append(default_params)

        # DIAGNOSTIC: Log processing statistics
        logger.info(f"=== PROMPT PROCESSING STATISTICS ===")
        logger.info(f"Total images: {stats['total_images']}")
        logger.info(f"Text files found: {stats['txt_found']}")
        if self.params_data_root is not None:
            logger.info(f"Parameter text files found: {stats['params_txt_found']}")
        logger.info(f"Text files read successfully: {stats['txt_read_success']}")
        logger.info(f"Parameter extraction successful: {stats['extraction_success']}")
        logger.info(f"Parameter extraction failed: {stats['extraction_failure']}")
        logger.info(f"Default parameters used: {stats['default_used']}")
        logger.info(f"=====================================")
        
        # Store processed data
        self.custom_instance_prompts = processed_prompts
        self.params = processed_params

    def _preprocess_prompt_with_parameters(self, prompt, extracted_params):
        """
        CORRECTED: Use the improved token processing with proper validation
        
        Args:
            prompt: Original prompt string
            extracted_params: Dictionary of extracted parameters
            
        Returns:
            Processed prompt with special tokens
        """
        # Use the corrected function from text_encoding.py
        processed_prompt = self.prompt_processor.process_parameter_tokens(prompt, extracted_params)
        
        # # Validate that all parameter tokens are present
        # expected_tokens = []
        # for param_name, param_value in extracted_params.items():
        #     if param_value is not None:
        #         if param_name == 'temperature':
        #             expected_tokens.append('<proc_temp>')
        #         elif param_name == 'time':
        #             expected_tokens.append('<proc_time>')
        #         elif param_name == 'magnification':
        #             expected_tokens.append('<proc_mag>')
        #         elif param_name == 'cooling_type':
        #             expected_tokens.append('<cooling_type>')
        #         elif param_name == 'micro_type':
        #             expected_tokens.append('<micro_type>')
        
        # # Ensure all expected tokens are in the processed prompt
        # for token in expected_tokens:
        #     if token not in processed_prompt:
        #         processed_prompt += f" {token}"
        #         logger.warning(f"Added missing token {token} to prompt")
        
        logger.debug(f"Original: {prompt}")
        logger.debug(f"Processed: {processed_prompt}")
        logger.debug(f"Params: {extracted_params}")
        
        return processed_prompt

    def _apply_repeats(self, repeats):
        """Apply repeats to dataset"""
        logger.info(f"Applying {repeats} repeats to dataset...")
        self.original_sizes = list(itertools.chain.from_iterable(
            itertools.repeat(size, repeats) for size in self.original_sizes
        ))
        self.crop_top_lefts = list(itertools.chain.from_iterable(
            itertools.repeat(pos, repeats) for pos in self.crop_top_lefts
        ))
        self.custom_instance_prompts = list(itertools.chain.from_iterable(
            itertools.repeat(prompt, repeats) for prompt in self.custom_instance_prompts
        ))
        self.params = list(itertools.chain.from_iterable(
            itertools.repeat(params, repeats) for params in self.params
        ))
        self.instance_image_paths = list(itertools.chain.from_iterable(
            itertools.repeat(path, repeats) for path in self.instance_image_paths
        ))

    def _update_param_statistics(self, params):
        """Update running statistics for numerical parameters"""
        for key in self.param_keys:
            value = params.get(key)
            if value is not None:
                stats = self.param_stats[key]
                stats['values'].append(value)
                stats['min'] = min(stats['min'], value)
                stats['max'] = max(stats['max'], value)
                stats['count'] += 1

        # Update categorical statistics
        for key in self.cat_keys:
            value = params.get(key)
            if value is not None and value in self.cat_stats[key]['counts']:
                self.cat_stats[key]['counts'][value] += 1

    def _finalize_statistics(self):
        """Compute final statistics after all data is processed"""
        total_samples = max(1, int(getattr(self, "num_instance_images", 0)))
        # Guard against sparse/noisy extraction: tiny observed counts are not representative.
        min_samples_for_observed = max(2, int(0.01 * total_samples))

        defaults = {
            'temperature': {'mean': 800.0, 'std': 200.0, 'min': 600.0, 'max': 1000.0, 'median': 800.0, 'q1': 700.0, 'q3': 900.0},
            'time': {'mean': 60.0, 'std': 30.0, 'min': 10.0, 'max': 180.0, 'median': 60.0, 'q1': 30.0, 'q3': 90.0},
            'magnification': {'mean': 1000.0, 'std': 500.0, 'min': 100.0, 'max': 5000.0, 'median': 1000.0, 'q1': 500.0, 'q3': 2000.0}
        }

        for key in self.param_keys:
            values = self.param_stats[key]['values']
            observed_count = len(values)

            if observed_count >= min_samples_for_observed:
                values_array = np.array(values)
                self.param_stats[key]['mean'] = float(np.mean(values_array))
                self.param_stats[key]['median'] = float(np.median(values_array))
                self.param_stats[key]['std'] = float(np.std(values_array))
                self.param_stats[key]['q1'] = float(np.percentile(values_array, 25))
                self.param_stats[key]['q3'] = float(np.percentile(values_array, 75))
                
                logger.info(f"Statistics for {key}: mean={self.param_stats[key]['mean']:.2f}, "
                          f"std={self.param_stats[key]['std']:.2f}, "
                          f"range=[{self.param_stats[key]['min']:.2f}, {self.param_stats[key]['max']:.2f}]")
            elif observed_count > 0:
                # Sparse extraction can create pathological stats (e.g., std~0 from 1 sample).
                # Fall back to robust defaults and mark as unavailable for model stat update.
                if key in defaults:
                    self.param_stats[key].update(defaults[key])
                self.param_stats[key]['count'] = 0
                logger.warning(
                    f"Sparse data for {key}: {observed_count}/{total_samples} extracted "
                    f"(<{min_samples_for_observed}). Using defaults."
                )
            else:
                if key in defaults:
                    self.param_stats[key].update(defaults[key])
                    logger.warning(f"No data for {key}, using defaults")
            
            # CRITICAL FIX: Remove the values list to save memory and clear arrays
            self.param_stats[key].pop('values', None)
            
        # CRITICAL FIX: Force garbage collection after statistics computation
        import gc
        gc.collect()

    def __len__(self):
        return len(self.custom_instance_prompts)

    def __getitem__(self, index):
        example = {}
        idx = index % self.num_instance_images

        if self.cache_latents and hasattr(self, 'instance_latents') and self.instance_latents is not None:
            example["instance_latents"] = self.instance_latents[idx]
        else:
            try:
                with Image.open(self.instance_image_paths[idx]) as image:
                    # CRITICAL FIX: More robust image loading with format verification
                    image = exif_transpose(image.convert("RGB"))
                    
                    # Verify image is valid by checking basic properties
                    width, height = image.size
                    if width < 32 or height < 32:
                        raise ValueError(f"Image too small: {width}x{height}")
                    
                    # Convert to tensor first to ensure compatibility
                    image_tensor = self.image_transforms(image)
                    
                    # Verify tensor shape
                    if image_tensor.dim() != 3 or image_tensor.shape[0] != 3:
                        raise ValueError(f"Invalid tensor shape: {image_tensor.shape}")
                    
                    example["instance_images"] = image_tensor
                    
            except Exception as e:
                logger.error(f"Error loading image {self.instance_image_paths[idx]}: {e}")
                logger.warning(f"Creating fallback tensor for corrupted image: {self.instance_image_paths[idx].name}")
                
                # Create a valid fallback tensor with proper normalization
                fallback_tensor = torch.zeros(3, self.size, self.size)
                # Add some texture to avoid completely flat images
                fallback_tensor += 0.1 * torch.randn_like(fallback_tensor)
                # Normalize to [-1, 1] range like other images
                fallback_tensor = torch.clamp(fallback_tensor, -1.0, 1.0)
                example["instance_images"] = fallback_tensor

        example["original_size"] = self.original_sizes[idx]
        example["crop_top_left"] = self.crop_top_lefts[idx]
        example["instance_prompt"] = self.custom_instance_prompts[idx]
        example["params"] = self.params[idx]
        
        # NEW: Add stable sample index for latent caching
        example["sample_idx"] = index % self.num_instance_images

        if self.class_data_root and self.class_images_path:
            try:
                with Image.open(self.class_images_path[index % self.num_class_images]) as class_image:
                    class_image = exif_transpose(class_image.convert("RGB"))
                    example["class_images"] = self.image_transforms(class_image)
                    example["class_prompt"] = self.class_prompt
            except Exception as e:
                logger.error(f"Error loading class image: {e}")
                fallback_tensor = torch.zeros(3, self.size, self.size)
                fallback_tensor += 0.1 * torch.randn_like(fallback_tensor)
                fallback_tensor = torch.clamp(fallback_tensor, -1.0, 1.0)
                example["class_images"] = fallback_tensor
                example["class_prompt"] = self.class_prompt

        return example


class PromptDataset(Dataset):
    """Simple dataset to prepare prompts for class image generation"""

    def __init__(self, prompt, num_samples):
        self.prompt = prompt
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, index):
        example = {}
        example["prompt"] = self.prompt
        example["index"] = index
        return example


def collate_fn(examples, with_prior_preservation=False):
    """Collate function for DreamBooth dataset with schema-aware parameter handling"""
    has_latents = "instance_latents" in examples[0]

    if has_latents:
        model_input = [ex["instance_latents"] for ex in examples]
        batch = {"instance_latents": torch.stack(model_input)}
    else:
        pixel_values = torch.stack([ex["instance_images"] for ex in examples])
        pixel_values = pixel_values.to(memory_format=torch.contiguous_format)
        batch = {"pixel_values": pixel_values}

    # FIXED: Schema-aware parameter handling - get keys from first example
    params_list = [ex["params"] for ex in examples]
    batch["params"] = params_list
    batch["instance_prompt"] = [ex["instance_prompt"] for ex in examples]
    
    # Extract all parameter keys dynamically from the first example
    if params_list and params_list[0]:
        all_keys = list(params_list[0].keys())
        # Split into numeric and categorical based on common patterns
        # This is a heuristic - ideally we'd have this info from the dataset
        numeric_keys = [k for k in all_keys if k in ['temperature', 'time', 'magnification', 'phase_temp', 'dist_edge']]
        cat_keys = [k for k in all_keys if k not in numeric_keys]
    else:
        # Fallback to UHCS defaults
        numeric_keys = ["temperature", "time", "magnification"]
        cat_keys = list(CATEGORIES_VOCAB.keys())

    numerical_params = [{k: p.get(k, None) for k in numeric_keys} for p in params_list]
    categorical_params = [{k: p.get(k, None) for k in cat_keys} for p in params_list]
    prompts = [ex["instance_prompt"] for ex in examples]

    if with_prior_preservation:
        # Match DreamBooth behavior: concatenate class samples so the training step can split
        # [instance | class] along batch dimension and compute prior loss correctly.
        null_num = {k: None for k in numeric_keys}
        null_cat = {k: None for k in cat_keys}

        if has_latents and "class_latents" in examples[0]:
            batch["instance_latents"] = torch.cat(
                [batch["instance_latents"], torch.stack([ex["class_latents"] for ex in examples])],
                dim=0,
            )
        elif "class_images" in examples[0]:
            batch["pixel_values"] = torch.cat(
                [batch["pixel_values"], torch.stack([ex["class_images"] for ex in examples]).to(memory_format=torch.contiguous_format)],
                dim=0,
            )

        class_prompts = [ex.get("class_prompt", "") for ex in examples]
        prompts = prompts + class_prompts
        numerical_params = numerical_params + [null_num.copy() for _ in examples]
        categorical_params = categorical_params + [null_cat.copy() for _ in examples]

    batch["instance_prompt"] = prompts
    batch["numerical_params"] = numerical_params
    batch["categorical_params"] = categorical_params
    if "sample_idx" in examples[0]:
        batch["sample_idx"] = torch.tensor([ex["sample_idx"] for ex in examples], dtype=torch.long)

    # CRITICAL FIX: Convert tuples to tensors before stacking
    batch["original_size"] = torch.stack([torch.tensor(ex["original_size"]) for ex in examples])
    batch["crop_top_left"] = torch.stack([torch.tensor(ex["crop_top_left"]) for ex in examples])
    
    return batch


def make_collate_fn(numeric_keys, categories_vocab):
    """Factory function to create collate_fn with dynamic keys"""
    cat_keys = list(categories_vocab.keys())

    def _fn(examples, with_prior_preservation=False):
        has_latents = "instance_latents" in examples[0]
        if has_latents:
            batch = {"instance_latents": torch.stack([ex["instance_latents"] for ex in examples])}
        else:
            pixel_values = torch.stack([ex["instance_images"] for ex in examples]).to(memory_format=torch.contiguous_format)
            batch = {"pixel_values": pixel_values}

        params_list = [ex["params"] for ex in examples]
        prompts = [ex["instance_prompt"] for ex in examples]
        numerical_params = [{k: p.get(k) for k in numeric_keys} for p in params_list]
        categorical_params = [{k: p.get(k) for k in cat_keys} for p in params_list]
        batch["params"] = params_list
        batch["original_size"] = torch.stack([torch.tensor(ex["original_size"]) for ex in examples])
        batch["crop_top_left"] = torch.stack([torch.tensor(ex["crop_top_left"]) for ex in examples])
        if "sample_idx" in examples[0]:
            batch["sample_idx"] = torch.tensor([ex["sample_idx"] for ex in examples], dtype=torch.long)

        if with_prior_preservation:
            # Concatenate class half to keep training loss split behavior consistent.
            if has_latents and "class_latents" in examples[0]:
                batch["instance_latents"] = torch.cat(
                    [batch["instance_latents"], torch.stack([ex["class_latents"] for ex in examples])],
                    dim=0,
                )
            elif "class_images" in examples[0]:
                class_images = torch.stack([ex["class_images"] for ex in examples]).to(memory_format=torch.contiguous_format)
                batch["pixel_values"] = torch.cat([batch["pixel_values"], class_images], dim=0)

            class_prompts = [ex.get("class_prompt", "") for ex in examples]
            prompts = prompts + class_prompts
            numerical_params = numerical_params + [{k: None for k in numeric_keys} for _ in examples]
            categorical_params = categorical_params + [{k: None for k in cat_keys} for _ in examples]

        batch["instance_prompt"] = prompts
        batch["numerical_params"] = numerical_params
        batch["categorical_params"] = categorical_params
        return batch

    return _fn
