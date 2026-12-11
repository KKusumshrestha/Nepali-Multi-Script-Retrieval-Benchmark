"""Nepal-specific Romanized-to-Devanagari transliterator.

Handles:
  - Matra-aware consonant-vowel pairing (ब + ि = बि, not बइ)
  - Virama for consonant clusters (र + ् + त = र्त)
  - Word-level exception table for common Nepali words

The exception table covers the ~40 words that appear in the 96 Romanized
queries and that the mechanical transliteration gets wrong (bibaha -> विवाह,
nagarikta -> नागरिकता, etc.). Words not in the table fall back to the
mechanical transliterator.
"""

# Word-level exceptions: (romanized_lowercase, devanagari)
EXCEPTIONS = {
    "bibaha": "विवाह",
    "darta": "दर्ता",
    "nagarikta": "नागरिकता",
    "nagrikta": "नागरिकता",
    "kampani": "कम्पनी",
    "kmpani": "कम्पनी",
    "pramanpatra": "प्रमाणपत्र",
    "pramanit": "प्रमाणित",
    "jagga": "जग्गा",
    "jagaja": "जग्गा",
    "lalpurja": "लालपुर्जा",
    "bhata": "भत्ता",
    "bhatta": "भत्ता",
    "passport": "राहदानी",
    "rahdani": "राहदानी",
    "rahadani": "राहदानी",
    "garna": "गर्न",
    "garne": "गर्ने",
    "gareko": "गरेको",
    "gareka": "गरेका",
    "banaune": "बनाउने",
    "banaunu": "बनाउनु",
    "kasari": "कसरी",
    "kaha": "कहाँ",
    "kina": "किन",
    "kati": "कति",
    "kahile": "कहिले",
    "ajai": "अझै",
    "ajjai": "अझै",
    "aaja": "आज",
    "aajai": "आजै",
    "chha": "छ",
    "chhaina": "छैन",
    "bhayo": "भयो",
    "bhaeko": "भएको",
    "hunchha": "हुन्छ",
    "huncha": "हुन्छ",
    "garchha": "गर्छ",
    "garcha": "गर्छ",
    "sakchha": "सक्छ",
    "sakchhu": "सक्छु",
    "parchha": "पर्छ",
    "parcha": "पर्छ",
    "lagchha": "लाग्छ",
    "lagcha": "लाग्छ",
    "lagxa": "लाग्छ",
    "lagx": "लाग्छ",
    "din": "दिन",
    "dina": "दिन",
    "mahina": "महिना",
    "mahin": "महिना",
    "barsa": "वर्ष",
    "barsh": "वर्ष",
    "sal": "साल",
    "saal": "साल",
    "kami": "कमी",
    "dherai": "धेरै",
    "thorai": "थोरै",
    "ramro": "राम्रो",
    "naramro": "नराम्रो",
    "sajilo": "सजिलो",
    "garho": "गाह्रो",
    "paisa": "पैसा",
    "rupaiya": "रुपैयाँ",
    "rupaya": "रुपैयाँ",
    "nepali": "नेपाली",
    "nepal": "नेपाल",
    "kathmandu": "काठमाडौं",
    "bidesh": "विदेश",
    "swadesh": "स्वदेश",
    "manche": "मान्छे",
    "manxe": "मान्छे",
    "buba": "बुबा",
    "aama": "आमा",
    "ama": "आमा",
    "chhora": "छोरा",
    "chhori": "छोरी",
    "shriman": "श्रीमान",
    "shrimati": "श्रीमती",
    "buhari": "बुहारी",
    "sasura": "ससुरा",
    "sasurali": "ससुराली",
    "mrityu": "मृत्यु",
    "mrit": "मृत",
    "janm": "जन्म",
    "janma": "जन्म",
    "janmeko": "जन्मेको",
    "mrityu_darta": "मृत्यु दर्ता",
    "birth": "जन्म",
    "death": "मृत्यु",
    "citizenship": "नागरिकता",
    "divorce": "सम्बन्ध विच्छेद",
    "marriage": "विवाह",
    "tax": "कर",
    "form": "फाराम",
    "fee": "शुल्क",
    "document": "कागजात",
    "documents": "कागजातहरु",
    "bank": "बैंक",
    "account": "खाता",
    "pan": "प्यान",
    "vat": "भ्याट",
    "nid": "राष्ट्रिय परिचयपत्र",
    "renew": "नवीकरण",
    "renewal": "नवीकरण",
    "paune": "पाउने",
    "paine": "पाइने",
    "nata": "नाता",
    "nat": "नाता",
}

# Consonants: longest first
CONSONANTS = [
    ("chh", "छ"), ("kh", "ख"), ("gh", "घ"), ("jh", "झ"),
    ("th", "थ"), ("dh", "ध"), ("ph", "फ"), ("bh", "भ"),
    ("ch", "च"), ("sh", "श"),
    ("k", "क"), ("g", "ग"), ("j", "ज"),
    ("T", "ट"), ("D", "ड"), ("N", "ण"),
    ("t", "त"), ("d", "द"), ("n", "न"),
    ("p", "प"), ("b", "ब"),
    ("m", "म"),
    ("y", "य"),
    ("r", "र"),
    ("l", "ल"),
    ("v", "व"), ("w", "व"),
    ("s", "स"),
    ("h", "ह"),
    ("f", "फ"),
    ("z", "ज"),
    ("q", "क"),
]

# Vowels: (roman, full_form, matra)
# matra = "" means inherent 'a'
VOWELS = [
    ("aa", "आ", "ा"),
    ("ai", "ऐ", "ै"),
    ("au", "औ", "ौ"),
    ("ee", "ई", "ी"),
    ("oo", "ऊ", "ू"),
    ("ou", "औ", "ौ"),
    ("a",  "अ", ""),
    ("i",  "इ", "ि"),
    ("I",  "ई", "ी"),
    ("u",  "उ", "ु"),
    ("U",  "ऊ", "ू"),
    ("e",  "ए", "े"),
    ("E",  "ए", "े"),
    ("o",  "ओ", "ो"),
    ("O",  "ओ", "ो"),
]

LOANWORDS = {
    "online", "offline", "ocr", "company", "login", "logout",
    "email", "password", "user", "print", "download",
    "upload", "click", "button", "menu", "home", "site", "app", "mobile",
    "phone", "no", "com", "www", "http", "https", "gov", "np", "otp",
    "sms", "pdf", "doc", "viber", "whatsapp",
}

VIRAMA = "्"


def _match_longest(word, i, table):
    for entry in table:
        pat = entry[0]
        if word.startswith(pat, i):
            return pat, list(entry[1:])
    return None, None


def _is_consonant_at(word, i):
    p, _ = _match_longest(word, i, CONSONANTS)
    return p is not None


def _transliterate_word(word):
    """Matra-aware + virama-aware transliteration."""
    w = word
    n = len(w)
    i = 0
    out = []
    while i < n:
        c_pat, c_vals = _match_longest(w, i, CONSONANTS)
        if c_pat:
            consonant = c_vals[0]
            i += len(c_pat)
            # Look for vowel (matra)
            v_pat, v_vals = _match_longest(w, i, VOWELS)
            if v_pat:
                full, matra = v_vals
                out.append(consonant + matra)
                i += len(v_pat)
            else:
                # No vowel: check if next is a consonant (needs virama)
                if i < n and _is_consonant_at(w, i):
                    out.append(consonant + VIRAMA)
                else:
                    # No next consonant and no vowel: inherent 'a'
                    out.append(consonant)
            continue
        v_pat, v_vals = _match_longest(w, i, VOWELS)
        if v_pat:
            full, matra = v_vals
            out.append(full)
            i += len(v_pat)
            continue
        out.append(w[i])
        i += 1
    return "".join(out)


def transliterate_nepali(text):
    if not text:
        return text
    out_words = []
    for word in text.split():
        prefix = ""
        suffix = ""
        s = word
        while s and not s[0].isalnum():
            prefix += s[0]
            s = s[1:]
        while s and not s[-1].isalnum():
            suffix = s[-1] + suffix
            s = s[:-1]
        if not s:
            out_words.append(prefix + suffix)
            continue
        # Exception table (word-level)
        if s.lower() in EXCEPTIONS:
            out_words.append(prefix + EXCEPTIONS[s.lower()] + suffix)
            continue
        if s.lower() in LOANWORDS:
            out_words.append(prefix + s + suffix)
            continue
        if not all(c.isascii() for c in s):
            out_words.append(prefix + s + suffix)
            continue
        out_words.append(prefix + _transliterate_word(s) + suffix)
    return " ".join(out_words)


if __name__ == "__main__":
    samples = [
        "bibaha darta ajai?",
        "nagarikta kasari banaune",
        "kampani darta online?",
        "passport renew garna kati lagxa",
        "lalpurja kasari paune",
        "bhata kati paune",
        "nata pramanit kaha",
        "janma darta kaha huncha",
    ]
    for s in samples:
        print(s, "->", transliterate_nepali(s))
