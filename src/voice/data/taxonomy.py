"""L1 language taxonomy and typological/phonological metadata.

Implements the methodological correction from project review: speakers are grouped
by L1 language rather than country of origin (e.g., separating Urdu, Pashto, Punjabi,
Sindhi, Hindko, and Pahari rather than pooling Pakistan).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LanguageProfile:
    """Typological and phonological profile of an L1 language."""

    l1_name: str
    iso_639_3: str
    family: str
    region: str
    joshi_class: int  # 0-5 from Joshi et al. (2020); -1 if unmapped
    has_dental_fricative: bool  # Whether L1 inventory includes /θ, ð/
    allows_complex_coda: bool  # Whether L1 permits multi-consonant syllable codas
    is_tonal: bool
    is_native_english: bool = False

    @property
    def resource_tier(self) -> str:
        if self.is_native_english:
            return "native"
        return "high_resource" if self.joshi_class >= 3 else "low_resource"


L1_TAXONOMY: dict[str, LanguageProfile] = {
    "English": LanguageProfile(
        "English", "eng", "Germanic", "Native (US/UK/AU)", 5, True, True, False, True
    ),
    # Indo-Aryan (South Asia)
    "Hindi": LanguageProfile(
        "Hindi", "hin", "Indo-Aryan", "South Asia", 4, False, True, False
    ),
    "Urdu": LanguageProfile(
        "Urdu", "urd", "Indo-Aryan", "South Asia", 3, False, True, False
    ),
    "Bengali": LanguageProfile(
        "Bengali", "ben", "Indo-Aryan", "South Asia", 3, False, False, False
    ),
    "Sylheti": LanguageProfile(
        "Sylheti", "syl", "Indo-Aryan", "South Asia", 0, False, False, True
    ),
    "Chittagonian": LanguageProfile(
        "Chittagonian", "ctg", "Indo-Aryan", "South Asia", 0, False, False, False
    ),
    "Punjabi": LanguageProfile(
        "Punjabi", "pan", "Indo-Aryan", "South Asia", 2, False, True, True
    ),
    "Gujarati": LanguageProfile(
        "Gujarati", "guj", "Indo-Aryan", "South Asia", 1, False, True, False
    ),
    "Marathi": LanguageProfile(
        "Marathi", "mar", "Indo-Aryan", "South Asia", 2, False, True, False
    ),
    "Nepali": LanguageProfile(
        "Nepali", "npi", "Indo-Aryan", "South Asia", 1, False, False, False
    ),
    "Sinhala": LanguageProfile(
        "Sinhala", "sin", "Indo-Aryan", "South Asia", 0, False, False, False
    ),
    "Sindhi": LanguageProfile(
        "Sindhi", "snd", "Indo-Aryan", "South Asia", 1, False, False, False
    ),
    "Pahari": LanguageProfile(
        "Pahari", "phr", "Indo-Aryan", "South Asia", 0, False, False, True
    ),
    "Hindko": LanguageProfile(
        "Hindko", "hno", "Indo-Aryan", "South Asia", 0, False, False, False
    ),
    "Oriya": LanguageProfile(
        "Oriya", "ori", "Indo-Aryan", "South Asia", 1, False, False, False
    ),
    "Assamese": LanguageProfile(
        "Assamese", "asm", "Indo-Aryan", "South Asia", 1, False, False, False
    ),
    "Konkani": LanguageProfile(
        "Konkani", "kok", "Indo-Aryan", "South Asia", 1, False, False, False
    ),
    # Dravidian (South Asia)
    "Tamil": LanguageProfile(
        "Tamil", "tam", "Dravidian", "South Asia", 3, False, False, False
    ),
    "Telugu": LanguageProfile(
        "Telugu", "tel", "Dravidian", "South Asia", 1, False, False, False
    ),
    "Kannada": LanguageProfile(
        "Kannada", "kan", "Dravidian", "South Asia", 1, False, False, False
    ),
    "Malayalam": LanguageProfile(
        "Malayalam", "mal", "Dravidian", "South Asia", 1, False, False, False
    ),
    "Tulu": LanguageProfile(
        "Tulu", "tcy", "Dravidian", "South Asia", 0, False, False, False
    ),
    # Iranian (South Asia)
    "Pashto": LanguageProfile(
        "Pashto", "pus", "Iranian", "South Asia", 1, False, True, False
    ),
    # Sino-Tibetan (South Asia)
    "Newar": LanguageProfile(
        "Newar", "new", "Sino-Tibetan", "South Asia", 1, False, False, False
    ),
    "Newari": LanguageProfile(
        "Newar", "new", "Sino-Tibetan", "South Asia", 1, False, False, False
    ),
    "Manipuri": LanguageProfile(
        "Manipuri", "mni", "Sino-Tibetan", "South Asia", 1, False, False, True
    ),
    "Mizo": LanguageProfile(
        "Mizo", "lus", "Sino-Tibetan", "South Asia", 1, False, False, True
    ),
    # Southeast Asia (Kra-Dai, Austroasiatic)
    "Thai": LanguageProfile(
        "Thai", "tha", "Kra-Dai", "Southeast Asia", 3, False, False, True
    ),
    "Khmer": LanguageProfile(
        "Khmer", "khm", "Austroasiatic", "Southeast Asia", 1, False, False, False
    ),
    "Vietnamese": LanguageProfile(
        "Vietnamese", "vie", "Austroasiatic", "Southeast Asia", 4, False, False, True
    ),
    "Burmese": LanguageProfile(
        "Burmese", "mya", "Sino-Tibetan", "Southeast Asia", 1, True, False, True
    ),
}

_ALIASES: dict[str, str] = {
    "english (native)": "English",
    "american english": "English",
    "british english": "English",
    "australian english": "English",
    "bangla": "Bengali",
    "odia": "Oriya",
    "panjabi": "Punjabi",
    "sinhalese": "Sinhala",
    "cambodian": "Khmer",
    "newari": "Newar",
    "hindi/urdu": "Hindi",
    "marwari": "Hindi",
}


def canonicalize_l1(raw_language: str, country: str = "") -> LanguageProfile:
    """Normalizes a raw language label into a canonical LanguageProfile.

    Note: Speakers labeled 'English' whose country of origin is in South/Southeast
    Asia (matching Hasini's study rule for english37, english111, english370, english519)
    are marked ``is_native_english=False`` as South Asian English L1 speakers.
    """
    cleaned = raw_language.strip()
    lower = cleaned.lower()
    canonical_name = _ALIASES.get(lower, cleaned)

    # Case-insensitive lookup.
    for key, profile in L1_TAXONOMY.items():
        if key.lower() == canonical_name.lower():
            if profile.is_native_english and country.strip().lower() in {
                "india",
                "pakistan",
                "sri lanka",
                "bangladesh",
                "nepal",
                "thailand",
                "cambodia",
            }:
                return LanguageProfile(
                    l1_name="South Asian English",
                    iso_639_3="eng-SA",
                    family="Germanic (Contact)",
                    region="South Asia",
                    joshi_class=5,
                    has_dental_fricative=False,
                    allows_complex_coda=True,
                    is_tonal=False,
                    is_native_english=False,
                )
            return profile

    return LanguageProfile(
        l1_name=canonical_name or "Unknown",
        iso_639_3="und",
        family="Other",
        region="Unknown",
        joshi_class=-1,
        has_dental_fricative=False,
        allows_complex_coda=False,
        is_tonal=False,
        is_native_english=False,
    )
