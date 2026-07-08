'''
Majority of the is from class notes and previous HW Assignment implementations
References:
[1] https://docs.docker.com/guides/language-translation/
[2] MCP server sample code from lecture
'''

from __future__ import annotations

from typing import Any, Dict

from deep_translator import GoogleTranslator
from fastmcp import FastMCP

mcp = FastMCP("Multilingual Translation Service (FastMCP)")


SUPPORTED_LANGUAGES = {
    "english": "en",
    "spanish": "es",
    "french": "fr",
    "italian": "it",
}


def _normalize_language(language: str) -> str:
    lang = language.strip().lower()
    if lang in SUPPORTED_LANGUAGES:
        return SUPPORTED_LANGUAGES[lang]
    if lang in SUPPORTED_LANGUAGES.values():
        return lang
    raise ValueError("Unsupported language. Supported languages: English (en), Spanish (es), French (fr), Italian (it).")

@mcp.tool
def translate_text(text: str, source_language: str, target_language: str) -> Dict[str, Any]:
    """
    Translate text between English, Spanish, French, and Italian.

    Accepted language values for source_language and target_language:
    - Names: english, spanish, french, italian
    - Codes: en, es, fr, it
    """
    cleaned_text = text.strip()
    if not cleaned_text:
        raise ValueError("Input text cannot be empty.")

    source_code = _normalize_language(source_language)
    target_code = _normalize_language(target_language)

    if source_code == target_code:
        translated_text = cleaned_text
    else:
        translated_text = GoogleTranslator(source=source_code, target=target_code).translate(cleaned_text)

    return {
        "source_language": source_code,
        "target_language": target_code,
        "original_text": cleaned_text,
        "translated_text": translated_text,
    }


if __name__ == "__main__":
    mcp.run(transport="http", host="0.0.0.0", port=9000)
