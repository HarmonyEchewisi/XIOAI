"""Optional audio dependencies are loaded only in voice mode."""

import asyncio
import os
import re
import threading

microphone = threading.Lock()


def listen():
    import speech_recognition as sr

    if not microphone.acquire(blocking=False):
        raise RuntimeError("Microphone busy")
    try:
        recognizer = sr.Recognizer()
        recognizer.operation_timeout = 10
        with sr.Microphone() as source:
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=20)
        return recognizer.recognize_google(audio)
    finally:
        microphone.release()


async def speak(text):
    import azure.cognitiveservices.speech as speech

    config = speech.SpeechConfig(
        subscription=os.environ["AZURE_SPEECH_KEY"],
        region=os.environ["AZURE_SPEECH_REGION"],
    )
    synth = speech.SpeechSynthesizer(speech_config=config)
    clean = clean_text_for_speech(text)
    if not clean:
        return
    operation = synth.speak_text_async(clean)
    try:
        async with asyncio.timeout(90):
            result = await asyncio.to_thread(operation.get)
    except (asyncio.CancelledError, TimeoutError):
        synth.stop_speaking_async()
        raise
    if result.reason != speech.ResultReason.SynthesizingAudioCompleted:
        raise RuntimeError("Speech failed")


def clean_text_for_speech(text):
    """
    Clean up text for speech synthesis by removing code blocks, markdown, and common symbols.
    Also expands common abbreviations to their full forms for natural speech.
    """
    # Remove triple backtick code blocks
    text = re.sub(r"```[\s\S]*?```", "", text)
    # Remove inline code
    text = re.sub(r"`[^`]+`", "", text)
    # Expand common abbreviations (do this before symbol removal)
    abbr_map = {
        r"\be\.g\.[,\.:;]?": "for example",
        r"\bi\.e\.[,\.:;]?": "that is",
        r"\betc\.[,\.:;]?": "and so on",
        r"\bvs\.[,\.:;]?": "versus",
        r"\bapprox\.[,\.:;]?": "approximately",
        r"\binfo\b": "information",
        r"\basap\b": "as soon as possible",
        r"\bbtw\b": "by the way",
    }
    for abbr, full in abbr_map.items():
        text = re.sub(abbr, full, text, flags=re.IGNORECASE)
    # Remove markdown formatting symbols
    text = re.sub(r"[\*_#>\[\]{}\(\)\-~]", "", text)
    # Remove URLs
    text = re.sub(r"http[s]?://\S+", "", text)
    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text)
    return text.strip()
