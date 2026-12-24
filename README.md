# Xio AI Assistant

Desktop chat in Kivy with optional voice, web search and persistent memory.
Python 3.11–3.12. Run from a checkout of this branch.

```sh
git clone https://github.com/Kingmoefa/XIOAI.git
cd XIOAI
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp example.env .env
# Edit .env before starting
python main.py
```

On Windows use `.venv\Scripts\activate` and copy the template manually.
Keep your keys in the ignored .env file.

## Chat

Set OPENAI_API_KEY or TOGETHER_API_KEY. Override the model IDs in .env
if your account requires different chat-completions models. Setting both
keys sends each question and up to ten prior turns to **both** providers.
The first nonempty successful answer wins. Remaining HTTP requests are
cancelled locally, but both providers may bill you. Set only one key to
limit costs. Model requests share a 30-second deadline.

Send or press Enter. A new question or mode change cancels the previous
interaction. Only completed exchanges enter memory. Use “time” for the
local clock, “My name is Alice” for an introduction and “bye” to quit.
Names are part of the rolling history. Inputs are limited to 4000 characters.

Search is explicit. With TAVILY_API_KEY set, type `/search latest Mars news`.
Only the query is sent to Tavily. Results go to the configured models.
Check sources before relying on answers.

## Memory and upgrades

Default memory lasts until exit. For Upstash REST set all three of
UPSTASH_URL, UPSTASH_TOKEN and XIO_PROFILE. Use a distinct profile per
person (1–80 letters, digits, underscores or hyphens). The last ten pairs
are stored as JSON under `xio:v2:<profile>` without automatic expiry.
Delete that key to clear saved data after closing Xio. Use one running
instance per profile. Profiles separate history within a trusted desktop
installation and provide no authentication. Never distribute shared tokens.

Legacy chat1 and user_name data remain untouched. Remove old REDIS_URL
and REDIS_TOKEN settings. A failed initial read stops startup to avoid
overwriting existing data. Failed saves are retried with the next answer.

## Audio

Install PortAudio headers (Debian/Ubuntu packages portaudio19-dev and
python3-dev), then run `python -m pip install -r requirements-voice.txt`.
Configure AZURE_SPEECH_KEY and AZURE_SPEECH_REGION. Azure receives
answer text for playback, including in text mode when configured.
Select Speak to Xio to send microphone audio to Google for English
transcription. Xio listens again after playback. Press Speak to interrupt
playback or a model request. A microphone capture already in progress may
finish in the background. Wait for it to release the device before retrying.

## Offline checks

```sh
python -m unittest -v
SDL_VIDEODRIVER=offscreen python smoke_ui.py
```

The second command uses SDL offscreen on Linux. On a desktop run
`python smoke_ui.py` with Azure settings unset. Tests use simulated HTTP
responses and do not verify subscriptions, model availability or hardware.

## Screenshots from the original version

[Mode selection](screenshots/AI%20HP.png) · [Text](screenshots/text%20xio.png) · [Voice](screenshots/speach%20xio.png)

## License
MIT License

## Contact
- **Author:** Harmony Echewisi
- **Email:** Afrozorro@protonmail.com
- **LinkedIn:** www.linkedin.com/in/harmonyechewisi

---
