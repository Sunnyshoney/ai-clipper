# AI Video Studio V1 (MVP)

A private dashboard you can use from your phone, with two modules:

1. **Clip a video**: upload a video or paste a link, then write an instruction such as *"Make 2 vertical clips of
   20-40 seconds about deadhead miles and fuel costs, with captions and a voiceover intro"*. The studio picks the
   segments, reframes them, burns in word-by-word captions and gives you MP4s.
2. **Create a video**: write an instruction such as *"Create a 30-second vertical video about how small fleets
   cut empty miles, covering backhauls, load boards and route planning. End with: Try it free."* The studio
   writes the script, voices it, builds the visuals, captions it and renders an MP4. Add `Script:` followed by
   your own text and it reads your words exactly.

**Free and local by default.** No paid API is ever called. Nothing is ever published: there is no upload or
publish code at all. You review and download every file.

## Run it

```bash
pip install -r scripts/requirements.txt flask      # includes faster-whisper (speech-to-text) and yt-dlp (links)
python -m studio serve                              # open http://127.0.0.1:8765
python -m studio health                             # which engines are available
```

To use it from your phone on the same Wi-Fi or a VPN, set a token. The server won't listen beyond localhost
without one:

```bash
STUDIO_TOKEN=$(openssl rand -hex 16) python -m studio serve --host 0.0.0.0
# then open http://<computer-ip>:8765/?token=<token> once; it sets a cookie and drops the token from the URL
```

Command line:

```bash
python -m studio clip talk.mp4 "2 vertical clips about pricing, 20-40 seconds" [--subtitles talk.srt]
python -m studio create "A horizontal 45 second explainer on what a load board is" [--media a.jpg b.mp4]
```

## What it is built from

| Piece | Source |
|---|---|
| Transcription (word timestamps) | **faster-whisper**, through Clipsmith's `transcribe()` |
| Loudness, segment features, boundary snapping, reframing (face / blur / split), word-by-word captions, encoding | **ai-clipper / Clipsmith** (this repo, `scripts/clipper`), used as a library |
| Word-timing estimation for TTS and subtitle files | **PurffleShorts** `timing.py` (vendored, MIT) |
| Script-writing brief for the optional local LLM, scene and search-term flow | **MoneyPrinterTurbo** `generate_script` / `generate_terms` (adapted) |
| Prompt parsing, prompt-aware ranking, TTS, generated scene cards, dashboard, job queue | new, in `studio/` |

The only change to Clipsmith itself is a new `16:9` (1920x1080) output shape, used for horizontal videos.

## Engines and approval switches

| Feature | Default (free, local) | Optional |
|---|---|---|
| Speech-to-text | faster-whisper, if installed | or upload a `.srt`/`.vtt` |
| Voice | ffmpeg `flite`, or `espeak-ng` | Edge neural voices: `pip install edge-tts` **and** `STUDIO_ALLOW_NETWORK_APIS=1` |
| Script / re-ranking | rule-based | local LLM: `STUDIO_LLM_URL=http://127.0.0.1:11434 STUDIO_LLM_MODEL=llama3.1:8b` (Ollama) |
| Remote LLM | refused | only with `STUDIO_ALLOW_REMOTE_LLM=1` (it may cost money) |
| Visuals | generated scene cards, or your own images and clips | Pexels stock: `PEXELS_API_KEY` **and** `STUDIO_ALLOW_NETWORK_APIS=1` |
| URL input | direct `.mp4`/`.mov`/... links | any site, with `pip install yt-dlp` |
| Publishing | **not available** | none |

## How the clip selection works

1. The instruction is parsed into a clip count, a length range, the shape (9:16, 16:9, 1:1, 4:5), the topic,
   the tone, and whether to add captions and a voiceover.
2. Every sentence-aligned window in the length range is scored with Clipsmith's heuristic features.
3. Windows are re-ranked by how closely they match the prompt's topic words (70%) and by clip strength (30%).
   Windows that open on the topic get a bonus. When a prompt names several topics ("A and B"), each clip
   focuses on a different one. A local LLM, when configured, can reorder the top candidates.
4. Clipsmith snaps the boundaries, reframes, captions and encodes. If you asked for a voiceover, a spoken
   title is mixed over the opening and the original audio is ducked under it.

## Privacy protections

- Without a token, the server only answers requests addressed to localhost names. That blocks DNS-rebinding
  attacks. Add extra names with `STUDIO_ALLOWED_HOSTS`.
- Requests that create or delete jobs from another website are refused, so a page can't start jobs on you
  (CSRF).
- Video links that point at localhost or your local network are refused, including after redirects. Set
  `STUDIO_ALLOW_PRIVATE_URLS=1` to allow them.
- Free models still download once when first used: the faster-whisper weights from Hugging Face and the
  YuNet face model. yt-dlp contacts the sites you give it links to.

## Known limits (V1)

- The offline script writer only restates what the instruction says, so the narration is generic. For a
  better script, use `Script:` with your own text or turn on a local LLM.
- The flite voice sounds robotic. espeak-ng is similar. Edge voices sound natural, but they are online
  services and need approval.
- Face tracking needs OpenCV's face models. Where they are missing, the clipper falls back to blur framing
  (the full frame over a blurred copy of itself).
- There is no background music yet.
- There is one worker, so jobs run one at a time.
- "AI segment selection" is keyword (TF-IDF) and loudness scoring unless a local LLM is configured.
- It uses Flask's built-in server: fine for private use, not for public hosting.

## Tests

```bash
python -m pytest tests/test_studio.py tests/test_studio_e2e.py   # unit + real renders (~30 s)
python -m studio.samples.make_demo_source out/                     # builds the demo talk used for the clip sample
```
