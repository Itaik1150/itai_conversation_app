# Changes from the original app

This repository is a modified copy of
[pollen-robotics/reachy_mini_conversation_app](https://github.com/pollen-robotics/reachy_mini_conversation_app)
at tag `v1.3.0` (commit `320c189`, 2026-12-02), which is licensed under the Apache License 2.0
(see [LICENSE](LICENSE)). The original's history is kept in this repository's git history; the
changes below were made in December 2026 by Itai Kohn with Claude.

## Renamed, so it installs beside the original

- The package `reachy_mini_conversation_app` is now `itai_conversation_app`: the folder under
  `src/`, every import in `src/` and `tests/`, and the project name, console script and app entry
  point in `pyproject.toml`.
- The data package `reachy_talk_data`, which carries the bundled personalities, is now
  `itai_talk_data` (`setup.py`, `pyproject.toml`, `src/itai_conversation_app/config.py`).
- The settings folder is `~/.config/reachy_mini/itai_conversation_app` instead of
  `~/.config/reachy_mini/conversation_app` (`config.py`, `resolve_instance_path`).

Apart from these renames, only the files listed below were changed.

## `src/itai_conversation_app/config.py`

- New settings read from the environment: `OPENAI_API_KEY`, `OPENAI_REALTIME_MODEL`,
  `OPENAI_TRANSCRIPTION_MODEL`, `OPENAI_OUTPUT_GAIN`.
- `openai_backend_enabled()`: true when an OpenAI key is set.
- `get_available_voices()` and `get_default_voice()` return OpenAI's voices when OpenAI is in use.
- `OPENAI_VOICE_FOR_HF_VOICE`: each of the original's voice names mapped to an OpenAI voice.
- Hebrew added to `HF_SPEECH_LANGUAGES`.

## `src/itai_conversation_app/huggingface_realtime.py`

These apply only when an OpenAI key is set, except the last two items, which apply in both modes.

- `_build_realtime_client` builds a client for OpenAI's hosted Realtime service, and the model is
  named when connecting.
- The session asks for 24 kHz PCM, and for transcription by the configured model; the language is
  left out when it is "auto".
- Microphone audio is converted to 24 kHz before it is sent, and reply audio back to the robot's
  rate and then amplified, before the handler's own timing and playback code sees it.
- A reply that called only motion tools is followed by one request for a spoken reply, once per
  user turn, never during idle behaviour and never after `idle_do_nothing` or `go_to_sleep`.
- `change_voice` reopens the session and greets again.
- `_resolve_backend_voice` maps the original's voice names to OpenAI voices.
- The backend error `response_cancel_not_active` is logged at debug level and not shown in the chat.
- New log lines, in both modes: when the greeting's first audio arrives; the level of each reply's
  audio; and for how much of a reply's playback the local barge-in turned the volume down.

## New files

- `src/itai_conversation_app/audio/resample.py`: `StreamResampler`, a streaming sample-rate
  converter for int16 mono audio that keeps its filter state between chunks.
- `src/itai_conversation_app/audio/loudness.py`: `apply_gain`, a gain with a soft limiter.
- `tests/audio/test_resample.py`, `tests/audio/test_loudness.py`: tests for the two files above.
- `CHANGES-FROM-UPSTREAM.md`: this file.

## Other files

- `README.md`: a new first part describing this copy; the original documentation follows it.
- `.env.example`: the four new settings.
- `pyproject.toml`: project name, description, console script, entry point, package data.
- Removed: `.github/` (the original's continuous integration and its publishing to Hugging Face)
  and `uv.lock` (it described the original package).
