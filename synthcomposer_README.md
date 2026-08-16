# 🎹 SynthComposer — A Synthesizer AND a Composer, Both From Scratch

Every sound in the output track is generated as raw waveform math — no audio library, no MIDI, no samples. And every note was chosen algorithmically, not by a human. This is a full music production pipeline built entirely with `numpy`.

## What's actually implemented from scratch

**Synthesis:**
- Sine, saw, square, and triangle oscillators — pure waveform math
- ADSR envelopes (attack/decay/sustain/release amplitude shaping)
- **Karplus-Strong synthesis** — the real physical-modeling algorithm for plucked strings: seed a short delay line with noise, then repeatedly average-and-decay it every sample. That feedback loop is *why* it starts to sound like a plucked string instead of noise — this is genuine DSP, the same core idea used in real guitar-synth hardware
- Fully synthesized drums: a kick (pitch-swept sine + transient click), a snare (filtered noise + tone), a hi-hat (differentiated noise burst) — zero drum samples
- A multi-tap delay/echo effect and a soft-saturation limiter on the master bus

**Composition (music theory, coded):**
- Scale and chord-interval tables (Aeolian, Dorian, major, pentatonic)
- A chord-progression-driven arranger (three different progressions to draw from)
- A scale-constrained melodic **random walk** for the lead line, with syncopated rhythm placement
- A programmatic drum pattern (four-on-the-floor kick, backbeat snare, 8th-note hi-hats, a fill every 4 bars)

**Analysis:**
- A **hand-written STFT spectrogram** (Hann-windowed short-time FFT via `numpy.fft`, no scipy/librosa) to visually verify the frequency content of the result

## Run it

```bash
pip install numpy pillow matplotlib

python synthcomposer.py --out song --seed 13 --bars 16 --bpm 98
```

Change `--seed` for a completely different progression, melody, and drum fill pattern. Produces a real `.wav` file you can play in any audio player, plus a waveform and spectrogram PNG.

## Why it's cool
Nothing here was recorded, sampled, or downloaded — the plucked string sound is a feedback loop of numbers, the kick drum is an exponentially-decaying sine sweep, and the melody was picked note-by-note by a constrained random walk through a scale. It's synthesis and composition, both literally from first principles.
