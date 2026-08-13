"""
SynthComposer
=============
A music synthesizer AND an algorithmic composer, both built completely from
scratch with numpy. No audio library, no MIDI synthesizer, no sample packs —
every sound you hear is generated as raw waveform math, and every note was
chosen by code, not a human.

What's actually implemented from first principles:
  - Oscillators: sine, saw, square, triangle (pure numpy waveform math)
  - ADSR envelopes (attack/decay/sustain/release amplitude shaping)
  - Karplus-Strong synthesis — the real physical-modeling algorithm for
    plucked strings: seed a delay line with noise, then repeatedly
    average-and-decay it, and it starts to sound like a plucked guitar/harp
    string. This is genuine DSP, not a sample.
  - Synthesized drums: a kick (pitch-swept sine + transient click), a snare
    (filtered noise + tone), a hi-hat (highpass-ish filtered noise burst) —
    no drum samples anywhere
  - A simple one-pole low-pass filter and a multi-tap delay/reverb, both
    implemented as explicit sample-by-sample or vectorized numpy operations
  - Music theory: scales, triads, and a chord-progression-driven algorithmic
    composer that generates a bassline, a scale-constrained melodic random
    walk, comping chords, and a drum pattern — then mixes them into one track
  - A real spectrogram of the result, computed with a hand-written STFT
    (short-time Fourier transform via numpy FFT), not a library call

Usage:
    python synthcomposer.py --out my_song --seed 7
Produces:
    my_song.wav          — the actual playable track
    my_song_waveform.png — the waveform
    my_song_spectrogram.png — a from-scratch STFT spectrogram
"""

import argparse
import math
import wave
import struct

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
