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

SR = 44100  # sample rate


# ---------------------------------------------------------------------------
# Music theory
# ---------------------------------------------------------------------------
NOTE_NAMES = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']

def note_freq(name, octave):
    """A4 = 440Hz reference."""
    semitone = NOTE_NAMES.index(name)
    n = (octave - 4) * 12 + (semitone - 9)  # semitones from A4
    return 440.0 * (2 ** (n / 12))

SCALES = {
    'aeolian':  [0,2,3,5,7,8,10],   # natural minor
    'dorian':   [0,2,3,5,7,9,10],
    'major':    [0,2,4,5,7,9,11],
    'pent_min': [0,3,5,7,10],
}

CHORD_TYPES = {
    'min': [0,3,7], 'maj': [0,4,7], 'dim': [0,3,6],
}

# Roman-numeral-ish progressions in a minor key (scale degree, chord type)
PROGRESSIONS = [
    [(0,'min'),(5,'maj'),(2,'maj'),(4,'min')],   # i - VI - III - v  (aeolian degrees 0-indexed)
    [(0,'min'),(3,'min'),(5,'maj'),(2,'maj')],   # i - iv - VI - III
    [(0,'min'),(2,'maj'),(3,'min'),(4,'min')],   # i - III - iv - v
]


def scale_freqs(root_name, root_octave, scale, span_octaves=3):
    intervals = SCALES[scale]
    freqs = []
    for o in range(span_octaves):
        for iv in intervals:
            semis = iv
            base = note_freq(root_name, root_octave + o)
            freqs.append(base * (2 ** (semis/12)))
    return freqs


def chord_freqs(root_name, root_octave, degree, chord_type, scale):
    intervals = SCALES[scale]
    n = len(intervals)
    deg_semi = intervals[degree % n] + 12*(degree // n)
    root_f = note_freq(root_name, root_octave) * (2 ** (deg_semi/12))
    return [root_f * (2 ** (iv/12)) for iv in CHORD_TYPES[chord_type]]


# ---------------------------------------------------------------------------
# Oscillators
# ---------------------------------------------------------------------------
def t_axis(duration):
    return np.linspace(0, duration, int(SR*duration), endpoint=False)

def sine(freq, duration, phase=0.0):
    return np.sin(2*np.pi*freq*t_axis(duration) + phase)

def saw(freq, duration):
    t = t_axis(duration)
    return 2 * (t*freq - np.floor(0.5 + t*freq))

def square(freq, duration, duty=0.5):
    t = t_axis(duration)
    frac = (t*freq) % 1.0
    return np.where(frac < duty, 1.0, -1.0)

def triangle(freq, duration):
    return 2*np.abs(saw(freq, duration)) - 1


# ---------------------------------------------------------------------------
# Envelopes & filters
# ---------------------------------------------------------------------------
def adsr(n_samples, attack=0.01, decay=0.1, sustain=0.7, release=0.2):
    a = max(1,int(attack*SR)); d = max(1,int(decay*SR)); r = max(1,int(release*SR))
    s = max(0, n_samples - a - d - r)
    env = np.concatenate([
        np.linspace(0,1,a),
        np.linspace(1,sustain,d),
        np.full(s, sustain),
        np.linspace(sustain,0,r),
    ])
    if len(env) < n_samples:
        env = np.pad(env, (0, n_samples-len(env)))
    return env[:n_samples]

def one_pole_lowpass(sig, cutoff_hz):
    alpha = 1 - math.exp(-2*math.pi*cutoff_hz/SR)
    out = np.zeros_like(sig)
    acc = 0.0
    for i in range(len(sig)):
        acc += alpha*(sig[i]-acc)
        out[i] = acc
    return out

def fast_lowpass(sig, cutoff_hz, passes=1):
    """Vectorized approx via cumulative exponential moving average using
    numpy's convolve for speed (equivalent-ish smoothing for drum noise)."""
    alpha = 1 - math.exp(-2*math.pi*cutoff_hz/SR)
    win = max(1, int(1/alpha) // 8 + 1)
    kernel = np.ones(win)/win
    out = sig
    for _ in range(passes):
        out = np.convolve(out, kernel, mode='same')
    return out

def highpass_via_diff(sig):
    return np.diff(sig, prepend=sig[0])

def multitap_delay(sig, taps):
    """taps: list of (delay_seconds, gain). Simple additive echo/reverb."""
    out = sig.copy()
    for delay_s, gain in taps:
        n = int(delay_s*SR)
        delayed = np.zeros_like(sig)
        if n < len(sig):
            delayed[n:] = sig[:-n] if n>0 else sig
        out = out + delayed*gain
    return out


# ---------------------------------------------------------------------------
# Instruments
# ---------------------------------------------------------------------------
def karplus_strong(freq, duration, decay=0.996, brightness=0.5):
    n = int(SR/freq)
    n = max(n, 2)
    buf = np.random.uniform(-1,1,n)
    n_samples = int(SR*duration)
    out = np.zeros(n_samples)
    for i in range(n_samples):
        out[i] = buf[i % n]
        avg = brightness*buf[i%n] + (1-brightness)*buf[(i+1)%n]
        buf[i % n] = avg * decay
    return out

def pad_voice(freqs, duration, detune=0.006):
    n_samples = int(SR*duration)
    sig = np.zeros(n_samples)
    for f in freqs:
        for d in (-detune, 0, detune):
            sig[:len(sine(f*(1+d), duration))] += 0.18*sine(f*(1+d), duration)
    env = adsr(n_samples, attack=0.6, decay=0.4, sustain=0.75, release=1.0)
    return sig[:n_samples]*env

def bass_voice(freq, duration):
    n_samples = int(SR*duration)
    sig = 0.7*saw(freq, duration) + 0.3*sine(freq, duration)
    sig = sig[:n_samples]
    env = adsr(n_samples, attack=0.005, decay=0.08, sustain=0.6, release=0.08)
    return sig*env

def pluck_voice(freq, duration):
    sig = karplus_strong(freq, duration, decay=0.995, brightness=0.45)
    env = adsr(len(sig), attack=0.002, decay=0.05, sustain=0.35, release=duration*0.5)
    return sig*env

def kick_drum(duration=0.35):
    n = int(SR*duration)
    t = np.linspace(0,duration,n,endpoint=False)
    freq_env = 150*np.exp(-t*28) + 42
    phase = 2*np.pi*np.cumsum(freq_env)/SR
    tone = np.sin(phase)
    click = np.random.uniform(-1,1,n)*np.exp(-t*400)*0.3
    amp_env = np.exp(-t*9)
    return (tone*amp_env + click)

def snare_drum(duration=0.2):
    n = int(SR*duration)
    t = np.linspace(0,duration,n,endpoint=False)
    noise = np.random.uniform(-1,1,n)
    noise = fast_lowpass(noise, 4500, passes=1) - fast_lowpass(noise,900,passes=1)*0.4
    tone = 0.35*np.sin(2*np.pi*190*t)
    env = np.exp(-t*22)
    return (noise*0.8 + tone)*env

def hihat(duration=0.09, open_=False):
    n = int(SR*duration)
    t = np.linspace(0,duration,n,endpoint=False)
    noise = np.random.uniform(-1,1,n)
    noise = highpass_via_diff(noise)
    decay_rate = 10 if open_ else 45
    env = np.exp(-t*decay_rate)
    return noise*env*0.5


# ---------------------------------------------------------------------------
# Composer
# ---------------------------------------------------------------------------
def compose(seed=None, bpm=96, bars=16, root='A', scale='aeolian'):
    if seed is not None:
        np.random.seed(seed)
    beat_dur = 60/bpm
    bar_dur = beat_dur*4
    total_samples = int(SR*bar_dur*bars) + SR*2
    mix = np.zeros(total_samples)

    progression = PROGRESSIONS[np.random.randint(len(PROGRESSIONS))]
    melody_scale = scale_freqs(root, 4, scale, span_octaves=2)

    def place(signal, start_time, track):
        start = int(start_time*SR)
        end = min(start+len(signal), len(track))
        if end > start:
            track[start:end] += signal[:end-start]

    # drum pattern (4 on the floor kick + backbeat snare + 8th hihats), with
    # a fill on the last bar of every 4
    for bar in range(bars):
        bar_t0 = bar*bar_dur
        for beat in range(4):
            place(kick_drum(), bar_t0+beat*beat_dur, mix)
        place(snare_drum(), bar_t0+beat_dur, mix)
        place(snare_drum(), bar_t0+3*beat_dur, mix)
        n_hats = 8
        for h in range(n_hats):
            openhat = (h == n_hats-1) and (bar % 4 == 3)
            place(hihat(open_=openhat)*0.6, bar_t0 + h*beat_dur/2, mix)
        if bar % 4 == 3:
            for k in range(4):
                place(snare_drum(duration=0.1)*0.7, bar_t0+3*beat_dur + k*beat_dur/4, mix)

    # chords (pad) + bass, one chord per bar cycling through progression
    for bar in range(bars):
        bar_t0 = bar*bar_dur
        degree, ctype = progression[bar % len(progression)]
        freqs = chord_freqs(root, 3, degree, ctype, scale)
        pad = pad_voice([f*2 for f in freqs], bar_dur*1.05)
        place(pad*0.35, bar_t0, mix)
        bass = bass_voice(freqs[0]/2, beat_dur*3.9)
        place(bass*0.55, bar_t0, mix)
        bass2 = bass_voice(freqs[0]/2, beat_dur*0.9)
        place(bass2*0.4, bar_t0+beat_dur*3, mix)

    # melody: scale-constrained random walk, syncopated rhythm, skip some bars for space
    idx = len(melody_scale)//2
    for bar in range(bars):
        if bar < 2:
            continue  # let the groove establish first
        bar_t0 = bar*bar_dur
        n_notes = np.random.choice([3,4,5,6])
        beat_positions = sorted(np.random.choice(
            np.arange(0,8), size=n_notes, replace=False))
        for bp in beat_positions:
            step = np.random.choice([-2,-1,-1,1,1,2,0])
            idx = int(np.clip(idx+step, 0, len(melody_scale)-1))
            freq = melody_scale[idx]
            note_dur = beat_dur*np.random.choice([0.4,0.5,0.9])
            note = pluck_voice(freq*2, note_dur)
            place(note*0.5, bar_t0 + bp*beat_dur/2, mix)

    # master effects: gentle delay/reverb + soft limiter
    mix = multitap_delay(mix, [(beat_dur*0.75, 0.22), (beat_dur*1.5, 0.12), (beat_dur*2.25, 0.06)])
    peak = np.max(np.abs(mix)) + 1e-9
    mix = mix / peak * 0.92
    mix = np.tanh(mix*1.15)  # soft saturation limiter
    return mix, {'progression': progression, 'bpm': bpm, 'bars': bars, 'root': root, 'scale': scale}


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def save_wav(signal, path):
    signal = np.clip(signal, -1, 1)
    pcm = (signal*32767).astype(np.int16)
    with wave.open(path, 'w') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes(pcm.tobytes())

def save_waveform_png(signal, path, width=1200, height=220):
    n = len(signal)
    step = max(1, n//width)
    trimmed = signal[:step*width].reshape(width, step)
    mins = trimmed.min(axis=1); maxs = trimmed.max(axis=1)
    img = Image.new('RGB', (width,height), (10,12,20))
    px = img.load()
    mid = height//2
    for x in range(width):
        y0 = int(mid - maxs[x]*mid*0.9)
        y1 = int(mid - mins[x]*mid*0.9)
        for y in range(min(y0,y1), max(y0,y1)+1):
            if 0<=y<height:
                px[x,y] = (126,249,255)
    img.save(path)

def save_spectrogram_png(signal, path, n_fft=1024, hop=256, width=1000, height=400):
    """From-scratch STFT spectrogram (numpy FFT only, no scipy/librosa)."""
    window = 0.5 - 0.5*np.cos(2*np.pi*np.arange(n_fft)/n_fft)  # Hann window
    n_frames = 1 + (len(signal)-n_fft)//hop
    n_frames = max(1, min(n_frames, width*4))
    spec = np.zeros((n_fft//2, n_frames))
    for i in range(n_frames):
        start = i*hop
        frame = signal[start:start+n_fft]
        if len(frame) < n_fft:
            frame = np.pad(frame,(0,n_fft-len(frame)))
        windowed = frame*window
        mag = np.abs(np.fft.rfft(windowed))[:n_fft//2]
        spec[:,i] = mag
    spec_db = 20*np.log10(spec+1e-6)
    spec_db = np.clip(spec_db, -60, 40)
    spec_db = (spec_db+60)/100

    fig, ax = plt.subplots(figsize=(width/100,height/100), dpi=100)
    fig.patch.set_facecolor('#0a0c14')
    ax.set_facecolor('#0a0c14')
    ax.imshow(spec_db, aspect='auto', origin='lower', cmap='magma',
              extent=[0, len(signal)/SR, 0, SR/2/1000])
    ax.set_xlabel('time (s)', color='white')
    ax.set_ylabel('freq (kHz)', color='white')
    ax.set_title('Spectrogram (hand-written STFT)', color='white')
    ax.tick_params(colors='white')
    for s in ax.spines.values(): s.set_color('#333a4d')
    fig.tight_layout()
    fig.savefig(path, facecolor='#0a0c14')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="SynthComposer — from-scratch synth + algorithmic composer")
    parser.add_argument("--out", default="song")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--bpm", type=int, default=96)
    parser.add_argument("--bars", type=int, default=16)
    args = parser.parse_args()

    print("Composing...")
    mix, info = compose(seed=args.seed, bpm=args.bpm, bars=args.bars)
    dur = len(mix)/SR
    print(f"  key: {info['root']} {info['scale']}, bpm={info['bpm']}, bars={info['bars']}, duration={dur:.1f}s")

    wav_path = f"{args.out}.wav"
    save_wav(mix, wav_path)
    print(f"Saved {wav_path}")

    wave_png = f"{args.out}_waveform.png"
    save_waveform_png(mix, wave_png)
    print(f"Saved {wave_png}")

    spec_png = f"{args.out}_spectrogram.png"
    save_spectrogram_png(mix, spec_png)
    print(f"Saved {spec_png}")


if __name__ == "__main__":
    main()
