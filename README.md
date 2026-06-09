# End-to-End Digital Communication System

A from-scratch simulation of every block of a baseband digital communication
chain: source → sampling/quantization → line coding → pulse shaping → AWGN
channel → matched filter → detection → BER, plus the BER-vs-SNR waterfall
curve.

Reference: Haykin, *Communication Systems*. The raised-cosine pulse follows
Eq. **7.36** and the eye-diagram diagnostic follows Sec. **7.10** (page 386).

----

## Files

| File | What it does |
|------|--------------|
| `dcs_blocks.py` | All ten building blocks as pure functions (importable). Read this for the implementation of any block. |
| `demo_main.py` | The "test code". Runs one full pass through the chain and saves every figure required for the demo. |
| `ber_waterfall.py` | The bonus waterfall curve. Sweeps SNR over `-4 … 12 dB` with 100 000 bits per point and overlays the theoretical curve. |
| `figures/` | Auto-created. All PNGs land here. |

## How to run

```bash
pip install numpy scipy matplotlib
python demo_main.py        # all the demo figures (1-6)
python ber_waterfall.py    # the bonus waterfall curve  (figure 7)
```

## What each demo figure shows

| File | Demo requirement |
|------|------------------|
| `01_pcm.png`              | (1) Sampling + quantization output, with the resulting PCM bit stream |
| `02a_line_codes.png`      | (2) Polar NRZ, On-Off (unipolar NRZ), Bipolar AMI, Polar RZ, Unipolar RZ, Manchester — same 18-bit pattern in all six |
| `02b_eye_linecode.png`    | (2) Eye diagram of the chosen line code |
| `02c_eye_all_pulses.png`  | (Bonus) Binary eyes for **NRZ, RZ, RC, Sinc** in one figure (prof asked for all four) |
| `03a_rc_pulse.png`        | (3) RC pulse in time and frequency domain, contrasted with the sinc pulse, for several roll-off factors |
| `03b_eye_rc.png`          | (3) Eye after RC pulse shaping, noise-free |
| `04_eye_noisy.png`        | (4) Eye at receiver input after AWGN |
| `05_eye_mf.png`           | (5) Eye at matched-filter output |
| `06_detected_bits.png`    | (6) Transmitted vs. detected bits with errors marked, and the BER value |
| `07_ber_waterfall.png`    | (Bonus) BER vs SNR curve, simulated rectangular and RC, with the theoretical Q-function reference |

## Parameters you can change

Both demo scripts have a clearly-marked parameter block at the top.
The prof's "your code must work for a range of parameters" is satisfied —
nothing below the parameter block is hard-coded.

`demo_main.py`:
```python
SOURCE_FREQ   = 50            # Hz
SAMPLE_RATE   = 1000          # Hz   (Nyquist sampling rate)
N_BITS_QUANT  = 4             # bits per PCM sample
SPS           = 10            # samples per bit
LINE_CODE     = 'polar_nrz'   # polar_nrz / unipolar_nrz / bipolar_ami /
                              # polar_rz / unipolar_rz / manchester
PULSE_BETA    = 0.5           # RC roll-off, 0..1
SNR_DB        = 0             # channel SNR for the single-shot run
N_DEMO_BITS   = 5000
```

`ber_waterfall.py`:
```python
SNR_DB_LIST = np.arange(-4, 13, 2)   # SNR points
N_BITS      = 100_000
SPS         = 10
PULSE_BETA  = 0.5
```

## Block-by-block notes

### 1. Source signal
A sum of sinusoids sampled at a high rate so it looks "continuous".
`generate_source_signal(duration, fs, freqs, amps)`.

### 2. Sampling
Pure decimation from the high-rate representation down to the chosen
sampling rate. Aliasing is the user's problem if `SAMPLE_RATE < 2*max(freqs)`.

### 3. Uniform quantization (PCM, mid-rise)
`quantize(x, n_bits)` clips to `±v_max`, returns reconstructed levels and the
integer codeword.  `indices_to_bits` packs MSB-first; `bits_to_indices`
inverts it. Roundtrip is bit-exact (verified at startup of `demo_main.py`).

### 4. Line codes
All six codes share the same `line_encode(bits, code_type, sps, A)` API.
Pulse is rectangular — the assignment allows that.

* `polar_nrz`     `1 → +A`, `0 → -A`
* `unipolar_nrz`  `1 → +A`, `0 →  0`     (also called On-Off)
* `bipolar_ami`   `1` alternates `+A / -A`,  `0 → 0`
* `polar_rz`      first half of the bit holds `±A`, second half is 0
* `unipolar_rz`   same idea, but `0` is silent
* `manchester`    `1 → +A,-A`,  `0 → -A,+A`

### 5. Pulse shaping (Haykin Eq. 7.36)
$$p(t) = \mathrm{sinc}(t/T)\cdot
        \dfrac{\cos(\pi\beta t/T)}{1-(2\beta t/T)^2}$$

`raised_cosine_pulse(T, beta, sps, span)`. The closed-form has a removable
singularity at `|t| = T/(2β)`; the implementation handles it analytically.
Sinc pulse = β = 0 case (also a separate `sinc_pulse` helper).

Frequency-domain comparison is in `03a_rc_pulse.png`:

* β = 0 → brick-wall spectrum, large time-domain side-lobes (sinc).
* β = 1 → wider transition band, very small time-domain side-lobes.
* All preserve **Nyquist's criterion**: zero crossings at every integer
  multiple of `T`, so `RC` pulses cause no ISI when sampled at `t = kT`.

### 6. AWGN channel
For a target SNR (dB):

```
P_s     = mean(tx_signal**2)              # average transmitted power
SNR_lin = 10**(SNR_dB / 10)
P_n     = P_s / SNR_lin                   # required noise power
noise   = sqrt(P_n) * randn(N)
```
This is exactly the recipe written on Classroom.

### 7. Matched filter
`h(t) = p(T - t)`, i.e. for the real RC pulse, just the time-reversed
pulse. For the rectangular case the matched filter is an integrate-and-dump
of length `sps`. Both are implemented as standard convolutions.

### 8. Symbol sampling and detection
The matched filter output peaks at `offset + i*sps`:

* rectangular pulse → `offset = sps - 1`
* RC pulse + RC matched filter → `offset = len(pulse) - 1`

The threshold is `0` for polar codes (zero is the optimum decision point
for symmetric, equiprobable antipodal signalling).

### 9. BER
`compute_ber(tx, rx)` returns `(BER, num_errors, num_bits)`.

### 10. Eye diagram
`plot_eye_diagram(signal, sps, …)` overlays consecutive 2T-length segments
of the signal. The `skip_start` argument throws away the leading transient
of any pulse-shaped/filtered waveform so the eye lines up with the symbol
peaks at integer t.

----

## A few things to be ready for in viva

* **Why does the rectangular curve match theory exactly but the RC curve
  doesn't?**
  Because RC × RC (matched filter) is **not** a Nyquist pulse — only SRRC ×
  SRRC = RC is. So the RC system has a small amount of residual ISI; it
  costs ~3 dB at low BER. If you wanted ISI-free transmission with a
  matched filter you'd use Square-Root Raised Cosine at both ends.

* **Why is the BER curve so steep?**
  The SNR convention used here is `P_signal / P_noise` measured at the
  channel (samples). After a matched filter of length `sps` the SNR at the
  decision point is `sps` times larger, so each dB of channel SNR buys you
  more than 1 dB of post-detection SNR. The closed form is
  `BER = Q(sqrt(sps · SNR_lin))`.

* **Why is `0.5/N` shown for points with no errors?**
  100 000 bits cannot resolve a BER below `1e-5`. We can only say
  "BER < 0.5/N". Those points are drawn as open down-triangles to make
  it explicit that the simulation has hit its measurement floor — they
  are not real BER values.

* **Why does the noisy eye (figure 04) look so much worse than the
  matched-filter eye (figure 05)?**
  The matched filter integrates noise over `sps` samples while keeping
  the signal coherent — that's `sps` worth of processing gain, ~10 dB
  for `sps = 10`. That's why the eye opens back up.
