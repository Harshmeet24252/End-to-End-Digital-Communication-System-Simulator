import os
import numpy as np
import matplotlib.pyplot as plt

import dcs_blocks as d


SOURCE_FREQ   = 50            
SOURCE_DUR    = 0.06          # seconds
HIRATE        = 50_000        # continuous time representation rate
SAMPLE_RATE   = 1_000         # Nyquist sampling rate
N_BITS_QUANT  = 4             # bits per sample (PCM resolution)

SPS           = 10            
BIT_AMPLITUDE = 1.0
LINE_CODE     = 'polar_nrz'   
PULSE_BETA    = 0.5           # RC roll-off
PULSE_SPAN    = 6             # truncate RC pulse to +/- span symbols

SNR_DB        = 8             
N_DEMO_BITS   = 5000          
N_BITS_SHORT  = 18            

RNG_SEED      = 0
SAVE_DIR      = 'figures'


os.makedirs(SAVE_DIR, exist_ok=True)
np.random.seed(RNG_SEED)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(SAVE_DIR, name), dpi=130)


print('\n[1] Sampling + Quantization (PCM)')

t_ct, x_ct = d.generate_source_signal(SOURCE_DUR, HIRATE,
                                      freqs=(SOURCE_FREQ,), amps=(1.0,))
t_s, x_s   = d.sample_signal(t_ct, x_ct, HIRATE, SAMPLE_RATE)
x_q, idx, vmax = d.quantize(x_s, n_bits=N_BITS_QUANT)
bits_pcm = d.indices_to_bits(idx, N_BITS_QUANT)
print(f'  samples = {len(x_s)},  bits per sample = {N_BITS_QUANT}, '
      f'total bits = {len(bits_pcm)}')

fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
ax[0].plot(t_ct * 1e3, x_ct, 'b-', lw=1.0, label='analog source m(t)')
ax[0].plot(t_s * 1e3, x_s, 'go', ms=4, label='sampled')
ax[0].step(t_s * 1e3, x_q, where='post', color='r',
           label=f'quantized ({N_BITS_QUANT} bits)')
ax[0].set_ylabel('Amplitude'); 
ax[0].grid(True, alpha=0.3); ax[0].legend()
ax[0].set_title(f'PCM:  {SOURCE_FREQ} Hz tone, fs = {SAMPLE_RATE} Hz, '
                f'{N_BITS_QUANT}-bit quantizer  ({2**N_BITS_QUANT} levels)')

# show a slice of the bit stream
ax[1].step(np.arange(min(80, len(bits_pcm))),
           bits_pcm[:80], where='post', color='b')
ax[1].set_ylim(-0.2, 1.5); ax[1].set_yticks([0, 1])
ax[1].set_xlim(0, 80)
ax[1].set_xlabel('bit index'); ax[1].set_ylabel('bit')
ax[1].set_title('First 80 bits of the PCM stream (MSB first per sample)')
ax[1].grid(True, alpha=0.3)
save(fig, '01_pcm.png')


print('\n[2] Line codes + eye diagram (rectangular pulse)')

demo_bits = np.random.randint(0, 2, size=N_DEMO_BITS)

codes = ['polar_nrz', 'unipolar_nrz', 'bipolar_ami',
         'polar_rz',  'unipolar_rz',  'manchester']
fig, axes = plt.subplots(len(codes), 1, figsize=(11, 9), sharex=True)
short = demo_bits[:N_BITS_SHORT]
for ax, c in zip(axes, codes):
    s = d.line_encode(short, code_type=c, sps=SPS, A=BIT_AMPLITUDE)
    tt = np.arange(len(s)) / SPS
    ax.plot(tt, s, 'green', lw=1.4)
    ax.set_ylim(-1.6 * BIT_AMPLITUDE, 1.6 * BIT_AMPLITUDE)
    ax.set_ylabel(c, rotation=0, ha='right', va='center')
    ax.grid(True, alpha=0.3)
for i, b in enumerate(short):
    axes[0].text(i + 0.5, 1.35 * BIT_AMPLITUDE, str(b),
                 ha='center', fontsize=9, color='k', fontweight='bold')
fig.suptitle(f'Line-code waveforms for the same {N_BITS_SHORT}-bit pattern '
             f'(rectangular pulse, sps = {SPS})', y=0.995)
axes[-1].set_xlabel('Time (bit periods)')
save(fig, '02a_line_codes.png')
sig_line = d.line_encode(demo_bits, code_type=LINE_CODE,
                         sps=SPS, A=BIT_AMPLITUDE)
fig, ax = plt.subplots(figsize=(8, 4.5))
d.eye_diagram(sig_line, SPS, symbols_per_trace=2, max_traces=150,
                   ax=ax, title=f'Eye diagram - {LINE_CODE}, '
                                f'rectangular pulse, noise-free')

ax.set_xlim(0, 2)      
ax.set_ylim(-2, 2)     
save(fig, '02b_eye_linecode.png')

s_nrz = d.line_encode(demo_bits, 'polar_nrz', sps=SPS, A=BIT_AMPLITUDE)
s_rz  = d.line_encode(demo_bits, 'polar_rz',  sps=SPS, A=BIT_AMPLITUDE)
symbols_dem = np.where(demo_bits == 1, BIT_AMPLITUDE, -BIT_AMPLITUDE).astype(float)
_, p_rc_dem  = d.raised_cosine_pulse(T=1.0, beta=PULSE_BETA, sps=SPS,
                                     span=PULSE_SPAN)
_, p_snc_dem = d.sinc_pulse(T=1.0, sps=SPS, span=PULSE_SPAN)
s_rc  = d.pulse_shape(symbols_dem, p_rc_dem,  SPS)
s_sin = d.pulse_shape(symbols_dem, p_snc_dem, SPS)
skip_rc  = (len(p_rc_dem)  - 1) // 2
skip_sin = (len(p_snc_dem) - 1) // 2

fig, axes = plt.subplots(2, 2, figsize=(11, 7))
d.eye_diagram(s_nrz, SPS, ax=axes[0, 0],
                   title='NRZ (rectangular pulse)')
d.eye_diagram(s_rz,  SPS, ax=axes[0, 1],
                   title='RZ (rectangular, half-bit return-to-zero)')
d.eye_diagram(s_rc,  SPS, ax=axes[1, 0], skip_start=skip_rc,
                   title=f'Raised-cosine pulse (β={PULSE_BETA})')
d.eye_diagram(s_sin, SPS, ax=axes[1, 1], skip_start=skip_sin,
                   title='Sinc pulse')
fig.suptitle('Binary eye diagrams for the four pulse shapes', y=0.998)
save(fig, '02c_eye_all_pulses.png')

print('\n[3] Raised-cosine pulse shaping (Haykin Eq. 7.36)')

T = 1.0   
t_rc, p_rc   = d.raised_cosine_pulse(T, beta=PULSE_BETA, sps=SPS,
                                     span=PULSE_SPAN)
t_sc, p_sinc = d.sinc_pulse(T, sps=SPS, span=PULSE_SPAN)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for beta in (0.0, 0.25, 0.5, 1.0):
    _, p = d.raised_cosine_pulse(T, beta, SPS, PULSE_SPAN)
    label = 'sinc (β=0)' if beta == 0 else f'RC β={beta}'
    ax[0].plot(t_rc, p, lw=1.6, label=label)
ax[0].set_title('Raised-cosine pulse, time domain')
ax[0].set_xlabel('t / T'); 
ax[0].set_ylabel('p(t)')
ax[0].grid(True, alpha=0.3); ax[0].legend()

N_fft = 4096
freqs = np.fft.fftshift(np.fft.fftfreq(N_fft, d=T / SPS))
for beta, color in zip((0.0, 0.25, 0.5, 1.0),
                       ('red', 'tab:purple', 'tab:blue', 'black')):
    _, p = d.raised_cosine_pulse(T, beta, SPS, PULSE_SPAN)
    P = np.fft.fftshift(np.fft.fft(p, N_fft))
    P_dB = 20 * np.log10(np.abs(P) / np.max(np.abs(P)) + 1e-12)
    label = 'sinc (β=0)' if beta == 0 else f'RC β={beta}'
    ax[1].plot(freqs, P_dB, color=color, lw=1.4, label=label)
ax[1].set_xlim(-1.5 / T, 1.5 / T); ax[1].set_ylim(-80, 5)
ax[1].set_xlabel('Frequency  (× 1/T)'); ax[1].set_ylabel('|P(f)|  (dB)')
ax[1].set_title('Raised-cosine vs sinc, frequency domain')
ax[1].grid(True, alpha=0.3); ax[1].legend()
save(fig, '03a_rc_pulse.png')

symbols = np.where(demo_bits == 1, BIT_AMPLITUDE, -BIT_AMPLITUDE).astype(float)
tx_rc = d.pulse_shape(symbols, p_rc, SPS)

skip_tx = (len(p_rc) - 1) // 2
fig, ax = plt.subplots(figsize=(8, 4.5))
d.eye_diagram(tx_rc, SPS, symbols_per_trace=2, max_traces=150,
                   ax=ax, skip_start=skip_tx,
                   title=f'Eye diagram after RC pulse shaping '
                         f'(β={PULSE_BETA}), noise-free')
save(fig, '03b_eye_rc.png')


print(f'\n[4] AWGN channel, SNR = {SNR_DB} dB')
rx_noisy, Pn = d.awgn(tx_rc, SNR_DB)
print(f'  signal power = {np.mean(tx_rc**2):.4f},  noise power = {Pn:.4f}')

fig, ax = plt.subplots(figsize=(8, 4.5))
d.eye_diagram(rx_noisy, SPS, symbols_per_trace=2, max_traces=200,
                   ax=ax, skip_start=skip_tx,
                   title=f'Eye diagram at receiver input (after AWGN, '
                         f'SNR = {SNR_DB} dB)')
save(fig, '04_eye_noisy.png')


print('\n[5] Matched filter')
rx_mf = d.matched_filter(rx_noisy, p_rc)

skip_mf = (len(p_rc) - 1)        
fig, ax = plt.subplots(figsize=(8, 4.5))
d.eye_diagram(rx_mf, SPS, symbols_per_trace=2, max_traces=200,
                   ax=ax, skip_start=skip_mf,
                   title=f'Eye diagram at matched-filter output '
                         f'(SNR = {SNR_DB} dB)')
save(fig, '05_eye_mf.png')


print('\n[6] Detection + BER')
n_sym = len(symbols)
samples = d.sample_symbols(rx_mf, sps=SPS, n_symbols=n_sym, offset=skip_mf)
detected = d.threshold_detect(samples, threshold=0.0)
ber, errs, n = d.compute_ber(demo_bits, detected)
print(f'  transmitted bits = {n},  errors = {errs},  BER = {ber:.3e}')

fig, ax = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
ix = np.arange(min(60, n_sym))
ax[0].stem(ix, demo_bits[:len(ix)], basefmt=' ', linefmt='g-',
           markerfmt='go', label='transmitted')
ax[0].set_ylim(-0.2, 1.2); ax[0].set_yticks([0, 1])
ax[0].set_title(f'Transmitted vs. detected bits   '
                f'(BER = {ber:.3e}, errors = {errs}/{n})')
ax[0].grid(True, alpha=0.3); ax[0].legend(loc='upper right')

ax[1].stem(ix, detected[:len(ix)], basefmt=' ', linefmt='purple',
           markerfmt='o', label='detected')
err_idx = np.where(demo_bits[:len(ix)] != detected[:len(ix)])[0]
if len(err_idx) > 0:
    ax[1].plot(err_idx, detected[err_idx], 'rx', ms=14, mew=2.5,
               label='error')
ax[1].set_ylim(-0.2, 1.2); ax[1].set_yticks([0, 1])
ax[1].set_xlabel('bit index'); ax[1].grid(True, alpha=0.3)
ax[1].legend(loc='upper right')
save(fig, '06_detected_bits.png')


print('\nAll figures written to ./%s/' % SAVE_DIR)
plt.show()
