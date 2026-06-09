import os
import time
import numpy as np
import matplotlib.pyplot as plt

import dcs_blocks as d



SNR_DB_LIST   = np.arange(-4, 13, 1)       
N_BITS        = 100_000                    
SPS           = 10
A             = 1.0
PULSE_BETA    = 0.5
PULSE_SPAN    = 6
RNG_SEED      = 42
SAVE_DIR      = 'figures'

os.makedirs(SAVE_DIR, exist_ok=True)
rng = np.random.default_rng(RNG_SEED)


def rectangular_pulse(snr_db, n_bits, sps, A, rng):
    """Polar NRZ + rectangular pulse + matched filter (rectangular)."""
    bits = rng.integers(0, 2, size=n_bits)
    tx = d.line_encode(bits, 'polar_nrz', sps=sps, A=A)
    rx, _ = d.awgn(tx, snr_db, rng=rng)

    h = np.ones(sps)
    mf = np.convolve(rx, h, mode='full')

    offset = sps - 1
    samples = d.sample_symbols(mf, sps=sps, n_symbols=n_bits, offset=offset)
    rx_bits = d.threshold_detect(samples, threshold=0.0)
    ber, errs, n = d.compute_ber(bits, rx_bits)
    return ber, errs, n


def raised_cosine(snr_db, n_bits, sps, A, beta, span, rng):
    """Polar NRZ symbols + RC pulse shaping + matched RC filter."""
    bits = rng.integers(0, 2, size=n_bits)
    symbols = np.where(bits == 1, A, -A).astype(float)
    _, p = d.raised_cosine_pulse(T=1.0, beta=beta, sps=sps, span=span)
    tx = d.pulse_shape(symbols, p, sps)
    rx, _ = d.awgn(tx, snr_db, rng=rng)
    mf = d.matched_filter(rx, p)

    offset = len(p) - 1
    samples = d.sample_symbols(mf, sps=sps, n_symbols=n_bits, offset=offset)
    rx_bits = d.threshold_detect(samples, threshold=0.0)
    ber, errs, n = d.compute_ber(bits, rx_bits)
    return ber, errs, n


print(f'BER waterfall sweep,  N = {N_BITS:,} bits,  sps = {SPS}\n')
print(f'{"SNR(dB)":>8} | {"BER (rect)":>14} {"errs":>8} | '
      f'{"BER (RC)":>14} {"errs":>8} | {"theory":>14}')
print('-' * 80)

ber_rect = []
ber_rc   = []
ber_theo = d.theoretical_ber_polar(SNR_DB_LIST, sps=SPS)

t0 = time.time()
for snr_db, theo in zip(SNR_DB_LIST, ber_theo):
    b1, e1, _ = rectangular_pulse(snr_db, N_BITS, SPS, A, rng)
    b2, e2, _ = raised_cosine(snr_db, N_BITS, SPS, A, PULSE_BETA, PULSE_SPAN, rng)
    ber_rect.append(b1)
    ber_rc.append(b2)
    print(f'{snr_db:>8.1f} | {b1:>14.3e} {e1:>8d} | '
          f'{b2:>14.3e} {e2:>8d} | {theo:>14.3e}')
print(f'\nelapsed: {time.time() - t0:.1f} s')


ber_rect = np.asarray(ber_rect)
ber_rc   = np.asarray(ber_rc)
floor    = 0.5 / N_BITS                   

fig, ax = plt.subplots(figsize=(9, 5.8))

ax.semilogy(SNR_DB_LIST, ber_theo, 'k:', lw=2,
            label=r'theory: $Q(\sqrt{sps \cdot \mathrm{SNR}_{lin}})$')

mask_rect_meas = ber_rect > 0
mask_rect_zero = ~mask_rect_meas
ax.semilogy(SNR_DB_LIST[mask_rect_meas], ber_rect[mask_rect_meas],
            'go-', lw=2, ms=8,
            label=f'simulated: NRZ + rectangular  (sps={SPS})')
if mask_rect_zero.any():
    ax.semilogy(SNR_DB_LIST[mask_rect_zero],
                np.full(mask_rect_zero.sum(), floor),
                'gv', ms=10, mfc='none', mew=2,
                label=f'rect:  no errors in {N_BITS:,} bits  (BER < {floor:.0e})')

mask_rc_meas = ber_rc > 0
mask_rc_zero = ~mask_rc_meas
ax.semilogy(SNR_DB_LIST[mask_rc_meas], ber_rc[mask_rc_meas],
            's--', color='purple', lw=2, ms=8,
            label=f'simulated: NRZ + RC pulse (β={PULSE_BETA})')
if mask_rc_zero.any():
    ax.semilogy(SNR_DB_LIST[mask_rc_zero],
                np.full(mask_rc_zero.sum(), floor),
                'v', color='purple', ms=10, mfc='none', mew=2,
                label=f'RC: no errors in {N_BITS:,} bits  (BER < {floor:.0e})')

ax.set_xlabel('SNR  (dB)')
ax.set_ylabel('Bit error rate')
ax.set_title(f'BER vs. SNR waterfall curve  (N = {N_BITS:,} bits / point, sps = {SPS})')
ax.grid(True, which='both', alpha=0.3)
ax.legend(loc='lower left', fontsize=9)
ax.set_xlim(-4, 12)
ax.set_xticks(np.arange(-4, 13, 1))   
ax.set_ylim(1e-9, 1)

fig.tight_layout()
fig.savefig(os.path.join(SAVE_DIR, '07_ber_waterfall.png'), dpi=140)
print(f'\nfigure saved to {SAVE_DIR}/07_ber_waterfall.png')
plt.show()
