import numpy as np

default_fir0_coeffs = [2, 1, 3, 12, 39, 59, 58, 35, 21, 7, 5, 0, 0, 1, 3, 3]

class Peak:
    def __init__(self, r0=0, r1=0, f0=0, f1=0, max_adc=0, max_idx=0):
        self.max_adc = max_adc
        self.max_idx = max_idx
        self.r0 = r0
        self.r1 = r1
        self.f0 = f0
        self.f1 = f1

    def __repr__(self):
        return "(v0: {}, i0: {}, i1: {}, i2: {}, i3: {}, i4: {})".format(
            self.max_adc, self.max_idx, self.r0, self.r1, self.f0, self.f1
        )

    def to_tuple(self):
        return (
            self.max_adc,
            self.max_idx,
            self.r0,
            self.r1,
            self.f0,
            self.f1,
        )


def hwacc_fsm(arr, thresh2=0, mask=0, soft_mask=0, retrigger=50):
    n = len(arr)
    peak_1, peak_2, peak_3, peak_4 = Peak(arr), Peak(arr), Peak(arr), Peak(arr)
    max_adc, max_idx, blind_cnt = 0, 0, 0
    state = 0
    r_0, r_1, f_0, f_1 = 0, 0, 0, 0
    sat = 127

    filt_adc_1 = arr[0]
    for i in range(1, n):
        filt_adc = arr[i]
        rising = filt_adc > filt_adc_1
        falling = filt_adc < filt_adc_1

        # state transit part:
        if state == 0:

            if rising and i > mask:
                state = 1
                r_0, r_1 = i - 1, i
                max_adc = filt_adc
                max_idx = i

        elif state == 1:

            if max_adc == sat:
                state = 2
                f_0, f_1 = i, i  # only update f_0
            elif not falling:
                r_1 = i
                max_adc = filt_adc
                max_idx = i
            else:
                state = 3
                f_0, f_1 = i, i  # only update f_0

        elif state == 2:

            if falling:  # falling
                f_1 = i
                state = 3
            else:
                f_0, f_1 = i, i

        elif state == 3:

            if not rising:
                f_1 = i
            else:
                if filt_adc > retrigger:
                    state = 2
                else:
                    if (max_adc > thresh2) | (i > soft_mask):
                        if max_adc >= peak_1.max_adc:
                            peak_4, peak_3, peak_2 = peak_3, peak_2, peak_1
                            peak_1 = Peak(r_0, r_1, f_0, f_1, max_adc, max_idx)
                        elif max_adc >= peak_2.max_adc:
                            peak_4, peak_3 = peak_3, peak_2
                            peak_2 = Peak(r_0, r_1, f_0, f_1, max_adc, max_idx)
                        elif max_adc >= peak_3.max_adc:
                            peak_4 = peak_3
                            peak_3 = Peak(r_0, r_1, f_0, f_1, max_adc, max_idx)
                        elif max_adc >= peak_4.max_adc:
                            peak_4 = Peak(r_0, r_1, f_0, f_1, max_adc, max_idx)

                    if max_adc == 127:
                        state = 4
                        blind_cnt = 0
                    else:
                        state = 1
                        r_0 = i - 1
                        max_adc = 0
                        max_idx = 0

        elif state == 4:

            max_adc = 0
            max_idx = 0
            blind_cnt += 1
            if blind_cnt > 14:
                state = 0
                blind_cnt = 0

        filt_adc_1 = filt_adc

    return peak_1, peak_2, peak_3, peak_4

def rescale(a):
    if a < 0:
        return 0
    return 0xFF if (a >> 16) != 0 else ((a >> 8) & 0xFF)

def fir0(coeffs, data, mode='same'):
    new_data = np.convolve(data, coeffs, mode)
    return np.vectorize(rescale)(new_data)

def do_dsp_detect(values, lo, hi, dc, scale=75):
    # when the signal saturated, use edge
    indices = range(lo, hi)
    w = [(a - dc)**2 if a > dc else 0 for a in values[lo:hi]]
    numer = sum([a*b for a, b in zip(indices, w)])
    denom = sum(w)
    return numer * scale // denom

def hwa_dsp_detect(fir_coeffs, data, **kwargs):
    new = fir0(fir_coeffs, data)
    entry, *_ = hwacc_fsm(new, **kwargs)
    dc = sum(new[16:64]) // 48
    return do_dsp_detect(new, entry.r0, entry.f1 + 1, dc)