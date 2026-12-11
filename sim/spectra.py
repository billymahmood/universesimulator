"""
Photon spectra — wavelength sampling and wavelength → colour (#18).

Planck-Einstein relation
------------------------
    E = h·c / λ,   h·c = 1239.841984 eV·nm

Blackbody sampling
------------------
Planck's law per unit wavelength,

    B_λ(T) ∝ λ⁻⁵ / (exp(c₂ / λT) − 1),   c₂ = h·c / k_B = 1.438777 × 10⁷ nm·K,

depends on λ and T only through x = λ·T. So one cumulative table over x
serves every temperature: draw u ~ U(0, 1), invert the table to get x,
and λ = x / T. The distribution's peak sits at Wien's x = b = 2.897772 ×
10⁶ nm·K (5800 K → 500 nm, 20 000 K → 145 nm). Sampling B_λ (energy per
wavelength, not photon number) is the right choice because every sim
photon is an equal-energy packet (Lucy 1999, A&A 344, 282).

Wavelength → colour
-------------------
CIE 1931 2° colour-matching functions from the multi-lobe Gaussian fit of
Wyman, Sloan & Shirley 2013 (JCGT 2(2)), converted XYZ → linear sRGB
(IEC 61966-2-1). Pure spectral colours lie outside the sRGB gamut, so
negative components are clipped. Ultraviolet and infrared come out black:
they are rendered honestly as invisible rather than in false colour.
"""

from __future__ import annotations
import numpy as np

HC_EV_NM = 1239.841984          # h·c in eV·nm (CODATA 2018)
C2_NM_K = 1.438776877e7         # second radiation constant h·c / k_B in nm·K
WIEN_B_NM_K = 2.897771955e6     # Wien displacement constant in nm·K


# ---------------------------------------------------------------------------
# Planck-Einstein conversions
# ---------------------------------------------------------------------------

def energy_ev(wavelength_nm):
    return HC_EV_NM / np.asarray(wavelength_nm, dtype=np.float64)


def wavelength_nm(energy_ev_):
    return HC_EV_NM / np.asarray(energy_ev_, dtype=np.float64)


# ---------------------------------------------------------------------------
# Blackbody sampling
# ---------------------------------------------------------------------------

def _planck_x(x: np.ndarray) -> np.ndarray:
    """B_λ shape as a function of x = λT (nm·K), up to a constant."""
    with np.errstate(over='ignore'):
        return x ** -5 / np.expm1(C2_NM_K / x)


def _build_cdf(n: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    # 10⁵ … 10⁹ nm·K holds all but ~10⁻⁷ of the distribution on each side.
    x = np.logspace(5.0, 9.0, n)
    pdf_dlnx = _planck_x(x) * x                      # integrate in ln x
    dlnx = np.diff(np.log(x))
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (pdf_dlnx[1:] + pdf_dlnx[:-1]) * dlnx)])
    return x, cdf / cdf[-1]


_X_TABLE, _CDF_TABLE = _build_cdf()


def sample_blackbody_nm(temperature_K, rng: np.random.Generator, size=None) -> np.ndarray:
    """Wavelengths (nm) drawn from the Planck B_λ spectrum at temperature_K.

    One independent draw per temperature when ``temperature_K`` is an array
    (``size`` defaults to its shape); ``size`` draws for a scalar.
    """
    T = np.asarray(temperature_K, dtype=np.float64)
    u = rng.random(T.shape if size is None else size)
    return np.interp(u, _CDF_TABLE, _X_TABLE) / T


# ---------------------------------------------------------------------------
# Wavelength → display colour
# ---------------------------------------------------------------------------

def _lobe(lam, mu, s_lo, s_hi):
    t = (lam - mu) / np.where(lam < mu, s_lo, s_hi)
    return np.exp(-0.5 * t * t)


def cie_xyz(wavelength_nm_) -> np.ndarray:
    """CIE 1931 colour-matching functions (x̄, ȳ, z̄), shape (N, 3)."""
    lam = np.atleast_1d(np.asarray(wavelength_nm_, dtype=np.float64))
    x = (1.056 * _lobe(lam, 599.8, 37.9, 31.0) + 0.362 * _lobe(lam, 442.0, 16.0, 26.7)
         - 0.065 * _lobe(lam, 501.1, 20.4, 26.2))
    y = 0.821 * _lobe(lam, 568.8, 46.9, 40.5) + 0.286 * _lobe(lam, 530.9, 16.3, 31.1)
    z = 1.217 * _lobe(lam, 437.0, 11.8, 36.0) + 0.681 * _lobe(lam, 459.0, 26.0, 13.8)
    return np.stack([x, y, z], axis=1)


_XYZ_TO_SRGB = np.array([
    [3.2406, -1.5372, -0.4986],
    [-0.9689, 1.8758, 0.0415],
    [0.0557, -0.2040, 1.0570],
])


def _raw_rgb(lam) -> np.ndarray:
    return np.clip(cie_xyz(lam) @ _XYZ_TO_SRGB.T, 0.0, None)


_RGB_NORM = float(_raw_rgb(np.arange(380.0, 781.0)).max())


def wavelength_rgb(wavelength_nm_) -> np.ndarray:
    """Linear sRGB (N, 3) in 0..1 for monochromatic light; UV / IR → ~0."""
    return np.clip(_raw_rgb(wavelength_nm_) / _RGB_NORM, 0.0, 1.0)
