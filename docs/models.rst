Models
======

A model holds STRIDER's trained networks, its templates and class light curves, and its priors, in one file.

``strider-15class`` is the default model, released with STRIDER 0.5.0 and Dixon et al. (in prep.). It is about 140 MB,
and is downloaded the first time it is used.

``strider models`` lists the released models. ``strider models --card NAME`` prints a model's card: its classes,
redshifts, weights, the input it expects, its known limits, its priors and how to cite it. It downloads the model
first if it is not there yet. In Python, ``strider.load_model()`` loads the default model, and
``strider.load_model("name")`` another, or a model file by its path. ``strider.load_model("test")`` loads the test
model that `The command line <usage.rst#the-command-line>`__ describes.

strider-15class
---------------

**What it gives.** The probability of each of 15 classes at each of 500 redshifts from 0 to 3, the peak date, and the
other outputs that `Result fields and files <results.rst>`__ lists.

**Classes.** Ia, 91bg, Iax, IIP, IIn, IIL, IIb, Ib, Ic, Ic-BL, SLSN, TDE, ILOT, KN and PISN.

**What it learned from.** Simulated Roman prism spectra of these classes at redshift 0 to 3 (the core-collapse classes
from 0.65), with Roman's expected noise. The joint spectral fit uses the templates the simulations were made from
(SALT3 for SN Ia), and each class's light curve from 30 rest-frame days before the peak to 200 after. Dixon et al. (in
prep.) describe how it was trained and tested, and give its results.

**Input.** Prism spectra from 7,600 to 17,800 Å, corrected for Milky Way dust, with the host galaxy's light
subtracted, and their 1σ errors.

**Known limits.**

- **Spectra only.** It reads the prism spectra only, not Roman's photometry.
- **Pixel width.** Spectra whose pixels are wider than STRIDER's wavelength bins, such as JWST's prism near 1 µm,
  must be rebinned onto finer pixels first; STRIDER refuses them.
- **15 classes.** It knows only its 15 classes. A transient of another kind still gets probabilities among them; a
  poor fit can show that it fits none of them well.
- **Simulations.** It was built and tested on simulations, and has not yet seen real Roman data.
- **Low S/N.** Below an `S/N per 100 Å <usage.rst#inputs>`__ of about 1, a result rests more on the survey prior than
  on the spectra, and its redshift is often wrong.
- **Host light.** The simulations have no host light, so subtract it first. A host as bright as the transient, or
  brighter, misleads the model.
- **Flux scale between spectra.** Errors in the flux scale from one spectrum to the next mislead the light-curve
  score and the time-series network.
- **Low redshift.** The training has no core-collapse supernovae below redshift 0.65, and below 0.5 only SN Ia, Iax
  and KN; there the class confidence is not assessed. A core-collapse supernova at low redshift can be called SN Ia.
  Below redshift 0.1 the redshift can come out too high: give a host redshift or a redshift range.
- **Rare classes.** In the simulations, TDE, ILOT, KN and PISN are often misclassified, many as SLSN. The joint
  spectral fit's KN templates reach only 20 rest-frame days after the peak.
- **SLSN redshifts.** Without a host redshift, an SLSN's redshift is usually wrong in the simulations, most often too
  high.
- **Late SN Ia spectra.** The SN Ia templates end 50 rest-frame days after the peak, so for a likely SN Ia, later
  spectra can be left out.
- **Peak date and phases.** Use them only for a confidently classified transient.
- **Calibration.** The weights of the three scores were set on simulations kept apart from training. On simulated
  Roman transients the probabilities mean what they say, or are slightly cautious: for example, 98.5% of transients
  given P(SN Ia) between 0.9 and 0.99 are SN Ia. This is not yet checked on real data.
- **Near ties.** A transient near a tie between two classes, or two redshifts, can change its answer when a spectrum's
  date moves slightly. On one machine with the same settings, the same input gives the same result;
  other machines and thread counts can differ in the last digits, which can flip a near tie.
