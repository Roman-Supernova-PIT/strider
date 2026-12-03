Models
======

A model holds STRIDER's trained networks, its templates and class light curves, and its priors, in one file.

``strider-15class`` 3.0 is the default model, released with STRIDER 0.4.0 and Dixon et al. (in prep.). It is about
120 MB, and is downloaded the first time it is used.

``strider models`` lists the released models. ``strider models --card NAME`` prints a model's card: its classes,
redshifts, weights, the input it expects, its known limits, its priors and how to cite it. In Python,
``strider.load_model()`` loads the default model, and ``strider.load_model("name")`` another, or a model file by its
path. ``strider.load_model("test")`` loads the bundled test model, whose results are placeholders.

strider-15class 3.0
-------------------

**What it gives.** The probability of each of 15 classes at each of 500 redshifts from 0 to 3, the peak date, and the
derived outputs (`Reading the results <results.rst>`__).

**Classes.** Ia, 91bg, Iax, IIP, IIn, IIL, IIb, Ib, Ic, Ic-BL, SLSN, TDE, ILOT, KN and PISN.

**What it learned from.** Simulated Roman prism spectra of these classes at redshift 0 to 3, with Roman's expected
noise. Dixon et al. (in prep.) describe how it was trained and tested, and give its results.

**Input.** Prism spectra from 7,600 to 17,800 Å, corrected for Milky Way dust, with the host galaxy's light
subtracted, and their 1σ errors (`Running STRIDER <usage.rst>`__).

**Known limits.**

- **Simulations.** It has not yet seen real Roman data. On mock Roman spectra of nearby real supernovae, SN Ia do
  well, but SN Ic, Ic-BL and SLSN are often misclassified. Spectra less noisy than Roman's expected noise, such as
  deep exposures, lie outside the network's training.
- **Low S/N.** Below an S/N per 100 Å of about 1, a result rests mostly on the prior, and its redshift is often wrong.
- **Host light.** The simulations have no host light, so subtract it first. A host as bright as the transient, or
  brighter, misleads the model.
- **Calibration between spectra.** Errors in the relative flux calibration of the spectra mislead the light-curve
  score and the time-series network.
- **Low redshift.** The training has no core-collapse supernovae below redshift 0.65, and below 0.5 only SN Ia, SN Iax
  and kilonovae. A nearby core-collapse supernova is called one of these, or given a wrong, higher redshift. A nearby
  SN Ia without a host redshift can also get a wrong redshift.
- **Rare classes.** TDE, ILOT, KN and PISN are rarely recovered: in the simulations most are called SLSN. The joint
  spectral fit has no ILOT templates, and its KN templates cover only the first 15 days.
- **SLSN redshifts.** Without a host redshift, an SLSN's redshift is nearly always wrong in the simulations, most
  often too high. A host redshift fixes about half of them.
- **Derived outputs.** Use the peak date, phases, stretch and colour only for a confidently classified transient. The
  stretch and colour were checked only on simulated SN Ia made from SALT3, so on real SN Ia they will scatter more
  than their ranges show.
- **Near ties.** A transient near a tie between two classes, or two redshifts, can change its answer when a spectrum's
  date moves by as little as a minute. The same input always gives the same result.
