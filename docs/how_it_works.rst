How STRIDER works
=================

.. image:: _static/how_it_works.png
   :target: _static/how_it_works.png
   :alt: How STRIDER works: a transformer network reads all the spectra with their dates, with each one's similarity
         to each class's templates at every redshift, and gives the network score; a joint spectral fit compares all
         the spectra at once with each class's templates at one redshift and one peak date, and gives the shape score
         and the light-curve score; the three scores are combined with calibrated weights and a prior on class and
         redshift, giving the probability of each class and redshift, the class confidence and the peak date.

STRIDER reads a transient's spectra in two ways: a time-series network and a joint spectral fit. For every class at
every redshift, the network gives one score, the network score, and the fit gives two, the shape score and the
light-curve score. A score says how well a class, at a given redshift, explains the spectra; higher is better.
STRIDER combines the three scores into the probability of every class at every redshift. `Running STRIDER
<usage.rst>`__ says what goes in.

The time-series network
-----------------------

The network first measures the template similarity: how closely the spectral features of each spectrum, and of the
mean of all the spectra, match template spectra of every class at every redshift.

A small network then reduces each spectrum and its date to a short summary. Three transformer layers relate the
spectra to one another, so the network follows how the spectrum evolves with time. The network combines this with the
template similarities, weighting each spectrum's similarities by the spectrum and its S/N. It returns a probability
for each class at 500 redshifts between 0 and 3.

The network was trained on simulated Roman transients, each shown with all of its spectra, its first few or a single
spectrum, so it handles any number of spectra. It was also trained on copies containing only noise, which it learned
to assign to no class in particular. It reads each spectrum against Roman's expected noise, not against its own
errors. In the simulations the errors differ between classes, so a network could classify from the errors alone, and
that would not carry over to real data.

STRIDER averages four such networks, trained from different random starts. The network score is the log of this
average, with how often each class at each redshift appeared in training divided out.

The network scales each transient's spectra by the level of their errors, so any flux unit works if all of a
transient's spectra share it. Errors that overstate the noise make the transient look fainter to it.

The joint spectral fit
----------------------

The fit compares every spectrum, with its errors, against templates of each class at every redshift and over a range
of peak dates. All the spectra are fitted together, under one redshift and one peak date, so each spectrum is compared
with the template at its own phase: its rest-frame days from the peak. No transient matches a template exactly, so
each spectrum may differ from it by a smooth change in colour across the prism and by a fractional scatter. The fit
also allows each spectrum's errors to be off by a factor of 0.6 to 3.2, kept near 1 unless the spectrum's scatter
says otherwise, and limits how much a few wrong errors can count.

The fit gives each class two scores:

- **Shape score.** Each spectrum's brightness is fitted separately, so only the shapes of the spectra count.
- **Light-curve score.** The spectra's brightnesses follow the class's light curve. These brightnesses come from the
  spectra themselves, not from photometry. The shapes still count, but this score adds how the transient brightens
  and fades. This often separates classes and redshifts that look alike in a single spectrum.

In both, the overall brightness is fitted, so the fit uses how a class's brightness changes, never how bright the
class is. A peak date, when given, is a prior on the peak dates the fit tries.

The templates are the ones the training simulations were made from: SALT3 for SN Ia, and spectral sequences for the
other classes. In the simulations, the library often holds the very template a transient was made from. Real
supernovae are more varied and match less closely. Each class's light curve, with its spread, comes from the training
simulations and runs from 30 days before peak to 200 days after, in the rest frame.

Both scores are measured against copies of the transient that contain only noise, so the dates and the noise by
themselves favour no class on average. For a bright transient the scores are scaled down, so that a template slightly
wrong at every wavelength does not count too strongly against its class.

Putting them together
---------------------

STRIDER adds the three scores, each with a weight calibrated on simulated transients kept apart from training. It then
applies a prior: how common each class is at each redshift in the simulated survey. A host redshift, a redshift range
or a set of classes, when given, are further priors. The result is the probability of every class at every redshift.
If one of the two parts cannot be used for a transient, the result uses the other and says so.

On simulated test transients with the expected class mix, P(SN Ia) and the top class's probability are close to
calibrated. Other classes, other class mixes and real data are not yet checked. `Reading the results <results.rst>`__
explains what comes out.

What it does not do
-------------------

- It reads the prism spectra only, not Roman's photometry.
- It assumes the spectra are corrected for Milky Way dust and have the host galaxy's light removed.
- It has seen no core-collapse supernovae below redshift 0.65, so it cannot select SN Ia there on its own.
- It knows only its 15 classes. A transient of another kind still gets probabilities among them; a poor match quality
  can show that it fits none of them well.
- Its peak date is the class templates' reference date, not the brightest point in Roman's bands.

`Models <models.rst>`__ lists the known limits.
