# Amasijo
This python code generates synthetic observables (astrometry+photometry) of open clusters

## Installation
---------------

Follow the next steps:

1. Create an environment with Anaconda.

2. Install [PyGaia](https://github.com/agabrown/PyGaia)

3. Install [isochrones](https://github.com/timothydmorton/isochrones)

4. Optional: install [Kalkayotl](https://github.com/olivares-j/Kalkayotl) (branch v2.3) for the Gaia release recipes (`release_recipes=True`) and the angular correlations of the astrometric errors, e.g. `pip install -e ".[kalkayotl]"` from the Amasijo clone, or `pip install -e .` from a Kalkayotl clone. Without it Amasijo generates data with independent astrometric errors.

5. Install [McLuster](https://github.com/ahwkuepper/mcluster)

## Citation
-----------

If you use Amasijo, please provide appropriate credits/citations to PyGaia, isochrones, Kalkayotl, and McLuster.
