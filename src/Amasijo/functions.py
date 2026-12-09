import sys
import numpy as np


def AngularSeparation(a):

	ra  = np.radians(a[:,0])
	dec = np.radians(a[:,1])

	N   = len(ra)

	A = np.zeros((N,N))

	for i in range(N):
		for j in range(i+1,N):
			A[i,j] = np.degrees(np.arccos(np.sin(dec[i])*np.sin(dec[j]) + np.cos(dec[i])*np.cos(dec[j])*np.cos(ra[i] - ra[j])))

	A = A + A.T

	return A

#------ The covariance functions now live in kalkayotl.Gaia (kept here for backward compatibility) ----
try:
	from kalkayotl.Gaia import CovariancePM,CovarianceParallax
except ImportError:
	# Optional dependency (pip install "amasijo[kalkayotl]")
	def _missing(*args,**kwargs):
		raise ImportError("The angular covariance functions need Kalkayotl (kalkayotl.Gaia): "+
			"pip install \"amasijo[kalkayotl]\"")
	CovariancePM = CovarianceParallax = _missing

def covariance_proper_motion(a,case):
	return CovariancePM(a,case)

def covariance_parallax(a,case):
	return CovarianceParallax(a,case)
