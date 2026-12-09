import sys
import os
import json
import numpy  as np
import pandas as pd
import string
import scipy.stats as st
from time import time
from subprocess import call
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.interpolate import splrep,splev
from scipy.spatial import distance
from extinction import ccm89

from .functions import AngularSeparation,covariance_parallax,covariance_proper_motion
from .binaries import generate_mass_ratios, combine_photometry
#------ Optional dependency: Kalkayotl (pip install "amasijo[kalkayotl]") -------
# Amasijo uses kalkayotl.Gaia for the Gaia release recipes (release_recipes=True)
# and for the angular covariances of the parallax and proper-motion systematics.
# Without it Amasijo still generates data, with independent (uncorrelated) errors.
try:
	from kalkayotl import Gaia
except ImportError:
	Gaia = None

KALKAYOTL_MISSING = ("{0} needs Kalkayotl (module kalkayotl.Gaia), which is not installed. "+
	"Install it with: pip install \"amasijo[kalkayotl]\" "+
	"(or pip install -e . from a clone of https://github.com/olivares-j/Kalkayotl).")

def _require_gaia(what):
	if Gaia is None:
		raise ImportError(KALKAYOTL_MISSING.format(what))
#--------------------------------------------------------------------------------

from pygaia.errors.astrometric import parallax_uncertainty,position_uncertainty,proper_motion_uncertainty
from pygaia.errors.photometric import magnitude_uncertainty
from pygaia.errors.spectroscopic import radial_velocity_uncertainty

from pygaia.astrometry.vectorastrometry import astrometry_to_phase_space,phase_space_to_astrometry
from pygaia.astrometry.coordinates import CoordinateTransformation
from pygaia.astrometry.coordinates import Transformations 

###############################################################################
#------------ Gaia photometric zero-point uncertainties [mmag] ------------------
# They are added in quadrature to the per-star G, BP and RP uncertainties.
# DR3 (=EDR3): Riello et al. 2021, A&A 649, A3 (Table 3, VEGAMAG zero points).
# DR4 and DR5: no published calibration yet; the DR3 values are used as
# placeholders. Override them with the photometric_zero_point_uncertainty
# argument once the release documentation provides them.
PHOTOMETRIC_ZERO_POINT_UNCERTAINTY = {
	"dr3":{"G":2.7553202,"BP":2.7901700,"RP":3.7793818},
	"dr4":{"G":2.7553202,"BP":2.7901700,"RP":3.7793818},
	"dr5":{"G":2.7553202,"BP":2.7901700,"RP":3.7793818},
	}
PLACEHOLDER_ZERO_POINT_RELEASES = ["dr4","dr5"]
#--------------------------------------------------------------------------------

class Amasijo(object):
	"""This class intends to construct synthetic clusters with simple 
		phase-space distributions and photometry from stellar models"""
	def __init__(self,isochrones_args,
					phasespace_args=None,
					binary_args=None,
					mcluster_args=None,
					kalkayotl_args={
						"file":None,
						"statistic":"mean"},
					photometry={
						"labels":{
							"phot_g_mean_mag":"phot_g_mean_mag",
							"phot_bp_mean_mag":"phot_bp_mean_mag",
							"phot_rp_mean_mag":"phot_rp_mean_mag"},
						"family":"Gaia"},
					radial_velocity={
						"labels":{"radial_velocity":"radial_velocity"},
						"family":"Gaia"},
					spectroscopy={
						"teff_uncertainty":100.0,
						"logg_uncertainty":0.1},
					additional_columns={"ruwe":1.0},
					reference_system="Galactic",
					release="dr3",
					photometric_zero_point_uncertainty=None,
					release_recipes=False,
					release_args=None,
					rv_mode="gaia_source",
					dr4_parallax_bias=-0.046,
					uncertainty_underestimation=None,
					dr4_passband_shift=False,
					seed=1234):
		'''
		Gaia release systematics (release_recipes=True):
			Amasijo injects in the synthetic data the effects that Kalkayotl's
			load_data(release=...) removes, using the same functions (kalkayotl.Gaia):
			- dr3: Lindegren+2021 parallax zero point, Cantat-Gaudin & Brandt 2021
			  bright-star spin, Katz+2023 and Blomme+2023 RV offsets, and RV errors
			  reported as sigma/f (Babusiaux+2023).
			- dr4: constant parallax bias (dr4_parallax_bias, written to the
			  tentative_parallax_bias column) and hot-star RVs removed
			  (rv_mode="gaia_source"; rv_mode="all_source_rvs" not implemented yet).
			  As in DR4 gaia_source, the output then has grvs_mag but no rv_template_teff.
			- both: a hidden common parallax offset ~ N(0,sigma_Z) and correlated
			  systematics drawn from the release covariance (corr_func).
			release_args: overrides of kalkayotl.Gaia.DEFAULT_ARGS (corr_func, sigma_Z,
			pm_cov_scale, pm_correction, rv_corrections).
			uncertainty_underestimation: {"parallax":eta,"pm":eta}; the noise is drawn
			with eta*sigma while sigma is reported (default 1.0).
			dr4_passband_shift: report G and BP on the DR4 archive (v3.4) passband scale,
			i.e. G - 0.0036 and BP - 0.0060 (Gaia Collaboration 2026, Eq. 2).
			With release_recipes=False (default) no systematics are injected (legacy).
		'''

		assert radial_velocity["family"] in ["Gaia","Uniform"],"Error: only Gaia or Uniform in radial_velocity family!"

		#------ Set Seed -----------------------------------
		np.random.seed(seed=seed)
		self.random_state = np.random.RandomState(seed=seed)
		self.seed = seed
		self.rng = np.random.default_rng(seed)
		self.radial_velocity = radial_velocity
		self.release = release
		#-----------------------------------------------------

		#------------ Gaia release systematics ----------------
		self.release_recipes = release_recipes
		self.recipe_release  = release if release in ["dr3","dr4"] else "dr4"
		if release_recipes and release not in ["dr3","dr4"]:
			print("WARNING: no recipes for {0}; using the dr4 ones.".format(release))
		assert rv_mode in ["gaia_source","all_source_rvs"],\
		"Error: rv_mode must be gaia_source or all_source_rvs"
		if release_recipes and rv_mode == "all_source_rvs":
			raise NotImplementedError("rv_mode='all_source_rvs' needs a hot-star RV error model (pending).")
		self.rv_mode = rv_mode
		self.dr4_parallax_bias = dr4_parallax_bias
		self.dr4_passband_shift = dr4_passband_shift
		eta = {"parallax":1.0,"pm":1.0}
		if uncertainty_underestimation is not None:
			assert set(uncertainty_underestimation.keys()).issubset(set(eta.keys())),\
			"Error: uncertainty_underestimation keys must be parallax and/or pm"
			eta.update(uncertainty_underestimation)
		self.uncertainty_underestimation = eta
		if release_recipes:
			_require_gaia("release_recipes=True")
		if Gaia is not None:
			self.release_args = Gaia.resolve_args(self.recipe_release,release_args)
		else:
			assert release_args is None, KALKAYOTL_MISSING.format("release_args")
			self.release_args = {}
			print("NOTE: Kalkayotl is not installed: no Gaia release recipes and, by default, "+
				"no angular correlations of the astrometric errors.")
		self.injected = {}
		self.reference_system = reference_system
		#-----------------------------------------------------

		#------------ Photometric zero-point uncertainties -----------------------
		assert release in PHOTOMETRIC_ZERO_POINT_UNCERTAINTY,\
		"Error: release must be one of {0}".format(list(PHOTOMETRIC_ZERO_POINT_UNCERTAINTY.keys()))
		zp = PHOTOMETRIC_ZERO_POINT_UNCERTAINTY[release].copy()
		if photometric_zero_point_uncertainty is not None:
			assert isinstance(photometric_zero_point_uncertainty,dict),\
			"Error: photometric_zero_point_uncertainty must be a dictionary with keys G, BP and/or RP [mmag]"
			assert set(photometric_zero_point_uncertainty.keys()).issubset(set(["G","BP","RP"])),\
			"Error: the keys of photometric_zero_point_uncertainty must be G, BP and/or RP"
			zp.update(photometric_zero_point_uncertainty)
		elif release in PLACEHOLDER_ZERO_POINT_RELEASES:
			print("WARNING: no published photometric zero-point uncertainties for {0}. ".format(release)+
				"Using the DR3 values as placeholders. "+
				"Set them with the photometric_zero_point_uncertainty argument.")
		self.photometric_zero_point_uncertainty = zp
		print("Photometric zero-point uncertainties [mmag]: G={0:.4f}, BP={1:.4f}, RP={2:.4f}".format(
			zp["G"],zp["BP"],zp["RP"]))
		#-----------------------------------------------------

		#------------------- Validate input arguments -------------------------------------------------
		assert reference_system in ["Galactic","ICRS"],\
		"ERROR:reference_system must be Galactic or ICRS"
		assert set(["G","BP","RP"]).issubset(set(isochrones_args["bands"])),\
		"The three Gaia bands (G,BP,RP, in capital letters) must be present in isochrones_args['bands']!"
		#---------------------------------------------------------------------------------------------


		#---------------- Mapper -----------------------------------
		self.mapper = photometry["labels"]
		for key,value in radial_velocity["labels"].items():
			self.mapper[key] = value

		for key,value in self.mapper.copy().items():
			self.mapper[key+"_error"] = "{0}_error".format(value)
		#-----------------------------------------------------------

		#---------- Arguments ---------------------------------------------------------------
		self.isochrones_args = isochrones_args

		# ---------------- Binary-system arguments ----------------

		if binary_args is None:
			binary_args = {
				"enabled": False,
				"q_distribution": "uniform",
				"q_limits": (0.1, 1.0),
				}

		self.binary_args = binary_args

		assert "enabled" in self.binary_args, \
	    "binary_args must contain the 'enabled' key!"

		if self.binary_args["enabled"]:

			assert self.isochrones_args["model"] in ["MIST", "PARSEC"], \
				"Binary systems are currently supported only with the MIST and PARSEC models."

			qmin, qmax = self.binary_args["q_limits"]

			assert 0.0 < qmin <= qmax <= 1.0, \
				"q_limits must satisfy 0 < q_min <= q_max <= 1."

		if phasespace_args is not None:
			self.phasespace_args = phasespace_args
			case = "phasespace"
		elif mcluster_args is not None:
			self.mcluster_args = mcluster_args
			case = "McLuster"
		elif kalkayotl_args is not None:
			self.phasespace_args = self._read_kalkayotl(kalkayotl_args)
			case = "Kalkayotl"
		else:
			sys.exit("You must provide phasespace_args, mcluster_args or a Kalkayotl_args!")

		print("Astrometry will be generated from the provided {0} arguments!".format(case))
		#-----------------------------------------------------------------------------------
		

		#------- Labels ----------------------------------------------------------------------------------
		self.labels_phase_space = self.phasespace_args["coordinates"]
		self.labels_true_as = ["ra_true","dec_true","parallax_true",
								"pmra_true","pmdec_true","radial_velocity_true"]
		self.labels_true_bands = [band+"_mag" for band in isochrones_args["bands"]]
		self.labels_cor_as  = ["ra_dec_corr","ra_parallax_corr","ra_pmra_corr","ra_pmdec_corr",
							   "dec_parallax_corr","dec_pmra_corr","dec_pmdec_corr",
							   "parallax_pmra_corr","parallax_pmdec_corr",
							   "pmra_pmdec_corr"]
		self.labels_obs_ph  = ["phot_g_mean_mag","phot_bp_mean_mag","phot_rp_mean_mag"]
		self.labels_unc_ph  = ["phot_g_mean_mag_error","phot_bp_mean_mag_error","phot_rp_mean_mag_error"]
		self.labels_obs_rv  = ["radial_velocity"]
		self.labels_unc_rv  = ["radial_velocity_error"]
		self.labels_obs_as  = ["ra","dec","parallax","pmra","pmdec","radial_velocity"]
		self.labels_unc_as  = ["ra_error","dec_error","parallax_error",
								"pmra_error","pmdec_error","radial_velocity_error"]
		self.labels_obs_bands = [band for band in isochrones_args["bands"]]
		self.labels_unc_bands = ["e_"+band for band in isochrones_args["bands"]]
		self.additional_columns = additional_columns
		#-----------------------------------------------------------------------------------------------------

	def _read_kalkayotl(self,args):
		assert os.path.exists(args["file"]), "Input Kalkayotl file does not exists!\n{0}".format(args["file"])
		statistic = args["statistic"]
		do_replace = True if "replace" in args else False

		#-------- Read file ---------------------------------------------
		param = pd.read_csv(args["file"],usecols=["Parameter",statistic])
		param.set_index("Parameter",inplace=True)
		if do_replace:
			for key,value in args["replace"].items():
				if key in param.index:
					old = param.loc[key,statistic]
				else:
					old = np.nan
				print("Parameter {0}: {1:2.1f} -> {2:2.3f}".format(key,old,value))
				param.loc[key,statistic] = value
		#-----------------------------------------------------------------

		has_UVW = any(param.index.str.contains("U")) &\
				  any(param.index.str.contains("V")) &\
				  any(param.index.str.contains("W"))
		assert has_UVW, "ERROR: The Kalkayotl file does not contains velocities UVW"

		#------- Parameter names: <prefix>name[...], e.g. "6D::loc[A, X]" ---------
		prefix = param.index[0].split("::")[0]+"::" if "::" in param.index[0] else ""
		coords = ["X","Y","Z","U","V","W"]
		names  = param.index.str.replace(prefix,"",regex=False)
		#--------------------------------------------------------------------------

		is_mixture = any(names.str.startswith("weights["))

		is_linear = any(names.str.startswith("kappa["))

		# The StudentT degrees of freedom are "nu" (joint) or "nu[0]","nu[1]" (linear);
		# exact match, so that e.g. "kappa_nu" of the age model is not taken for it.
		is_studentt = any(names.str.fullmatch(r"nu(\[\d+\])?"))

		if is_mixture:
			print("A mixture model was identified")
			#===================== GMM, CGMM and FGMM ================================
			# Component names are read from the weights: "A","B",... and, in
			# Kalkayotl's FGMM, "Field" (whose std is the fixed field_scale and whose
			# correlations are zero). In CGMM and FGMM all components share the
			# location, which Kalkayotl writes for each component as loc[<c>, <x>].
			def value(name):
				key = prefix+name
				assert key in param.index, "ERROR: parameter {0} not found in {1}".format(key,args["file"])
				return param.loc[key,statistic]

			wgh = param[names.str.startswith("weights[")]
			names_components = [n[len(prefix)+len("weights["):-1] for n in wgh.index]
			wghs = wgh[statistic].to_numpy(dtype=float)

			#-------- Optional selection of components (e.g. drop "Field") -------
			if "components" in args and args["components"] is not None:
				keep = list(args["components"])
				missing = set(keep) - set(names_components)
				assert len(missing) == 0, "ERROR: components {0} not in the Kalkayotl file {1}".format(
					sorted(missing),names_components)
				idx  = [names_components.index(c) for c in keep]
				wghs = wghs[idx]/np.sum(wghs[idx])
				names_components = keep
				print("Components kept: {0} (weights renormalised)".format(keep))
			#----------------------------------------------------------------------

			locs = []
			stds = []
			cors = []
			covs = []
			for c in names_components:
				loc = np.array([value("loc[{0}, {1}]".format(c,x)) for x in coords])
				std = np.array([value("std[{0}, {1}]".format(c,x)) for x in coords])
				cor = np.array([[value("corr[{0}, {1}, {2}]".format(c,x,y)) for y in coords]
								for x in coords])
				cov = np.diag(std).dot(cor.dot(np.diag(std)))

				locs.append(loc)
				stds.append(std)
				cors.append(cor)
				covs.append(cov)

			same_loc = all(np.allclose(l,locs[0]) for l in locs)
			family = "CGMM" if same_loc and len(locs) > 1 else "GMM"
			print("Family type: {0}. Components: {1}. Weights: {2}".format(
				family,names_components,np.round(wghs,3)))
			if "Field" in names_components:
				print("NOTE: the Field component of Kalkayotl's FGMM is included. "+
					"Use kalkayotl_args['components'] to select components.")

			phasespace_args = {
			"position+velocity":{
					"family":family,
					"weights":wghs,
					"location":locs,
					"covariance":covs}
				}
			#========================================================================

		#=================== Student T =================================================
		elif is_studentt:
			print("A StudentT model was identified")
			
			#---- Extract parameters ------------------------------------------------
			loc  = param.loc[param.index.str.contains("loc"),statistic].values
			std  = param.loc[param.index.str.contains('std'),statistic].values
			nu   = param.loc[names.str.fullmatch(r"nu(\[\d+\])?"),statistic].values
			#-------------------------------------------------------------------------

			param.fillna(value=1.0,inplace=True)

			if is_linear:
				kappa = np.array([
					param.loc[param.index=="6D::kappa[X]",statistic].values,
					param.loc[param.index=="6D::kappa[Y]",statistic].values,
					param.loc[param.index=="6D::kappa[Z]",statistic].values
					]).flatten()

				if any(param.index.str.contains("omega")):
					omega = param.loc[param.index.str.contains("omega"),statistic].values
					omega = omega.reshape((2,3))
				else:
					omega = np.zeros((2,3))

				# Kalkayotl's linear StudentT has nu[0] (positions) and nu[1] (velocities)
				nu_pos = nu[0]
				nu_vel = nu[1] if len(nu) > 1 else nu[0]

				#---------------------- Extract -------------------------------------------
				corr_pos = param.loc[param.index.str.contains('corr_pos'),statistic].values
				corr_vel = param.loc[param.index.str.contains('corr_vel'),statistic].values
				#------------------------------------------------------------------------

				#---- Construct covariance ---------
				std_pos = np.diag(std[:3])
				std_vel = np.diag(std[3:])
				corr_pos = np.reshape(corr_pos,(3,3))
				corr_vel = np.reshape(corr_vel,(3,3))
				cov_pos  = np.dot(std_pos,corr_pos.dot(std_pos))
				cov_vel  = np.dot(std_vel,corr_vel.dot(std_vel))
				#----------------------------------

				phasespace_args = {
				"position":{
						"family":"StudentT",
						"nu":nu_pos,
						"location":loc[:3],
						"covariance":cov_pos},
				"velocity":{
						"family":"StudentT",
						"nu":nu_vel,
						"location":loc[3:],
						"covariance":cov_vel,
						"kappa":kappa,
						"omega":omega}
						}
			else:
				#---------------------- Extract -------------------------------------------
				std = param.loc[param.index.str.contains('std'),statistic].values
				corr = param.loc[param.index.str.contains('corr'),statistic].values
				#------------------------------------------------------------------------

				#---- Construct covariance ---------
				std  = np.diag(std)
				corr = np.reshape(corr,(6,6))
				cov  = np.dot(std,corr.dot(std))
				#----------------------------------

				phasespace_args = {
				"position+velocity":{
						"family":"StudentT",
						"nu":float(nu[0]),
						"location":loc,
						"covariance":cov}
					}
		#================================================================================

		else:
		#=================== Gaussian ====================================================
			print("A Gaussian model was identified")
			#---- Extract parameters ------------------------------------------------
			loc  = param.loc[param.index.str.contains("loc"),statistic].values
			std  = param.loc[param.index.str.contains('std'),statistic].values
			#------------------------------------------------------------------------

			param.fillna(value=1.0,inplace=True)

			if is_linear:
				kappa = np.array([
					param.loc[param.index=="6D::kappa[X]",statistic].values,
					param.loc[param.index=="6D::kappa[Y]",statistic].values,
					param.loc[param.index=="6D::kappa[Z]",statistic].values
					]).flatten()

				if any(param.index.str.contains("omega")):
					omega = param.loc[param.index.str.contains("omega"),statistic].values
					omega = omega.reshape((2,3))
				else:
					omega = np.zeros((2,3))

				#---------------------- Extract correlations -------------------------------------
				corr_pos = param.loc[param.index.str.contains('corr_pos'),statistic].values
				corr_vel = param.loc[param.index.str.contains('corr_vel'),statistic].values
				#---------------------------------------------------------------------------------

				#---- Construct covariance ---------
				std_pos = np.diag(std[:3])
				std_vel = np.diag(std[3:])
				corr_pos = np.reshape(corr_pos,(3,3))
				corr_vel = np.reshape(corr_vel,(3,3))
				cov_pos  = np.dot(std_pos,corr_pos.dot(std_pos))
				cov_vel  = np.dot(std_vel,corr_vel.dot(std_vel))
				#----------------------------------

				phasespace_args = {
				"position":{
						"family":"Gaussian",
						"location":loc[:3],
						"covariance":cov_pos},
				"velocity":{
						"family":"Gaussian",
						"location":loc[3:],
						"covariance":cov_vel,
						"kappa":kappa,
						"omega":omega}
						}
			else:
				#---------------------- Extract -------------------------------------------
				corr = param.loc[param.index.str.contains('corr'),statistic].values
				#------------------------------------------------------------------------

				#---- Construct covariance ---------
				std  = np.diag(std)
				corr = np.reshape(corr,(6,6))
				cov  = np.dot(std,corr.dot(std))
				#----------------------------------

				phasespace_args = {
				"position+velocity":{
						"family":"Gaussian",
						"location":loc,
						"covariance":cov}
					}
			#==========================================================================
		phasespace_args["coordinates"] =["X","Y","Z","U","V","W"]
		return phasespace_args

	#====================== Generate Astrometric Data ==================================================
	def _generate_phase_space(self,n_stars,max_mahalanobis_distance=np.inf,max_n=2):
		'''	The phase space coordinates are
			assumed to represent barycentric (i.e. centred on the Sun) positions and velocities.
		'''
		if max_mahalanobis_distance != np.inf :
			msg_maha = "Error: max_mahalanobis_distance argument only valid for Gaussian iid positions and velocities"
			if "position" in self.phasespace_args:
				assert (self.phasespace_args["position"]["family"] == "Gaussian") and \
						(self.phasespace_args["velocity"]["family"] == "Gaussian"), msg_maha
			elif "position+velocity" in self.phasespace_args:
				assert self.phasespace_args["position+velocity"]["family"] == "Gaussian",msg_maha
			else:
				sys.exit(msg_maha)
			

		#=============== Joined =================================================================
		if "position+velocity" in self.phasespace_args:
			join_args = self.phasespace_args["position+velocity"]
			if join_args["family"] == "Gaussian":
				XYZUVW = st.multivariate_normal.rvs(
							mean=join_args["location"],
							cov=join_args["covariance"],
							size=n_stars,
							random_state=self.seed)

			elif self.phasespace_args["position+velocity"]["family"] in ["GMM", "CGMM"]:
				np.testing.assert_almost_equal(np.sum(join_args["weights"]),1.0,
						err_msg="ERROR: sum of weights must be 1.0. It is ",verbose=True)
				n_cmp = len(join_args["weights"])
				n_stars_cmp = np.floor(join_args["weights"]*n_stars).astype('int')
				n_res = n_stars - np.sum(n_stars_cmp)
				residual = np.ones(n_cmp).astype('int')
				residual[n_res:] = 0
				n_stars_cmp += residual
				assert np.sum(n_stars_cmp) == n_stars, "Check division of sources in GMM!"

				l = []
				for n,loc,cov in zip(n_stars_cmp,join_args["location"],join_args["covariance"]):
					# Independent draws per component (a fixed seed here gave every component the same normal deviates)
					l.append(st.multivariate_normal.rvs(mean=loc,cov=cov,size=n,random_state=self.random_state))

				XYZUVW = np.concatenate(l,axis=0)

			elif join_args["family"] == "StudentT":
				XYZUVW = st.multivariate_t.rvs(
							loc=join_args["location"],
							shape=join_args["covariance"],
							df=join_args["nu"],
							size=n_stars,
							random_state=self.random_state)

			else:
				sys.exit("Specified family currently not supported for 'position+velocity' type")


		#========================================================================================
		else:
			position_args = self.phasespace_args["position"]
			velocity_args = self.phasespace_args["velocity"]

			#======================= Verification ==============================================================
			msg_0 = "Error in position arguments: loc and scale must have same dimension."
			msg_1 = "Error in position arguments: family {0} is not implemented".format(position_args["family"]) 

			assert len(position_args["location"]) == len(position_args["covariance"]), msg_0
			assert position_args["family"] in ["Gaussian","StudentT","GMM"], msg_1
			#===================================================================================================

			#=============================== Positions ========================================================
			if position_args["family"] == "Gaussian":
				max_n_stars = int(max_n*n_stars)
				# Positions and velocities must use different random deviates: with the same
				# fixed seed for both, they were perfectly correlated (a spurious velocity field).
				xyz = st.multivariate_normal.rvs(
											mean=position_args["location"],
											cov=position_args["covariance"],
											size=max_n_stars,
											random_state=self.random_state)
				if max_mahalanobis_distance == np.inf:
					idx = np.arange(n_stars)
				else:
					mhl_pos = np.zeros(max_n_stars)
					loc_pos = position_args["location"]
					inv_pos = np.linalg.inv(position_args["covariance"])
					for i in range(max_n_stars):
						mhl_pos[i] = distance.mahalanobis(xyz[i],loc_pos, inv_pos)

					idx = np.where(mhl_pos <= max_mahalanobis_distance)[0]

					if len(idx) >= n_stars:
						idx = np.random.choice(idx,size=n_stars,replace=False)
					else:
						sys.exit("Error: The number of available stars is smaller than the requested\n"+
							"Try increasing the 'max_n' factor")

					print("Maximum Mahalanobis distance in position: {0:2.1f}".format(mhl_pos[idx].max()))

				XYZ = xyz[idx]

			elif position_args["family"] == "StudentT":
				XYZ = st.multivariate_t.rvs(
											loc=position_args["location"],
											shape=position_args["covariance"],
											df=position_args["nu"],
											size=n_stars,
											random_state=self.random_state)

			elif position_args["family"] == "GMM":
				assert np.sum(position_args["weights"]) == 1.0,"weights must be a simplex"
				n_cmp = len(position_args["weights"])
				n_stars_cmp = np.floor(position_args["weights"]*n_stars).astype('int')
				n_res = n_stars - np.sum(n_stars_cmp)
				residual = np.ones(n_cmp).astype('int')
				residual[n_res:] = 0
				n_stars_cmp += residual
				assert np.sum(n_stars_cmp) == n_stars, "Check division of sources in GMM!"

				l = []
				for n,loc,scl in zip(n_stars_cmp,position_args["location"],position_args["covariance"]):
					l.append(st.multivariate_normal.rvs(mean=loc,cov=scl,size=n,random_state=self.random_state))

				XYZ = np.concatenate(l,axis=0)

			else:
				sys.exit("Error: incorrect position family argument")
			#===============================================================================================

			#=============================== Velocities ========================================
			if velocity_args["family"] == "Gaussian":
				max_n_stars = int(max_n*n_stars)
				uvw = st.multivariate_normal.rvs(
											mean=velocity_args["location"],
											cov=velocity_args["covariance"],
											size=max_n_stars,
											random_state=self.random_state)
				if max_mahalanobis_distance == np.inf:
					idx = np.arange(n_stars)
				else:
					mhl_vel = np.zeros(max_n_stars)
					loc_vel = velocity_args["location"]
					inv_vel = np.linalg.inv(velocity_args["covariance"])
					for i in range(max_n_stars):
						mhl_vel[i] = distance.mahalanobis(uvw[i],loc_vel, inv_vel)

					idx = np.where(mhl_vel <= max_mahalanobis_distance)[0]

					if len(idx) >= n_stars:
						idx = np.random.choice(idx,size=n_stars,replace=False)
					else:
						sys.exit("Error: The number of available stars is smaller than the requested\n"+
							"Try increasing the 'max_n' factor")

					print("Maximum Mahalanobis distance in velocity: {0:2.1f}".format(mhl_vel[idx].max()))
				
				UVW = uvw[idx]

			elif velocity_args["family"] == "StudentT":
				UVW = st.multivariate_t.rvs(
									loc=velocity_args["location"],
									shape=velocity_args["covariance"],
									df=velocity_args["nu"],
											size=n_stars,
											random_state=self.random_state)

			elif velocity_args["family"] == "GMM":
				assert np.sum(velocity_args["weights"]) == 1.0,"weights must be a simplex"
				n_cmp = len(velocity_args["weights"])
				n_stars_cmp = np.floor(velocity_args["weights"]*n_stars).astype('int')
				n_res = n_stars - np.sum(n_stars_cmp)
				residual = np.ones(n_cmp).astype('int')
				residual[n_res:] = 0
				n_stars_cmp += residual
				assert np.sum(n_stars_cmp) == n_stars, "Check division of sources in GMM!"

				l = []
				for n,loc,scl in zip(n_stars_cmp,velocity_args["location"],velocity_args["covariance"]):
					l.append(st.multivariate_normal.rvs(mean=loc,cov=scl,size=n,random_state=self.random_state))

				UVW = np.concatenate(l,axis=0)

			else:
				sys.exit("Error: incorrect velocity family argument")


			if "kappa" in velocity_args:
				lnv = np.zeros((3,3))

				lnv[np.diag_indices(3)]    = velocity_args["kappa"]
				lnv[np.triu_indices(3,1)]  = velocity_args["omega"][0]
				lnv[np.tril_indices(3,-1)] = velocity_args["omega"][1]

				offset_pos = XYZ - position_args["location"]

				offset_vel = np.dot(lnv,offset_pos.T).T

				print("Mean velocity offset: {0:2.3f}".format(np.mean(offset_vel)))

				UVW += offset_vel
			#===============================================================================================

			XYZUVW = np.hstack((XYZ,UVW))

		return XYZUVW

	def _generate_true_astrometry(self,X):

		#--------------  Galactic to ICRS --------------------------------
		if self.reference_system == "Galactic":
			GAL2ICRS = CoordinateTransformation(Transformations.GAL2ICRS)

			x,y,z = GAL2ICRS.transform_cartesian_coordinates(
							X[:,0],X[:,1],X[:,2])
			u,v,w = GAL2ICRS.transform_cartesian_coordinates(
							X[:,3],X[:,4],X[:,5])
		else:
			x,y,z,u,v,w = X[:,0],X[:,1],X[:,2],X[:,3],X[:,4],X[:,5]
		
		#-----------------------------------------------------------------
		
		#------- Astrometry & Radial velocity ---------------------------
		ra,dec,plx,mua,mud,rvel = phase_space_to_astrometry(x,y,z,u,v,w)
		#----------------------------------------------------------------

		#----- Transform ----------------------
		ra   = np.rad2deg(ra)       # In degrees
		dec  = np.rad2deg(dec)      # In degrees
		r    = 1000.0/plx           # Distance
		true = np.column_stack((ra,dec,plx,mua,mud,rvel))

		#-------- Data Frames ---------------------------
		df_as = pd.DataFrame(data=true,columns=self.labels_true_as)

		return df_as,r

	def _generate_true_photometry(self,distance):
		n_stars = len(distance)
		log_age = np.log10(self.isochrones_args["age"]*1.e6)

		#------------ Extinctions ------------------------------
		avs = self.random_state.uniform(
				low=self.isochrones_args["Av_limits"][0],
				high=self.isochrones_args["Av_limits"][1],
				size=n_stars)
		#--------------------------------------------------

		if self.isochrones_args["model"] == "MIST":
			# ------------------------------------------------------------------
			# MIST isochrones are only valid down to 0.1 Msun.
			# ------------------------------------------------------------------
			assert self.isochrones_args["mass_limits"][0] >= 0.1, \
			    "Error: The lower mass allowed by the MIST model is 0.1. Adjust mass_limits!"

			from isochrones import get_ichrone

			# ------------------------------------------------------------------
			# Load MIST tracks
			# ------------------------------------------------------------------
			tracks = get_ichrone(
			    "mist",
			    tracks=True,
			    bands=self.isochrones_args["bands"]
			)

			# ------------------------------------------------------------------
			# Primary masses
			#
			# Every simulated object is a stellar system. The primary is
			# therefore generated for every system, independently of whether
			# q = 0 or q > 0.
			# ------------------------------------------------------------------
			primary_masses = self.random_state.uniform(
			    low=self.isochrones_args["mass_limits"][0],
			    high=self.isochrones_args["mass_limits"][1],
			    size=n_stars
			)

			# ------------------------------------------------------------------
			# Mass ratios
			#
			# q = 0 identifies a single-star system.
			# q > 0 identifies an unresolved binary.
			# ------------------------------------------------------------------
			if self.binary_args["enabled"]:
				q = generate_mass_ratios(
					n_stars=n_stars,
					q_distribution=self.binary_args["q_distribution"],
					q_limits=self.binary_args["q_limits"],
					random_state=self.random_state
					)
			else:
				q = np.zeros(n_stars)

			# ------------------------------------------------------------------
			# Secondary masses
			#
			# Mathematically:
			#
			#     M2 = q * M1
			#
			# For q = 0 this gives M2 = 0, but we DO NOT pass M2 = 0 to
			# isochrones. The zero-mass secondary is instead interpreted as a
			# zero-flux component.
			# ------------------------------------------------------------------
			secondary_masses = q * primary_masses

			is_binary = q > 0.0

			# ------------------------------------------------------------------
			# Verify that all physical secondary masses are inside the MIST
			# mass range.
			#
			# q = 0 systems are deliberately excluded from this check because
			# they do not have a physical secondary star.
			# ------------------------------------------------------------------
			if np.any(is_binary):

				min_mist_mass = 0.1
				max_mist_mass = self.isochrones_args["mass_limits"][1]

				invalid_secondary = (
				    (secondary_masses[is_binary] < min_mist_mass) |
				    (secondary_masses[is_binary] > max_mist_mass)
				)

				if np.any(invalid_secondary):

					idx_binary = np.where(is_binary)[0]
					idx_invalid = idx_binary[invalid_secondary]

					raise ValueError(
					    "Some secondary masses are outside the allowed "
					    "MIST mass range. "
					    f"MIST mass range: [{min_mist_mass}, {max_mist_mass}] Msun. "
					    f"First invalid system index: {idx_invalid[0]}, "
					    f"M1 = {primary_masses[idx_invalid[0]]:.4f} Msun, "
					    f"q = {q[idx_invalid[0]]:.4f}, "
					    f"M2 = {secondary_masses[idx_invalid[0]]:.4f} Msun. "
					    "Reduce q_limits or adjust mass_limits."
					)

			# ------------------------------------------------------------------
			# Primary photometry
			#
			# This interpolation is performed for ALL systems.
			# ------------------------------------------------------------------
			df_primary = tracks.generate(
				mass=primary_masses,
				age=log_age,
				feh=self.isochrones_args["MIST_args"]["metallicity"],
				distance=distance,
				AV=avs,
				return_df=True
				)

			# ------------------------------------------------------------------
			# Secondary photometry
			#
			# Start by copying the primary photometry. This provides a valid
			# DataFrame with the same number and order of rows as the primary.
			#
			# For q = 0 systems these values are only placeholders: the
			# combine_photometry() function ignores the secondary completely.
			#
			# For q > 0 systems, the corresponding rows are replaced by the
			# actual MIST interpolation of M2.
			# ------------------------------------------------------------------
			df_secondary = df_primary.copy()

			if np.any(is_binary):

				idx_binary = np.where(is_binary)[0]

				df_secondary_binary = tracks.generate(
				    mass=secondary_masses[is_binary],
				    age=log_age,
				    feh=self.isochrones_args["MIST_args"]["metallicity"],
				    distance=distance[is_binary],
				    AV=avs[is_binary],
				    return_df=True
				)

				# Replace only the binary rows.
				df_secondary.loc[idx_binary, :] = (
				    df_secondary_binary.to_numpy()
				)

			# ------------------------------------------------------------------
			# Combine the component photometry.
			#
			# q = 0:
			#     primary + zero flux = primary
			#
			# q > 0:
			#     primary + secondary flux
			# ------------------------------------------------------------------
			df_ph = combine_photometry(
			    primary=df_primary,
			    secondary=df_secondary,
			    q=q,
			    bands=self.isochrones_args["bands"]
			)

			# ------------------------------------------------------------------
			# Store system-level quantities.
			#
			# mass is retained as the primary/system mass for backward
			# compatibility with the existing Amasijo catalogue.
			# ------------------------------------------------------------------
			df_ph["mass"] = primary_masses

			df_ph["mass_secondary"] = np.where(
			    is_binary,
			    secondary_masses,
			    np.nan
			)

			df_ph["mass_ratio"] = q
			df_ph["is_binary"] = is_binary

			df_ph["Av"] = avs
			df_ph["distance"] = distance

		elif self.isochrones_args["model"] == "PARSEC":
			assert (len(self.isochrones_args["PARSEC_args"]["bands_wavelengths"]) ==
			len(self.isochrones_args["bands"])),"Error: the wavelengths do not match!"
			#-------------------------- Load data --------------------------------------------------
			dfs_iso = []
			for file_iso in self.isochrones_args["PARSEC_args"]["files"]:
				if ".dat" in file_iso:
					df_tmp = pd.read_csv(file_iso,
										delimiter=r"\s+",
										header="infer",
										comment="#")
				else:
					df_tmp = pd.read_csv(file_iso)

				df_tmp.rename(columns={"Mass":"mass"},inplace=True)
				try:
					df_tmp.set_index(
					["logAge","logL","logTe","logg","mass","label"],
					inplace=True)
				except Exception as e:
					print("ERROR: the input files must have uncommented column names.")
					raise e
				df_tmp = df_tmp.loc[:,[col for col in df_tmp.columns if "mag" in col]]
				df_tmp.drop(columns="mbolmag",inplace=True)
				dfs_iso.append(df_tmp)
			
			try:
				df_iso = pd.concat(dfs_iso,axis=1,ignore_index=False)
			except Exception as e:
				print("ERROR: the input files must have the same number of rows.")
				raise e
			#-------------------------------------------------------------------------------------------

			#-------------------- Rename columns ------------------------------
			df_iso.rename(columns=lambda x: x.replace("mag","_mag"),
						inplace=True)
			df_iso.rename(columns={
						"G_BP_mag":"BP_mag",
						"G_RP_mag":"RP_mag"
						},
						inplace=True)
			parsec_bands = df_iso.columns.copy()
			df_iso.reset_index(inplace=True)
			df_iso["Teff"] = np.pow(10.,df_iso["logTe"])
			#------------------------------------------------------------------

			#----------- Select age ----------------------------------------------------
			ages = df_iso["logAge"].to_numpy()
			diff = np.abs(ages-log_age)
			age  = ages[np.argmin(diff)]
			df_iso = df_iso.query("logAge == {0}".format(age))
			msg = "The closest available age differs from requested by more than 10 Myr"
			age_diff = np.abs(np.pow(10,age)-np.pow(10,log_age))/np.pow(10,6)
			assert age_diff < 10,msg 
			print("The closest available age in the input PARSEC file is:")
			print("{0:3.2f} Myr".format(np.pow(10,age)/np.pow(10,6)))
			#----------------------------------------------------------------------------

			#------------- Select label (evolutionary stage) ----------
			df_iso = df_iso.query("label <= {0}".format(
				self.isochrones_args["PARSEC_args"]["max_label"]))
			#----------------------------------------------------------

			#-------------------- Select masses ----------------------
			df_iso_primary = df_iso.query(
				"mass >= {0} & mass <= {1}".format(
					*self.isochrones_args["mass_limits"])
			).copy()
			#----------------------------------------------------------

			#-------------------- Select secondary masses ----------------------
			#
			# The secondary is allowed to extend down to the physical lower
			# mass limit of the PARSEC grid. It must NOT be restricted to the
			# primary mass range.
			#
			# Primary:   mass_limits[0] <= M1 <= mass_limits[1]
			# Secondary: 0.1 <= M2 <= mass_limits[1]
			#
			df_iso_secondary = df_iso.query(
			    "mass >= 0.1 & mass <= {0}".format(
			        self.isochrones_args["mass_limits"][1])
			).copy()
			#-------------------------------------------------------------------

			#------------------- Select requested number of stars ----------------
			n_sources = df_iso_primary.shape[0]
			assert n_sources >= n_stars, \
				"Error: the PARSEC file for the requested age " + \
				"only has {0} sources! Reduce n_stars or provide a different file".format(
					n_sources)

			# Sample the primary component of every stellar system.
			df_primary = df_iso_primary.sample(
				n=n_stars,
				random_state=self.random_state
			).copy()
			#---------------------------------------------------------------------

			#---------- Verify bands ----------------------------------------------------------
			requested_bands = np.array(
				[band+"_mag" for band in self.isochrones_args["bands"]]
			)

			cnd = sum(
				np.isin(requested_bands, parsec_bands)
			) == requested_bands.shape[0]

			msg = "Error: requested bands not present in PARSEC files:\n" + \
				"Requested: {0}.\n".format(requested_bands) + \
				"Available PARSEC bands: {0}".format(parsec_bands)

			assert cnd, msg
			#---------------------------------------------------------------------------------

			#==========================================================================
			# Primary masses
			#==========================================================================
			primary_masses = df_primary["mass"].to_numpy()

			#==========================================================================
			# Generate mass ratios
			#
			# q = 0 -> single-star system
			# q > 0 -> unresolved binary system
			#==========================================================================
			if self.binary_args["enabled"]:
				q_requested = generate_mass_ratios(
					n_stars=n_stars,
					q_distribution=self.binary_args["q_distribution"],
					q_limits=self.binary_args["q_limits"],
					random_state=self.random_state
					)
			else:
				q_requested = np.zeros(n_stars)

			is_binary = q_requested > 0.0

			# Target secondary masses.
			secondary_masses_target = q_requested * primary_masses

			#==========================================================================
			# Select secondary PARSEC models
			#
			# PARSEC does not interpolate masses. Therefore, for each binary,
			# select the available PARSEC point whose mass is closest to
			#
			#     M2_target = q * M1
			#
			# q = 0 systems do not require a secondary model.
			#==========================================================================
			df_secondary = df_primary.copy()

			mass_secondary = np.full(
				n_stars,
				np.nan,
				dtype=float
			)

			parsec_masses = df_iso_secondary["mass"].to_numpy()

			if np.any(is_binary):

				idx_binary = np.where(is_binary)[0]

				for idx in idx_binary:

					target_mass = secondary_masses_target[idx]

					# Find the closest available PARSEC mass.
					idx_secondary = np.argmin(
						np.abs(parsec_masses - target_mass)
					)

					df_secondary.iloc[idx] = (
						df_iso_secondary.iloc[idx_secondary].to_numpy()
					)

					mass_secondary[idx] = parsec_masses[idx_secondary]

			#==========================================================================
			# Actual mass ratio
			#
			# For PARSEC, the actual secondary mass can differ slightly from
			# q * M1 because the model provides a discrete mass grid.
			#==========================================================================
			q_actual = q_requested.copy()

			q_actual[is_binary] = (
				mass_secondary[is_binary] /
				primary_masses[is_binary]
			)

			#==========================================================================
			# Convert indexed DataFrames back to a convenient representation
			#==========================================================================
			df_primary.reset_index(inplace=True)
			df_secondary.reset_index(inplace=True)

			#==========================================================================
			# Absolute photometry
			#
			# Keep the primary absolute magnitudes for backward compatibility.
			#==========================================================================
			df_abs = df_primary.loc[:, requested_bands].copy()
			df_abs.rename(
				columns=lambda x: "abs_" + x,
				inplace=True
			)

			#==========================================================================
			# Apparent photometry of primary and secondary
			#
			# Distance and extinction are common to both components.
			# We therefore first calculate the apparent magnitudes of each
			# component and then combine their fluxes.
			#==========================================================================
			df_apa_primary = df_primary.loc[:, requested_bands].copy()
			df_apa_secondary = df_secondary.loc[:, requested_bands].copy()

			for band in requested_bands:

				# Distance modulus
				dm = 5.0 * np.log10(distance) - 5.0

				df_apa_primary[band] += dm
				df_apa_secondary[band] += dm

			#==========================================================================
			# Reddening
			#==========================================================================
			redden = np.zeros(
				(n_stars, len(requested_bands))
			)

			for i in range(n_stars):

				redden[i] = ccm89(
					np.array(
						self.isochrones_args["PARSEC_args"]
						["bands_wavelengths"]
					),
					avs[i],
					self.isochrones_args["PARSEC_args"]["Rv"]
				)

			df_red = pd.DataFrame(
				data=redden,
				columns=requested_bands
			)

			for band in requested_bands:

				df_apa_primary[band] += df_red[band].to_numpy()
				df_apa_secondary[band] += df_red[band].to_numpy()

			#==========================================================================
			# Combine unresolved photometry
			#
			# q = 0:
			#     secondary contributes zero flux and the primary is unchanged.
			#
			# q > 0:
			#     primary and secondary fluxes are added.
			#==========================================================================
			if self.binary_args["enabled"]:
				df_ph = combine_photometry(
					primary=df_apa_primary,
					secondary=df_apa_secondary,
					q=q_requested,
					bands=self.isochrones_args["bands"]
					)
			else:
				df_ph = df_apa_primary.copy()

			#==========================================================================
			# Add absolute magnitudes of the primary.
			#==========================================================================
			df_ph = df_ph.join(df_abs)

			#==========================================================================
			# Add stellar parameters of the primary.
			#
			# Teff, logg, logL and label are properties of the primary.
			# For an unresolved binary there is no unique Teff/logg obtained
			# by simply combining the two component fluxes.
			#==========================================================================
			for column in ["logL", "logg", "Teff", "label"]:

				if column in df_primary.columns:
					df_ph[column] = df_primary[column].to_numpy()

			#==========================================================================
			# System-level quantities
			#==========================================================================
			df_ph["mass"] = primary_masses

			df_ph["mass_secondary"] = mass_secondary

			# Actual q, after mapping the requested secondary mass onto the
			# discrete PARSEC mass grid.
			df_ph["mass_ratio"] = q_actual

			# Requested q, useful for quantifying the discretization error.
			df_ph["mass_ratio_requested"] = q_requested

			df_ph["is_binary"] = is_binary

			df_ph["Av"] = avs
			df_ph["distance"] = distance

			#==========================================================================
			# Keep the original ordering of the columns as much as possible.
			#==========================================================================
			df_ph.reset_index(drop=True, inplace=True)

		else:
			sys.exit("ERROR: model currently not supported")

		assert np.all(np.isfinite(df_ph["G_mag"])),"ERROR: There are missing values in the photometry!"

		#------- Assert valid magnitudes------------------------------------------------
		bad =  (df_ph["G_mag"] > 21.0) | (df_ph["G_mag"] < 4.0)
		#---------------------------------------------------------------------------------------

		if sum(bad) > 0:
			print("WARNING: The following sources were generated outside the PyGaia limits [4,21]:\n")
			# print(df_ph.loc[bad,["G_mag","mass"]])
			print(df_ph.loc[bad,["G_mag", "mass", "mass_ratio"]])
		#--------------------------------------------------------------------

		df_ph.rename(columns={"logg":"Logg"},inplace=True) # Logg with capital is the true value

		return df_ph
	#======================================================================================

	def _generate_observed_values(self,true,
				angular_correlations="release",
				soil_mag_uncertainty=1.0,
				g_mag_shift_for_uncertainty=None,
				impute_radial_velocity=False,
				fraction_radial_velocities_observed=None,
				spectroscopic_uncertainty=None,
				):
		frac_rvs_obs = fraction_radial_velocities_observed

		g_mag_shift_for_uncertainty = g_mag_shift_for_uncertainty if \
		g_mag_shift_for_uncertainty is not None else {"astrometry":0.0,"GRVS":0.0}

		assert frac_rvs_obs is None or isinstance(frac_rvs_obs,float),\
		"Error: fraction_radial_velocities_observed must be float or None"
		assert (len(self.isochrones_args["bands"])==
			len(self.isochrones_args["uncertainties"])),"ERROR: uncertainties and bands do not match!"

		N = len(true)

		rng = self.rng
		recipes = self.release_recipes
		rel     = self.recipe_release
		rargs   = self.release_args
		injected = {"release":self.release,"release_recipes":recipes}

		#---- Astrometric and photometric values ------
		true_as = true.loc[:,self.labels_true_as].copy()
		true_ph = true.loc[:,["G_mag","BP_mag","RP_mag"]].copy()
		true_sp = true.loc[:,["Teff","Logg"]]
		true_grvs = true.loc[:,["G_mag","BP_mag","RP_mag","Teff","Logg"]].copy()
		true_bands = true.loc[:,self.labels_true_bands].copy()
		index = true.index
		del true
		#------------------------------------------------

		#-------- G RVS -----------------------------------------------------------------------
		# https://dms.cosmos.esa.int/COSMOS/doc_fetch.php?id=2760608
		# file:///home/jolivares/Downloads/GAIA-C5-TN-UB-CJ-041.pdf
		# G − GRVS = 0.0386 + 0.9457*(BP-RP) - 0.1149*(BP-RP)**2 + 0.0022 (BP-RP)**3 + E(0.06)
		# GRVS = G - 0.0386 - 0.9457*(BP-RP) + 0.1149*(BP-RP)**2 - 0.0022 (BP-RP)**3
		true_grvs["GRVS_mag"] = true_grvs.apply(lambda x: 
			x["G_mag"] - 0.0386 - 0.9457*(x["BP_mag"]-x["RP_mag"]) + 
			0.1149*((x["BP_mag"]-x["RP_mag"])**2) - 0.0022*((x["BP_mag"]-x["RP_mag"])**3),
			axis=1)
		#--------------------------------------------------------------------------------------

		#================== Uncertainties ================================
		#------- Apply photometric shift to compute astrometric uncertainties------
		shifted_G_mag_as = true_ph["G_mag"]    + g_mag_shift_for_uncertainty["astrometry"]
		shifted_G_mag_grvs = true_grvs["GRVS_mag"] + g_mag_shift_for_uncertainty["GRVS"]
		#---------------------------------------------------------------------------

		#------------- Spectroscopy ------------------------
		teff_unc = np.full(N,fill_value=spectroscopic_uncertainty["teff"])
		logg_unc = np.full(N,fill_value=spectroscopic_uncertainty["logg"])
		#--------------------------------------------------

		#------- Observed spectroscopy (also used as rv_template_teff) ------
		obs_sp = np.empty((N,2))
		for i,mu in enumerate(true_sp.to_numpy()):
			obs_sp[i] = rng.multivariate_normal(
					mean=mu,cov=np.diag([teff_unc[i]**2,logg_unc[i]**2]),
					tol=1e-8,method="cholesky",size=1)
		rv_template_teff = obs_sp[:,0].copy()
		grvs_mag = true_grvs["GRVS_mag"].to_numpy().copy()
		#--------------------------------------------------------------------

		#------- Ecliptic latitude ---------------------------------------------
		ICRS2ECL = CoordinateTransformation(Transformations.ICRS2ECL)
		_,ecl_lat = ICRS2ECL.transform_sky_coordinates(
						np.deg2rad(true_as["ra_true"].to_numpy()),
						np.deg2rad(true_as["dec_true"].to_numpy()))
		ecl_lat = np.rad2deg(ecl_lat)
		#------------------------------------------------------------------------
		
		#-------------------- Gaia -------------------------------------------------------------
		ra_unc,dec_unc = position_uncertainty(shifted_G_mag_as,
							release=self.release) # In micro-arcseconds

		plx_unc = parallax_uncertainty(shifted_G_mag_as,
							release=self.release) # In micro-arcseconds

		mua_unc,mud_unc = proper_motion_uncertainty(shifted_G_mag_as, 
							release=self.release) # In micro-arcseconds per year

		if self.radial_velocity["family"] == "Gaia":
			rvl_unc = radial_velocity_uncertainty(grvs=shifted_G_mag_grvs,
								teff=true_grvs["Teff"],
								logg=true_grvs["Logg"],
								release=self.release) # km per second
		elif self.radial_velocity["family"] == "Uniform":
			print("rv_uncertainty ~ Uniform(limits) [km.s-1]")
			rvl_unc = np.random.uniform(
				low=self.radial_velocity["limits"][0],
				high=self.radial_velocity["limits"][1],
				size=N)
		else:
			sys.exit("Error: The radial velocity family '{0}' is not implemented".format(
				self.radial_velocity["family"]))

		rvl_unc = np.array(rvl_unc,dtype=float)
		gaia_rv = self.radial_velocity["family"] == "Gaia"

		#------- DR4 hot stars: absent from gaia_source (Blomme+2026 Sect. 4.5) -------
		if recipes and rel == "dr4" and gaia_rv:
			hot,_ = Gaia.dr4_hot_star_flag(grvs_mag,rv_template_teff)
			injected["n_rv_hot_removed"] = int(np.sum(hot & np.isfinite(rvl_unc)))
			rvl_unc[hot] = np.nan
			print("DR4 hot-star RVs removed (gaia_source): {0}".format(injected["n_rv_hot_removed"]))
		#-------------------------------------------------------------------------------
		
		g_unc  = np.full(N,fill_value=soil_mag_uncertainty)
		bp_unc = np.full(N,fill_value=soil_mag_uncertainty)
		rp_unc = np.full(N,fill_value=soil_mag_uncertainty)

		idx_g = np.where(
			(true_ph["G_mag"] > 4.0) & 
			(true_ph["G_mag"] < 21.0))[0]

		idx_bp = np.where(
			(true_ph["BP_mag"] > 4.0) & 
			(true_ph["BP_mag"] < 21.0))[0]

		idx_rp = np.where(
			(true_ph["RP_mag"] > 4.0) & 
			(true_ph["RP_mag"] < 21.0))[0]

		g_unc[idx_g]   = np.sqrt(magnitude_uncertainty(band="g",
							maglist=true_ph["G_mag"][idx_g],
							release=self.release)**2 + # In mmag
							self.photometric_zero_point_uncertainty["G"]**2)

		bp_unc[idx_bp]  = np.sqrt(magnitude_uncertainty(band="bp",
							maglist=true_ph["BP_mag"][idx_bp],
							release=self.release)**2 + # In mmag
							self.photometric_zero_point_uncertainty["BP"]**2)

		rp_unc[idx_rp]  = np.sqrt(magnitude_uncertainty(band="rp",
							maglist=true_ph["RP_mag"][idx_rp], 
							release=self.release)**2 + # In mmag
							self.photometric_zero_point_uncertainty["RP"]**2)

		del true_grvs
		#---------------------------------------------------------------------------------------------

		#--- Correct units ----
		# Micro to mili arcsec
		ra_unc  *= 1e-3
		dec_unc *= 1e-3
		plx_unc *= 1e-3
		mua_unc *= 1e-3
		mud_unc *= 1e-3
		# mmag to mag
		g_unc   *= 1e-3
		bp_unc  *= 1e-3
		rp_unc  *= 1e-3
		#----------------------

		#------ Stack values ------------------------------
		unc_as = np.column_stack((ra_unc,dec_unc,plx_unc,
								  mua_unc,mud_unc,rvl_unc))
		unc_ph = np.column_stack((g_unc,bp_unc,rp_unc))

		unc_sp = np.column_stack((teff_unc,logg_unc))
		#---------------------------------------------------
		#==================================================================

		#================= Astrometry ======================================================
		#-------------- Missing rvel ----------------------------------------------------
		idx_nan_rvl = np.where(np.isnan(rvl_unc))[0]
		idx_obs_rvl = np.where(np.isfinite(rvl_unc))[0]

		if frac_rvs_obs is not None:
			target_n_obs_rvl = int(np.ceil(N*frac_rvs_obs))
			actual_n_obs_rvl = len(idx_obs_rvl)
			if actual_n_obs_rvl < target_n_obs_rvl:
				print("WARNING: The number of non-missing radial velocities "+
				"is smaller than the target one")
				print("Actual: {0}. Target: {1}".format(
					actual_n_obs_rvl,target_n_obs_rvl))
				print("Try increasing the minimum mass")
			else:
				idx_nan_rvl_extra = np.random.choice(idx_obs_rvl,
									size=actual_n_obs_rvl - target_n_obs_rvl,
									replace=False)

				idx_nan_rvl = np.union1d(idx_nan_rvl,idx_nan_rvl_extra)
			print("The fraction of missing radial velocities is {0:2.2f}: target {1:2.2f}".format(
			float(len(idx_nan_rvl)/N),1.0-frac_rvs_obs))

		unc_as[idx_nan_rvl,5] = 99
		#---------------------------------------------------------------------------------------

		#------ Fix units --------------------------
		# Uncertainty must be in same units as value
		unc_as[:,0] /= 3.6e6 # mas to degrees
		unc_as[:,1] /= 3.6e6 # mas to degrees
		#-------------------------------------------

		#------- Noise scale: true scatter = eta * reported uncertainty ------
		unc_draw = unc_as.copy()
		if recipes:
			eta = self.uncertainty_underestimation
			unc_draw[:,2] *= eta["parallax"]
			unc_draw[:,3] *= eta["pm"]
			unc_draw[:,4] *= eta["pm"]
			injected["uncertainty_underestimation"] = dict(eta)
		#----------------------------------------------------------------------

		if angular_correlations == "release":
			# Release default with recipes; the previous default otherwise (legacy).
			if Gaia is None:
				# Without Kalkayotl the default falls back to independent errors.
				angular_correlations = None
				print("WARNING: Kalkayotl not installed: astrometric errors drawn without angular correlations.")
			else:
				angular_correlations = rargs["corr_func"] if recipes else "Lindegren+2020"
		elif angular_correlations is not None:
			_require_gaia("angular_correlations='{0}'".format(angular_correlations))

		if angular_correlations is not None:
			print("Using {} angular correlation function".format(
				angular_correlations))
			#-------------- Allocate matrix --------------
			cov_as = np.zeros((6*N,6*N))

			#------ Angular separations ------------------
			theta = AngularSeparation(
				true_as[self.labels_true_as[:2]].to_numpy())
			#---------------------------------------------

			#-- Parallax and proper-motion angular correlations ----------
			# The common offset (sigma_Z) is drawn explicitly below, so it is
			# excluded here to record its value.
			cov_args = dict(rargs,corr_func=angular_correlations,sigma_Z=0.0)
			df_cov = pd.DataFrame({"phot_g_mean_mag":true_ph["G_mag"].to_numpy(),
								   "ecl_lat":ecl_lat})
			corr_plx,corr_ppm = Gaia.covariances(theta,df_cov,cov_args,6)
			if not (recipes and angular_correlations == "Lindegren+2026"):
				corr_ppm = Gaia.CovariancePM(theta,angular_correlations)
			#--------------------------------------------------------------

			#----- Fill parallax part ---------------
			idx = np.arange(2,6*N,step=6)
			cov_as[np.ix_(idx,idx)] = corr_plx
			#----------------------------------------

			#----- Fill pmra part ---------------
			idx = np.arange(3,6*N,step=6)
			cov_as[np.ix_(idx,idx)] = corr_ppm
			#----------------------------------------

			#----- Fill pmdec part ---------------
			idx = np.arange(4,6*N,step=6)
			cov_as[np.ix_(idx,idx)] = corr_ppm
			#---------------------------------------

			del theta,corr_plx,corr_ppm

			# Add variances to angular correlations
			cov_as += np.diag(unc_draw.flatten()**2)
		
			#------- Observed values ---------------------
			obs_as = rng.multivariate_normal(
						mean=true_as.to_numpy().flatten(),
						cov=cov_as,
						tol=1e-8,
						method='cholesky',
						size=1).reshape((N,6))
			#---------------------------------------------

		else:
			#----- Loop over stars -------------------------
			obs_as = np.empty((N,6))
			for i,mu in true_as.iterrows():
				obs_as[i] = rng.multivariate_normal(
						mean=mu,cov=np.diag(unc_draw[i]**2),
						tol=1e-8,method="cholesky",size=1)
			#-----------------------------------------------

		#=============== Gaia release systematics ==========================
		extra_cols = {"ecl_lat":ecl_lat,"grvs_mag":grvs_mag,"rv_template_teff":rv_template_teff}
		if rel == "dr4" and self.rv_mode == "gaia_source":
			# DR4 gaia_source has grvs_mag but not rv_template_teff (only in all_source_rvs)
			del extra_cols["rv_template_teff"]
		if recipes:
			g_true = true_ph["G_mag"].to_numpy()

			#------------- Parallax bias + hidden common offset -----------
			if rel == "dr3":
				bp_rp = (true_ph["BP_mag"] - true_ph["RP_mag"]).to_numpy()
				nu_eff = 1.76 - (1.61/np.pi)*np.arctan(0.531*bp_rp) # Lindegren+2021 Eq. (1)
				df_zp = pd.DataFrame({"phot_g_mean_mag":g_true,
						"nu_eff_used_in_astrometry":nu_eff,
						"pseudocolour":np.full(N,np.nan),
						"ecl_lat":ecl_lat,
						"astrometric_params_solved":np.full(N,31)})
				bias = Gaia.dr3_parallax_zero_point(df_zp)
				extra_cols["nu_eff_used_in_astrometry"] = nu_eff
				extra_cols["pseudocolour"] = np.full(N,np.nan)
				extra_cols["astrometric_params_solved"] = np.full(N,31)
			else:
				bias = np.full(N,self.dr4_parallax_bias)
				extra_cols["tentative_parallax_bias"] = bias
			common = rng.normal(0.0,rargs["sigma_Z"]) if rargs["sigma_Z"] > 0.0 else 0.0
			obs_as[:,2] += bias + common
			injected["parallax_bias_median_mas"] = float(np.median(bias))
			injected["parallax_common_offset_mas"] = float(common)
			injected["sigma_Z_mas"] = float(rargs["sigma_Z"])
			#--------------------------------------------------------------

			#------------- DR3 bright-star proper-motion spin -------------
			if rel == "dr3" and rargs["pm_correction"]:
				dpmra,dpmdec = Gaia.cgb21_pm_correction(
					true_as["ra_true"].to_numpy(),true_as["dec_true"].to_numpy(),g_true)
				obs_as[:,3] += dpmra
				obs_as[:,4] += dpmdec
				injected["n_pm_spin"] = int(np.sum((dpmra != 0) | (dpmdec != 0)))
			#--------------------------------------------------------------

			#------------- DR3 radial velocities --------------------------
			if rel == "dr3" and rargs["rv_corrections"] and gaia_rv:
				katz,use_k = Gaia.katz23_rv_correction(grvs_mag,rv_template_teff)
				blom,use_b = Gaia.blomme23_rv_correction(grvs_mag,rv_template_teff)
				obs_as[:,5] += katz + blom
				factor = Gaia.babusiaux23_rv_error_factor(grvs_mag)
				unc_as[:,5] = np.where(np.isfinite(rvl_unc),unc_as[:,5]/factor,unc_as[:,5])
				injected["n_rv_katz23"] = int(np.sum(use_k & np.isfinite(rvl_unc)))
				injected["n_rv_blomme23"] = int(np.sum(use_b & np.isfinite(rvl_unc)))
			#--------------------------------------------------------------

			injected["corr_func"] = angular_correlations
		self.injected = injected
		#===================================================================

		if impute_radial_velocity:
			#------ Radial velocity mean and std -------
			mu_rv = np.nanmedian(obs_as[idx_obs_rvl,5])
			sd_rv = 2.*np.nanstd(obs_as[idx_obs_rvl,5])
			#------------------------------------------

			#-- Replace nan rvel by median -------
			obs_as[idx_nan_rvl,5] = mu_rv
			unc_as[idx_nan_rvl,5] = sd_rv
			#--------------------------------
		else:
			#-- Replace nan rvel by nan -------
			obs_as[idx_nan_rvl,5] = np.nan
			unc_as[idx_nan_rvl,5] = np.nan
			#--------------------------------

		#------ Fix units --------------------------
		unc_as[:,0] *= 3.6e6 #degrees back to mas
		unc_as[:,1] *= 3.6e6 #degrees back to mas
		#-------------------------------------------

		#--------- Data Frames ------------------
		df_obs_as = pd.DataFrame(data=obs_as,
					columns=self.labels_obs_as)
		df_unc_as = pd.DataFrame(data=unc_as,
					columns=self.labels_unc_as)

		df_as = df_obs_as.join(df_unc_as)
		#-----------------------------------------

		#-------- Correlations ------------------
		df_cor_as = pd.DataFrame(data=np.zeros(
					(N,len(self.labels_cor_as))),
					columns=self.labels_cor_as)
		df_as = df_as.join(df_cor_as)
		#----------------------------------------

		del df_obs_as,df_unc_as,df_cor_as,obs_as,unc_as
		#===========================================================

		#======= Photometry ====================================================================
		#----- Gaia -------------------------
		obs_ph = np.empty((N,3))
		for i,mu in true_ph.iterrows():
			obs_ph[i] = rng.multivariate_normal(
					mean=mu,cov=np.diag(unc_ph[i]**2),
					tol=1e-8,method="cholesky",size=1)
		#-----------------------------------------------

		if recipes and rel == "dr4" and self.dr4_passband_shift:
			obs_ph[:,0] -= 0.0036
			obs_ph[:,1] -= 0.0060
			injected["passband_shift"] = {"G":-0.0036,"BP":-0.0060}

		#--------- Additional (including Gaia) ------------------
		obs_bands = np.empty_like(true_bands)
		unc_bands = np.full(obs_bands.shape,
			self.isochrones_args["uncertainties"])
		for i,mu in true_bands.iterrows(): 
			obs_bands[i] = rng.multivariate_normal(
					mean=mu,cov=np.diag(unc_bands[i]**2),
					tol=1e-8,method="cholesky",size=1)
		#-----------------------------------------------

		#--------- Data Frames -------------------------------
		df_obs_ph = pd.DataFrame(data=obs_ph,
					columns=self.labels_obs_ph)
		df_unc_ph = pd.DataFrame(data=unc_ph,
					columns=self.labels_unc_ph)

		df_obs_bands = pd.DataFrame(data=obs_bands,
					columns=self.labels_obs_bands)
		df_unc_bands = pd.DataFrame(data=unc_bands,
					columns=self.labels_unc_bands)
		df_ph = pd.concat(
			[df_obs_ph,df_unc_ph,df_obs_bands,df_unc_bands],
			ignore_index=False,axis=1)
		#-----------------------------------------------------

		del df_obs_ph,df_unc_ph,obs_ph,unc_ph
		del df_obs_bands,df_unc_bands,obs_bands,unc_bands
		#=========================================================================================

		#======= Spectroscopy ====================================================================
		#----- Gaia ------------------------------------
		# Drawn above (obs_sp), as it also sets rv_template_teff.
		#-----------------------------------------------

		#--------- Data Frames -------------------------------
		df_obs_sp = pd.DataFrame(data=obs_sp,
					columns=["teff","logg"])
		df_unc_sp = pd.DataFrame(data=unc_sp,
					columns=["teff_error","logg_error"])
		df_sp = pd.concat(
			[df_obs_sp,df_unc_sp],
			ignore_index=False,axis=1)
		#-----------------------------------------------------

		del df_obs_sp,df_unc_sp
		#=========================================================================================

		#------- Join --------------------------
		df_obs = df_as.join(df_ph).join(df_sp)
		del df_as,df_ph,df_sp
		#----------------------------------------

		#--------------- Additional columns -------------
		for key,value in self.additional_columns.items():
			df_obs[key] = value
		for key,value in extra_cols.items():
			df_obs[key] = value
		#------------------------------------------------

		#------- Set index ------------------
		df_obs.set_index(index,inplace=True)
		#--------------------------------------

		return df_obs

	def read_mcluster(self,file):
		''' Reads mcluster code input files '''
		mc = pd.read_csv(file,sep="\t",header=None,skiprows=1,
				names=sum([["Mass"],self.labels_phase_space],[]))
		masses = mc["Mass"].to_numpy()
		X = mc[self.labels_phase_space].to_numpy()

		return masses,X

	#================= Generate cluster ==========================
	def generate_cluster(self,file,n_stars=100,
						angular_correlations="release",
						index_label="source_id",
						soil_mag_uncertainty=4.0,
						impute_radial_velocity=False,
						g_mag_shift_for_uncertainty=None,
						fraction_radial_velocities_observed=None,
						spectroscopic_uncertainty={"teff":100.,"logg":0.1},
						max_mahalanobis_distance=np.inf,
						max_n=2):

		if hasattr(self,"mcluster_args"):
			#--------------- Generate McLuster file ------------
			path = self.mcluster_args["path"]
			base_cmd = "{0}mcluster -f0 -s {1} -N {2} "
			base_cmd = base_cmd.format(path,self.seed,n_stars)

			if self.mcluster_args["family"] == "EFF":
				rc = self.mcluster_args["core_radius"]
				rt = self.mcluster_args["truncation_radius"]
				g  = self.mcluster_args["gamma"]
				name = "EFF_n{0}_r{1}_g{2}_c{3}"
				args = "-P 3 -u 1 -r {0} -g {1} -c {2} -o {3}"
				name = name.format(n_stars,rc,g,rt)
				args = args.format(rc,g,rt,name)
				cmd  = base_cmd + args

			elif self.mcluster_args["family"] == "King":
				rc = self.mcluster_args["core_radius"]
				rt = self.mcluster_args["tidal_radius"]
				w  = self.mcluster_args["W0"]
				name = "King_n{0}_r{1}_w{3}"
				args = "-P 1 -u 1 -r {0} -W {1} -c {2} -o {3}"
				name = name.format(n_stars,rc,w)
				args = args.format(rc,w,name)
				cmd  = base_cmd + args
			
			mcluster_file = "{0}/{1}.txt".format(os.getcwd(),name)
			print("Running McLuster command:")
			print(cmd)
			call(cmd, shell=True)
			#---------------------------------------------------

			#--------------- Read mcluster file ----------------
			print("Reading McLuster phase-space values ...")
			_,X = self.read_mcluster(file=mcluster_file)
			#--------------------------------------------------

			#-------- Shift positions and velocities ------------------
			X += np.array(mcluster_args["position+velocity"])
			#----------------------------------------------------------
			
		elif hasattr(self,"phasespace_args"):

			#---------- Phase space coordinates --------------
			print("Generating phase-space values ...")
			X = self._generate_phase_space(n_stars=n_stars,
				max_mahalanobis_distance=max_mahalanobis_distance,
				max_n=max_n)
			#------------------------------------------------

		#---------- Phase-space ------------------------------------
		df_ps = pd.DataFrame(data=X,columns=self.labels_phase_space)

		#--------- True astrometry -----------------------
		print("Generating true astrometry ...")
		df_as,distance = self._generate_true_astrometry(X)
		#--------------------------------------------------

		#--------- True photometry -------------------------------
		print("Generating true photometry ...")
		df_ph = self._generate_true_photometry(distance)
		#---------------------------------------------------------

		#---- Join true values ----------------
		df_true = df_as.join(df_ph,how="inner")
		#--------------------------------------

		#------------- Observed values ----------------------------
		print("Generating observed values ...")
		df_obs = self._generate_observed_values(df_true,
		angular_correlations=angular_correlations,
		soil_mag_uncertainty=soil_mag_uncertainty,
		impute_radial_velocity=impute_radial_velocity,
		g_mag_shift_for_uncertainty=g_mag_shift_for_uncertainty,
		fraction_radial_velocities_observed=fraction_radial_velocities_observed,
		spectroscopic_uncertainty=spectroscopic_uncertainty)
		#----------------------------------------------------------

		#-------- Join data frames -----------------------------
		df = df_obs.join(df_true).join(df_ps)

		#-------- Reset index -----------------------
		df.reset_index(drop=True,inplace=True)

		self.df = df.copy()

		#----------- Rename columns ---------------
		df.rename(columns=self.mapper,inplace=True)

		#----------- Save data frame ----------------------------
		if ".csv" in file:
			df.to_csv(path_or_buf=file,index_label=index_label)
		elif ".h5" in file:
			df.to_hdf(path_or_buf=file,key="amasijo")
		else:
			sys.exit("Unrecognized file type")

		#----------- Record injected systematics ------------------
		if self.release_recipes:
			self.injected["release_args"] = self.release_args
			self.injected["seed"] = self.seed
			file_json = os.path.splitext(file)[0] + "_systematics.json"
			with open(file_json,"w") as f:
				json.dump(self.injected,f,indent=2,default=str)
		#----------------------------------------------------------


	#=========================Plot =====================================================
	def plot_cluster(self,file_plot,figsize=(10,10),n_bins=50,
			cases={
					"true":    {"color":'#377eb8', "ms":5,  "label":"True values"},
					"observed":{"color":'#ff7f00',"ms":10, "label":"Observed values"}
				}
				):
		print("Plotting ...")
		pdf = PdfPages(filename=file_plot)

		#----------------- X Y Z -----------------------------
		coords = {
		2:[self.labels_phase_space[0],self.labels_phase_space[2]], 
		3:[self.labels_phase_space[2],self.labels_phase_space[1]], 
		4:[self.labels_phase_space[0],self.labels_phase_space[1]]
		}

		fig = plt.figure(figsize=figsize)
		count = 2

		for i in range(2):
			for j in range(2):
				if (i + j) != 0 :
					ax = fig.add_subplot(2, 2, count)
					x = coords[count][0]
					y = coords[count][1]

					ax.scatter(self.df[x],self.df[y],
								s=cases["true"]["ms"],
								color=cases["true"]["color"],
								label=cases["true"]["label"])
					ax.set_xlabel(x + " [pc]")
					ax.set_ylabel(y + " [pc]")
					ax.locator_params(nbins=4)
					count += 1


		ax = fig.add_subplot(2, 2, 1, projection='3d')
		ax.scatter(
			self.df[self.labels_phase_space[0]], 
			self.df[self.labels_phase_space[1]], 
			self.df[self.labels_phase_space[2]], 
			s=cases["true"]["ms"], 
			color=cases["true"]["color"],
			label=cases["true"]["label"])
		ax.set_xlabel("{0} [pc]".format(self.labels_phase_space[0]))
		ax.set_ylabel("{0} [pc]".format(self.labels_phase_space[1]))
		ax.set_zlabel("{0} [pc]".format(self.labels_phase_space[2]))
		# View point
		ax.view_init(25,-135)
		# Avoids crowded ticks 
		ax.locator_params(nbins=4)

		fig.tight_layout()
		pdf.savefig(bbox_inches='tight')
		plt.close()
		#-----------------------------------------------------

		#----------------- U V W -----------------------------
		coords = {
		2:[self.labels_phase_space[3],self.labels_phase_space[5]], 
		3:[self.labels_phase_space[5],self.labels_phase_space[4]], 
		4:[self.labels_phase_space[3],self.labels_phase_space[4]]
		}

		fig = plt.figure(figsize=figsize)
		count = 2

		for i in range(2):
			for j in range(2):
				if (i + j) != 0 :
					ax = fig.add_subplot(2, 2, count)
					x = coords[count][0]
					y = coords[count][1]

					ax.scatter(self.df[x],self.df[y],
								s=cases["true"]["ms"],
								color=cases["true"]["color"],
								label=cases["true"]["label"])
					ax.set_xlabel(x + " [km/s]")
					ax.set_ylabel(y + " [km/s]")
					ax.locator_params(nbins=4)
					count += 1


		ax = fig.add_subplot(2, 2, 1, projection='3d')
		ax.scatter(
				self.df[self.labels_phase_space[3]],
				self.df[self.labels_phase_space[4]],
				self.df[self.labels_phase_space[5]], 
				s=cases["true"]["ms"], 
				color=cases["true"]["color"],
				label=cases["true"]["label"])
		ax.set_xlabel("{0} [km/s]".format(self.labels_phase_space[3]))
		ax.set_ylabel("{0} [km/s]".format(self.labels_phase_space[4]))
		ax.set_zlabel("{0} [km/s]".format(self.labels_phase_space[5]))
		# View point
		ax.view_init(25,-135)
		# Avoids crowded ticks 
		ax.locator_params(nbins=4)

		fig.tight_layout()
		pdf.savefig(bbox_inches='tight')
		plt.close()
		#-----------------------------------------------------

		#---------- Sky coordinates -----------------------
		plt.figure(figsize=figsize)
		plt.scatter(self.df["ra"],self.df["dec"],
						s=cases["observed"]["ms"], 
						color=cases["observed"]["color"],
						label=cases["observed"]["label"])
		plt.scatter(self.df["ra_true"],self.df["dec_true"],
						s=cases["true"]["ms"], 
						color=cases["true"]["color"],
						label=cases["true"]["label"])
		plt.ylabel("ra [deg]")
		plt.xlabel("dec [deg]")
		plt.legend(loc="best")
		pdf.savefig(bbox_inches='tight')
		plt.close()
		#--------------------------------------------------

		#---------- Proper motions -----------------------
		plt.figure(figsize=figsize)
		plt.scatter(self.df["pmra"],self.df["pmdec"],
						s=cases["observed"]["ms"], 
						color=cases["observed"]["color"],
						label=cases["observed"]["label"])
		plt.scatter(self.df["pmra_true"],self.df["pmdec_true"],
						s=cases["true"]["ms"], 
						color=cases["true"]["color"],
						label=cases["true"]["label"])
		plt.ylabel("pmra [mas/yr]")
		plt.xlabel("pmdec [mas/yr]")
		plt.legend(loc="best")
		pdf.savefig(bbox_inches='tight')
		plt.close()
		#--------------------------------------------------

		#---------- Proper motions -----------------------
		plt.figure(figsize=figsize)
		plt.scatter(self.df["parallax"],self.df["pmdec"],
						s=cases["observed"]["ms"], 
						color=cases["observed"]["color"],
						label=cases["observed"]["label"])
		plt.scatter(self.df["parallax_true"],self.df["pmdec_true"],
						s=cases["true"]["ms"], 
						color=cases["true"]["color"],
						label=cases["true"]["label"])
		plt.xlabel("parallax [mas]")
		plt.ylabel("pmdec [mas/yr]")
		plt.legend(loc="best")
		pdf.savefig(bbox_inches='tight')
		plt.close()
		#--------------------------------------------------

		#------------ Parallax ----------------------------
		plt.figure(figsize=figsize)
		plt.hist(self.df["parallax"],density=False,
					bins=n_bins,histtype="step",
					color=cases["observed"]["color"],
					label=cases["observed"]["label"])
		plt.hist(self.df["parallax_true"],density=False,
					bins=n_bins,histtype="step",
					color=cases["true"]["color"],
					label=cases["true"]["label"])
		plt.ylabel("Density")
		plt.xlabel("parallax [mas]")
		plt.legend(loc="best")
		pdf.savefig(bbox_inches='tight')
		plt.close()
		#--------------------------------------------------

		#------------ Radial velocity ----------------------------
		plt.figure(figsize=figsize)
		plt.hist(self.df["radial_velocity"],density=False,
					bins=n_bins,histtype="step",
					color=cases["observed"]["color"],
					label=cases["observed"]["label"])
		plt.hist(self.df["radial_velocity_true"],density=False,
					bins=n_bins,histtype="step",
					color=cases["true"]["color"],
					label=cases["true"]["label"])
		plt.ylabel("Density")
		plt.xlabel("radial_velocity [km/s]")
		plt.legend(loc="best")
		pdf.savefig(bbox_inches='tight')
		plt.close()
		#--------------------------------------------------

		#------------- Mass -------------
		plt.figure(figsize=figsize)
		plt.hist(self.df["mass"],bins=50)
		plt.xlabel("Mass [$M_{\\odot}$]")
		pdf.savefig(bbox_inches='tight')
		plt.close()
		#-----------------------------------------------------

		#----------- CMDs -----------------------------------
		plt.figure(figsize=figsize)
		plt.scatter(self.df["phot_bp_mean_mag"]-self.df["phot_rp_mean_mag"],
					self.df["phot_g_mean_mag"],
					s=cases["observed"]["ms"],
					color=cases["observed"]["color"],
					label=cases["observed"]["label"])
		plt.scatter(self.df["BP_mag"]-self.df["RP_mag"],
					self.df["G_mag"],
					s=cases["true"]["ms"],
					color=cases["true"]["color"],
					label=cases["true"]["label"])
		plt.ylabel("G [mag]")
		plt.xlabel("BP - RP [mag]")
		plt.gca().invert_yaxis()
		plt.legend(loc="best")
		pdf.savefig(bbox_inches='tight')
		plt.close()

		plt.figure(figsize=figsize)
		plt.scatter(self.df["phot_g_mean_mag"]-self.df["phot_rp_mean_mag"],
					self.df["phot_g_mean_mag"],
					s=cases["observed"]["ms"],
					color=cases["observed"]["color"],
					label=cases["observed"]["label"])
		plt.scatter(self.df["G_mag"]-self.df["RP_mag"],
					self.df["G_mag"],
					s=cases["true"]["ms"],
					color=cases["true"]["color"],
					label=cases["true"]["label"])
		plt.ylabel("G [mag]")
		plt.xlabel("G - RP [mag]")
		plt.gca().invert_yaxis()
		plt.legend(loc="best")
		pdf.savefig(bbox_inches='tight')
		plt.close()
		#-------------------------------------------------

		#---------- Uncertainties --------------------------------
		features = sum([self.labels_unc_as,self.labels_unc_ph],[])
		features.remove("dec_error")
		labels_features = [" [mas]"," [mas]",
							" [mas/yr]"," [mas/yr]",
							" [km/s]"," [mag]",
							" [mag]"," [mag]"]
		labels = [f+u for f,u in zip(features,labels_features)]

		fig, axs = plt.subplots(nrows=4, ncols=2,figsize=figsize,
					gridspec_kw={"hspace":0.3})
		for ax,feature,label in zip(axs.flatten(),features,labels):
			ax.hist(self.df[feature],density=True,
					bins=n_bins,log=True,histtype="step",
					color=cases["observed"]["color"])
			ax.set_ylabel("Density",labelpad=0)
			ax.set_xlabel(label,labelpad=0)
		pdf.savefig(bbox_inches='tight')
		plt.close()
		#----------------------------------------------------------

		pdf.close()
	#------------------------------------------------------------------------------

if __name__ == "__main__":

	seed      = 0
	n_stars   = 58
	distance  = 136.0
	model     = "PARSEC"
	dir_main  = "/home/jolivares/Repos/Amasijo/Validation/Test/"
	base_name = "{0}_n{1}_d{2}_s{3}".format(model,n_stars,int(distance),seed)
	file_plot = dir_main + base_name + ".pdf"
	file_data = dir_main + base_name + ".csv"
	
	phasespace_args = {
		"coordinates":["X_gal","Y_gal","Z_gal","U_gal","V_gal","W_gal"],
		"position":{"family":"Gaussian",
					"location":np.array([distance,0.0,0.0]),
					"covariance":np.diag([9.,9.,9.])},
		"velocity":{"family":"Gaussian",
					"location":np.array([10.0,10.0,10.0]),
					"covariance":np.diag([1.,1.,1.]),
					"kappa":np.ones(3),
					"omega":np.array([[-1,-1,-1],[1,1,1]])
					}}
	binary_args = {
				"enabled": False,
				"q_distribution": "uniform",
				"q_limits": (0.1, 1.0),
				}

	isochrones_args = {
	"model":model,
	"age": 120.0,# [Myr]
	"Av_limits":[0.0,0.0],
	"mass_limits":[0.1,1.95],
	"MIST_args":{
		"metallicity":0.012,
		},
	"PARSEC_args":{
		"files":[
		"/home/jolivares/Models/PARSEC/20-220Myr/Gaia_EDR3+2MASS_0.1myr_no-turn.csv"
		],
		"max_label":1,
		"bands_wavelengths":[6217.6,5109.7,7769.0,12350.,16620.,21590.], # Same order as bands
		"Rv":3.1
		},
	"bands":["G","BP","RP","J","H","Ks"],
	"uncertainties":[0.001,0.02,0.004,0.025,0.030,0.025]
	# "bands":["V","I","G","BP","RP"],
	# "uncertainties":[0.02,0.02,0.001,0.02,0.005]
	}

	mcluster_args = {
		"path":"/home/jolivares/Repos/mcluster/",
		"family":"EFF","gamma":5.0,"core_radius":1.0,
		"position+velocity":[0.0,100.0,0.0,0.0,0.0,0.0],
		"truncation_radius":20.0}

	# kalkayotl_file = dir_main + "Cluster_statistics.csv"

	ama = Amasijo(
				phasespace_args=phasespace_args,
				# mcluster_args=mcluster_args,
				# kalkayotl_args={"file":kalkayotl_file},
				isochrones_args=isochrones_args,
				binary_args= binary_args,
				reference_system="Galactic",
				seed=seed)
	ama.generate_cluster(file_data,n_stars=n_stars,angular_correlations=None)
	ama.plot_cluster(file_plot=file_plot)











