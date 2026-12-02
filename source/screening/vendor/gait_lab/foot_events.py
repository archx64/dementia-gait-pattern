"""
Phase 3 -- Maximum-likelihood foot-off / heel-strike detection.

This replaces threshold/peak heuristics (e.g. Zeni's coordinate method) with a
probabilistic model, as suggested for accurate foot-off estimation. It is the
step where ground-plane calibration (Phase 1) pays off: because foot height is
measured against the *true* floor, "foot on the ground" is a real physical
observation, not an artefact of a guessed floor.

Model
-----
Per foot, a 2-state HMM over gait phase:  {stance, swing}.
Observations per frame: foot clearance above the floor h_t and foot speed s_t.
  stance emission : N(h; 0, sigma_h^2 + var_meas_t) * N(s; 0, sigma_s^2)
  swing  emission : broad uniform "background" density
The measurement variance var_meas_t (from stereo triangulation, Phase 2) is
*added* to the stance clearance variance: as a joint becomes uncertain (far
from the cameras) its stance Gaussian flattens toward the background, so the
frame becomes uninformative and the gait-timing transition prior takes over --
this is how uncertainty-aware triangulation and the ML detector connect, and
why far/skewed joints no longer force spurious events.

Transition priors encode expected stance/swing durations, which regularises
against the over-segmentation that inflated cadence / stride-time variability
earlier in this project.

Viterbi gives the MAP phase sequence; each stance->swing transition is a
toe-off and each swing->stance a heel-strike. A weighted hinge changepoint fit
then refines each event to sub-frame time (needed to compare against VICON).
"""

import numpy as np

LOG2PI = np.log(2.0 * np.pi)


def _log_gauss(x, var):
    return -0.5 * (LOG2PI + np.log(var) + (x * x) / var)


class FootOffDetector:
    def __init__(
        self,
        fps=25.0,
        stance_clearance_std=0.02,   # m, foot height jitter while on floor
        stance_speed_std=0.10,       # m/s, residual speed while on floor
        swing_clearance_range=0.6,   # m, background support for clearance
        swing_speed_range=5.0,       # m/s, background support for speed
        stance_dur_s=0.45,           # expected stance duration (timing prior)
        swing_dur_s=0.40,            # expected swing duration
    ):
        self.fps = float(fps)
        self.sh2 = float(stance_clearance_std) ** 2
        self.ss2 = float(stance_speed_std) ** 2
        self.bg_clear = -np.log(float(swing_clearance_range))
        self.bg_speed = -np.log(float(swing_speed_range))

        # geometric duration priors -> self-transition probabilities
        p_stay_stance = 1.0 - 1.0 / max(2.0, stance_dur_s * self.fps)
        p_stay_swing = 1.0 - 1.0 / max(2.0, swing_dur_s * self.fps)
        self.log_T = np.log(np.array([
            [p_stay_stance, 1 - p_stay_stance],     # from stance
            [1 - p_stay_swing, p_stay_swing],        # from swing
        ]))

    # -------- emissions --------

    def _emissions(self, clearance, speed, clearance_var):
        """Return (T,2) log-likelihoods [stance, swing]."""
        T = len(clearance)
        E = np.zeros((T, 2))
        for k in range(T):
            var_h = self.sh2 + (clearance_var[k] if clearance_var is not None else 0.0)
            log_stance = _log_gauss(clearance[k], var_h) + _log_gauss(speed[k], self.ss2)
            log_swing = self.bg_clear + self.bg_speed
            E[k] = [log_stance, log_swing]
        return E

    # -------- Viterbi --------

    def _viterbi(self, E):
        T = len(E)
        dp = np.full((T, 2), -np.inf)
        bp = np.zeros((T, 2), dtype=int)
        dp[0] = np.log([0.5, 0.5]) + E[0]
        for k in range(1, T):
            for s in range(2):
                trans = dp[k - 1] + self.log_T[:, s]
                bp[k, s] = int(np.argmax(trans))
                dp[k, s] = trans[bp[k, s]] + E[k, s]
        path = np.zeros(T, dtype=int)
        path[-1] = int(np.argmax(dp[-1]))
        for k in range(T - 2, -1, -1):
            path[k] = bp[k + 1, path[k + 1]]
        return path

    # -------- public API --------

    def detect(self, clearance, speed, clearance_var=None):
        """
        clearance : (T,) foot height above floor (m), world frame.
        speed     : (T,) foot speed (m/s).
        clearance_var : optional (T,) measurement variance of the height.
        Returns dict: state (T,), contact (T bool), toe_off (frames, sub-frame),
        heel_strike (frames, sub-frame), and *_time (seconds).
        """
        clearance = np.asarray(clearance, dtype=float)
        speed = np.asarray(speed, dtype=float)
        if clearance_var is not None:
            clearance_var = np.asarray(clearance_var, dtype=float)

        E = self._emissions(clearance, speed, clearance_var)
        state = self._viterbi(E)                 # 0=stance, 1=swing
        contact = state == 0

        toe_off, heel_strike = [], []
        for k in range(1, len(state)):
            if state[k - 1] == 0 and state[k] == 1:          # stance -> swing
                toe_off.append(self._refine(clearance, clearance_var, k, rising=True))
            elif state[k - 1] == 1 and state[k] == 0:        # swing -> stance
                heel_strike.append(self._refine(clearance, clearance_var, k, rising=False))

        toe_off = np.array(toe_off)
        heel_strike = np.array(heel_strike)
        return {
            "state": state,
            "contact": contact,
            "toe_off": toe_off,
            "heel_strike": heel_strike,
            "toe_off_time": toe_off / self.fps,
            "heel_strike_time": heel_strike / self.fps,
        }

    # -------- sub-frame refinement --------

    def _refine(self, clearance, clearance_var, k, rising, half=4):
        """
        Weighted hinge changepoint around frame k: the foot clearance is ~0 on
        the floor side and rises linearly on the air side. Fit the continuous
        crossing time tau (sub-frame) by minimising weighted residual over a
        sub-frame grid. `rising` True for toe-off (0 then up), False for
        heel-strike (down then 0).
        """
        a = max(0, k - half)
        b = min(len(clearance), k + half + 1)
        idx = np.arange(a, b)
        h = clearance[idx]
        if clearance_var is not None:
            w = 1.0 / (clearance_var[idx] + 1e-6)
        else:
            w = np.ones_like(h)

        best_tau, best_cost = float(k), np.inf
        for tau in np.arange(a, b - 1 + 1e-9, 0.1):
            if rising:
                model = np.clip(idx - tau, 0, None)          # 0 before, rising after
            else:
                model = np.clip(tau - idx, 0, None)          # rising before, 0 after
            # least-squares slope for this tau
            denom = np.sum(w * model * model)
            slope = np.sum(w * model * h) / denom if denom > 1e-9 else 0.0
            resid = h - slope * model
            cost = float(np.sum(w * resid * resid))
            if cost < best_cost:
                best_cost, best_tau = cost, float(tau)
        return best_tau


def foot_kinematics(foot_xyz, fps, floor_z=0.0, up_axis=2):
    """
    Convenience: from a world-frame foot trajectory (T,3), compute
    (clearance, speed) for the detector. `up_axis` is the vertical index
    (2 for Z-up world frame). Clearance is height above `floor_z`.
    """
    P = np.asarray(foot_xyz, dtype=float)
    clearance = P[:, up_axis] - floor_z
    vel = np.gradient(P, axis=0) * fps
    speed = np.linalg.norm(vel, axis=1)
    return clearance, speed
