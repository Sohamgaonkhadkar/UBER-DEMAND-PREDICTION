"""Fit publication-gated seasonal, top-down and Poisson residual models."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import BOROUGHS, FEATURES, Panel, ny_stamp
from geography import Grouping

DISTANCES = {"1d":pd.DateOffset(days=1), "1w":pd.DateOffset(weeks=1), "1m":pd.DateOffset(months=1),
             "3m":pd.DateOffset(months=3), "6m":pd.DateOffset(months=6)}
NAMES = ("prior_year","seasonal_blend","adaptive","top_down","shrunk","poisson_residual")
BOOST = {"objective":"count:poisson","tree_method":"hist","max_depth":4,"learning_rate":.075,
         "n_estimators":80,"max_bin":96,"n_jobs":4,"random_state":719,"min_child_weight":24,
         "reg_lambda":15,"max_delta_step":.5}

def aggregate_study(study, description):
    by_id = {loc:group for group in description["regions"] for loc in group["zones"]}
    g = Grouping([by_id[z]["region"] for z in study.zones])
    # Preserve the original availability contract and replace only the spatial crosswalk.
    from copy import copy
    aggregate = copy(study)
    aggregate.zones = g.keys
    aggregate.n_zones = len(g.keys)
    aggregate.lookup = pd.DataFrame([
        {"LocationID":rec["region"], "Borough":rec["borough"],"Zone":f"Modern region {rec['region']}"}
        for rec in description["regions"]]).set_index("LocationID").loc[g.keys]
    aggregate.panels = {month:Panel(g.sum(panel.counts),panel.valid,g.sum(panel.weekly_sum),panel.weekly_n)
                        for month,panel in study.panels.items()}
    return aggregate,g


def issue_months(targets, distance):
    starts = targets.floor("12h")
    issued = starts - DISTANCES[distance]
    return issued.to_period("M")


def components(study, dates, cutoff):
    refs,x = study.features(dates, cutoff)
    return refs, x, np.stack([
        refs["recent_3m_profile"], refs["prior_year_profile"], np.expm1(x[:,:,1]), np.expm1(x[:,:,5])
    ], axis=-1)


def weights(features, labels):
    x = features.reshape(-1,4)
    y = labels.reshape(-1)
    if len(y) > 18000:
        rng = np.random.default_rng(811)
        rows = rng.choice(len(y),18000,replace=False)
        x,y = x[rows],y[rows]
    x = x.astype(float)
    normalizer = max(y.mean(),.3)
    # Smooth approximation to MAE, with gentle shrinkage toward equal weighting.
    def objective(w):
        e = (x @ w-y)/normalizer
        smooth = np.sqrt(np.square(e)+.0025)
        return (smooth.mean()+.008*np.square(w-.25).sum(),
                (e/smooth) @ x/(len(y)*normalizer)+.016*(w-.25))
    fit = minimize(objective,np.full(4,.25),jac=True,method="SLSQP",bounds=[(0,1)]*4,
                   constraints={"type":"eq","fun":lambda w:w.sum()-1},options={"maxiter":32,"ftol":1e-6})
    if not fit.success:
        raise ValueError(f"Seasonal weight fitting failed: {fit.message}")
    return (fit.x/fit.x.sum()).astype(np.float32)


def share(rates, boroughs):
    totals = boroughs.expand(boroughs.sum(rates))
    group_size = boroughs.expand(boroughs.sum(np.ones((1,rates.shape[1]))))
    return np.divide(rates,totals,out=np.broadcast_to(1/group_size,rates.shape).copy(),where=totals>0)


def allocate(borough_total, likelihood, boroughs):
    return boroughs.expand(borough_total)*share(likelihood,boroughs)


def bucket(values):
    return np.digitize(values,[1,5])


def spread_scale(pred):
    # Overdispersed count scale. Calibration estimates the multiplier on separate labels.
    return np.sqrt(.25 + pred + .18*np.square(pred))


@dataclass
class Fit:
    zone: dict
    borough: dict
    city: dict
    model: XGBRegressor
    fit_months: list
    calibration_months: list
    intervals: dict


class Experiment:
    def __init__(self, study):
        self.study = study
        self.boroughs = Grouping(study.lookup.Borough.to_numpy())
        self.first = pd.Period("2025-02",freq="M")
        self.fits = {}

    @lru_cache(maxsize=200)
    def sample(self, month, distance):
        panel = self.study.panels[month]
        dates = pd.date_range(month.start_time,periods=len(panel.valid),freq="15min")
        rng = np.random.default_rng(784 + month.ordinal)
        # Stratify six wall-clock times per day across six 4-hour bins.
        all_rows = np.arange(len(dates)).reshape(-1,16)
        sample = all_rows[:,0] + rng.integers(0,16,len(all_rows))
        good = sample[panel.valid[sample]]
        dates = dates[good]
        count = panel.counts[good].astype(np.float32)
        issues = issue_months(dates,distance)
        refs, x_parts, c_parts, y_parts = [],[],[],[]
        for p in issues.unique():
            take = issues == p
            base, x, seasonal = components(self.study, dates[take], ny_stamp(p.start_time))
            refs.append(base["seasonal_blend"])
            x_parts.append(x)
            c_parts.append(seasonal)
            y_parts.append(count[take])
        return tuple(np.concatenate(parts) for parts in [refs,x_parts,c_parts,y_parts])

    def fit(self, cutoff):
        if cutoff in self.fits:
            return self.fits[cutoff]
        available = [m for m in self.study.eligible(cutoff) if m >= self.first]
        if len(available) < 4:
            raise ValueError("Fitting requires at least four published target months")
        training, calibration = available[:-2], available[-2:]
        zone, borough, city = {},{},{}
        xs,ys,offsets = [],[],[]
        for number,distance in enumerate(DISTANCES):
            previous = [self.sample(p,distance) for p in training]
            baseline,x,seasonal,y = (np.concatenate(parts) for parts in zip(*previous))
            zone[distance] = np.stack([
                weights(seasonal[:,self.boroughs.membership==j],y[:,self.boroughs.membership==j])
                for j in range(len(self.boroughs.keys))])
            coarse_x,coarse_y = self.boroughs.sum(seasonal),self.boroughs.sum(y)
            borough[distance] = np.stack([weights(coarse_x[:,j],coarse_y[:,j])
                                         for j in range(coarse_y.shape[1])])
            city[distance] = weights(coarse_x.sum(axis=1),coarse_y.sum(axis=1))
            # One in two training timestamps. The offsets are the as-of seasonal blend.
            count = len(y[::2])
            lead = np.full((count*y.shape[1],1),number,np.float32)
            xs.append(np.concatenate([x[::2].reshape(-1,len(FEATURES)),lead],axis=1))
            ys.append(y[::2].reshape(-1))
            offsets.append(np.log(np.maximum(.025,baseline[::2].reshape(-1))))
        model = XGBRegressor(**BOOST)
        model.fit(np.concatenate(xs),np.concatenate(ys),base_margin=np.concatenate(offsets))
        fit = Fit(zone,borough,city,model,list(map(str,training)),list(map(str,calibration)),{})
        for distance in DISTANCES:
            reference,x,seasonal,y = (np.concatenate(parts) for parts in zip(
                *(self.sample(p,distance) for p in calibration)))
            base = {"seasonal_blend":reference,"prior_year_profile":seasonal[:,:,1]}
            predicted = self.predict(fit,distance,base,x,seasonal)
            fit.intervals[distance] = {
                key:self.calibrate(y,p) for key,p in predicted.items()
            }
        self.fits[cutoff] = fit
        return fit

    def predict(self,fit,distance,refs,x,seasonal):
        baseline = refs["seasonal_blend"]
        w = fit.zone[distance][self.boroughs.membership]
        adaptive = (seasonal*w[None]).sum(axis=-1)
        borough_base = (self.boroughs.sum(seasonal)*fit.borough[distance][None]).sum(axis=-1)
        city = (seasonal.sum(axis=1)*fit.city[distance]).sum(axis=-1)
        b_total = borough_base.sum(axis=1,keepdims=True)
        coherent = np.divide(borough_base,b_total,out=np.zeros_like(borough_base),where=b_total>0)
        coherent *= city[:,None]
        # Use released time-dependent shares, shrunk to the borough's long-term zone share.
        vol = np.expm1(x[:,:,7])
        static = share(vol,self.boroughs)
        share_prior = static * self.boroughs.expand(self.boroughs.sum(seasonal[:,:,0]))
        recent_support = 12 * vol
        trust = recent_support/(recent_support+18)
        allocation = seasonal[:,:,0] * trust + share_prior*(1-trust)
        hierarchical = allocate(coherent, allocation, self.boroughs)
        local_prior = self.boroughs.expand(borough_base) * static
        shrunk = trust*adaptive + (1-trust)*local_prior
        ordinal = list(DISTANCES).index(distance)
        augmented = np.concatenate([x.reshape(-1,len(FEATURES)),
                                    np.full((baseline.size,1),ordinal,np.float32)],axis=1)
        residual = fit.model.predict(augmented,base_margin=np.log(np.maximum(.025,baseline).ravel())).reshape(baseline.shape)
        return dict(prior_year=refs["prior_year_profile"],seasonal_blend=baseline,adaptive=adaptive,
                    top_down=hierarchical,shrunk=shrunk,poisson_residual=residual)

    def guarded(self, predictions, routing):
        local = np.empty_like(predictions["prior_year"])
        for borough, model in routing.items():
            columns = self.study.lookup.Borough.eq(borough).to_numpy()
            local[:, columns] = predictions[model][:, columns]
        return local

    def calibrate_guarded(self, fit, distance, routing):
        if "guarded" not in fit.intervals[distance]:
            months = [pd.Period(month, freq="M") for month in fit.calibration_months]
            reference,x,seasonal,y = (np.concatenate(parts) for parts in zip(
                *(self.sample(month,distance) for month in months)))
            base = {"seasonal_blend":reference,"prior_year_profile":seasonal[:,:,1]}
            models = self.predict(fit,distance,base,x,seasonal)
            fit.intervals[distance]["guarded"] = self.calibrate(y,self.guarded(models,routing))

    def views(self, values):
        borough = self.boroughs.sum(values)
        return {"local":values,"borough":borough,"city":borough.sum(axis=1,keepdims=True)}

    def calibrate(self,y,p):
        quantiles = {}
        for (key,actual),pred in zip(self.views(y).items(),self.views(p).values()):
            score = abs(actual-pred)/spread_scale(pred)
            b = bucket(pred)
            if key == "local":
                groups = [np.flatnonzero(self.boroughs.membership==j)
                          for j in range(len(self.boroughs.keys))]
            else:
                groups = [np.array([j]) for j in range(pred.shape[1])]
            result = []
            for options in groups:
                g_score, g_bucket = score[:,options], b[:,options]
                row = []
                for k in range(3):
                    valid = g_score[g_bucket==k]
                    if len(valid) < 70:
                        valid = g_score.ravel()
                    # Split conformal order statistic, under exchangeability.
                    row.append([float(np.sort(valid)[min(len(valid)-1,int(np.ceil((len(valid)+1)*level))-1)])
                                for level in [.8,.9]])
                result.append(row)
            quantiles[key] = np.asarray(result)
        return quantiles

    def coverage(self, key, actual, predictions, calibrated):
        b = bucket(predictions)
        pos = self.boroughs.membership if key == "local" else np.arange(predictions.shape[1])
        q = calibrated[pos[None,:],b]
        d = q*spread_scale(predictions)[:,:,None]
        lo = np.maximum(0,predictions[:,:,None]-d)
        hi = predictions[:,:,None]+d
        observed = actual[:,:,None]
        return (lo<=observed)&(observed<=hi),hi-lo
