#!/usr/bin/env python3
"""Mathematical prototype only: no fitting, self-play or policy evaluation."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def conditional_dp_log_prior(x):
    # Three existing V4 global moment forecasts. Approximate each by a normal
    # and average their bin probabilities; this is a prior, not exact game odds.
    moments = x[:, 1334:1340].reshape(-1, 3, 2)
    mean = torch.atanh(moments[:, :, 0].clamp(-.999999, .999999)) * 60000
    sd = (torch.atanh(moments[:, :, 1].clamp(0, .999999)) * 60000).clamp_min(250)
    edges = x.new_tensor([-48000, -24000, -12000, -6000, -3000, -1500, -500,
                         0, 500, 1500, 3000, 6000, 12000, 24000, 48000])
    cdf = .5 * torch.erfc(-(edges[None,None,:] - mean[:,:,None]) / (sd[:,:,None] * 2 ** .5))
    cdf = torch.cat([torch.zeros_like(cdf[:,:,:1]), cdf, torch.ones_like(cdf[:,:,:1])], 2)
    mass = (cdf[:,:,1:] - cdf[:,:,:-1]).mean(1).clamp_min(1e-6)
    # Separate sign normalization retains the existing policy's win odds at
    # zero correction. The prior supplies only within-sign margin information.
    log_mass = mass.log()
    return torch.cat([log_mass[:,:8] - torch.logsumexp(log_mass[:,:8],1,keepdim=True),
                      log_mass[:,8:] - torch.logsumexp(log_mass[:,8:],1,keepdim=True)],1)


def win_logit(base, prior, correction):
    negative = torch.logsumexp(prior[:,:8] + correction[:,:8],1) - torch.logsumexp(prior[:,:8],1)
    positive = torch.logsumexp(prior[:,8:] + correction[:,8:],1) - torch.logsumexp(prior[:,8:],1)
    return base + positive - negative


def main():
    out = Path('logs/exploration_1v1/margin_distribution_math_prototype.json')
    if out.exists():
        raise ValueError('refusing overwrite')
    torch.set_num_threads(2);torch.manual_seed(3340000000)
    states = 'logs/exploration_1v1/dp_duel_verification.f32'
    x = torch.from_numpy(np.fromfile(states,dtype='<f4').reshape(-1,1340))
    prior = conditional_dp_log_prior(x)
    base = torch.linspace(-15,15,len(x))
    zero = torch.zeros_like(prior)
    identity = win_logit(base,prior,zero)
    assert torch.equal(identity,base)
    correction = (torch.randn_like(prior) * .1).requires_grad_()
    z = prior + correction
    normalized = torch.cat([z[:,:8] - torch.logsumexp(prior[:,:8],1,keepdim=True),
                            z[:,8:] - torch.logsumexp(prior[:,8:],1,keepdim=True) + base[:,None]],1)
    distribution = normalized.softmax(1)
    value = win_logit(base,prior,correction).sigmoid()
    error = float((distribution[:,8:].sum(1) - value).abs().max())
    assert error < 2e-6 and torch.isfinite(prior).all()
    # Positive/negative margin labels choose the corresponding sign; a draw
    # gives equal target mass to the two bins immediately adjacent to zero.
    targets = torch.arange(len(x)) % 16
    loss = torch.nn.functional.cross_entropy(normalized,targets)
    loss.backward()
    assert torch.isfinite(correction.grad).all() and correction.grad.abs().sum()>0
    result = {'states':len(x),'bins':16,'seed':3340000000,
              'zero_correction_preserves_base_logits_exactly':True,
              'win_probability_vs_positive_bin_mass_max_error':error,
              'finite_prior_and_multinomial_gradients':True,
              'scope':'Mathematical prototype on saved V4 states. No model fitted, games generated or strength measured. Normal moment mixtures are approximate conditional-margin priors; they retain the parent win logit initially.',
              'file_sha256':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in [states,__file__]}}
    with out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
