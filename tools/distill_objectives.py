"""Teacher losses; the experimental active objective adds no runtime rules."""


def risk_loss(output,risk,objective='teacher'):
    import torch
    import torch.nn.functional as F
    known=torch.isfinite(risk)
    if objective=='active-v2':
        unsafe=known&(risk>.5)
        return F.softplus(output[unsafe]).mean() if unsafe.any() else output.sum()*0
    if objective!='teacher':raise ValueError('unknown student objective')
    return F.binary_cross_entropy_with_logits(output[known],1-risk[known]) if known.any() else output.sum()*0
