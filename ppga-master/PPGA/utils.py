import glob
import os
import numpy as np
import torch
import torch.nn as nn


def init(module, weight_init, bias_init, gain=1):
    weight_init(module.weight.data, gain=gain)
    bias_init(module.bias.data)
    return module


def make_init_fn(gain):
    """Return an initializer that applies orthogonal weights and zero biases."""
    return lambda m: init(
        m, nn.init.orthogonal_, lambda x: nn.init.constant_(x, 0), gain=gain
    )


def cleanup_log_dir(log_dir):
    try:
        os.makedirs(log_dir)
    except OSError:
        files = glob.glob(os.path.join(log_dir, "*.monitor.csv"))
        for f in files:
            os.remove(f)


def squash_info(info):
    """Aggregate a list of info dicts into a single dict of means."""
    info = [i for i in info if i]
    new_info = {}
    keys = set([k for i in info for k in i.keys()])
    keys.discard("TimeLimit.truncated")
    for key in keys:
        mean = np.mean([np.array(d[key]).sum() for d in info if key in d])
        new_info[key] = mean
    return new_info


def create_agents(agent_cls, obs_spaces, action_spaces, **kwargs):
    """Create one agent per observation/action space pair."""
    return [
        agent_cls(i, osp, asp, **kwargs)
        for i, (osp, asp) in enumerate(zip(obs_spaces, action_spaces))
    ]


def done_to_masks(done, device=None):
    """Convert a done signal (bool/float iterable) to a float mask tensor."""
    data = [[0.0] if d else [1.0] for d in done]
    if device is not None:
        return torch.tensor(data, dtype=torch.float32, device=device)
    return torch.FloatTensor(data)


def collect_agent_actions(agents, obs_list, rnn_states_list, masks):
    """Run model.act for every agent and return zipped results."""
    with torch.no_grad():
        results = [
            agent.model.act(obs, rnn, m)
            for agent, obs, rnn, m in zip(agents, obs_list, rnn_states_list, masks)
        ]
    return zip(*results)


def zip_model_parameters(model1, model2):
    """Yield aligned (name, param1, param2) for two models with matching layers."""
    for (name1, param1), (name2, param2) in zip(
        model1.named_parameters(), model2.named_parameters()
    ):
        if name1 == name2 and param1.shape == param2.shape:
            yield name1, param1, param2
