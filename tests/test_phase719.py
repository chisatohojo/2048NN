import io

import numpy as np
import pytest
import torch

from learning_2048.afterstate import local_fast, local_value
from learning_2048.afterstate.search import choose
from learning_2048.afterstate.training import input_features, target_values
from learning_2048_phase6.kernel import candidates
from scripts.phase716_learning import LocalLearner, LocalNetwork, local_search
from scripts.phase719_learning import FastLocalLearner, FastLocalNetwork


def boards():
    rng = np.random.default_rng(719001)
    data = rng.integers(0, 18, (128, 16), dtype=np.int8)
    data[0] = 0
    data[1] = np.arange(16)
    data[2] = 62
    data[3] = [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8]
    return data


def bits(left, right):
    assert left.shape == right.shape and left.dtype == right.dtype
    assert left.tobytes() == right.tobytes()


@pytest.mark.parametrize("size", [1, 4, 128])
def test_every_pattern_and_ordered_layer_bitwise(size):
    data = boards()[:size]
    arrays = list(local_value.unpack(local_value.initialize(719002)))
    arrays[1] = np.linspace(-0.5, 0.5, 16, dtype=np.float32)
    expected = np.minimum(data[:, local_value.PATTERNS], 17).astype(np.int64)
    expected += np.arange(4) * 18
    bits(local_fast.pattern_ids(data), expected)
    old, new = [f(data, *arrays[:2]) for f in (local_value.first_layer, local_fast.first_layer)]
    bits(old, new)
    bits(np.tanh(old).reshape(size, 272), np.tanh(new).reshape(size, 272))
    bits(local_value.predict(data, arrays), local_fast.predict(data, arrays))


@pytest.mark.parametrize("depth", [1, 2])
def test_all_actions_terminal_ties_and_high_ranks(depth):
    for arrays in (
        local_value.unpack(local_value.initialize(719003)),
        tuple(np.zeros(shape, np.float32) for shape in local_value.SHAPES),
    ):
        for board in boards()[:16]:
            choices = candidates(board)
            old, new = [f(choices, arrays, depth) for f in (local_search, local_fast.search)]
            bits(old[0], new[0])
            assert old[1:] == new[1:]
            assert choose(old[0], choices[2]) == choose(new[0], choices[2])
    with pytest.raises(ValueError):
        local_fast.search(candidates(boards()[0]), arrays, 3)


def test_torch_outputs_td_gradients_and_adam_are_bitwise():
    global_rng = torch.random.get_rng_state().clone()
    raw = local_value.initialize(719004)
    old, new = LocalNetwork(raw), FastLocalNetwork(raw)
    data = boards()
    active = input_features(data)
    bits(old.local_features(active).detach().numpy(), new.local_features(active).detach().numpy())
    bits(old(active).detach().numpy(), new(active).detach().numpy())
    bits(target_values(old, data).numpy(), target_values(new, data).numpy())
    optimizers = [torch.optim.Adam(net.parameters(), lr=0.001, foreach=False) for net in (old, new)]
    for _ in range(3):
        for net, optimizer in zip((old, new), optimizers, strict=True):
            optimizer.zero_grad(set_to_none=True)
            torch.nn.functional.huber_loss(net(active), torch.zeros(len(data))).backward()
        for a, b in zip(old.parameters(), new.parameters(), strict=True):
            bits(a.grad.numpy(), b.grad.numpy())
        for optimizer in optimizers:
            optimizer.step()
        assert old.weights() == new.weights()
        for a, b in zip(optimizers[0].state.values(), optimizers[1].state.values(), strict=True):
            for key in a:
                bits(a[key].numpy(), b[key].numpy())
    # Nonpersistent integer buffers preserve existing state_dict compatibility.
    old.load_state_dict(new.state_dict())
    new.load_state_dict(old.state_dict())
    assert old.weights() == new.weights()
    assert torch.equal(global_rng, torch.random.get_rng_state())


def test_legacy_restore_and_updates_never_reuse_stale_values():
    plan = dict(
        learning_rate=0.001,
        capacity=8,
        epsilon=0.1,
        batch=2,
        update_every=1,
        warmup=2,
        gradient_bound=10000,
        sync_every=2,
    )
    spec = dict(initialization_seed=719005, exploration_seed=719006, sampling_seed=719007)
    old, new = LocalLearner(spec, plan), FastLocalLearner(spec, plan)
    after = np.array([0, 1, 0, 0, 2, 0, 1, 0, 3, 0, 0, 0, 0, 0, 0, 0], np.int8)
    spawned = after.copy()
    spawned[0] = 1
    before = local_fast.predict(after[None], new.parameters).copy()
    for _ in range(4):
        assert old.observe(after, spawned) == new.observe(after, spawned)
        assert old.online.weights() == new.online.weights()
        assert old.target.weights() == new.target.weights()
    assert not np.array_equal(before, local_fast.predict(after[None], new.parameters))
    new.restore(old.snapshot())
    old.restore(new.snapshot())
    assert old.online.weights() == new.online.weights()
    for learner in (old, new):
        state = learner.optimizer.state_dict()
        blob = io.BytesIO()
        torch.save(state, blob)
        assert torch.load(io.BytesIO(blob.getvalue()), weights_only=True)["param_groups"]


def test_fast_value_preserves_nonfinite_and_extreme_checks():
    arrays = [np.zeros(shape, np.float32) for shape in local_value.SHAPES]
    for bad in (np.nan, np.inf, 10001):
        arrays[-1][0] = bad
        with pytest.raises(FloatingPointError):
            local_fast.predict(boards()[:1], arrays)
