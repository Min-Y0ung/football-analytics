import numpy as np

from opress.features import featurize, lane_blocked, names


def test_lane_blocked_simple():
    carrier = np.array([0.0, 0.0])
    receivers = np.array([[10.0, 0.0], [0.0, 10.0]])
    blockers = np.array([[5.0, 0.5]])  # sits on the first lane only
    assert lane_blocked(carrier, receivers, blockers).tolist() == [True, False]


def test_blocker_behind_carrier_does_not_block():
    carrier = np.array([0.0, 0.0])
    receivers = np.array([[10.0, 0.0]])
    blockers = np.array([[-3.0, 0.0]])
    assert lane_blocked(carrier, receivers, blockers).tolist() == [False]


def test_feature_length_and_nan_padding():
    for kind in ("base", "lanes"):
        f = featurize([0, 0], [[1, 1]], [[2, 0], [10, 0]], kind)
        assert len(f) == len(names(kind))
    f = featurize([0, 0], [[1, 1]], [[2, 0]], "base")
    assert np.isnan(f[2 + 3 * 1])  # second teammate missing


def test_moving_defender_into_lane_closes_it():
    press = [0.0, 0.0]
    opps = [[1.0, 0.0], [21.0, 0.0]]  # carrier next to presser, one receiver
    open_ = featurize(press, [[10.0, 8.0]], opps, "lanes")
    shut = featurize(press, [[11.0, 0.5]], opps, "lanes")
    i = names("lanes").index("n_open")
    assert open_[i] == 1 and shut[i] == 0


def test_soft_lanes_match_hard_lanes_far_from_threshold():
    import numpy as np
    from opress.features import lane_open_prob

    carrier = np.array([0.0, 0.0])
    receivers = np.array([[20.0, 0.0], [0.0, 20.0]])
    on_line = np.array([[10.0, 0.2]])      # blocks the first lane only
    far = np.array([[10.0, 8.0]])          # blocks nothing
    p = lane_open_prob(carrier, receivers, on_line)
    assert p[0] < 0.1 and p[1] > 0.95
    assert (lane_open_prob(carrier, receivers, far) > 0.95).all()


def test_soft_lanes_are_continuous():
    import numpy as np
    from opress.features import featurize

    mates = np.array([[3.0, 1.0], [5.0, -4.0]])
    opps = np.array([[1.0, 0.5], [-8.0, 3.0], [-6.0, -7.0]])
    f0 = featurize((0, 0), mates, opps, "lanes_soft")
    moved = mates.copy()
    moved[0] += 0.05
    f1 = featurize((0, 0), moved, opps, "lanes_soft")
    assert np.nanmax(np.abs(f1[32:] - f0[32:])) < 0.2
