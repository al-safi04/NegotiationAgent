import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from negotiation_agent import (
    Buyer,
    OpponentModel,
    Seller,
    negotiate_v1,
    negotiate_v2,
    negotiate_v3,
    negotiate_v4,
    negotiate_v5_learning,
    ucs_plan_concession,
    validate_inputs,
    zopa_check,
)


def make_seller(**kw):
    args = {"min_price": 200, "opening_price": 400, "max_warranty": 6, "opening_warranty": 0}
    args.update(kw)
    return Seller(**args)


def make_buyer(**kw):
    args = {"max_price": 350, "opening_price": 150, "min_warranty": 3, "opening_warranty": 18}
    args.update(kw)
    return Buyer(**args)


# ---- ZOPA ------------------------------------------------------------------

def test_zopa_overlap():
    assert zopa_check(make_seller(), make_buyer()) is True


def test_zopa_no_price_overlap():
    assert zopa_check(make_seller(min_price=400, opening_price=500), make_buyer()) is False


def test_zopa_no_warranty_overlap():
    assert zopa_check(make_seller(max_warranty=2), make_buyer()) is False


# ---- Utility ---------------------------------------------------------------

def test_seller_utility_range_and_clipping():
    s = make_seller()
    assert s.utility(400, 0) == pytest.approx(1.0)   # dream deal
    assert s.utility(200, 6) == pytest.approx(0.0)   # worst acceptable deal
    assert s.utility(1000, -5) == pytest.approx(1.0)
    assert s.utility(0, 50) == pytest.approx(0.0)


def test_buyer_utility_range_and_clipping():
    b = make_buyer()
    assert b.utility(150, 18) == pytest.approx(1.0)
    assert b.utility(350, 3) == pytest.approx(0.0)
    assert b.utility(0, 100) == pytest.approx(1.0)
    assert b.utility(1000, 0) == pytest.approx(0.0)


# ---- UCS planner -----------------------------------------------------------

@pytest.mark.parametrize("start, target", [
    ((400, 0), (310, 5)),    # seller conceding: price down, warranty up
    ((150, 18), (240, 7)),   # buyer conceding: price up, warranty down
    ((300, 4), (213, 1)),
])
def test_ucs_reaches_target_without_overshooting(start, target):
    plan = ucs_plan_concession(*start, *target)
    assert abs(plan["price"] - target[0]) <= 3
    assert abs(plan["warranty"] - target[1]) <= 1
    # never moves past the target
    assert min(start[0], target[0]) <= plan["price"] <= max(start[0], target[0])
    assert min(start[1], target[1]) <= plan["warranty"] <= max(start[1], target[1])


def test_ucs_start_equals_target():
    plan = ucs_plan_concession(300, 5, 300, 5)
    assert plan["path"] == []
    assert (plan["price"], plan["warranty"]) == (300, 5)


# ---- No ZOPA -> immediate failure -----------------------------------------

@pytest.mark.parametrize("negotiate", [negotiate_v1, negotiate_v2, negotiate_v3, negotiate_v4])
def test_no_zopa_fails_immediately(negotiate):
    result = negotiate(make_seller(min_price=400, opening_price=500), make_buyer(), verbose=False)
    assert result["success"] is False
    assert result["rounds"] == 0


# ---- Hard limits -----------------------------------------------------------

def random_scenario(rng):
    """A random seller/buyer pair that always has a ZOPA."""
    min_price = rng.randint(100, 400)
    max_price = rng.randint(min_price, min_price + 200)
    min_warranty = rng.randint(0, 10)
    max_warranty = rng.randint(min_warranty, min_warranty + 10)
    w_s, w_b = rng.random(), rng.random()
    seller = Seller(min_price=min_price, opening_price=max_price + rng.randint(0, 200),
                    max_warranty=max_warranty, opening_warranty=rng.randint(0, min_warranty),
                    w_price=w_s, w_warranty=1 - w_s)
    buyer = Buyer(max_price=max_price, opening_price=rng.randint(max(0, min_price - 200), min_price),
                  min_warranty=min_warranty, opening_warranty=max_warranty + rng.randint(0, 10),
                  w_price=w_b, w_warranty=1 - w_b)
    return seller, buyer


@pytest.mark.parametrize("negotiate", [negotiate_v3, negotiate_v4])
def test_two_issue_versions_always_respect_both_limits(negotiate):
    rng = random.Random(12345)
    for _ in range(500):
        seller, buyer = random_scenario(rng)
        result = negotiate(seller, buyer, verbose=False)
        assert result["success"], (seller.__dict__, buyer.__dict__)
        assert seller.min_price <= result["price"] <= buyer.max_price
        assert buyer.min_warranty <= result["warranty"] <= seller.max_warranty


@pytest.mark.parametrize("negotiate", [negotiate_v1, negotiate_v2])
def test_price_only_versions_respect_price_limits(negotiate):
    seller = make_seller(min_price=200, opening_price=400, max_warranty=6, opening_warranty=0)
    buyer = make_buyer(max_price=350, opening_price=150, min_warranty=0, opening_warranty=12)
    result = negotiate(seller, buyer, verbose=False)
    assert result["success"]
    assert seller.min_price <= result["price"] <= buyer.max_price


# ---- v2 opponent model ----------------------------------------------------

def make_model(offers):
    model = OpponentModel()
    for offer in offers:
        model.observe(offer)
    return model


def test_is_stalling_false_when_opponent_moves():
    assert make_model([150, 165, 180, 195]).is_stalling() is False


def test_is_stalling_true_when_opponent_is_stuck():
    assert make_model([150, 165, 200, 200, 200, 200]).is_stalling() is True


def test_v2_demo_deal_uses_opponent_model():
    seller1 = Seller(min_price=200, opening_price=400, max_warranty=6, opening_warranty=0)
    buyer1 = Buyer(max_price=350, opening_price=150, min_warranty=0, opening_warranty=12)
    result = negotiate_v2(seller1, buyer1, verbose=False)
    assert result == {"success": True, "rounds": 9, "price": 270}


# ---- Regression: demo deal -------------------------------------------------

def test_v4_demo_deal_unchanged():
    seller4 = Seller(min_price=200, opening_price=400, max_warranty=6, opening_warranty=0,
                     w_price=0.8, w_warranty=0.2)
    buyer4 = Buyer(max_price=350, opening_price=150, min_warranty=3, opening_warranty=18,
                   w_price=0.4, w_warranty=0.6)
    result = negotiate_v4(seller4, buyer4, verbose=False)
    assert result["success"] is True
    assert result["rounds"] == 14
    assert result["price"] == 312
    assert result["warranty"] == 4
    # The buyer accepts in round 14; both utilities are reported on that deal.
    assert round(result["seller_utility"], 2) == 0.51
    assert round(result["buyer_utility"], 2) == 0.12


def test_v4_no_deal_has_no_utilities():
    result = negotiate_v4(make_seller(min_price=400, opening_price=500), make_buyer(), verbose=False)
    assert result["seller_utility"] is None
    assert result["buyer_utility"] is None


# ---- v5 learning -----------------------------------------------------------

def average_profit(learn):
    profits = [r["profit"]
               for seed in range(20)
               for r in negotiate_v5_learning(num_sessions=30, seed=seed, learn=learn, verbose=False)]
    return sum(profits) / len(profits)


def test_v5_reservation_stays_in_range():
    for seed in range(20):
        for r in negotiate_v5_learning(num_sessions=30, seed=seed, verbose=False):
            assert 200 <= r["reservation"] <= 370


def test_v5_learning_beats_no_learning():
    assert average_profit(learn=True) > average_profit(learn=False)


# ---- Interactive input validation ----------------------------------------

def test_validate_inputs_accepts_valid_input():
    assert validate_inputs(make_seller(), make_buyer()) == []


def test_validate_inputs_rejects_weight_above_one():
    errors = validate_inputs(seller=make_seller(w_price=1.5, w_warranty=-0.5))
    assert any("weight on price" in e for e in errors)
    assert any("weight on warranty" in e for e in errors)


def test_validate_inputs_rejects_negative_price():
    errors = validate_inputs(buyer=make_buyer(max_price=-10, opening_price=-20))
    assert any("max price must be 0 or more" in e for e in errors)


def test_validate_inputs_rejects_seller_opening_below_min():
    errors = validate_inputs(seller=make_seller(min_price=300, opening_price=250))
    assert errors == ["Seller: opening price must be at least the lowest acceptable price."]


def test_validate_inputs_rejects_buyer_opening_above_max():
    errors = validate_inputs(buyer=make_buyer(max_price=300, opening_price=320))
    assert errors == ["Buyer: opening price must not exceed the highest price the buyer will pay."]
