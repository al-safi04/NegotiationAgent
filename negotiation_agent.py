"""
================================================================================
 NEGOTIATION AGENT
================================================================================

Originally built as a course project for an Artificial Intelligence course at Al al-Bayt University.

Two AI agents (a SELLER and a BUYER) negotiate a deal with TWO issues:
PRICE and WARRANTY (in months). Neither agent knows the other agent's
true limits -- they only see each other's OFFERS, round by round,
exactly like two people haggling in real life.

The agent is built in 5 increasingly smart versions, matching the five
classic agent types (Simple Reflex -> Model-Based -> Goal-Based ->
Utility-Based -> Learning). Each version fixes a real weakness in the
version before it, and each section explains WHY it exists and WHAT
problem it solves.

PEAS description:
    Performance measure : reach a deal close to the agent's own limit,
                           in as few rounds as possible
    Environment          : the opponent's offers (a Multi-Agent
                            environment) + a round counter
    Actuators             : "make an offer", "accept"
    Sensors               : the opponent's last offer + full offer history
================================================================================
"""

import heapq
import random
import statistics

# ---- Pretty output (rich) --------------------------------------------------
# `rich` turns the plain terminal into colored tables/panels. If it isn't
# installed yet, the program still runs (falls back to plain prints) instead
# of crashing -- but for the nice colored look, run: pip install rich
try:
    from rich import box as rich_box
    from rich.console import Console
    from rich.panel import Panel
    from rich.prompt import Prompt
    from rich.table import Table
    from rich.text import Text
    RICH_AVAILABLE = True
    # force_terminal=True: PyCharm's Run console pipes program output rather
    # than exposing a real TTY, so rich's automatic color-detection would
    # otherwise disable all colors (while still drawing box characters,
    # which is exactly the "colorless boxes" symptom this fixes).
    console = Console(force_terminal=True, color_system="standard", width=100)
except ImportError:
    RICH_AVAILABLE = False
    console = None


# ============================================================================
# SECTION 0 -- SHARED ENVIRONMENT / AGENT DEFINITIONS
# ============================================================================
"""
Each agent has a HARD LIMIT (the wall they will never cross) and an
OPENING OFFER (the ambitious number they start with). Negotiation is the
process of moving from the opening offer toward the hard limit, round by
round, only as much as necessary.
"""

class Seller:
    def __init__(self, min_price, opening_price, max_warranty, opening_warranty,
                 w_price=0.5, w_warranty=0.5):
        self.min_price = min_price            # hard floor -- will never sell below this
        self.opening_price = opening_price    # ambitious starting ask (high)
        self.max_warranty = max_warranty      # hard ceiling -- most warranty they'll ever offer
        self.opening_warranty = opening_warranty  # ambitious starting offer (low)
        self.w_price = w_price
        self.w_warranty = w_warranty

    def acceptable(self, price, warranty):
        return price >= self.min_price and warranty <= self.max_warranty

    def utility(self, price, warranty):
        """0 = worst deal I'd still accept, 1 = my dream deal."""
        p_range = max(self.opening_price - self.min_price, 1e-6)
        w_range = max(self.max_warranty - self.opening_warranty, 1e-6)
        price_score = (price - self.min_price) / p_range
        warranty_score = (self.max_warranty - warranty) / w_range
        return self.w_price * clip01(price_score) + self.w_warranty * clip01(warranty_score)


class Buyer:
    def __init__(self, max_price, opening_price, min_warranty, opening_warranty,
                 w_price=0.5, w_warranty=0.5):
        self.max_price = max_price            # hard ceiling -- will never pay above this
        self.opening_price = opening_price    # ambitious starting offer (low)
        self.min_warranty = min_warranty      # hard floor -- least warranty they'll accept
        self.opening_warranty = opening_warranty  # ambitious starting ask (high)
        self.w_price = w_price
        self.w_warranty = w_warranty

    def acceptable(self, price, warranty):
        return price <= self.max_price and warranty >= self.min_warranty

    def utility(self, price, warranty):
        p_range = max(self.max_price - self.opening_price, 1e-6)
        w_range = max(self.opening_warranty - self.min_warranty, 1e-6)
        price_score = (self.max_price - price) / p_range
        warranty_score = (warranty - self.min_warranty) / w_range
        return self.w_price * clip01(price_score) + self.w_warranty * clip01(warranty_score)


def clip01(x):
    return min(max(x, 0.0), 1.0)


def zopa_check(seller, buyer):
    """
    ZOPA = Zone Of Possible Agreement.
    Before wasting a single round, check: is a deal even MATHEMATICALLY
    possible? If seller's minimum price is already above buyer's maximum
    price, NO strategy can produce a deal. This implements Completeness:
    correctly report failure when no solution exists, instead of looping.
    """
    price_possible = seller.min_price <= buyer.max_price
    warranty_possible = buyer.min_warranty <= seller.max_warranty
    return price_possible and warranty_possible


# ============================================================================
# SECTION 1 -- v1 : SIMPLE REFLEX NEGOTIATOR   (single issue: price only)
# ============================================================================
"""
The simplest possible agent. No memory, no planning -- just an if-then
rule applied to the CURRENT offer only:
    "if the opponent's offer is good enough -> accept.
     otherwise -> concede by a FIXED amount and try again."

WEAKNESS: it accepts the FIRST offer that crosses
its bare limit, even when the opponent is still conceding quickly and a
better deal is only a round or two away -- it has no idea what the
opponent is doing. Fixed in v2.
"""

def negotiate_v1(seller, buyer, price_step=15, max_rounds=15, verbose=True):
    if not zopa_check(seller, buyer):
        if verbose:
            print("[v1] No possible agreement (ZOPA is empty). Stopping immediately.")
        return {"success": False, "rounds": 0, "price": None}

    seller_offer = seller.opening_price
    buyer_offer = buyer.opening_price

    for r in range(1, max_rounds + 1):
        if seller.acceptable(buyer_offer, seller.opening_warranty):
            if verbose:
                print(f"[v1] Round {r}: Seller ACCEPTS {buyer_offer:.0f}")
            return {"success": True, "rounds": r, "price": buyer_offer}
        if buyer.acceptable(seller_offer, buyer.opening_warranty):
            if verbose:
                print(f"[v1] Round {r}: Buyer ACCEPTS {seller_offer:.0f}")
            return {"success": True, "rounds": r, "price": seller_offer}

        seller_offer = max(seller_offer - price_step, seller.min_price)
        buyer_offer = min(buyer_offer + price_step, buyer.max_price)
        if verbose:
            print(f"[v1] Round {r}: Seller->{seller_offer:.0f}  Buyer->{buyer_offer:.0f}")

    # Final check: the last concession of the loop might have just crossed
    # the acceptance line -- always re-check once more before giving up.
    if seller.acceptable(buyer_offer, seller.opening_warranty):
        if verbose:
            print(f"[v1] Final check: Seller ACCEPTS {buyer_offer:.0f}")
        return {"success": True, "rounds": max_rounds, "price": buyer_offer}
    if buyer.acceptable(seller_offer, buyer.opening_warranty):
        if verbose:
            print(f"[v1] Final check: Buyer ACCEPTS {seller_offer:.0f}")
        return {"success": True, "rounds": max_rounds, "price": seller_offer}

    if verbose:
        print("[v1] Max rounds reached. No agreement.")
    return {"success": False, "rounds": max_rounds, "price": None}


# ============================================================================
# SECTION 2 -- v2 : MODEL-BASED NEGOTIATOR   (single issue: price only)
# ============================================================================
"""
NEW COMPONENT: an internal MODEL of the opponent, built from their offer
history. Concession is the same fixed step as v1; what changes is WHEN
an agent accepts (the "AC_next" acceptance rule). An acceptable offer is
taken only if:
    - it is at least as good as my OWN next planned offer (waiting
      cannot do better than what I was about to propose anyway), OR
    - my model of the opponent says they are stalling (their offers
      have stopped moving, so waiting will not bring a better one), OR
    - this is the last round.
Otherwise the agent keeps negotiating while the opponent is still
conceding, instead of grabbing the first barely-acceptable offer.

WEAKNESS: it still only reacts round-by-round with a hand-tuned rule --
it never PLANS a sequence of moves ahead of time. Fixed in v3.
"""

class OpponentModel:
    """
    Records the opponent's offer history (observe()) and answers one
    question with is_stalling() (exploitation detection):
    if the opponent's last few offers barely moved, they are stuck (at
    their limit or just stubborn), so waiting for a real concession is
    pointless. Used by v2 and v4 when deciding whether to accept.
    """
    def __init__(self):
        self.history = []

    def observe(self, offer):
        self.history.append(offer)

    def is_stalling(self, window=3, threshold=2):
        """True if the opponent's last `window` offers moved less than
        `threshold` in total -- a sign they might be stuck/stubborn."""
        if len(self.history) < window + 1:
            return False
        recent = self.history[-(window + 1):]
        total_movement = sum(abs(recent[i + 1] - recent[i]) for i in range(window))
        return total_movement < threshold


def negotiate_v2(seller, buyer, base_step=15, max_rounds=15, verbose=True):
    if not zopa_check(seller, buyer):
        if verbose:
            print("[v2] No possible agreement (ZOPA is empty). Stopping immediately.")
        return {"success": False, "rounds": 0, "price": None}

    seller_offer = seller.opening_price
    buyer_offer = buyer.opening_price
    seller_view_of_buyer = OpponentModel()   # the seller watches the buyer's offers
    buyer_view_of_seller = OpponentModel()   # the buyer watches the seller's offers

    for r in range(1, max_rounds + 1):
        seller_view_of_buyer.observe(buyer_offer)
        buyer_view_of_seller.observe(seller_offer)
        last_round = r == max_rounds

        # Each side's own next planned offer (same fixed step as v1).
        seller_next = max(seller_offer - base_step, seller.min_price)
        buyer_next = min(buyer_offer + base_step, buyer.max_price)

        # AC_next: accept an acceptable offer only if it is at least as good
        # as my own next offer, the opponent is stalling, or time is up.
        if seller.acceptable(buyer_offer, seller.opening_warranty) and (
                buyer_offer >= seller_next or seller_view_of_buyer.is_stalling() or last_round):
            if verbose:
                print(f"[v2] Round {r}: Seller ACCEPTS {buyer_offer:.0f}")
            return {"success": True, "rounds": r, "price": buyer_offer}
        if buyer.acceptable(seller_offer, buyer.opening_warranty) and (
                seller_offer <= buyer_next or buyer_view_of_seller.is_stalling() or last_round):
            if verbose:
                print(f"[v2] Round {r}: Buyer ACCEPTS {seller_offer:.0f}")
            return {"success": True, "rounds": r, "price": seller_offer}

        seller_offer = seller_next
        buyer_offer = buyer_next
        if verbose:
            print(f"[v2] Round {r}: Seller->{seller_offer:.0f}  Buyer->{buyer_offer:.0f}")

    if seller.acceptable(buyer_offer, seller.opening_warranty):
        if verbose:
            print(f"[v2] Final check: Seller ACCEPTS {buyer_offer:.0f}")
        return {"success": True, "rounds": max_rounds, "price": buyer_offer}
    if buyer.acceptable(seller_offer, buyer.opening_warranty):
        if verbose:
            print(f"[v2] Final check: Buyer ACCEPTS {seller_offer:.0f}")
        return {"success": True, "rounds": max_rounds, "price": seller_offer}

    if verbose:
        print("[v2] Max rounds reached. No agreement.")
    return {"success": False, "rounds": max_rounds, "price": None}


# ============================================================================
# SECTION 3 -- REAL UCS SEARCH  (used by v3, v4, v5)
# ============================================================================
"""
Turns "what should my next offer be?" into a genuine SEARCH PROBLEM
(the six components of a search problem):

    STATE            = (my_price, my_warranty)
    INITIAL STATE     = my current offer
    ACTIONS           = concede price / concede warranty, by a small,
                        medium or large step (6 actions total)
    TRANSITION MODEL  = applying an action moves price or warranty one
                        step CLOSER to this round's target
    GOAL TEST         = state is within `tolerance` of the target
    PATH COST         = size of the concession (bigger step = higher
                        cost, because it gives away more value)

Uniform Cost Search (a priority queue ordered by cumulative path cost)
finds the CHEAPEST sequence of concession steps that reaches the
round's target. The resulting offer is therefore always the round's
target (within tolerance); UCS decides only HOW to get there, using as
few and as small steps as possible.
"""

def ucs_plan_concession(start_price, start_warranty, target_price, target_warranty,
                         price_tolerance=3, warranty_tolerance=1, max_depth=20):
    price_steps = [5, 15, 30]      # small, medium, large price concession
    warranty_steps = [1, 2, 4]     # small, medium, large warranty concession

    dir_price = 1 if target_price >= start_price else -1
    dir_warranty = 1 if target_warranty >= start_warranty else -1

    start_state = (round(start_price), round(start_warranty))
    frontier = [(0, start_state, [])]        # (g(n), state, path) -- priority queue
    best_cost = {start_state: 0}

    while frontier:
        cost, (price, warranty), path = heapq.heappop(frontier)

        # GOAL TEST -- separate tolerances because price and warranty
        # live on very different numeric scales (hundreds vs single digits)
        if abs(price - target_price) <= price_tolerance and abs(warranty - target_warranty) <= warranty_tolerance:
            return {"price": price, "warranty": warranty, "cost": cost, "path": path}

        if len(path) >= max_depth:
            continue

        # EXPAND (successor function): try every concession action
        for step in price_steps:
            new_price = price + dir_price * step
            if (dir_price == 1 and new_price > target_price) or \
               (dir_price == -1 and new_price < target_price):
                new_price = round(target_price)
            new_state = (new_price, warranty)
            new_cost = cost + step
            if new_state not in best_cost or new_cost < best_cost[new_state]:
                best_cost[new_state] = new_cost
                heapq.heappush(frontier, (new_cost, new_state, path + [f"price-{step}"]))

        for step in warranty_steps:
            new_warranty = warranty + dir_warranty * step
            if (dir_warranty == 1 and new_warranty > target_warranty) or \
               (dir_warranty == -1 and new_warranty < target_warranty):
                new_warranty = round(target_warranty)
            new_state = (price, new_warranty)
            new_cost = cost + step
            if new_state not in best_cost or new_cost < best_cost[new_state]:
                best_cost[new_state] = new_cost
                heapq.heappush(frontier, (new_cost, new_state, path + [f"warranty-{step}"]))

    return {"price": round(target_price), "warranty": round(target_warranty), "cost": None, "path": ["direct"]}


def time_pressure_fraction(round_no, max_rounds):
    """
    Both agents concede a LARGER fraction of the gap as rounds pass --
    exactly like real negotiations, where both sides get more flexible
    as a deadline approaches. This guarantees that IF a ZOPA exists, the
    two offers are mathematically forced to meet before max_rounds is
    reached (each agent reaches its own hard limit at the final round).
    """
    return min(1.0, round_no / max_rounds)


# ============================================================================
# SECTION 4 -- v3 : GOAL-BASED NEGOTIATOR   (2 issues, real UCS planning)
# ============================================================================
"""
NEW COMPONENT: a real GOAL (this round's target offer) and a real SEARCH
ALGORITHM (UCS, above) used to PLAN the next offer instead of a
hand-written rule. The target itself is computed with time-pressure
concession (see time_pressure_fraction), so progress is guaranteed.

WEAKNESS: both issues (price, warranty) are conceded at the SAME rate,
regardless of which one the agent actually cares more about. Fixed in v4.
"""

def negotiate_v3(seller, buyer, max_rounds=15, verbose=True):
    if not zopa_check(seller, buyer):
        if verbose:
            print("[v3] No possible agreement (ZOPA is empty). Stopping immediately.")
        return {"success": False, "rounds": 0, "price": None, "warranty": None}

    s_price, s_war = seller.opening_price, seller.opening_warranty
    b_price, b_war = buyer.opening_price, buyer.opening_warranty

    for r in range(1, max_rounds + 1):
        if seller.acceptable(b_price, b_war):
            if verbose:
                print(f"[v3] Round {r}: Seller ACCEPTS price={b_price:.0f}, warranty={b_war:.0f}")
            return {"success": True, "rounds": r, "price": b_price, "warranty": b_war}
        if buyer.acceptable(s_price, s_war):
            if verbose:
                print(f"[v3] Round {r}: Buyer ACCEPTS price={s_price:.0f}, warranty={s_war:.0f}")
            return {"success": True, "rounds": r, "price": s_price, "warranty": s_war}

        frac = time_pressure_fraction(r, max_rounds)
        s_target_price = seller.opening_price - frac * (seller.opening_price - seller.min_price)
        s_target_war = seller.opening_warranty + frac * (seller.max_warranty - seller.opening_warranty)
        b_target_price = buyer.opening_price + frac * (buyer.max_price - buyer.opening_price)
        b_target_war = buyer.opening_warranty - frac * (buyer.opening_warranty - buyer.min_warranty)

        if r == max_rounds:
            s_price, s_war = seller.min_price, seller.max_warranty
            b_price, b_war = buyer.max_price, buyer.min_warranty
        else:
            s_plan = ucs_plan_concession(s_price, s_war, s_target_price, s_target_war)
            b_plan = ucs_plan_concession(b_price, b_war, b_target_price, b_target_war)
            s_price = max(s_plan["price"], seller.min_price)
            s_war = min(s_plan["warranty"], seller.max_warranty)
            b_price = min(b_plan["price"], buyer.max_price)
            b_war = max(b_plan["warranty"], buyer.min_warranty)

        if verbose:
            print(f"[v3] Round {r}: Seller->(price={s_price:.0f}, war={s_war:.0f})  "
                  f"Buyer->(price={b_price:.0f}, war={b_war:.0f})")

    if seller.acceptable(b_price, b_war):
        if verbose:
            print(f"[v3] Final check: Seller ACCEPTS price={b_price:.0f}, warranty={b_war:.0f}")
        return {"success": True, "rounds": max_rounds, "price": b_price, "warranty": b_war}
    if buyer.acceptable(s_price, s_war):
        if verbose:
            print(f"[v3] Final check: Buyer ACCEPTS price={s_price:.0f}, warranty={s_war:.0f}")
        return {"success": True, "rounds": max_rounds, "price": s_price, "warranty": s_war}

    if verbose:
        print("[v3] Max rounds reached. No agreement.")
    return {"success": False, "rounds": max_rounds, "price": None, "warranty": None}


# ============================================================================
# SECTION 4b -- DISPLAY HELPERS
# ============================================================================

ROUND_COL = 6
PRICE_COL = 12
WAR_COL = 12

def print_round_header():
    if RICH_AVAILABLE:
        # The header is drawn once here; the actual boxed grid lines come
        # from the rich Table used inside print_round_row (rich redraws a
        # fresh mini-table per call so PyCharm's console -- which can't
        # move the cursor -- still shows a clean growing transcript).
        console.print()
        console.rule("[bold gold3]Negotiation Rounds[/bold gold3]", style="gold3")
        return
    header = (f"{'Round':^{ROUND_COL}}|"
              f"{'Seller $':^{PRICE_COL}}{'Seller mo':^{WAR_COL}}|"
              f"{'Buyer $':^{PRICE_COL}}{'Buyer mo':^{WAR_COL}}|")
    print(header)
    print("-" * len(header))


def print_round_row(r, s_price, s_war, b_price, b_war, note=""):
    if RICH_AVAILABLE:
        # Color the note by what kind of event it is, so accepts/holds/
        # plain concessions are visually distinct at a glance.
        if "ACCEPTS" in note:
            note_style, prefix = "bold green", "✔ "
        elif "holds out" in note:
            note_style, prefix = "yellow", "⏸ "
        else:
            note_style, prefix = "dim", ""

        line = Text()
        line.append(f"Round {r:>2}  ", style="bold white")
        line.append("Seller: ", style="bold steel_blue1")
        line.append(f"{s_price:>5,.0f}$ / {s_war:>2.0f} mo   ", style="steel_blue1")
        line.append("Buyer: ", style="bold dark_orange")
        line.append(f"{b_price:>5,.0f}$ / {b_war:>2.0f} mo", style="dark_orange")
        if note:
            line.append(f"   {prefix}{note}", style=note_style)
        console.print(line)
        return

    line = (f"{r:^{ROUND_COL}}|"
            f"{s_price:^{PRICE_COL},.0f}{s_war:^{WAR_COL},.0f}|"
            f"{b_price:^{PRICE_COL},.0f}{b_war:^{WAR_COL},.0f}|")
    if note:
        line += f"  <- {note}"
    print(line)


BOX_WIDTH = 50

def _box_line(text=""):
    print("| " + text.ljust(BOX_WIDTH - 4) + " |")


def _deal_utilities(result, seller, buyer):
    """(seller utility, buyer utility) of a successful deal. Uses the values
    a v4 result already reports; computes them for results without them."""
    if result.get("seller_utility") is not None:
        return result["seller_utility"], result["buyer_utility"]
    price = result["price"]
    s_war = result.get("warranty", seller.opening_warranty)
    b_war = result.get("warranty", buyer.opening_warranty)
    return seller.utility(price, s_war), buyer.utility(price, b_war)


def print_deal_summary(result, seller, buyer, label="DEAL"):
    if RICH_AVAILABLE:
        body = Text()
        if result["success"]:
            s_u, b_u = _deal_utilities(result, seller, buyer)
            body.append("Final price     ", style="bold"); body.append(f"{result['price']:,.0f} $\n", style="bold green")
            if result.get("warranty") is not None:
                body.append("Final warranty  ", style="bold"); body.append(f"{result['warranty']:.0f} months\n", style="bold green")
            body.append("Rounds taken    ", style="bold"); body.append(f"{result['rounds']}\n")
            body.append("Seller utility  ", style="bold steel_blue1"); body.append(f"{s_u:.2f}  ", style="steel_blue1")
            body.append("(0=worst, 1=best)\n", style="dim")
            body.append("Buyer utility   ", style="bold dark_orange"); body.append(f"{b_u:.2f}  ", style="dark_orange")
            body.append("(0=worst, 1=best)", style="dim")
            border_style = "bold green"
            title = f"✔ {label}"
        else:
            body.append("NO AGREEMENT REACHED\n", style="bold red")
            body.append("Rounds used     ", style="bold"); body.append(f"{result['rounds']}")
            border_style = "bold red"
            title = f"✘ {label}"
        console.print()
        console.print(Panel(body, title=title, border_style=border_style, box=rich_box.ROUNDED, width=58))
        return

    print()
    border = "+" + "-" * (BOX_WIDTH - 2) + "+"
    print(border)
    _box_line(label)
    print(border)
    if result["success"]:
        _box_line(f"Final price      : {result['price']:,.0f} $")
        if result.get("warranty") is not None:
            _box_line(f"Final warranty   : {result['warranty']:.0f} months")
        _box_line(f"Rounds taken     : {result['rounds']}")
        s_u, b_u = _deal_utilities(result, seller, buyer)
        _box_line(f"Seller utility   : {s_u:.2f}  (0=worst, 1=best)")
        _box_line(f"Buyer utility    : {b_u:.2f}  (0=worst, 1=best)")
    else:
        _box_line("NO AGREEMENT REACHED")
        _box_line(f"Rounds used      : {result['rounds']}")
    print(border)


# ============================================================================
# SECTION 5 -- v4 : UTILITY-BASED NEGOTIATOR
# ============================================================================
"""
NEW COMPONENT: each agent now splits its time-pressure concession
BETWEEN price and warranty according to its OWN importance weights
(w_price / w_warranty), instead of conceding both issues at the same
rate. An agent that cares much more about price (high w_price) will
give up warranty months quickly to protect the price -- a genuine
utility trade-off, not just "move both equally".
"""

def _v4_result(seller, buyer, success, rounds, price, warranty, history):
    """v4 result dict. Both utilities are measured on the final deal
    (None when there is no deal), whichever side accepted it."""
    if success:
        seller_u, buyer_u = seller.utility(price, warranty), buyer.utility(price, warranty)
    else:
        seller_u = buyer_u = None
    return {"success": success, "rounds": rounds, "price": price, "warranty": warranty,
            "seller_utility": seller_u, "buyer_utility": buyer_u, "history": history}


def negotiate_v4(seller, buyer, max_rounds=15, patience_utility=0.55, verbose=True):
    """
    Strategic patience: earlier versions accepted the
    FIRST offer that crossed their bare minimum, even if it was barely
    acceptable (utility close to 0). Real negotiators don't do that --
    they hold out for a good deal AS LONG AS there is still time left.

    Rule: when an offer becomes acceptable, only accept immediately if
    EITHER (a) its utility is already >= patience_utility ("good enough"),
    OR (b) we are almost out of rounds (can't afford to gamble on a
    better offer coming later), OR (c) the opponent looks "stuck"
    (exploitation detection) so waiting longer is unlikely to help. Otherwise: reject, note the reason, and keep
    negotiating -- but remember this offer in case nothing better shows
    up before the deadline.

    Explainability: every accept/reject/hold decision
    prints WHY, so the transcript itself documents the agent's reasoning.
    """
    if not zopa_check(seller, buyer):
        if verbose:
            print("[v4] No possible agreement (ZOPA is empty). Stopping immediately.")
        result = _v4_result(seller, buyer, False, 0, None, None, [])
        if verbose:
            print_deal_summary(result, seller, buyer, label="v4 Utility-Based Result")
        return result

    s_price, s_war = seller.opening_price, seller.opening_warranty
    b_price, b_war = buyer.opening_price, buyer.opening_warranty
    history = []
    seller_view_of_buyer = OpponentModel()   # the seller watches the buyer's offers
    buyer_view_of_seller = OpponentModel()   # the buyer watches the seller's offers
    best_for_seller = None   # best acceptable buyer-offer seen so far: (price, war, utility, round)
    best_for_buyer = None    # best acceptable seller-offer seen so far
    if verbose:
        print_round_header()

    for r in range(1, max_rounds + 1):
        history.append((r, s_price, b_price))
        seller_view_of_buyer.observe(b_price)
        buyer_view_of_seller.observe(s_price)
        rounds_left = max_rounds - r

        note = ""

        # ---- Seller's decision about the buyer's current offer ----
        if seller.acceptable(b_price, b_war):
            u = seller.utility(b_price, b_war)
            if best_for_seller is None or u > best_for_seller[2]:
                best_for_seller = (b_price, b_war, u, r)
            good_enough = u >= patience_utility
            out_of_time = rounds_left <= 1
            opponent_stuck = seller_view_of_buyer.is_stalling()
            if good_enough or out_of_time or opponent_stuck:
                why = ("utility good enough" if good_enough else
                       "out of rounds" if out_of_time else "buyer appears stuck (stalling)")
                if verbose:
                    print_round_row(r, s_price, s_war, b_price, b_war,
                                     note=f"Seller ACCEPTS (utility={u:.2f}, {why})")
                result = _v4_result(seller, buyer, True, r, b_price, b_war, history)
                if verbose:
                    print_deal_summary(result, seller, buyer, label="v4 Utility-Based Result")
                return result
            else:
                note = f"Seller holds out (utility only {u:.2f}, {rounds_left} rounds left)"

        # ---- Buyer's decision about the seller's current offer ----
        if buyer.acceptable(s_price, s_war):
            u = buyer.utility(s_price, s_war)
            if best_for_buyer is None or u > best_for_buyer[2]:
                best_for_buyer = (s_price, s_war, u, r)
            good_enough = u >= patience_utility
            out_of_time = rounds_left <= 1
            opponent_stuck = buyer_view_of_seller.is_stalling()
            if good_enough or out_of_time or opponent_stuck:
                why = ("utility good enough" if good_enough else
                       "out of rounds" if out_of_time else "seller appears stuck (stalling)")
                if verbose:
                    print_round_row(r, s_price, s_war, b_price, b_war,
                                     note=f"Buyer ACCEPTS (utility={u:.2f}, {why})")
                result = _v4_result(seller, buyer, True, r, s_price, s_war, history)
                if verbose:
                    print_deal_summary(result, seller, buyer, label="v4 Utility-Based Result")
                return result
            else:
                note = f"Buyer holds out (utility only {u:.2f}, {rounds_left} rounds left)"

        frac = time_pressure_fraction(r, max_rounds)

        # Each agent concedes MORE on the issue it cares LESS about.
        # EXCEPTION: on the very last round, deadline pressure overrides
        # personal weighting completely (frac=1 on both issues) -- this
        # guarantees that if a ZOPA exists, both agents reach their hard
        # limits and the offers are mathematically forced to cross.
        if r == max_rounds:
            s_price_frac = s_war_frac = b_price_frac = b_war_frac = 1.0
        else:
            s_price_frac = frac * (1.0 - seller.w_price * 0.6)
            s_war_frac = frac * (1.0 - seller.w_warranty * 0.6)
            b_price_frac = frac * (1.0 - buyer.w_price * 0.6)
            b_war_frac = frac * (1.0 - buyer.w_warranty * 0.6)

        s_target_price = seller.opening_price - s_price_frac * (seller.opening_price - seller.min_price)
        s_target_war = seller.opening_warranty + s_war_frac * (seller.max_warranty - seller.opening_warranty)
        b_target_price = buyer.opening_price + b_price_frac * (buyer.max_price - buyer.opening_price)
        b_target_war = buyer.opening_warranty - b_war_frac * (buyer.opening_warranty - buyer.min_warranty)

        if r == max_rounds:
            s_price, s_war = seller.min_price, seller.max_warranty
            b_price, b_war = buyer.max_price, buyer.min_warranty
        else:
            s_plan = ucs_plan_concession(s_price, s_war, s_target_price, s_target_war)
            b_plan = ucs_plan_concession(b_price, b_war, b_target_price, b_target_war)
            s_price = max(s_plan["price"], seller.min_price)
            s_war = min(s_plan["warranty"], seller.max_warranty)
            b_price = min(b_plan["price"], buyer.max_price)
            b_war = max(b_plan["warranty"], buyer.min_warranty)

        if verbose:
            print_round_row(r, s_price, s_war, b_price, b_war, note=note)

    # Safety net: after the deadline round forces both agents to their
    # hard limits, do one final direct check -- this is what guarantees
    # that ANY existing ZOPA always converges to a deal (checked on 500
    # random scenarios in tests/test_negotiation.py). Only fall back to "best offer seen" in the
    # extremely unlikely case even this final check fails.
    if seller.acceptable(b_price, b_war):
        result = _v4_result(seller, buyer, True, max_rounds, b_price, b_war, history)
    elif buyer.acceptable(s_price, s_war):
        result = _v4_result(seller, buyer, True, max_rounds, s_price, s_war, history)
    elif best_for_seller:
        p, w, _, _ = best_for_seller
        result = _v4_result(seller, buyer, True, max_rounds, p, w, history)
    elif best_for_buyer:
        p, w, _, _ = best_for_buyer
        result = _v4_result(seller, buyer, True, max_rounds, p, w, history)
    else:
        result = _v4_result(seller, buyer, False, max_rounds, None, None, history)

    if verbose:
        print_deal_summary(result, seller, buyer, label="v4 Utility-Based Result")
    return result


# ============================================================================
# SECTION 6 -- v5 : LEARNING NEGOTIATOR
# ============================================================================
"""
NEW COMPONENT: the agent plays MANY negotiation sessions in a row
(against a slightly different opponent each time) and ADJUSTS its own
strategy between sessions based on how the last session went.

The seller has a fixed TRUE COST of 200 (what the item really costs it)
and always opens at 380. What it LEARNS is its reservation price -- the
lowest price it will accept (the min_price it negotiates with). It
starts at 254.

LEARNING RULE (simple and explainable), applied after every session:
    - Deal reached -> raise the reservation by 4 (ask for more next time).
    - No deal      -> lower the reservation by 15 (be more flexible).
    The reservation always stays between 200 (true cost) and 370.

PROFIT of a session = (price - 200) / (380 - 200), or 0 with no deal.
It is measured against the fixed true cost, not the changing
reservation, so sessions (and learning vs. no learning) are comparable.
"""

V5_TRUE_COST = 200
V5_OPENING_PRICE = 380
V5_START_RESERVATION = 254
V5_MIN_RESERVATION, V5_MAX_RESERVATION = 200, 370
V5_STEP_UP, V5_STEP_DOWN = 4, 15


def v5_profit(price):
    """Normalized profit against the seller's fixed true cost (0 = no deal)."""
    if price is None:
        return 0.0
    return (price - V5_TRUE_COST) / (V5_OPENING_PRICE - V5_TRUE_COST)


def negotiate_v5_learning(num_sessions=10, seed=7, learn=True, verbose=True):
    """Play `num_sessions` v4 negotiations against random buyers drawn from
    random.Random(seed). With learn=False the reservation stays at 254
    (the no-learning baseline); the opponents are identical either way."""
    rng = random.Random(seed)
    reservation = V5_START_RESERVATION
    results = []

    for session in range(1, num_sessions + 1):
        buyer_max = rng.randint(300, 340)
        seller = Seller(min_price=reservation, opening_price=V5_OPENING_PRICE,
                        max_warranty=rng.randint(9, 14), opening_warranty=0,
                        w_price=0.7, w_warranty=0.3)
        buyer = Buyer(max_price=buyer_max, opening_price=220,
                      min_warranty=rng.randint(3, 8), opening_warranty=18,
                      w_price=0.5, w_warranty=0.5)

        deal = negotiate_v4(seller, buyer, max_rounds=15, verbose=False)
        profit = v5_profit(deal["price"] if deal["success"] else None)
        results.append({"session": session, "success": deal["success"], "rounds": deal["rounds"],
                        "price": deal["price"], "warranty": deal["warranty"],
                        "reservation": reservation, "profit": profit})

        if verbose:
            status = "SUCCESS" if deal["success"] else "FAILED "
            print(f"[v5] Session {session:2d}: {status} | rounds={deal['rounds']:2d} "
                  f"| reservation={reservation} | profit={profit:.2f}")

        if learn:
            step = V5_STEP_UP if deal["success"] else -V5_STEP_DOWN
            reservation = min(V5_MAX_RESERVATION, max(V5_MIN_RESERVATION, reservation + step))

    return results


# ============================================================================
# SECTION 7 -- VISUALIZATION (optional polish)
# ============================================================================

def plot_price_convergence(history, save_path="price_convergence.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rounds = [h[0] for h in history]
    seller_prices = [h[1] for h in history]
    buyer_prices = [h[2] for h in history]

    plt.figure(figsize=(7, 4.5))
    plt.plot(rounds, seller_prices, marker="o", label="Seller offer", color="#1b2a4a")
    plt.plot(rounds, buyer_prices, marker="o", label="Buyer offer", color="#a9762f")
    plt.xlabel("Round")
    plt.ylabel("Price")
    plt.title("Price Convergence Over Rounds (v4 Utility-Based Negotiator)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def plot_learning_progress(results, save_path="learning_progress.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sessions = [r["session"] for r in results]
    profits = [r["profit"] for r in results]
    reservations = [r["reservation"] for r in results]

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.bar(sessions, profits, color="#1b2a4a", alpha=0.7, label="Profit (0 = no deal)")
    ax1.set_xlabel("Session")
    ax1.set_ylabel("Profit vs. true cost (0-1)")
    ax1.set_ylim(0, 1)

    ax2 = ax1.twinx()
    ax2.plot(sessions, reservations, color="#a9762f", marker="o", linewidth=2,
             label="Reservation price")
    ax2.set_ylabel("Reservation price ($)")
    ax2.set_ylim(V5_MIN_RESERVATION - 10, V5_MAX_RESERVATION + 10)

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper left", fontsize=8)

    fig.suptitle("v5 Learning Negotiator: Profit & Reservation Price Across Sessions")
    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def plot_sensitivity_analysis(seller_template, buyer_template, save_path="sensitivity_analysis.png"):
    """
    Sensitivity analysis: re-runs the SAME deal several times, changing
    only the seller's w_price weight (0.1 -> 0.9), and plots how the final
    price and number of rounds change.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    weights = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    final_prices, rounds_taken = [], []

    for w in weights:
        seller = Seller(min_price=seller_template.min_price,
                         opening_price=seller_template.opening_price,
                         max_warranty=seller_template.max_warranty,
                         opening_warranty=seller_template.opening_warranty,
                         w_price=w, w_warranty=1 - w)
        buyer = Buyer(max_price=buyer_template.max_price,
                      opening_price=buyer_template.opening_price,
                      min_warranty=buyer_template.min_warranty,
                      opening_warranty=buyer_template.opening_warranty,
                      w_price=buyer_template.w_price, w_warranty=buyer_template.w_warranty)
        result = negotiate_v4(seller, buyer, max_rounds=15, verbose=False)
        final_prices.append(result["price"] if result["success"] else None)
        rounds_taken.append(result["rounds"])

    from matplotlib.ticker import MaxNLocator

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 5.5), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(weights, final_prices, marker="o", color="#1b2a4a", linewidth=2)
    ax1.set_ylabel("Final agreed price ($)")
    ax1.grid(alpha=0.3)

    ax2.plot(weights, rounds_taken, marker="s", color="#a9762f", linewidth=2)
    ax2.set_ylabel("Rounds taken")
    ax2.set_xlabel("Seller's importance weight on PRICE (w_price)")
    ax2.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax2.set_ylim(min(rounds_taken) - 1, max(rounds_taken) + 1)
    ax2.grid(alpha=0.3)

    fig.suptitle("Sensitivity Analysis: Effect of Seller's Price-Weight on the Outcome")
    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")
    return {"weights": weights, "final_prices": final_prices, "rounds_taken": rounds_taken}


# ============================================================================
# SECTION 7b -- BENCHMARK TABLE (compare v1-v4 on the SAME deal)
# ============================================================================
"""
Runs v1, v2, v3 and v4 on the EXACT same seller/buyer limits and prints
one comparison table, so the versions can be compared side by side.
"""

def run_benchmark(seller_template, buyer_template, max_rounds=15):
    def fresh_seller():
        return Seller(seller_template.min_price, seller_template.opening_price,
                      seller_template.max_warranty, seller_template.opening_warranty,
                      seller_template.w_price, seller_template.w_warranty)

    def fresh_buyer():
        return Buyer(buyer_template.max_price, buyer_template.opening_price,
                     buyer_template.min_warranty, buyer_template.opening_warranty,
                     buyer_template.w_price, buyer_template.w_warranty)

    rows = []

    r1 = negotiate_v1(fresh_seller(), fresh_buyer(), max_rounds=max_rounds, verbose=False)
    rows.append(("v1 Simple Reflex", r1["success"], r1["rounds"], r1.get("price"), None, None, None))

    r2 = negotiate_v2(fresh_seller(), fresh_buyer(), max_rounds=max_rounds, verbose=False)
    rows.append(("v2 Model-Based", r2["success"], r2["rounds"], r2.get("price"), None, None, None))

    r3 = negotiate_v3(fresh_seller(), fresh_buyer(), max_rounds=max_rounds, verbose=False)
    rows.append(("v3 Goal-Based (UCS)", r3["success"], r3["rounds"], r3.get("price"), r3.get("warranty"), None, None))

    s4, b4 = fresh_seller(), fresh_buyer()
    r4 = negotiate_v4(s4, b4, max_rounds=max_rounds, verbose=False)
    rows.append(("v4 Utility-Based", r4["success"], r4["rounds"], r4.get("price"), r4.get("warranty"),
                 r4.get("seller_utility"), r4.get("buyer_utility")))

    if RICH_AVAILABLE:
        table = Table(title="BENCHMARK — same deal, all 4 negotiator versions compared",
                      box=rich_box.ROUNDED, header_style="bold white on #1B2A4A",
                      title_style="bold gold3")
        table.add_column("Version", style="bold")
        table.add_column("Result", justify="center")
        table.add_column("Rounds", justify="center")
        table.add_column("Price", justify="right")
        table.add_column("Warranty", justify="right")
        table.add_column("Seller U", justify="right")
        table.add_column("Buyer U", justify="right")
        for name, success, rounds, price, warranty, s_util, b_util in rows:
            result_txt = "[bold green]SUCCESS[/bold green]" if success else "[bold red]FAILED[/bold red]"
            price_txt = f"{price:,.0f}$" if price is not None else "-"
            war_txt = f"{warranty:.0f} mo" if warranty is not None else "-"
            s_util_txt = f"{s_util:.2f}" if s_util is not None else "-"
            b_util_txt = f"{b_util:.2f}" if b_util is not None else "-"
            table.add_row(name, result_txt, str(rounds), price_txt, war_txt, s_util_txt, b_util_txt)
        console.print()
        console.print(table)
        return rows

    print()
    print("=" * 78)
    print(" BENCHMARK: same deal, all 4 negotiator versions compared")
    print("=" * 78)
    header = (f"{'Version':<22}{'Result':<10}{'Rounds':<9}{'Price':<10}{'Warranty':<11}"
              f"{'Seller U':<10}{'Buyer U':<8}")
    print(header)
    print("-" * len(header))
    for name, success, rounds, price, warranty, s_util, b_util in rows:
        result_txt = "SUCCESS" if success else "FAILED"
        price_txt = f"{price:,.0f}$" if price is not None else "-"
        war_txt = f"{warranty:.0f} mo" if warranty is not None else "-"
        s_util_txt = f"{s_util:.2f}" if s_util is not None else "-"
        b_util_txt = f"{b_util:.2f}" if b_util is not None else "-"
        print(f"{name:<22}{result_txt:<10}{rounds:<9}{price_txt:<10}{war_txt:<11}"
              f"{s_util_txt:<10}{b_util_txt:<8}")
    print("=" * 78)
    return rows


# ============================================================================
# SECTION 7c -- CSV EXPORT (v5 session results)
# ============================================================================

def export_v5_results_csv(results, save_path="learning_sessions.csv"):
    import csv
    with open(save_path, "w", newline="") as f:
        writer = csv.writer(f)
        fields = ["session", "success", "rounds", "price", "warranty", "reservation", "profit"]
        writer.writerow(fields)
        for r in results:
            writer.writerow([r[field] for field in fields])
    print(f"Saved: {save_path}")


# ============================================================================
# SECTION 8 -- INTERACTIVE MODE (type in your own deal numbers)
# ============================================================================
"""
Lets the PERSON RUNNING THE PROGRAM type in the negotiation numbers
instead of using the hard-coded demo values. Press Enter on any question
to keep the suggested default (shown in brackets).
"""

def validate_inputs(seller=None, buyer=None):
    """Return a list of error messages for the given seller and/or buyer
    (empty when everything is valid). Pure: no input or output."""
    errors = []
    for name, agent in (("Seller", seller), ("Buyer", buyer)):
        if agent is None:
            continue
        for label, w in (("price", agent.w_price), ("warranty", agent.w_warranty)):
            if not 0.0 <= w <= 1.0:
                errors.append(f"{name}: importance weight on {label} must be between 0.0 and 1.0 (got {w:g}).")
        for label, value in vars(agent).items():
            if not label.startswith("w_") and value < 0:
                errors.append(f"{name}: {label.replace('_', ' ')} must be 0 or more (got {value:g}).")
    if seller is not None:
        if seller.opening_price < seller.min_price:
            errors.append("Seller: opening price must be at least the lowest acceptable price.")
        if seller.opening_warranty > seller.max_warranty:
            errors.append("Seller: opening warranty must not exceed the most warranty offered.")
    if buyer is not None:
        if buyer.opening_price > buyer.max_price:
            errors.append("Buyer: opening price must not exceed the highest price the buyer will pay.")
        if buyer.opening_warranty < buyer.min_warranty:
            errors.append("Buyer: opening warranty ask must be at least the least warranty needed.")
    return errors


def show_input_error(message):
    if RICH_AVAILABLE:
        console.print(f"  [bold red]{message}[/bold red]")
    else:
        print(f"  ({message})")


def ask_number(prompt, default, is_float=False, min_value=None, max_value=None):
    """Ask for a number. Enter keeps the default and a non-number falls back
    to the default; a number outside [min_value, max_value] is asked again."""
    while True:
        if RICH_AVAILABLE:
            raw = Prompt.ask(f"[bold steel_blue1]?[/bold steel_blue1] {prompt}",
                              default=str(default))
        else:
            raw = input(f"{prompt} [{default}]: ").strip()
        if raw == "":
            return default
        try:
            value = float(raw) if is_float else int(raw)
        except ValueError:
            if RICH_AVAILABLE:
                console.print(f"  [bold red]Not a valid number, using default {default}[/bold red]")
            else:
                print("  (not a valid number, using default)")
            return default
        if (min_value is not None and value < min_value) or (max_value is not None and value > max_value):
            low = "" if min_value is None else f"at least {min_value}"
            high = "" if max_value is None else f"at most {max_value}"
            show_input_error(f"Out of range: must be {' and '.join(x for x in (low, high) if x)}. Try again.")
            continue
        if RICH_AVAILABLE:
            console.print(f"  [dim]-> using[/dim] [bold green]{value}[/bold green]")
        return value


def get_seller_from_input():
    if RICH_AVAILABLE:
        console.print()
        console.print(Panel("[bold]SELLER limits[/bold]", border_style="steel_blue1",
                             box=rich_box.ROUNDED, width=58))
    else:
        print("\n--- SELLER limits ---")
    min_price, opening_price, max_warranty, opening_warranty, w_price = 200, 400, 6, 0, 0.6
    while True:
        min_price = ask_number("Lowest price the seller will accept", min_price, min_value=0)
        opening_price = ask_number("Seller's opening (starting) price", opening_price, min_value=0)
        max_warranty = ask_number("Most warranty months the seller will offer", max_warranty, min_value=0)
        opening_warranty = ask_number("Seller's opening (starting) warranty offer", opening_warranty, min_value=0)
        w_price = ask_number("Seller's importance weight on PRICE (0.0-1.0)", w_price, is_float=True,
                             min_value=0.0, max_value=1.0)
        seller = Seller(min_price=min_price, opening_price=opening_price,
                        max_warranty=max_warranty, opening_warranty=opening_warranty,
                        w_price=w_price, w_warranty=1 - w_price)
        errors = validate_inputs(seller=seller)
        if not errors:
            return seller
        for message in errors:
            show_input_error(message)
        show_input_error("Please enter the seller's numbers again (Enter keeps your last answer).")


def get_buyer_from_input():
    if RICH_AVAILABLE:
        console.print()
        console.print(Panel("[bold]BUYER limits[/bold]", border_style="dark_orange",
                             box=rich_box.ROUNDED, width=58))
    else:
        print("\n--- BUYER limits ---")
    max_price, opening_price, min_warranty, opening_warranty, w_price = 350, 150, 3, 18, 0.5
    while True:
        max_price = ask_number("Highest price the buyer will pay", max_price, min_value=0)
        opening_price = ask_number("Buyer's opening (starting) price", opening_price, min_value=0)
        min_warranty = ask_number("Least warranty months the buyer needs", min_warranty, min_value=0)
        opening_warranty = ask_number("Buyer's opening (starting) warranty ask", opening_warranty, min_value=0)
        w_price = ask_number("Buyer's importance weight on PRICE (0.0-1.0)", w_price, is_float=True,
                             min_value=0.0, max_value=1.0)
        buyer = Buyer(max_price=max_price, opening_price=opening_price,
                      min_warranty=min_warranty, opening_warranty=opening_warranty,
                      w_price=w_price, w_warranty=1 - w_price)
        errors = validate_inputs(buyer=buyer)
        if not errors:
            return buyer
        for message in errors:
            show_input_error(message)
        show_input_error("Please enter the buyer's numbers again (Enter keeps your last answer).")


def run_interactive():
    if RICH_AVAILABLE:
        console.print(Panel(
            "[bold]INTERACTIVE MODE[/bold] -- type your own deal numbers\n"
            "[dim]Press Enter on any question to keep the suggested default.[/dim]",
            border_style="gold3", box=rich_box.DOUBLE, width=68))
    else:
        print("=" * 72)
        print(" INTERACTIVE MODE -- type your own deal numbers")
        print(" (press Enter on any question to keep the default shown in [ ])")
        print("=" * 72)

    seller = get_seller_from_input()
    buyer = get_buyer_from_input()

    if RICH_AVAILABLE:
        console.print()
        with console.status("[bold gold3]Checking ZOPA (is a deal even possible)...[/bold gold3]", spinner="dots"):
            zopa_ok = zopa_check(seller, buyer)
        if zopa_ok:
            console.print("[bold green]✔ POSSIBLE[/bold green] — a deal can mathematically be reached. Starting negotiation...\n")
        else:
            console.print("[bold red]✘ IMPOSSIBLE[/bold red] — these limits do not overlap.\n")
    else:
        print("\nZOPA check (is a deal even mathematically possible)... ", end="")
        if zopa_check(seller, buyer):
            print("POSSIBLE - starting negotiation.\n")
        else:
            print("IMPOSSIBLE - these limits do not overlap.\n")

    negotiate_v4(seller, buyer, max_rounds=15, verbose=True)

    if RICH_AVAILABLE:
        extra = Prompt.ask(
            "\n[bold]Also run[/bold]: [steel_blue1](b)[/steel_blue1]enchmark table, "
            "[dark_orange](s)[/dark_orange]ensitivity chart, or nothing",
            choices=["b", "s", "n"], default="n")
    else:
        extra = input(
            "\nAlso run: (b)enchmark table comparing v1-v4, "
            "(s)ensitivity analysis chart, (n)othing else? [n]: "
        ).strip().lower()
    if extra == "b":
        run_benchmark(seller, buyer)
    elif extra == "s":
        plot_sensitivity_analysis(seller, buyer)


# ============================================================================
# SECTION 9 -- DEMO / MAIN
# ============================================================================

if __name__ == "__main__":
    if RICH_AVAILABLE:
        console.print(Panel(
            "[bold gold3]Intelligent Negotiation Agent[/bold gold3]\n"
            "[dim]Two agents negotiating price and warranty[/dim]",
            box=rich_box.DOUBLE, border_style="gold3", width=68))
        mode = Prompt.ask(
            "[bold]i[/bold] = interactive mode (type your own numbers)   "
            "[bold]Enter[/bold] = run automatic demo",
            default="")
    else:
        mode = input(
            "Type 'i' + Enter for INTERACTIVE mode (type your own numbers),\n"
            "or just press Enter to run the automatic demo of all 5 versions: "
        )
    mode = mode.strip().lower()

    if mode == "i":
        run_interactive()
        raise SystemExit


    print("=" * 72)
    print(" DEMO 1: v1 Simple Reflex Negotiator (single issue: price only)")
    print("=" * 72)
    seller1 = Seller(min_price=200, opening_price=400, max_warranty=6, opening_warranty=0)
    buyer1 = Buyer(max_price=350, opening_price=150, min_warranty=0, opening_warranty=12)
    negotiate_v1(seller1, buyer1)

    print("\n" + "=" * 72)
    print(" DEMO 2: v2 Model-Based Negotiator (opponent model decides when to accept)")
    print("=" * 72)
    negotiate_v2(seller1, buyer1)

    print("\n" + "=" * 72)
    print(" DEMO 3: v3 Goal-Based Negotiator (real UCS planning, 2 issues)")
    print("=" * 72)
    seller3 = Seller(min_price=200, opening_price=400, max_warranty=6, opening_warranty=0)
    buyer3 = Buyer(max_price=350, opening_price=150, min_warranty=3, opening_warranty=18)
    negotiate_v3(seller3, buyer3)

    print("\n" + "=" * 72)
    print(" DEMO 4: v4 Utility-Based Negotiator (weighted trade-offs)")
    print("=" * 72)
    seller4 = Seller(min_price=200, opening_price=400, max_warranty=6, opening_warranty=0,
                      w_price=0.8, w_warranty=0.2)     # cares much more about price
    buyer4 = Buyer(max_price=350, opening_price=150, min_warranty=3, opening_warranty=18,
                    w_price=0.4, w_warranty=0.6)        # cares more about warranty
    result4 = negotiate_v4(seller4, buyer4)
    plot_price_convergence(result4["history"])

    print("\n" + "=" * 72)
    print(" DEMO 5: v5 Learning Negotiator (30 sessions, strategy adapts)")
    print("=" * 72)
    results5 = negotiate_v5_learning(num_sessions=30)
    baseline5 = negotiate_v5_learning(num_sessions=30, learn=False, verbose=False)
    avg_learn = statistics.mean(r["profit"] for r in results5)
    avg_base = statistics.mean(r["profit"] for r in baseline5)
    print(f"Average profit over 30 sessions: with learning {avg_learn:.2f} "
          f"vs. without learning {avg_base:.2f} (same opponents, seed 7)")
    plot_learning_progress(results5)
    export_v5_results_csv(results5)

    print("\n" + "=" * 72)
    print(" DEMO 6b: Benchmark table (v1-v4 on the same deal)")
    print("=" * 72)
    run_benchmark(seller4, buyer4)

    print("\n" + "=" * 72)
    print(" DEMO 6c: Sensitivity analysis (effect of seller's price-weight)")
    print("=" * 72)
    plot_sensitivity_analysis(seller4, buyer4)

    print("\n" + "=" * 72)
    print(" DEMO 6: ZOPA failure case (mathematically impossible deal)")
    print("=" * 72)
    seller_fail = Seller(min_price=500, opening_price=700, max_warranty=6, opening_warranty=0)
    buyer_fail = Buyer(max_price=300, opening_price=150, min_warranty=0, opening_warranty=12)
    negotiate_v1(seller_fail, buyer_fail)
