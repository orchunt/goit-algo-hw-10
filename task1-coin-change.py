"""Giving change with a greedy algorithm and with dynamic programming.

Two functions solve the same problem for the coin set [50, 25, 10, 5, 2, 1]:

* `find_coins_greedy` takes as many of the largest denomination as fit, then
  moves on. O(k) for k denominations - it does not depend on the amount at all.
  The answer is optimal only if the coin system is canonical.

* `find_min_coins` fills `best[s]` = the least number of coins for every sum
  `s` from 1 to the requested amount, and reconstructs the answer through the
  remembered last coin. O(amount * k) time and O(amount) memory - always
  optimal, for any coin set.

The two agree on this particular set because it is canonical. That is verified
here rather than assumed: by the Kozen-Zaks bound, if a greedy counterexample
exists at all, the smallest one is below the sum of the two largest
denominations, so checking every amount up to 50 + 25 is a complete proof.
`demo_non_canonical` shows a set where greedy does fail.

Usage:
    python task1-coin-change.py
    python task1-coin-change.py --amount 113
    python task1-coin-change.py --benchmark
"""

import argparse
import time

COINS = [50, 25, 10, 5, 2, 1]


def _validate(amount):
    if not isinstance(amount, int) or isinstance(amount, bool):
        raise TypeError("amount must be an integer number of the smallest unit")
    if amount < 0:
        raise ValueError("amount must not be negative")


# ==================================================================== greedy
def find_coins_greedy(amount, coins=COINS):
    """Take as many of the biggest coin as fit, then the next one, and so on.

    Returns {denomination: count}, largest denomination first. Runs in O(k) -
    one division per denomination - so the amount influences only the size of
    the numbers, not the number of steps.
    """
    _validate(amount)

    result = {}
    remainder = amount
    for coin in sorted(coins, reverse=True):
        if remainder >= coin:
            count, remainder = divmod(remainder, coin)
            result[coin] = count
        if remainder == 0:
            break

    if remainder:
        raise ValueError(f"amount {amount} cannot be paid with {coins}")
    return result


# ======================================================== dynamic programming
def find_min_coins(amount, coins=COINS):
    """Minimal number of coins for the amount, by dynamic programming.

    `best[s]` is the fewest coins summing to `s`, built bottom-up from
    `best[s] = 1 + min(best[s - coin])` over all coins that fit. `last[s]`
    remembers which coin achieved that minimum, which is what makes the answer
    reconstructible without storing a set per sum.
    """
    _validate(amount)
    if amount == 0:
        return {}

    unreachable = amount + 1                      # larger than any real answer
    best = [0] + [unreachable] * amount
    last = [0] * (amount + 1)

    for current in range(1, amount + 1):
        for coin in coins:
            if coin <= current and best[current - coin] + 1 < best[current]:
                best[current] = best[current - coin] + 1
                last[current] = coin

    if best[amount] == unreachable:
        raise ValueError(f"amount {amount} cannot be paid with {coins}")

    result = {}
    remainder = amount
    while remainder:
        coin = last[remainder]
        result[coin] = result.get(coin, 0) + 1
        remainder -= coin
    return dict(sorted(result.items()))


# =================================================================== checking
def coin_count(selection):
    return sum(selection.values())


def verify_greedy_is_optimal(coins=COINS):
    """Prove the greedy result is optimal for every amount with this coin set.

    Kozen-Zaks: for a coin system containing 1, if greedy is ever suboptimal,
    the smallest such amount is strictly below the sum of the two largest
    denominations. Checking every amount up to that bound therefore settles the
    question for all amounts, not just the tested ones.
    """
    ordered = sorted(coins, reverse=True)
    bound = ordered[0] + ordered[1]
    failures = []
    for amount in range(1, bound + 1):
        greedy = coin_count(find_coins_greedy(amount, coins))
        optimal = coin_count(find_min_coins(amount, coins))
        if greedy != optimal:
            failures.append((amount, greedy, optimal))
    return bound, failures


def demo_non_canonical():
    """A coin set where greedy loses - to show the difference is real."""
    coins = [25, 10, 1]
    amount = 30
    greedy = find_coins_greedy(amount, coins)
    optimal = find_min_coins(amount, coins)
    print(f"Набір {coins}, сума {amount}:")
    print(f"  жадібний: {greedy} → {coin_count(greedy)} монет")
    print(f"  ДП:       {optimal} → {coin_count(optimal)} монет")
    print("  → жадібний бере 25 і добиває одиницями, ДП знаходить 10+10+10")


# ================================================================= benchmarks
def measure(function, amount, repeats=1):
    start = time.perf_counter()
    for _ in range(repeats):
        function(amount)
    return (time.perf_counter() - start) / repeats


def benchmark(amounts, coins=COINS):
    """Time both functions on growing amounts."""
    print(f"{'сума':>10} {'жадібний, мс':>15} {'ДП, мс':>13} {'у скільки разів':>17}")
    for amount in amounts:
        repeats = 1000 if amount <= 10_000 else 10
        greedy_time = measure(lambda value: find_coins_greedy(value, coins),
                              amount, repeats)
        dp_repeats = 100 if amount <= 10_000 else 1
        dp_time = measure(lambda value: find_min_coins(value, coins),
                          amount, dp_repeats)
        ratio = dp_time / greedy_time if greedy_time else float("inf")
        print(f"{amount:>10} {greedy_time * 1000:>15.5f} {dp_time * 1000:>13.3f} "
              f"{ratio:>17,.0f}")


# ====================================================================== demo
def parse_args():
    parser = argparse.ArgumentParser(
        description="Видача решти: жадібний алгоритм і динамічне програмування")
    parser.add_argument("--amount", type=int, default=113,
                        help="сума решти (типово 113)")
    parser.add_argument("--benchmark", action="store_true",
                        help="виміряти час виконання на зростаючих сумах")
    return parser.parse_args()


def main():
    args = parse_args()

    print("=== Завдання 1. Видача решти ===\n")
    print("номінали:", COINS)
    print(f"\nСума {args.amount}:")
    greedy = find_coins_greedy(args.amount)
    optimal = find_min_coins(args.amount)
    print(f"  find_coins_greedy → {greedy} ({coin_count(greedy)} монет)")
    print(f"  find_min_coins    → {optimal} ({coin_count(optimal)} монет)")
    print("  результати збігаються"
          if coin_count(greedy) == coin_count(optimal)
          else "  результати різні")

    print("\n--- Крайні випадки ---")
    for amount in (0, 1, 3, 4, 49, 99):
        print(f"  {amount:>3}: жадібний {find_coins_greedy(amount)} | "
              f"ДП {find_min_coins(amount)}")

    print("\n--- Чи завжди жадібний оптимальний на цьому наборі ---")
    bound, failures = verify_greedy_is_optimal()
    if failures:
        print(f"  ні: знайдено {len(failures)} розбіжностей, перша - {failures[0]}")
    else:
        print(f"  так: перевірено всі суми 1..{bound}, розбіжностей немає.")
        print("  За теоремою Козена-Закса цього достатньо для всіх сум: "
              "найменший контрприклад, якби він існував,")
        print(f"  був би меншим за {bound} (сума двох найбільших номіналів).")

    print("\n--- Коли жадібний помиляється ---")
    demo_non_canonical()

    if args.benchmark:
        print("\n--- Час виконання ---")
        benchmark([100, 1_000, 10_000, 100_000, 1_000_000])

    print("\nСкладність: жадібний O(k) незалежно від суми; "
          "ДП O(сума · k) за часом і O(сума) за пам'яттю.")


if __name__ == "__main__":
    main()
