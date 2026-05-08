"""
Visualize MNL car-market demand.

This script shows that the cheapest car is not necessarily the most chosen car
in a differentiated-products MNL market.

Run:
    python plot_car_market_mnl_explained.py
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


def mnl_quantities(
    alpha: np.ndarray,
    prices: np.ndarray,
    beta: float,
    market_size: float,
    outside_utility: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute MNL utilities, market shares, and quantities.

    Utility:
        u_i = alpha_i - beta * p_i

    Market share:
        s_i = exp(u_i) / (exp(u_0) + sum_j exp(u_j))

    Quantity:
        q_i = M * s_i
    """
    utilities = alpha - beta * prices

    exp_products = np.exp(utilities)
    exp_outside = np.exp(outside_utility)

    denominator = exp_outside + np.sum(exp_products)
    shares = exp_products / denominator
    quantities = market_size * shares

    return utilities, shares, quantities

def firm_profits(
    alpha: np.ndarray,
    prices: np.ndarray,
    beta: float,
    market_size: float,
    outside_utility: float,
    marginal_costs: np.ndarray,
) -> np.ndarray:
    _, _, quantities = mnl_quantities(
        alpha=alpha,
        prices=prices,
        beta=beta,
        market_size=market_size,
        outside_utility=outside_utility,
    )
    return (prices - marginal_costs) * quantities


def best_response_for_firm(
    firm_idx: int,
    alpha: np.ndarray,
    prices: np.ndarray,
    price_grid: np.ndarray,
    beta: float,
    market_size: float,
    outside_utility: float,
    marginal_costs: np.ndarray,
) -> tuple[float, float]:
    """
    Given rival prices, find the price that maximizes firm_idx's profit.
    """
    candidate_profits = []

    for candidate_price in price_grid:
        test_prices = prices.copy()
        test_prices[firm_idx] = candidate_price

        profits = firm_profits(
            alpha=alpha,
            prices=test_prices,
            beta=beta,
            market_size=market_size,
            outside_utility=outside_utility,
            marginal_costs=marginal_costs,
        )

        candidate_profits.append(profits[firm_idx])

    candidate_profits = np.array(candidate_profits)
    best_idx = int(np.argmax(candidate_profits))

    return float(price_grid[best_idx]), float(candidate_profits[best_idx])


def deviation_table(
    firms: np.ndarray,
    alpha: np.ndarray,
    prices: np.ndarray,
    price_grid: np.ndarray,
    beta: float,
    market_size: float,
    outside_utility: float,
    marginal_costs: np.ndarray,
    price_scale: float,
) -> None:
    """
    Print whether each firm has a profitable unilateral price deviation.
    """
    current_profits = firm_profits(
        alpha=alpha,
        prices=prices,
        beta=beta,
        market_size=market_size,
        outside_utility=outside_utility,
        marginal_costs=marginal_costs,
    )

    print("\nUnilateral deviation incentives")
    print("-------------------------------")

    for i, firm in enumerate(firms):
        best_price, best_profit = best_response_for_firm(
            firm_idx=i,
            alpha=alpha,
            prices=prices,
            price_grid=price_grid,
            beta=beta,
            market_size=market_size,
            outside_utility=outside_utility,
            marginal_costs=marginal_costs,
        )

        gain = best_profit - current_profits[i]

        print(
            f"{firm:12s} | "
            f"current price = EUR {prices[i] * price_scale:8,.0f} | "
            f"best response = EUR {best_price * price_scale:8,.0f} | "
            f"current profit = {current_profits[i]:8.3f} | "
            f"best profit = {best_profit:8.3f} | "
            f"gain from deviation = {gain:8.3f}"
        )

def iterate_best_responses(
    alpha: np.ndarray,
    initial_prices: np.ndarray,
    price_grid: np.ndarray,
    beta: float,
    market_size: float,
    outside_utility: float,
    marginal_costs: np.ndarray,
    max_iter: int = 200,
    tolerance: float = 1e-6,
) -> np.ndarray:
    """
    Approximate a simultaneous-price Nash equilibrium using iterated best responses.
    """
    prices = initial_prices.copy()

    for _ in range(max_iter):
        old_prices = prices.copy()

        for i in range(len(prices)):
            best_price, _ = best_response_for_firm(
                firm_idx=i,
                alpha=alpha,
                prices=prices,
                price_grid=price_grid,
                beta=beta,
                market_size=market_size,
                outside_utility=outside_utility,
                marginal_costs=marginal_costs,
            )
            prices[i] = best_price

        if np.max(np.abs(prices - old_prices)) < tolerance:
            break

    return prices

def plot_deviation_gains(
    firms: np.ndarray,
    alpha: np.ndarray,
    prices: np.ndarray,
    price_grid: np.ndarray,
    beta: float,
    market_size: float,
    outside_utility: float,
    marginal_costs: np.ndarray,
    price_scale: float,
    filename: str,
) -> None:
    current_profits = firm_profits(
        alpha=alpha,
        prices=prices,
        beta=beta,
        market_size=market_size,
        outside_utility=outside_utility,
        marginal_costs=marginal_costs,
    )

    gains = []
    best_prices = []

    for i in range(len(firms)):
        best_price, best_profit = best_response_for_firm(
            firm_idx=i,
            alpha=alpha,
            prices=prices,
            price_grid=price_grid,
            beta=beta,
            market_size=market_size,
            outside_utility=outside_utility,
            marginal_costs=marginal_costs,
        )

        gains.append(best_profit - current_profits[i])
        best_prices.append(best_price)

    gains = np.array(gains)
    best_prices = np.array(best_prices)

    x = np.arange(len(firms))

    plt.figure(figsize=(13, 6))
    plt.bar(x, gains)

    plt.xticks(x, firms, rotation=25, ha="right")
    plt.ylabel("Profit gain from best unilateral deviation")
    plt.title("Incentive to deviate from current prices")

    for i in x:
        label = (
            f"current: EUR {prices[i] * price_scale:,.0f}\n"
            f"best: EUR {best_prices[i] * price_scale:,.0f}\n"
            f"gain: {gains[i]:.3f}"
        )

        plt.text(
            i,
            gains[i] + max(gains.max() * 0.03, 0.01),
            label,
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.axhline(0.0, linewidth=1)
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.show()

def euro_price(normalized_price: float, scale: float = 200_000.0) -> float:
    """Convert normalized model price to euro price."""
    return normalized_price * scale


def main() -> None:
    # ---------------------------------------------------------------------
    # Market parameters
    # ---------------------------------------------------------------------
    firms = np.array(
        [
            "Apex Motors",
            "Zenith Auto",
            "NordAuto",
            "Terra Motors",
            "Voltis",
        ]
    )

    products = np.array(
        [
            "Executive EV Sedan",
            "Sport GT EV",
            "Family EV SUV",
            "Utility EV Pickup",
            "City EV Compact",
        ]
    )

    cars = [
        [1, "Apex Motors", "Executive EV Sedan", 0.80, 0.75, 0.55, 0.60, 0.75],
        [2, "Zenith Auto", "Sport GT EV", 0.70, 0.60, 0.95, 0.35, 0.35],
        [3, "NordAuto", "Family EV SUV", 0.45, 0.65, 0.30, 0.60, 0.95],
        [4, "Terra Motors", "Utility EV Pickup", 0.55, 0.70, 0.35, 0.45, 0.90],
        [5, "Voltis", "City EV Compact", 0.35, 0.40, 0.20, 0.85, 0.65],
    ]

    theta = [0.50, 0.70, 0.35, 0.30, 0.25]

    alpha = [
        sum(value * weight for value, weight in zip(car[3:], theta))
        for car in cars
    ]

    market_size = 1000.0
    beta = 10.0
    outside_utility = 0.0
    marginal_cost = 0.15
    marginal_costs = np.full(len(firms), marginal_cost)
    price_scale = 200_000.0

    euro_cost = marginal_cost * price_scale

    # ---------------------------------------------------------------------
    # simulation price grid
    # ---------------------------------------------------------------------
    simulation_price_grid = np.linspace(0.15, 0.45, 250)

    print("\nRecommended simulation price grid")
    print("---------------------------------")
    for p in simulation_price_grid:
        print(f"{p:.3f} = EUR {p * price_scale:,.0f}")

    # ---------------------------------------------------------------------
    # Fixed-price scenario
    # Voltis is cheaper than Apex, but Apex still sells more.
    # ---------------------------------------------------------------------
    prices = np.array(
        [
            0.325,  # Apex Motors: EUR 65,000
            0.340,  # Zenith Auto: EUR 68,000
            0.320,  # NordAuto: EUR 64,000
            0.360,  # Terra Motors: EUR 72,000
            0.300,  # Voltis: EUR 60,000
        ]
    )

    utilities, shares, quantities = mnl_quantities(
        alpha=alpha,
        prices=prices,
        beta=beta,
        market_size=market_size,
        outside_utility=outside_utility,
    )

    profits = (prices - marginal_cost) * quantities
    euro_prices = prices * price_scale
    euro_margins = euro_prices - euro_cost

    cheapest_idx = int(np.argmin(prices))
    most_chosen_idx = int(np.argmax(quantities))
    most_profitable_idx = int(np.argmax(profits))

    print("\nFixed-price scenario")
    print("--------------------")
    print(f"M = {market_size:.0f}")
    print(f"beta = {beta:.2f}")
    print(f"outside utility u_0 = {outside_utility:.2f}")
    print(f"marginal cost c = {marginal_cost:.2f} = EUR {euro_cost:,.0f}")
    print()

    for firm, product, p_norm, p_eur, a, u, s, q, margin_eur, pi in zip(
        firms,
        products,
        prices,
        euro_prices,
        alpha,
        utilities,
        shares,
        quantities,
        euro_margins,
        profits,
        strict=True,
    ):
        print(
            f"{firm:12s} | {product:20s} | "
            f"p = {p_norm:.3f} = EUR {p_eur:8,.0f} | "
            f"alpha = {a:5.2f} | "
            f"utility = {u:6.3f} | "
            f"share = {s:6.2%} | "
            f"quantity = {q:7.2f} | "
            f"margin = EUR {margin_eur:8,.0f} | "
            f"profit = {pi:7.2f}"
        )

    print("\nCheapest car:")
    print(f"  {firms[cheapest_idx]} at EUR {euro_prices[cheapest_idx]:,.0f}")

    print("Most chosen car:")
    print(f"  {firms[most_chosen_idx]} with {quantities[most_chosen_idx]:.2f} expected sales")

    print("Most profitable car:")
    print(f"  {firms[most_profitable_idx]} with normalized profit {profits[most_profitable_idx]:.2f}")

    deviation_table(
        firms=firms,
        alpha=np.array(alpha),
        prices=prices,
        price_grid=simulation_price_grid,
        beta=beta,
        market_size=market_size,
        outside_utility=outside_utility,
        marginal_costs=marginal_costs,
        price_scale=price_scale,
    )
    # ---------------------------------------------------------------------
    # Common text boxes
    # ---------------------------------------------------------------------
    parameter_text = (
        f"Market parameters\n"
        f"M = {market_size:.0f} consumers\n"
        f"beta = {beta:.2f}\n"
        f"u_0 = {outside_utility:.2f}\n"
        f"c = {marginal_cost:.2f} = EUR {euro_cost:,.0f}\n"
        f"Price scale = EUR {price_scale:,.0f}"
    )

    # ---------------------------------------------------------------------
    # Plot 1: fixed-price quantities
    # ---------------------------------------------------------------------
    x = np.arange(len(firms))

    plt.figure(figsize=(13, 6))
    plt.bar(x, quantities)

    plt.xticks(x, firms, rotation=25, ha="right")
    plt.ylabel("Expected quantity sold")
    plt.title("Fixed MNL car market: Voltis is cheaper, but Apex sells more")

    for idx in x:
        label = (
            f"price: EUR {euro_prices[idx] / 1000:.0f}k\n"
            f"alpha: {alpha[idx]:.2f}\n"
            f"u: {utilities[idx]:.2f}\n"
            f"share: {shares[idx]:.1%}\n"
            f"q: {quantities[idx]:.0f}\n"
            f"profit: {profits[idx]:.1f}"
        )
        plt.text(
            idx,
            quantities[idx] + 5,
            label,
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.text(
        0.98,
        0.02,
        parameter_text,
        transform=plt.gca().transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
    )

    plt.text(
        cheapest_idx,
        quantities[cheapest_idx] * 0.55,
        "CHEAPEST\nCAR",
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
    )

    plt.text(
        most_chosen_idx,
        quantities[most_chosen_idx] * 0.55,
        "MOST\nCHOSEN",
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
    )

    plt.tight_layout()
    plt.savefig("car_market_fixed_scenario_explained.png", dpi=200)
    plt.show()

    # ---------------------------------------------------------------------
    # Plot 2 and 3: vary Apex price while keeping all other prices fixed
    # ---------------------------------------------------------------------
    apex_idx = 0
    voltis_idx = 4

    # Smooth plotting grid: EUR 30,000 to EUR 90,000
    apex_price_grid = np.linspace(0.15, 0.45, 500)

    apex_quantities = []
    voltis_quantities = []
    apex_profits = []
    voltis_profits = []

    for apex_price in apex_price_grid:
        varied_prices = prices.copy()
        varied_prices[apex_idx] = apex_price

        _, _, varied_quantities = mnl_quantities(
            alpha=alpha,
            prices=varied_prices,
            beta=beta,
            market_size=market_size,
            outside_utility=outside_utility,
        )

        varied_profits = (varied_prices - marginal_cost) * varied_quantities

        apex_quantities.append(varied_quantities[apex_idx])
        voltis_quantities.append(varied_quantities[voltis_idx])
        apex_profits.append(varied_profits[apex_idx])
        voltis_profits.append(varied_profits[voltis_idx])

    apex_quantities = np.array(apex_quantities)
    voltis_quantities = np.array(voltis_quantities)
    apex_profits = np.array(apex_profits)
    voltis_profits = np.array(voltis_profits)

    voltis_price = prices[voltis_idx]

    # Equal-sales threshold:
    # alpha_Apex - beta * p_Apex = alpha_Voltis - beta * p_Voltis
    equal_sales_threshold = (
        voltis_price + (alpha[apex_idx] - alpha[voltis_idx]) / beta
    )

    voltis_info = (
        f"Voltis fixed\n"
        f"price = {voltis_price:.3f} = EUR {euro_price(voltis_price):,.0f}\n"
        f"alpha = {alpha[voltis_idx]:.4f}\n"
        f"c = {marginal_cost:.2f} = EUR {euro_cost:,.0f}"
    )

    apex_info = (
        f"Apex varies\n"
        f"alpha = {alpha[apex_idx]:.4f}\n"
        f"c = {marginal_cost:.2f} = EUR {euro_cost:,.0f}"
    )

    # ---------------------------------------------------------------------
    # Find all equal-profit thresholds
    # ---------------------------------------------------------------------
    profit_difference = apex_profits - voltis_profits

    crossing_indices = np.where(
        np.sign(profit_difference[:-1]) != np.sign(profit_difference[1:])
    )[0]

    equal_profit_thresholds: list[float] = []

    for idx in crossing_indices:
        x0 = apex_price_grid[idx]
        x1 = apex_price_grid[idx + 1]
        y0 = profit_difference[idx]
        y1 = profit_difference[idx + 1]

        # Linear interpolation for a more precise crossing
        if y1 != y0:
            crossing_price = x0 - y0 * (x1 - x0) / (y1 - y0)
            equal_profit_thresholds.append(float(crossing_price))

    print("\nEqual-profit thresholds")
    print("-----------------------")
    if not equal_profit_thresholds:
        print("No equal-profit threshold in plotted range.")
    else:
        for i, threshold in enumerate(equal_profit_thresholds, start=1):
            print(f"Equal profit #{i}: EUR {threshold * price_scale:,.0f}")

    # ---------------------------------------------------------------------
    # Plot 2: expected sales comparison
    # ---------------------------------------------------------------------
    plt.figure(figsize=(13, 6))

    plt.plot(
        apex_price_grid * price_scale,
        apex_quantities,
        label="Apex expected sales",
    )

    plt.plot(
        apex_price_grid * price_scale,
        voltis_quantities,
        label="Voltis expected sales",
    )

    plt.axvline(
        voltis_price * price_scale,
        linestyle=":",
        label=f"Voltis fixed price: EUR {voltis_price * price_scale:,.0f}",
    )

    plt.axvline(
        equal_sales_threshold * price_scale,
        linestyle="--",
        label=f"Equal expected sales: EUR {equal_sales_threshold * price_scale:,.0f}",
    )

    plt.xlabel("Apex Motors price in EUR")
    plt.ylabel("Expected quantity sold")
    plt.title("Apex price sensitivity, with Voltis price fixed")

    plt.text(
        0.02,
        0.95,
        parameter_text,
        transform=plt.gca().transAxes,
        ha="left",
        va="top",
        fontsize=10,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
    )

    plt.text(
        0.98,
        0.95,
        voltis_info + "\n\n" + apex_info,
        transform=plt.gca().transAxes,
        ha="right",
        va="top",
        fontsize=10,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
    )

    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig("apex_vs_voltis_sales_explained.png", dpi=200)
    plt.show()

    # ---------------------------------------------------------------------
    # Plot 3: profit comparison with both equal-profit points
    # ---------------------------------------------------------------------
    plt.figure(figsize=(13, 6))

    plt.plot(
        apex_price_grid * price_scale,
        apex_profits,
        label="Apex normalized profit",
    )

    plt.plot(
        apex_price_grid * price_scale,
        voltis_profits,
        label="Voltis normalized profit",
    )

    plt.axvline(
        voltis_price * price_scale,
        linestyle=":",
        label=f"Voltis fixed price: EUR {voltis_price * price_scale:,.0f}",
    )

    plt.axvline(
        equal_sales_threshold * price_scale,
        linestyle="--",
        label=f"Equal expected sales: EUR {equal_sales_threshold * price_scale:,.0f}",
    )

    for i, threshold in enumerate(equal_profit_thresholds, start=1):
        threshold_eur = threshold * price_scale

        plt.axvline(
            threshold_eur,
            linestyle="-.",
            label=f"Equal profit #{i}: EUR {threshold_eur:,.0f}",
        )

        plt.text(
            threshold_eur + 500,
            plt.ylim()[1] * (0.08 + 0.08 * i),
            f"Equal profit #{i}\nEUR {threshold_eur:,.0f}",
            fontsize=9,
            va="bottom",
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.75},
        )

    plt.xlabel("Apex Motors price in EUR")
    plt.ylabel("Normalized profit")
    plt.title("Equal expected sales is not the same as equal profit")

    plt.text(
        0.02,
        0.95,
        parameter_text,
        transform=plt.gca().transAxes,
        ha="left",
        va="top",
        fontsize=10,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
    )

    plt.text(
        0.98,
        0.95,
        voltis_info + "\n\n" + apex_info,
        transform=plt.gca().transAxes,
        ha="right",
        va="top",
        fontsize=10,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
    )

    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig("apex_vs_voltis_profit_explained.png", dpi=200)
    plt.show()


    equilibrium_prices = iterate_best_responses(
        alpha=np.array(alpha),
        initial_prices=prices,
        price_grid=simulation_price_grid,
        beta=beta,
        market_size=market_size,
        outside_utility=outside_utility,
        marginal_costs=marginal_costs,
    )

    print("\nApproximate Bertrand-Nash equilibrium prices")
    print("--------------------------------------------")
    for firm, p in zip(firms, equilibrium_prices, strict=True):
        print(f"{firm:12s} | EUR {p * price_scale:,.0f}")

    deviation_table(
        firms=firms,
        alpha=np.array(alpha),
        prices=equilibrium_prices,
        price_grid=simulation_price_grid,
        beta=beta,
        market_size=market_size,
        outside_utility=outside_utility,
        marginal_costs=marginal_costs,
        price_scale=price_scale,
    )


    plot_deviation_gains(
        firms=firms,
        alpha=np.array(alpha),
        prices=prices,
        price_grid=simulation_price_grid,
        beta=beta,
        market_size=market_size,
        outside_utility=outside_utility,
        marginal_costs=marginal_costs,
        price_scale=price_scale,
        filename="deviation_gains_fixed_prices.png",
    )

    plot_deviation_gains(
        firms=firms,
        alpha=np.array(alpha),
        prices=equilibrium_prices,
        price_grid=simulation_price_grid,
        beta=beta,
        market_size=market_size,
        outside_utility=outside_utility,
        marginal_costs=marginal_costs,
        price_scale=price_scale,
        filename="deviation_gains_equilibrium_prices.png",
    )


if __name__ == "__main__":
    main()

    cars = [
        [1, "Apex Motors", "Executive EV Sedan", 0.80, 0.75, 0.55, 0.60, 0.75],
        [2, "Zenith Auto", "Sport GT EV", 0.70, 0.60, 0.95, 0.35, 0.35],
        [3, "NordAuto", "Family EV SUV", 0.45, 0.65, 0.30, 0.60, 0.95],
        [4, "Terra Motors", "Utility EV Pickup", 0.55, 0.70, 0.35, 0.45, 0.90],
        [5, "Voltis", "City EV Compact", 0.35, 0.40, 0.20, 0.85, 0.65],
    ]

    theta = [0.50, 0.70, 0.35, 0.30, 0.25]

    s = [
        sum(value * weight for value, weight in zip(car[3:], theta)) 
        for car in cars
    ]

    print(s)

