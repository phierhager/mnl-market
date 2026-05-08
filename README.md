# MNL Car-Market Demand Visualization

This project visualizes demand, market shares, profits, and unilateral pricing incentives in a differentiated-products multinomial logit (MNL) car market.

The main takeaway is:

> The cheapest car is not necessarily the most chosen car.

In this example, Voltis offers the cheapest vehicle, but Apex Motors can still sell more because its product has higher perceived quality.

---

## Overview

The script simulates a market with five electric vehicles:

| Firm | Product |
|---|---|
| Apex Motors | Executive EV Sedan |
| Zenith Auto | Sport GT EV |
| NordAuto | Family EV SUV |
| Terra Motors | Utility EV Pickup |
| Voltis | City EV Compact |

Each car has product attributes such as quality, range, performance, compactness, and utility. These attributes are weighted by consumer preferences to form a product-specific demand intercept, `alpha`.

Demand is computed using a multinomial logit model:

```text
u_i = alpha_i - beta * p_i
```

where:

- `u_i` is the utility of product `i`
- `alpha_i` is the product attractiveness score
- `beta` is price sensitivity
- `p_i` is the normalized price

Market share is:

```text
s_i = exp(u_i) / (exp(u_0) + sum_j exp(u_j))
```

Quantity sold is:

```text
q_i = M * s_i
```

where `M` is the market size.

---

## Running the script

Install the required Python packages:

```bash
pip install numpy matplotlib
```

Run:

```bash
python plot_car_market_mnl_explained.py
```

The script prints model outputs to the console and saves several explanatory figures as PNG files.

---

## Generated figures

### 1. Fixed-price market outcome

![Fixed MNL car market outcome](car_market_fixed_scenario_explained.png)

This chart shows expected quantities sold at the fixed prices used in the example.

Although Voltis is the cheapest car, Apex Motors sells more because Apex has a higher product attractiveness score. The MNL model therefore captures both price competition and product differentiation.

---

### 2. Apex price sensitivity

![Apex versus Voltis expected sales](apex_vs_voltis_sales_explained.png)

This figure varies only the Apex Motors price while holding the Voltis price fixed.

It shows how Apex expected sales decline as its price rises, and where Apex and Voltis would have equal expected sales. The equal-sales threshold is determined by the point where their utilities are equal.

---

### 3. Profit comparison

![Apex versus Voltis profit](apex_vs_voltis_profit_explained.png)

This figure compares normalized profits for Apex and Voltis as the Apex price changes.

The key insight is that equal expected sales does not imply equal profit. Profits depend on both quantity and price-cost margin.

---

### 4. Deviation incentives from fixed prices

![Deviation gains at fixed prices](deviation_gains_fixed_prices.png)

This chart shows each firm's gain from its best unilateral price deviation, holding rival prices fixed.

Positive gains indicate that the fixed-price scenario is not a Nash equilibrium because at least one firm can increase profit by changing only its own price.

---

### 5. Deviation incentives near equilibrium

![Deviation gains at equilibrium prices](deviation_gains_equilibrium_prices.png)

The script also approximates a simultaneous-price Bertrand-Nash equilibrium using iterated best responses.

At the approximate equilibrium, unilateral deviation gains should be close to zero, meaning no firm has a meaningful profitable one-firm price deviation on the chosen price grid.

---

## Model components

### Demand

Demand is computed with the function:

```python
mnl_quantities(alpha, prices, beta, market_size, outside_utility)
```

It returns:

1. product utilities
2. market shares
3. expected quantities

### Profit

Firm profit is:

```text
profit_i = (p_i - c_i) * q_i
```

where `c_i` is marginal cost.

The script uses a normalized marginal cost of `0.15`, equivalent to EUR 30,000 under the price scale.

### Best responses

For each firm, the script searches over a grid of candidate prices and finds the price that maximizes that firm's profit, holding rival prices fixed.

```python
best_response_for_firm(...)
```

### Approximate equilibrium

The script uses iterated best responses to approximate a simultaneous-price Nash equilibrium:

```python
iterate_best_responses(...)
```

This is a grid-based approximation, so the result depends on the resolution of the price grid.

---

## Key parameters

| Parameter | Value | Meaning |
|---|---:|---|
| `market_size` | `1000` | Number of consumers |
| `beta` | `10.0` | Price sensitivity |
| `outside_utility` | `0.0` | Utility of not buying any car |
| `marginal_cost` | `0.15` | Normalized marginal cost |
| `price_scale` | `200,000` | Conversion from normalized price to EUR |

---

## Interpretation

This example illustrates several core ideas from differentiated-products demand and pricing models:

- Lower price does not guarantee higher demand.
- Product quality and consumer preferences can outweigh price differences.
- Equal quantities and equal profits are different concepts.
- A fixed-price scenario may not be strategically stable.
- Bertrand-Nash prices can be approximated by iterated best responses.

---

## Output files

Running the script generates:

```text
car_market_fixed_scenario_explained.png
apex_vs_voltis_sales_explained.png
apex_vs_voltis_profit_explained.png
deviation_gains_fixed_prices.png
deviation_gains_equilibrium_prices.png
```

Place these images in the same directory as this README so that the embedded figures display correctly on GitHub or other Markdown viewers.