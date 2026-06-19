# Product

## Register

brand

## Users

Quantitative researchers, trading-desk engineers, and technical recruiters evaluating the
author's work. They arrive skeptical: they have seen many backtests that look profitable only
because they leak future information or ignore trading costs. Their job-to-be-done is to decide,
quickly and with evidence, whether this system is statistically honest and engineered with care.

## Product Purpose

A single-page showcase that explains the statistical-arbitrage backtester end to end — the math
(cointegration, the Ornstein-Uhlenbeck spread model, the ADF/MacKinnon test, multiple-testing
control), the engineering (a Numba event loop replaying millions of ticks), and the results
(walk-forward, post-friction performance). Every number and chart is generated from a real run of
the engine, not mocked. Success is a reader coming away convinced the platform defends against
look-ahead bias and phantom alpha.

## Brand Personality

Precise, scholarly, quietly confident. It reads like a well-typeset research paper, not a sales
page: claims are stated plainly and backed by a figure or a derivation. The voice never oversells;
the rigor is the pitch.

## Anti-references

- SaaS landing pages: gradient hero, hero-metric template, identical feature-card grids.
- Neon-green-on-black "hacker terminal" and navy-and-gold "fintech" clichés.
- The saturated editorial fingerprint: italic display-serif headline + tracked lowercase mono
  eyebrows above every section + three rule-separated columns. We earn the editorial register
  through real math and data viz, and avoid the costume.
- Decorative charts. Every figure must carry information a reader needs.

## Design Principles

- **Show the evidence.** Each claim is adjacent to the figure or equation that proves it.
- **Real data only.** Visuals are driven by an actual engine run; no invented numbers.
- **Honesty as the aesthetic.** The look signals scientific restraint — the rigor is the brand.
- **Information density without clutter.** Generous whitespace, but figures are dense and precise.
- **Math is first-class.** Equations are typeset (KaTeX), not screenshots or prose paraphrases.

## Accessibility & Inclusion

Target WCAG AA: body text ≥4.5:1, large text ≥3:1. Charts encode series with shape/label, not
color alone. Full `prefers-reduced-motion` alternative (reveals become instant; no parallax).
