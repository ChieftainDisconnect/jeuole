# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Import this module once (before generating a batch) to register every
hypothesis family with research.engine.generator. Keeping registration in one
place means adding a new family later is a one-line addition here, not a
scattered set of import-order assumptions.
"""

from research.engine import generator
from research.hypotheses.direction_regime import RegimeConditionedDirectionFamily
from research.hypotheses.instrument_families import StepRangeBreakDirectionFamily
from research.hypotheses.microstructure import CrossSymbolLeadLagFamily
from research.hypotheses.pricing_mispricing import (
    DigitMatchDifferFamily,
    DigitOverUnderFamily,
    HigherLowerMispricingFamily,
    RegimeConditionedHigherLowerFamily,
)

# BoomCrashHazardAccumulatorFamily is intentionally NOT registered - retired after a live
# run produced edges up to +61%, which turned out to be a proxy-vs-reality bug (see its
# class docstring in instrument_families.py), not a discovery. The real fix isn't
# available: Deriv's own ticks_stayed_in survival data is a fixed 100-sample array per
# (symbol, growth_rate) that doesn't grow with more requests, well under the 500-per-stage
# minimum this pipeline requires for any verdict. Kept in the codebase as a documented
# negative result, not as usable code.

_REGISTERED = False


def ensure_registered() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    generator.register(DigitOverUnderFamily())
    generator.register(DigitMatchDifferFamily())
    generator.register(HigherLowerMispricingFamily())
    generator.register(RegimeConditionedHigherLowerFamily())
    generator.register(RegimeConditionedDirectionFamily())
    generator.register(CrossSymbolLeadLagFamily())
    generator.register(StepRangeBreakDirectionFamily())
    _REGISTERED = True
